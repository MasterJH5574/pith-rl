"""M-grouped FP8 (e4m3) GEMM, DeepGEMM contiguous layout, sm_100a, mma.sync path."""
import tirx_kernels.tirx_lite as txl

_MMA = "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"
_CP = "cp.async.ca.shared.global"
_PITCH = 144
_STAGES = 2


def _sbyte(buf, row, colb):
    c = (colb >> 4) ^ (row & 7)
    return buf.ptr_to([(row * _PITCH + 16 * c + (colb & 15))])


def _issue_stage(bufA, bufB, A, B, mb, nt, g, j):
    pooloff = txl.thread_id()
    t = txl.local_scalar("uint32")
    for i in range(4):
        idx = pooloff + 256 * i
        r = idx >> 3
        c = idx & 7
        gcol = j * 128 + c * 16
        dst = r * _PITCH + 16 * ((c ^ (r & 7)))
        for h in range(4):
            txl.ptx.ld.global_.b32(t, A.ptr_to([mb * 128 + r, gcol + 4 * h]))
            txl.ptx.st.shared_.b32(bufA.ptr_to([dst + 4 * h]), t)
            txl.ptx.ld.global_.b32(t, B.ptr_to([g, nt * 128 + r, gcol + 4 * h]))
            txl.ptx.st.shared_.b32(bufB.ptr_to([dst + 4 * h]), t)


@txl.kernel()
def grouped_fp8_gemm(A: txl.Tensor((16384, 1024), "uint8"),
                     SFA: txl.Tensor((16384, 8), "float32"),
                     B: txl.Tensor((4, 512, 1024), "uint8"),
                     SFB: txl.Tensor((4, 4, 8), "float32"),
                     M_INDICES: txl.Tensor((16384,), "int32"),
                     D: txl.Tensor((16384, 512), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(4, 128), block=256))
    nt = txl.cuda.block_idx("x")
    mb = txl.cuda.block_idx("y")
    pool = txl.smem_pool()
    a0_ = pool.alloc([128 * _PITCH], "uint8", align=16)
    a1_ = pool.alloc([128 * _PITCH], "uint8", align=16)
    b0_ = pool.alloc([128 * _PITCH], "uint8", align=16)
    b1_ = pool.alloc([128 * _PITCH], "uint8", align=16)
    gsi = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(gsi, M_INDICES.ptr_to([mb * 128]))
    gs = txl.Select(gsi < 0, txl.int32(0), gsi)
    ABT = [(a0_, b0_), (a1_, b1_)]
    if True:
            tid = txl.thread_id()
            lane = tid & 31
            t3 = lane & 3
            g4 = lane >> 2
            warp = tid >> 5
            wm = warp & 3
            wn = warp >> 2
            G = txl.uint32(4)
            _issue_stage(a0_, b0_, A, B, mb, nt, gs, 0)
            f = txl.alloc_local((64,), "float32")
            for i in range(64):
                txl.ptx.mov.b32(f[i], txl.float32(0.0))
            sf = txl.local_scalar("float32")
            for j in range(8):
                txl.cuda.cta_sync()
                ca, cb = ABT[j & 1]
                acc = txl.alloc_local((64,), "float32")
                for i in range(64):
                    txl.ptx.mov.b32(acc[i], txl.float32(0.0))
                fr = txl.alloc_local((4,), "uint32")
                fb = txl.alloc_local((2,), "uint32")
                txl.ptx.ld.global_.f32(sf, SFB.ptr_to([gs, nt, j]))
                for ks in range(4):
                    c0 = 32 * ks + 4 * t3
                    for mi in range(2):
                        r0 = wm * 32 + mi * 16 + g4
                        r1 = r0 + 8
                        txl.ptx.ld.shared.b32(fr[0], _sbyte(ca, r0, c0))
                        txl.ptx.ld.shared.b32(fr[1], _sbyte(ca, r1, c0))
                        txl.ptx.ld.shared.b32(fr[2], _sbyte(ca, r0, c0 + 16))
                        txl.ptx.ld.shared.b32(fr[3], _sbyte(ca, r1, c0 + 16))
                        for nn in range(8):
                            rb = wn * 64 + nn * 8 + g4
                            txl.ptx.ld.shared.b32(fb[0], _sbyte(cb, rb, c0))
                            txl.ptx.ld.shared.b32(fb[1], _sbyte(cb, rb, c0 + 16))
                            base = (mi * 8 + nn) * 4
                            txl.ptx[_MMA](acc[base], acc[base + 1], acc[base + 2],
                                          acc[base + 3], fr[0], fr[1], fr[2], fr[3],
                                          fb[0], fb[1], acc[base], acc[base + 1],
                                          acc[base + 2], acc[base + 3])
                sfa = txl.alloc_local((4,), "float32")
                for mi in range(2):
                    for hh in range(2):
                        r = mb * 128 + wm * 32 + mi * 16 + g4 + 8 * hh
                        txl.ptx.ld.global_.f32(sfa[mi * 2 + hh], SFA.ptr_to([r, j]))
                for mi in range(2):
                    for hh in range(2):
                        s = txl.local_scalar("float32")
                        txl.ptx.mul.f32(s, sfa[mi * 2 + hh], sf)
                        for nn in range(8):
                            base = (mi * 8 + nn) * 4 + 2 * hh
                            txl.ptx.fma.rn.f32(f[base], acc[base], s, f[base])
                            txl.ptx.fma.rn.f32(f[base + 1], acc[base + 1], s, f[base + 1])
                if j < 7:
                    _issue_stage(ABT[(j + 1) & 1][0], ABT[(j + 1) & 1][1],
                                 A, B, mb, nt, gs, j + 1)
            D32 = D.view("uint32")
            pk = txl.local_scalar("uint32")
            for mi in range(2):
                for hh in range(2):
                    for nn in range(8):
                        base = (mi * 8 + nn) * 4 + 2 * hh
                        txl.ptx.cvt.rn.bf16x2.f32(pk, f[base + 1], f[base])
                        row = mb * 128 + wm * 32 + mi * 16 + g4 + 8 * hh
                        col = (nt * 128 + wn * 64 + nn * 8 + 2 * t3) // 2
                        txl.ptx.st.global_.b32(D32.ptr_to([row, col]), pk)
