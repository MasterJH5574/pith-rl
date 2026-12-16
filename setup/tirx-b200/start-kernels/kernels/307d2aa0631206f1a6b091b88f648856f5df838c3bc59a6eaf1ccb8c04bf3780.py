# M-grouped FP8 GEMM, DeepGEMM contiguous layout, B200 (sm_100a).
# CTA = 512 threads computes a 128(M) x 128(N) D tile for one A 128-row block.
# K is partitioned at the 128-K granularity of SFA/SFB: per chunk, mma.sync
# m16n8k32 e4m3 accumulates in FP32 regs, the chunk is scaled by
# SFA[row,kc]*SFB[g,nb,kc] (powers of two) and added to the tile accumulator.
# 3-stage cp.async pipeline; 144-byte padded smem rows (ldmatrix-friendly).
import tirx_kernels.tirx_lite as txl

_CP16 = "cp.async.ca.shared.global"
_LDT4 = "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
_LDT2 = "ldmatrix.sync.aligned.m8n8.x2.shared.b16"
_MMA = "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"


def cp_tile(dst, src, st, r0, c0, tid):
    for s in range(2):
        row = (s << 6) + (tid % 64)
        col = (tid // 64) * 16
        txl.ptx[_CP16](dst.ptr_to([st, row, col]), src.ptr_to([r0 + row, c0 + col]), 16, 16)


@txl.kernel()
def grouped_fp8_gemm(
    A: txl.Tensor((16384, 1024), "uint8"),
    SFA: txl.Tensor((16384, 8), "float32"),
    B: txl.Tensor((4, 512, 1024), "uint8"),
    SFB: txl.Tensor((4, 4, 8), "float32"),
    M_INDICES: txl.Tensor((16384,), "int32"),
    D: txl.Tensor((16384, 512), "bfloat16"),
):
    txl.device_entry(
        launch=txl.cuda.LaunchConfig(grid=(512,), block=512),
        kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
    )
    pool = txl.smem_pool()
    sA = pool.alloc((3, 128, 144), "uint8")
    sB = pool.alloc((3, 128, 144), "uint8")

    cta = txl.cta_id()
    nb = cta % 4
    mb = cta // 4
    tid = txl.thread_id()
    lane = txl.lane_id()
    w = txl.warp_id()
    rb = w // 4
    cb = w % 4

    g = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(g, M_INDICES.ptr_to([mb * 128]))
    with txl.if_(g >= txl.int32(0)):
        with txl.then_():
            sfa = txl.alloc_local([32], "float32")
            sfb = txl.alloc_local([8], "float32")
            acc = txl.alloc_local([32], "float32")
            rr0 = mb * 128 + rb * 32 + (lane // 4)
            for kk in range(8):
                for ss in range(4):
                    txl.ptx.ld.global_.f32(sfa[kk * 4 + ss], SFA.ptr_to([rr0 + 8 * ss, kk]))
                txl.ptx.ld.global_.f32(sfb[kk], SFB.ptr_to([g, nb, kk]))
            for q in range(32):
                txl.assign(acc[q], txl.float32(0.0))

            Bv = B.view(2048, 1024)
            cb0 = g * 512 + nb * 128
            cp_tile(sA, A, 0, mb * 128, 0, tid)
            cp_tile(sB, Bv, 0, cb0, 0, tid)
            txl.ptx.cp.async_.commit_group()
            cp_tile(sA, A, 1, mb * 128, 128, tid)
            cp_tile(sB, Bv, 1, cb0, 128, tid)
            txl.ptx.cp.async_.commit_group()
            aF = txl.alloc_local([8], "uint32")
            bF = txl.alloc_local([8], "uint32")
            chunk = txl.alloc_local([32], "float32")
            for kc in range(8):
                st = kc % 3
                txl.cuda.cta_sync()
                if kc < 6:
                    nst = (kc + 2) % 3
                    cp_tile(sA, A, nst, mb * 128, (kc + 2) * 128, tid)
                    cp_tile(sB, Bv, nst, cb0, (kc + 2) * 128, tid)
                    txl.ptx.cp.async_.commit_group()
                txl.ptx.cp.async_.wait_group(min(2, 9 - kc - 2))
                txl.cuda.cta_sync()
                for q in range(32):
                    txl.assign(chunk[q], txl.float32(0.0))
                for ks in range(4):
                    for i in range(2):
                        arow = rb * 32 + i * 16 + (lane % 16)
                        acol = ks * 32 + (lane // 16) * 16
                        txl.ptx[_LDT4](aF[i * 4], aF[i * 4 + 1], aF[i * 4 + 2], aF[i * 4 + 3],
                                       sA.ptr_to([st, arow, acol]))
                    for j in range(4):
                        brow = cb * 32 + j * 8 + (lane % 8)
                        bcol = ks * 32 + txl.min(lane // 8, txl.int32(1)) * 16
                        txl.ptx[_LDT2](bF[j * 2], bF[j * 2 + 1], sB.ptr_to([st, brow, bcol]))
                    for i in range(2):
                        for j in range(4):
                            base = (i * 4 + j) * 4
                            txl.ptx[_MMA](
                                chunk[base], chunk[base + 1], chunk[base + 2], chunk[base + 3],
                                aF[i * 4], aF[i * 4 + 1], aF[i * 4 + 2], aF[i * 4 + 3],
                                bF[j * 2], bF[j * 2 + 1],
                                chunk[base], chunk[base + 1], chunk[base + 2], chunk[base + 3])
                for i in range(2):
                    for p in range(16):
                        sc = sfa[kc * 4 + i * 2 + (p % 4) // 2] * sfb[kc]
                        txl.ptx.fma.rn.f32(acc[i * 16 + p], sc, chunk[i * 16 + p], acc[i * 16 + p])
            D32 = D.view("uint32")
            colb = nb * 64 + cb * 16 + (lane % 4)
            for i in range(2):
                rowb = mb * 128 + rb * 32 + i * 16 + (lane // 4)
                for j in range(4):
                    base = (i * 4 + j) * 4
                    rr = txl.local_scalar("uint32")
                    txl.ptx.cvt.rn.bf16x2.f32(rr, acc[base + 1], acc[base])
                    txl.ptx.st.global_.u32(D32.ptr_to([rowb, colb + j * 4]), rr)
                    txl.ptx.cvt.rn.bf16x2.f32(rr, acc[base + 3], acc[base + 2])
                    txl.ptx.st.global_.u32(D32.ptr_to([rowb + 8, colb + j * 4]), rr)
