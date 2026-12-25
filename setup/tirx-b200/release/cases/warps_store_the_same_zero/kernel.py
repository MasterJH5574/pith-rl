"""M-grouped FP8 (e4m3) GEMM, DeepGEMM contiguous layout, B200 (sm_100a).

D[r, n] = sum_k e4m3(A[r,k]) * SFA[r,k/128] * e4m3(B[g,n,k]) * SFB[g,n/128,k/128]

All scales are powers of two, so per-128-k-chunk scale factors are folded into
FP32 accumulator registers after each chunk; the FP32 running sum is rounded to
BF16 once at the end.

Implementation: one CTA per (128-row M block, 128-col N tile) -> grid 512,
256 threads (8 warps); each warp owns a 16-row x 128-col slice and uses
mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32. The 512 A/B vector tiles
(128 x 32 bytes) are staged in shared memory with a four-stage cp.async ring:
per ring step l = kc*4+kt the ring prefetches stage l+1, commits, waits until
stage l's own data has landed wait_group(1), cta_synchronizes, loads fragments,
issues 16 mmas.
Written from scratch with txl.ptx; no public source reused.
"""
import tirx_kernels.tirx_lite as txl


@txl.kernel()
def grouped_fp8_gemm(
    A: txl.Tensor((16384, 1024), "uint8"),
    SFA: txl.Tensor((16384, 8), "float32"),
    B: txl.Tensor((4, 512, 1024), "uint8"),
    SFB: txl.Tensor((4, 4, 8), "float32"),
    M_INDICES: txl.Tensor((16384,), "int32"),
    D: txl.Tensor((16384, 512), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=512, block=256))

    cta = txl.cta_id()
    mblk = cta >> 2
    n0 = cta & 3
    mbase = mblk * 128
    tid = txl.thread_id()
    w = txl.warp_id()
    lane = txl.lane_id()
    gid = lane >> 2
    t4 = lane & 3
    a_row = (tid >> 1) & 127
    a_half = tid & 1
    D32 = D.view("uint32")  # (16384, 256): two packed bf16 per element

    pool = txl.smem_pool()
    As = pool.alloc([4, 128, 32], "uint8")
    Bs = pool.alloc([4, 128, 32], "uint8")
    Asu = As.view("uint32").view(-1)
    BsU = Bs.view("uint32").view(-1)

    g = txl.local_scalar("int32", init=0)
    txl.ptx.ld.global_.s32(g, M_INDICES.ptr_to([mbase]))
    with txl.if_(g >= 0), txl.then_():
        Bbase = n0 * 128

        c = [txl.local_scalar("float32", init=0.0) for _ in range(64)]  # per-chunk acc [n8;r0,c0;rh;ch]
        S = [txl.local_scalar("float32", init=0.0) for _ in range(64)]  # running fp32 sum
        bf = [txl.local_scalar("uint32", init=0) for _ in range(32)]    # B frags: [n8][0,1]
        af = [txl.local_scalar("uint32", init=0) for _ in range(4)]     # A frags: [j]
        f0 = txl.local_scalar("float32", init=0.0)
        f1 = txl.local_scalar("float32", init=0.0)
        sb = txl.local_scalar("float32", init=0.0)
        kapx = txl.float32(0.0)
        drow = mbase + 16 * w + gid

        # ---------------- stage-0 prologue ----------------
        txl.ptx.cp.async_.cg.shared.global_(
            As.ptr_to([0, a_row, a_half * 16]),
            A.ptr_to([mbase + a_row, 16 * a_half]),
            16,
            16,
        )
        txl.ptx.cp.async_.cg.shared.global_(
            Bs.ptr_to([0, a_row, a_half * 16]),
            B.ptr_to([g, Bbase + a_row, 16 * a_half]),
            16,
            16,
        )
        txl.ptx.cp.async_.commit_group()
        txl.ptx.cp.async_.commit_group()  # empty groups: keep wait_group(1)
        txl.ptx.cp.async_.commit_group()  # safe at l=0 even though g_l is issued

        with txl.serial(8) as kc:
            txl.ptx.ld.global_.f32(sb, SFB.ptr_to([g, n0, kc]))
            txl.ptx.ld.global_.f32(f0, SFA.ptr_to([drow, kc]))
            txl.ptx.ld.global_.f32(f1, SFA.ptr_to([drow + 8, kc]))
            kap0d = f0 * sb
            kap1d = f1 * sb

            for i in range(64):
                txl.assign(c[i], kapx)

            with txl.serial(4) as kt:
                kl = kc * 4 + kt
                # prefetch ring step kl+1 into stage (kl+1)&3
                txl.ptx.cp.async_.cg.shared.global_(
                    As.ptr_to([((kl + 1) & 3), a_row, a_half * 16]),
                    A.ptr_to([mbase + a_row, (kl + 1) * 32 + a_half * 16]),
                    16,
                    16,
                    pred=kl < 31,
                )
                txl.ptx.cp.async_.cg.shared.global_(
                    Bs.ptr_to([((kl + 1) & 3), a_row, a_half * 16]),
                    B.ptr_to([g, Bbase + a_row, (kl + 1) * 32 + a_half * 16]),
                    16,
                    16,
                    pred=kl < 31,
                )
                txl.ptx.cp.async_.commit_group()
                txl.ptx.cp.async_.wait_group(1)
                txl.cuda.cta_sync()  # every thread's stage-k data is in

                stage = kl & 3
                for j in range(4):
                    txl.ptx.ld.shared.u32(
                        af[j],
                        Asu.ptr_to([stage * 1024 + (16 * w + gid + 8 * (j & 1)) * 8 + 4 * (j >> 1) + t4]),
                    )
                for bb in range(16):
                    txl.ptx.ld.shared.u32(
                        bf[2 * bb],
                        BsU.ptr_to([stage * 1024 + (8 * bb + gid) * 8 + t4]),
                    )
                    txl.ptx.ld.shared.u32(
                        bf[2 * bb + 1],
                        BsU.ptr_to([stage * 1024 + (8 * bb + gid) * 8 + 4 + t4]),
                    )
                for bb in range(16):
                    txl.ptx.mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32(
                        c[4 * bb], c[4 * bb + 1], c[4 * bb + 2], c[4 * bb + 3],
                        af[0], af[1], af[2], af[3],
                        bf[2 * bb], bf[2 * bb + 1],
                        c[4 * bb], c[4 * bb + 1], c[4 * bb + 2], c[4 * bb + 3],
                    )

            # fold this chunk's products into the running sum
            for bb in range(16):
                txl.assign(S[4 * bb], S[4 * bb] + kap0d * c[4 * bb])
                txl.assign(S[4 * bb + 1], S[4 * bb + 1] + kap0d * c[4 * bb + 1])
                txl.assign(S[4 * bb + 2], S[4 * bb + 2] + kap1d * c[4 * bb + 2])
                txl.assign(S[4 * bb + 3], S[4 * bb + 3] + kap1d * c[4 * bb + 3])

        # ---------------- epilogue: pack bf16x2 and store ----------------
        u = txl.local_scalar("uint32", init=0)
        for bb in range(16):
            txl.ptx.cvt.rn.bf16x2.f32(u, S[4 * bb + 1], S[4 * bb])
            txl.ptx.st.global_.u32(D32.ptr_to([drow, 64 * n0 + 4 * bb + t4]), u)
            txl.ptx.cvt.rn.bf16x2.f32(u, S[4 * bb + 3], S[4 * bb + 2])
            txl.ptx.st.global_.u32(D32.ptr_to([drow + 8, 64 * n0 + 4 * bb + t4]), u)
    with txl.if_(g < 0), txl.then_():
        txl.ptx.st.global_.u32(D32.ptr_to([mbase, 64 * n0 + t4]), 0)
