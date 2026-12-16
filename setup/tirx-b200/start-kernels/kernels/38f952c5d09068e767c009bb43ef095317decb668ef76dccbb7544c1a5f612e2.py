# FP8 e4m3 GEMM (DeepGEMM-style blockwise scales) on B200, warp-level mma.sync path.
import tirx_kernels.tirx_lite as txl

__all__ = ["fp8_blockwise_gemm"]

M = 4096
N = 2048
K = 2048
BM = 128
BN = 128
BK = 32
NR = 48  # smem row stride (elements = bytes), 16B aligned, ~2-way conflicts max
KS = 64  # 64 mma k steps; scales change every 4 (K//128)


@txl.kernel()
def fp8_blockwise_gemm(
    A: txl.Tensor((M, K), "uint8"),
    SFA: txl.Tensor((M, 16), "float32"),
    B: txl.Tensor((N, K), "uint8"),
    SFB: txl.Tensor((16, 16), "float32"),
    D: txl.Tensor((M, N), "bfloat16"),
):
    txl.device_entry(
        launch=txl.cuda.LaunchConfig(grid=(M // BM) * (N // BN), block=256),
        kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
    )
    tid = txl.thread_id()
    warp = txl.cast(tid >> 5, "int32")
    lane = txl.cast(tid & 31, "int32")
    cid = txl.cta_id()
    m0 = (txl.cast(cid >> 4, "int32")) * BM
    n0 = (txl.cast(cid & 15, "int32")) * BN
    wm = txl.cast(warp % 4, "int32")  # warp-tile 32 m
    wn = txl.cast(warp // 4, "int32")  # warp-tile 64 n

    pool = txl.smem_pool()
    sa = pool.alloc((2, BM, NR), "uint8", align=1024)
    sb = pool.alloc((2, BN, NR), "uint8", align=1024)

    lv = [txl.local_scalar("uint32") for _ in range(4)]
    row = txl.cast(tid >> 1, "int32")
    half = txl.cast(tid & 1, "int32")

    acc = [[[[txl.local_scalar("float32") for _ in range(4)] for _ in range(8)] for _ in range(2)]]
    bacc = [[[[txl.local_scalar("float32") for _ in range(4)] for _ in range(8)] for _ in range(2)]]
    for i in range(2):
        for j in range(8):
            for t in range(4):
                txl.assign(acc[0][i][j][t], txl.float32(0))
                txl.assign(bacc[0][i][j][t], txl.float32(0))

    r4 = txl.cast(lane >> 2, "int32")
    c2 = txl.cast(2 * (lane & 3), "int32")
    c4 = txl.cast(4 * (lane & 3), "int32")
    sa0 = txl.local_scalar("float32")
    sa1 = txl.local_scalar("float32")
    sa2 = txl.local_scalar("float32")
    sa3 = txl.local_scalar("float32")
    sbv = txl.local_scalar("float32")
    cw = txl.local_scalar("uint32")
    txl.ptx.ld.global_.v4.b32(*lv, A.ptr_to([m0 + row, half * 16]))
    txl.ptx.st.shared.v4.u32(sa.ptr_to([0, row, half * 16]), *lv)
    txl.ptx.ld.global_.v4.b32(*lv, B.ptr_to([n0 + row, half * 16]))
    txl.ptx.st.shared.v4.u32(sb.ptr_to([0, row, half * 16]), *lv)
    txl.ptx.bar.sync(txl.uint32(0), txl.uint32(256))
    with txl.serial(0, KS) as kk:
        s = txl.cast(kk & 1, "int32")
        sn = txl.cast((kk + 1) & 1, "int32")
        kn = txl.cast((kk + 1) & (KS - 1), "int32")
        txl.ptx.ld.global_.v4.b32(*lv, A.ptr_to([m0 + row, kn * BK + half * 16]))
        txl.ptx.st.shared.v4.u32(sa.ptr_to([sn, row, half * 16]), *lv)
        txl.ptx.ld.global_.v4.b32(*lv, B.ptr_to([n0 + row, kn * BK + half * 16]))
        txl.ptx.st.shared.v4.u32(sb.ptr_to([sn, row, half * 16]), *lv)
        la = [txl.local_scalar("uint32") for _ in range(4)]
        for i in range(2):
            txl.ptx.ld.shared.u32(la[0], sa.ptr_to([s, wm * 32 + i * 16 + r4, c4]))
            txl.ptx.ld.shared.u32(la[1], sa.ptr_to([s, wm * 32 + i * 16 + r4 + 8, c4]))
            txl.ptx.ld.shared.u32(la[2], sa.ptr_to([s, wm * 32 + i * 16 + r4, c4 + 16]))
            txl.ptx.ld.shared.u32(la[3], sa.ptr_to([s, wm * 32 + i * 16 + r4 + 8, c4 + 16]))
            for j in range(8):
                rb = wn * 64 + j * 8 + r4
                txl.ptx.ld.shared.u32(lv[0], sb.ptr_to([s, rb, c4]))
                txl.ptx.ld.shared.u32(lv[1], sb.ptr_to([s, rb, c4 + 16]))
                d = bacc[0][i][j]
                txl.ptx.mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32(d[0], d[1], d[2], d[3], la[0], la[1], la[2], la[3], lv[0], lv[1], d[0], d[1], d[2], d[3])
        with txl.if_((kk & 3) == 3):
            with txl.then_():
                kb = txl.cast(kk >> 2, "int32")
                txl.ptx.ld.global_.f32(sa0, SFA.ptr_to([m0 + wm * 32 + r4, kb]))
                txl.ptx.ld.global_.f32(sa1, SFA.ptr_to([m0 + wm * 32 + 8 + r4, kb]))
                txl.ptx.ld.global_.f32(sa2, SFA.ptr_to([m0 + wm * 32 + 16 + r4, kb]))
                txl.ptx.ld.global_.f32(sa3, SFA.ptr_to([m0 + wm * 32 + 24 + r4, kb]))
                txl.ptx.ld.global_.f32(sbv, SFB.ptr_to([(n0 + wn * 64) >> 7, kb]))
                p0 = txl.local_scalar("float32")
                p1 = txl.local_scalar("float32")
                p2 = txl.local_scalar("float32")
                p3 = txl.local_scalar("float32")
                txl.assign(p0, sa0 * sbv)
                txl.assign(p1, sa1 * sbv)
                txl.assign(p2, sa2 * sbv)
                txl.assign(p3, sa3 * sbv)
                for i in range(2):
                    p = p2 if i else p0
                    q = p3 if i else p1
                    for j in range(8):
                        dd = bacc[0][i][j]
                        a_ = acc[0][i][j]
                        for t in range(4):
                            sv = p if t < 2 else q
                            txl.assign(a_[t], dd[t] * sv + a_[t])
                        for t in range(4):
                            txl.assign(dd[t], txl.float32(0))
        txl.ptx.bar.sync(txl.uint32(0), txl.uint32(256))
    for i in range(2):
        for j in range(8):
            r_base = m0 + wm * 32 + i * 16 + r4
            col = n0 + wn * 64 + j * 8 + c2
            dd = bacc[0][i][j]
            ss = acc[0][i][j]
            for half_i in range(2):
                r = r_base + half_i * 8
                txl.ptx.cvt.rn.bf16x2.f32(cw, ss[2 * half_i + 1], ss[2 * half_i])
                txl.ptx.st.global_.u32(D.ptr_to([r, col]), cw)
