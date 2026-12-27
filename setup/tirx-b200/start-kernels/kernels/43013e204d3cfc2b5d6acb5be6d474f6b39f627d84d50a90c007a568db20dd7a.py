import tirx_kernels.tirx_lite as txl

__all__ = ["gemm_bf16_fp8"]

_M = 512
_N = 3584
_K = 3584
_STAGES = 4
_THREADS = 256
_NCHUNKS = _K // 16
_MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"


@txl.kernel()
def gemm_bf16_fp8(
    A: txl.Tensor((_M, _K), "bfloat16"),
    B: txl.Tensor((_N, _K), "uint8"),
    SB: txl.Tensor((1,), "float32"),
    D: txl.Tensor((_M, _N), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=112, block=256))

    cta = txl.cta_id()
    tid = txl.thread_id()
    lane = txl.lane_id()
    warp = txl.warp_id()
    wm = warp // 2
    wn = warp % 2
    mt = cta % 4
    nt = cta // 4
    m0 = mt * 128
    n0 = nt * 128

    pool = txl.smem_pool()
    a_s = pool.alloc((4, 128, 16), "bfloat16", align=16)
    braw = pool.alloc((4, 128, 16), "uint8", align=16)
    b_s = pool.alloc((4, 128, 16), "bfloat16", align=16)

    sb = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(sb, SB.ptr_to([0]))

    acc = txl.alloc_local((64,), "float32")
    for i in range(64):
        txl.assign(acc[i], txl.float32(0.0))

    def issue(c):
        st = c % 4
        r = tid // 2
        h = tid % 2
        txl.ptx["cp.async.cg.shared.global"](
            a_s.ptr_to([st, r, 8 * h]),
            A.ptr_to([m0 + r, 16 * c + 8 * h]),
            txl.uint32(16), txl.uint32(16))
        with txl.if_(tid < 128), txl.then_():
            txl.ptx["cp.async.cg.shared.global"](
                braw.ptr_to([st, tid, 0]),
                B.ptr_to([n0 + tid, 16 * c]),
                txl.uint32(16), txl.uint32(16))
        txl.ptx.cp.async_.commit_group()

    def dec(c2):
        st = c2 % 4
        with txl.if_(tid < 128), txl.then_():
            w = txl.alloc_local((4,), "uint32")
            txl.ptx.ld.shared.v4.b32(w[0], w[1], w[2], w[3], braw.ptr_to([st, tid, 0]))
            o = txl.alloc_local((8,), "uint32")
            for k in range(4):
                lo = txl.local_scalar("uint32")
                hi = txl.local_scalar("uint32")
                plo = txl.local_scalar("uint16")
                phi = txl.local_scalar("uint16")
                txl.ptx.and_.b32(lo, w[k], txl.uint32(0xFFFF))
                txl.ptx.shr.b32(hi, w[k], txl.uint32(16))
                txl.ptx.cvt.u16.u32(plo, lo)
                txl.ptx.cvt.u16.u32(phi, hi)
                txl.ptx["cvt.rn.bf16x2.e4m3x2"](o[2 * k], plo)
                txl.ptx["cvt.rn.bf16x2.e4m3x2"](o[2 * k + 1], phi)
            txl.ptx.st.shared.v4.b32(b_s.ptr_to([st, tid, 0]), o[0], o[1], o[2], o[3])
            txl.ptx.st.shared.v4.b32(b_s.ptr_to([st, tid, 8]), o[4], o[5], o[6], o[7])

    def mma(c):
        st = c % 4
        a_f = txl.alloc_local((8,), "uint32")
        b_f = txl.alloc_local((16,), "uint32")
        l = lane
        for mj in (0, 1):
            txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                a_f[4 * mj], a_f[4 * mj + 1], a_f[4 * mj + 2], a_f[4 * mj + 3],
                a_s.ptr_to([st, 32 * wm + 16 * mj + 8 * ((l // 8) % 2) + (l % 8),
                           8 * ((l // 8) // 2)]))
        for jb in (0, 1, 2, 3):
            txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                b_f[4 * jb], b_f[4 * jb + 1], b_f[4 * jb + 2], b_f[4 * jb + 3],
                b_s.ptr_to([st, 64 * wn + 16 * jb + 8 * ((l // 8) // 2) + (l % 8),
                           8 * ((l // 8) % 2)]))
        for mj in (0, 1):
            for j in range(8):
                i = (mj * 8 + j) * 4
                bb = 4 * (j // 2) + 2 * (j % 2)
                txl.ptx[_MMA](
                    acc[i], acc[i + 1], acc[i + 2], acc[i + 3],
                    a_f[4 * mj], a_f[4 * mj + 1], a_f[4 * mj + 2], a_f[4 * mj + 3],
                    b_f[bb], b_f[bb + 1],
                    acc[i], acc[i + 1], acc[i + 2], acc[i + 3])

    issue(0)
    issue(1)
    issue(2)
    txl.ptx.cp.async_.wait_group(1)
    txl.cuda.cta_sync()
    dec(0)

    with txl.serial(_NCHUNKS) as c:
        txl.ptx.cp.async_.wait_group(1)
        with txl.if_(c >= _NCHUNKS - 3), txl.then_():
            txl.ptx.cp.async_.wait_group(0)
        txl.cuda.cta_sync()
        dec(c + 1)
        mma(c)
        with txl.if_(c + 3 < _NCHUNKS), txl.then_():
            issue(c + 3)

    g = lane // 4
    t = lane % 4
    for mj in (0, 1):
        for j in range(8):
            i = (mj * 8 + j) * 4
            txl.ptx.mul.rn.f32(acc[i], acc[i], sb)
            txl.ptx.mul.rn.f32(acc[i + 1], acc[i + 1], sb)
            txl.ptx.mul.rn.f32(acc[i + 2], acc[i + 2], sb)
            txl.ptx.mul.rn.f32(acc[i + 3], acc[i + 3], sb)
            p0 = txl.local_scalar("uint32")
            p1 = txl.local_scalar("uint32")
            txl.ptx.cvt.rn.bf16x2.f32(p0, acc[i + 1], acc[i])
            txl.ptx.cvt.rn.bf16x2.f32(p1, acc[i + 3], acc[i + 2])
            rr = m0 + 32 * wm + 16 * mj + g
            cc = n0 + 64 * wn + 8 * j + 2 * t
            txl.ptx.st.global_.b32(D.ptr_to([rr, cc]), p0)
            txl.ptx.st.global_.b32(D.ptr_to([rr + 8, cc]), p1)
