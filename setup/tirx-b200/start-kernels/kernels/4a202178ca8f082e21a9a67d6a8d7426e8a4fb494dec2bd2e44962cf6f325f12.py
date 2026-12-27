import tirx_kernels.tirx_lite as txl

NT = 1024
HC = 7168
NB = 8
LOG2E = 1.4426950408889634
INVT = 1.0 / 7168.0
EPS = 1e-5
_TMASK = txl.uint32(0xFFFF0000)
_FMSK = txl.uint32(0xFFFFFFFF)
_S16 = txl.uint32(16)


def _w2f(w):
    d0 = txl.local_scalar("float32")
    d1 = txl.local_scalar("float32")
    t1 = txl.local_scalar("uint32")
    txl.ptx.shl.b32(t1, w, _S16)
    txl.assign(d0, txl.reinterpret(t1, ty="float32"))
    txl.ptx.and_.b32(t1, w, _TMASK)
    txl.assign(d1, txl.reinterpret(t1, ty="float32"))
    return d0, d1


def _cvt2(lo, hi):
    d = txl.local_scalar("uint32")
    txl.ptx.cvt.rn.bf16x2.f32(d, hi, lo)
    return d


def _sector_reduce(vals, L, base, bcast):
    warp = txl.warp_id()
    lane = txl.lane_id()
    for v in range(L):
        tv = txl.local_scalar("float32")
        txl.assign(tv, vals[v])
        for off in (16, 8, 4, 2, 1):
            ot = txl.local_scalar("float32")
            txl.ptx.shfl_sync.bfly.b32(ot, tv, txl.uint32(off), txl.uint32(31), _FMSK)
            txl.ptx.add.f32(tv, tv, ot)
        with txl.if_(lane == txl.uint32(0)), txl.then_():
            txl.ptx.st.shared.f32(base.ptr_to([warp * L + v]), tv)
    txl.cuda.cta_sync()
    with txl.if_(warp == txl.uint32(0)), txl.then_():
        for v in range(L):
            xv = txl.local_scalar("float32")
            txl.assign(xv, txl.float32(0.0))
            with txl.if_(txl.lane_id() < txl.uint32(8)), txl.then_():
                txl.ptx.ld.shared.f32(xv, base.ptr_to([txl.lane_id() * L + v]))
            for off in (4, 2, 1):
                ot = txl.local_scalar("float32")
                txl.ptx.shfl_sync.bfly.b32(ot, xv, txl.uint32(off), txl.uint32(31), _FMSK)
                txl.ptx.add.f32(xv, xv, ot)
            with txl.if_(txl.lane_id() == txl.uint32(0)), txl.then_():
                txl.ptx.st.shared.f32(bcast.ptr_to([v]), xv)
    txl.cuda.cta_sync()


@txl.kernel()
def attention_residual(
    prefix: txl.Tensor((NT, HC), "bfloat16"),
    delta: txl.Tensor((NT, HC), "bfloat16"),
    blocks: txl.Tensor((NT, NB, HC), "bfloat16"),
    norm_w: txl.Tensor((HC,), "bfloat16"),
    qk_w: txl.Tensor((HC,), "bfloat16"),
    out_w: txl.Tensor((HC,), "bfloat16"),
    out: txl.Tensor((2, NT, HC), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=NT, block=256))
    pool = txl.smem_pool()
    w1s = pool.alloc([HC], "float32")
    psm = pool.alloc([HC // 2], "uint32")
    blk = pool.alloc([ NB, HC // 2 ], "uint32")
    red = pool.alloc([8 * 28], "float32")
    bcast = pool.alloc([28], "float32")

    t = txl.cta_id()
    tid = txl.thread_id()

    s = txl.alloc_local([18], "float32")
    mm = txl.alloc_local([28], "float32")
    for i in range(18):
        txl.assign(s[i], txl.float32(0.0))
    for i in range(28):
        txl.assign(mm[i], txl.float32(0.0))

    for k in range(7):
        h0 = 4 * (256 * k + tid)
        u0 = txl.local_scalar("uint32")
        u1 = txl.local_scalar("uint32")
        v0 = txl.local_scalar("uint32")
        v1 = txl.local_scalar("uint32")
        txl.ptx.ld.global_.v2.u32(u0, u1, prefix.ptr_to([t, h0]))
        txl.ptx.ld.global_.v2.u32(v0, v1, delta.ptr_to([t, h0]))
        pf = _w2f(u0)
        pf += _w2f(u1)
        df = _w2f(v0)
        df += _w2f(v1)
        y = [txl.local_scalar("float32") for _ in range(4)]
        for j in range(4):
            txl.ptx.add.f32(y[j], pf[j], df[j])
        p0 = _cvt2(y[0], y[1])
        p1 = _cvt2(y[2], y[3])
        txl.ptx.st.global_.v2.u32(out.ptr_to([0, t, h0]), p0, p1)
        txl.ptx.st.shared.v2.u32(psm.ptr_to([2 * (256 * k + tid)]), p0, p1)

    for k in range(7):
        h0 = 4 * (256 * k + tid)
        a0 = txl.local_scalar("uint32")
        a1 = txl.local_scalar("uint32")
        b0 = txl.local_scalar("uint32")
        b1 = txl.local_scalar("uint32")
        txl.ptx.ld.global_.v2.u32(a0, a1, norm_w.ptr_to([h0]))
        txl.ptx.ld.global_.v2.u32(b0, b1, qk_w.ptr_to([h0]))
        af = _w2f(a0)
        af += _w2f(a1)
        bf = _w2f(b0)
        bf += _w2f(b1)
        fz = [txl.local_scalar("float32") for _ in range(4)]
        for j in range(4):
            txl.ptx.mul.f32(fz[j], af[j], bf[j])
        txl.ptx.st.shared.v4.f32(w1s.ptr_to([h0]), fz[0], fz[1], fz[2], fz[3])

    for i in range(NB):
        for k in range(7):
            h0 = 4 * (256 * k + tid)
            c0 = txl.local_scalar("uint32")
            c1 = txl.local_scalar("uint32")
            txl.ptx.ld.global_.v2.u32(c0, c1, blocks.ptr_to([t, i, h0]))
            txl.ptx.st.shared.v2.u32(blk.ptr_to([i, 2 * (256 * k + tid)]), c0, c1)

    txl.cuda.cta_sync()

    for i in range(NB):
        for k in range(7):
            h0 = 4 * (256 * k + tid)
            c0 = txl.local_scalar("uint32")
            c1 = txl.local_scalar("uint32")
            txl.ptx.ld.shared.v2.u32(c0, c1, blk.ptr_to([i, 2 * (256 * k + tid)]))
            w0 = txl.local_scalar("float32")
            w1 = txl.local_scalar("float32")
            w2 = txl.local_scalar("float32")
            w3 = txl.local_scalar("float32")
            txl.ptx.ld.shared.v4.f32(w0, w1, w2, w3, w1s.ptr_to([h0]))
            cf = _w2f(c0)
            cf += _w2f(c1)
            for j in range(4):
                wj = (w0, w1, w2, w3)[j]
                txl.ptx.fma.rn.f32(s[i], cf[j], wj, s[i])
                txl.ptx.fma.rn.f32(s[9 + i], cf[j], cf[j], s[9 + i])
    for k in range(7):
        h0 = 4 * (256 * k + tid)
        c0 = txl.local_scalar("uint32")
        c1 = txl.local_scalar("uint32")
        txl.ptx.ld.shared.v2.u32(c0, c1, psm.ptr_to([2 * (256 * k + tid)]))
        w0 = txl.local_scalar("float32")
        w1 = txl.local_scalar("float32")
        w2 = txl.local_scalar("float32")
        w3 = txl.local_scalar("float32")
        txl.ptx.ld.shared.v4.f32(w0, w1, w2, w3, w1s.ptr_to([h0]))
        cf = _w2f(c0)
        cf += _w2f(c1)
        for j in range(4):
            wj = (w0, w1, w2, w3)[j]
            txl.ptx.fma.rn.f32(s[8], cf[j], wj, s[8])
            txl.ptx.fma.rn.f32(s[17], cf[j], cf[j], s[17])

    _sector_reduce(s, 18, red, bcast)
    sb = [txl.local_scalar("float32") for _ in range(18)]
    for i in range(18):
        txl.ptx.ld.shared.f32(sb[i], bcast.ptr_to([i]))

    pv = [txl.local_scalar("float32") for _ in range(9)]
    for i in range(9):
        arg = txl.local_scalar("float32")
        txl.ptx.fma.rn.f32(arg, sb[9 + i], txl.float32(INVT), txl.float32(EPS))
        inv = txl.local_scalar("float32")
        txl.ptx.rsqrt.approx.ftz.f32(inv, arg)
        txl.ptx.mul.f32(pv[i], sb[i], inv)
    mx = txl.local_scalar("float32")
    txl.assign(mx, pv[0])
    for i in range(1, 9):
        txl.ptx.max.f32(mx, mx, pv[i])
    ds = [txl.local_scalar("float32") for _ in range(9)]
    tsum = [txl.local_scalar("float32")]
    txl.assign(tsum[0], txl.float32(0.0))
    for i in range(9):
        d = txl.local_scalar("float32")
        txl.ptx.sub.f32(d, pv[i], mx)
        aq = txl.local_scalar("float32")
        txl.ptx.mul.f32(aq, d, txl.float32(LOG2E))
        txl.ptx.ex2.approx.ftz.f32(ds[i], aq)
        txl.ptx.add.f32(tsum[0], tsum[0], ds[i])
    tinv = txl.local_scalar("float32")
    txl.ptx.rcp.approx.ftz.f32(tinv, tsum[0])
    q = [txl.local_scalar("float32") for _ in range(9)]
    for i in range(9):
        txl.ptx.mul.f32(q[i], ds[i], tinv)

    for i in range(NB):
        for k in range(7):
            h0 = 4 * (256 * k + tid)
            c0 = txl.local_scalar("uint32")
            c1 = txl.local_scalar("uint32")
            txl.ptx.ld.shared.v2.u32(c0, c1, blk.ptr_to([i, 2 * (256 * k + tid)]))
            cf = _w2f(c0)
            cf += _w2f(c1)
            for j in range(4):
                txl.ptx.fma.rn.f32(mm[4 * k + j], cf[j], q[i], mm[4 * k + j])
    for k in range(7):
        h0 = 4 * (256 * k + tid)
        c0 = txl.local_scalar("uint32")
        c1 = txl.local_scalar("uint32")
        txl.ptx.ld.shared.v2.u32(c0, c1, psm.ptr_to([2 * (256 * k + tid)]))
        cf = _w2f(c0)
        cf += _w2f(c1)
        for j in range(4):
            txl.ptx.fma.rn.f32(mm[4 * k + j], cf[j], q[8], mm[4 * k + j])

    m2 = txl.local_scalar("float32")
    txl.assign(m2, txl.float32(0.0))
    for j in range(28):
        txl.ptx.fma.rn.f32(m2, mm[j], mm[j], m2)
    m2v = txl.alloc_local([1], "float32")
    txl.assign(m2v[0], m2)
    _sector_reduce(m2v, 1, red, bcast)
    m2b = txl.local_scalar("float32")
    txl.ptx.ld.shared.f32(m2b, bcast.ptr_to([0]))

    ms = txl.local_scalar("float32")
    txl.ptx.fma.rn.f32(ms, m2b, txl.float32(INVT), txl.float32(EPS))
    txl.ptx.rsqrt.approx.ftz.f32(ms, ms)
    for k in range(7):
        h0 = 4 * (256 * k + tid)
        a0 = txl.local_scalar("uint32")
        a1 = txl.local_scalar("uint32")
        txl.ptx.ld.global_.v2.u32(a0, a1, out_w.ptr_to([h0]))
        af = _w2f(a0)
        af += _w2f(a1)
        y = [txl.local_scalar("float32") for _ in range(4)]
        for j in range(4):
            t1 = txl.local_scalar("float32")
            txl.ptx.mul.f32(t1, mm[4 * k + j], af[j])
            txl.ptx.mul.f32(y[j], t1, ms)
        p0 = _cvt2(y[0], y[1])
        p1 = _cvt2(y[2], y[3])
        txl.ptx.st.global_.v2.u32(out.ptr_to([1, t, h0]), p0, p1)
