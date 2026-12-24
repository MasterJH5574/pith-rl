import tirx_kernels.tirx_lite as txl
import math

B = 64
N = 32000
TS = 1024
KS = 32
FULL = 0xFFFFFFFF
LASTJ = 31


def _shflb(d, s, off):
    txl.ptx.shfl_sync.bfly.b32(d, s, txl.uint32(off), txl.uint32(31), txl.uint32(FULL))


def _pairadd(s, c, bs, bc):
    t1 = txl.local_scalar("float32")
    e1 = txl.local_scalar("float32")
    txl.ptx.add.rn.f32(t1, s, bs)
    txl.ptx.sub.f32(e1, s, t1)
    txl.ptx.add.f32(e1, e1, bs)
    txl.ptx.add.f32(e1, e1, c)
    txl.ptx.add.f32(e1, e1, bc)
    txl.assign(s, t1)
    txl.assign(c, e1)


def _pairb(s, c):
    for off in (16, 8, 4, 2, 1):
        os_ = txl.local_scalar("float32")
        oc_ = txl.local_scalar("float32")
        _shflb(os_, s, off)
        _shflb(oc_, c, off)
        _pairadd(s, c, os_, oc_)


def _block_u32(accu, partf, partu, bcu, ti, lane, out):
    warp = ti // 32
    ru = txl.local_scalar("uint32")
    txl.ptx.redux_sync.add.u32(ru, accu, txl.uint32(FULL))
    with txl.if_(lane == 0), txl.then_():
        txl.ptx.st.shared.u32(partu.ptr_to([warp]), ru)
    txl.cuda.cta_sync()
    with txl.if_(ti < 32), txl.then_():
        txl.ptx.ld.shared.u32(ru, partu.ptr_to([ti]))
        txl.ptx.redux_sync.add.u32(ru, ru, txl.uint32(FULL))
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.st.shared.u32(bcu.ptr_to([0]), ru)
    txl.cuda.cta_sync()
    txl.ptx.ld.shared.u32(out, bcu.ptr_to([0]))


def _block_pair(s, c, partf, bcf, ti, warp, lane, outs, outc):
    _pairb(s, c)
    with txl.if_(lane == 0), txl.then_():
        txl.ptx.st.shared.f32(partf.ptr_to([warp * 2]), s)
        txl.ptx.st.shared.f32(partf.ptr_to([warp * 2 + 1]), c)
    txl.cuda.cta_sync()
    with txl.if_(ti < 32), txl.then_():
        txl.ptx.ld.shared.f32(s, partf.ptr_to([ti * 2]))
        txl.ptx.ld.shared.f32(c, partf.ptr_to([ti * 2 + 1]))
        _pairb(s, c)
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.st.shared.f32(bcf.ptr_to([0]), s)
            txl.ptx.st.shared.f32(bcf.ptr_to([1]), c)
    txl.cuda.cta_sync()
    txl.ptx.ld.shared.f32(outs, bcf.ptr_to([0]))
    txl.ptx.ld.shared.f32(outc, bcf.ptr_to([1]))


def _pair_to_f64(rs, rc, d64):
    w1 = txl.local_scalar("float64")
    w2 = txl.local_scalar("float64")
    txl.ptx.cvt.f64.f32(w1, rs)
    txl.ptx.cvt.f64.f32(w2, rc)
    txl.ptx.add.f64(d64, w1, w2)


def _kahan(accs, acs, x):
    yv = txl.local_scalar("float32")
    ta = txl.local_scalar("float32")
    ev = txl.local_scalar("float32")
    txl.ptx.sub.f32(yv, x, acs)
    txl.ptx.add.f32(ta, accs, yv)
    txl.ptx.sub.f32(ev, ta, accs)
    txl.ptx.sub.f32(ev, ev, x)
    txl.assign(accs, ta)
    txl.assign(acs, ev)


@txl.kernel()
def top_k_top_p(
    probs: txl.Tensor((B, N), "float32"),
    top_k: txl.Tensor((B,), "int32"),
    top_p: txl.Tensor((B,), "float32"),
    us: txl.Tensor((B,), "float32"),
    out: txl.Tensor((B, 2), "int32"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=B, block=TS))
    pool = txl.smem_pool()
    partf = pool.alloc([64], "float32")
    partu = pool.alloc([32], "uint32")
    bcf = pool.alloc([2], "float32")
    bcu = pool.alloc([1], "uint32")

    row = txl.cta_id()
    ti = txl.thread_id()
    lane = txl.lane_id()
    warp = txl.warp_id()

    kk_s = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(kk_s, top_k.ptr_to([row]))
    kk_u = txl.local_scalar("uint32")
    txl.ptx.mov.b32(kk_u, kk_s)
    top_p_ = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(top_p_, top_p.ptr_to([row]))
    uu = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(uu, us.ptr_to([row]))

    p = txl.alloc_local([KS], "float32")
    for j in range(KS):
        i = ti + (TS * j)
        if j == LASTJ:
            with txl.if_(ti < 256), txl.then_():
                txl.ptx.ld.global_.f32(p[j], probs.ptr_to([row, i]))
        else:
            txl.ptx.ld.global_.f32(p[j], probs.ptr_to([row, i]))

    m_lo = txl.local_scalar("uint32", txl.uint32(0))
    m_hi = txl.local_scalar("uint32", txl.uint32(0x80000000))
    m_mid = txl.local_scalar("uint32")
    accu = txl.local_scalar("uint32", txl.uint32(0))
    resu = txl.local_scalar("uint32", txl.uint32(0))
    with txl.serial(31) as _it:
        txl.assign(m_mid, (m_lo + m_hi) >> 1)
        txl.assign(accu, txl.uint32(0))
        for j in range(KS):
            if j == LASTJ:
                continue
            bits = txl.reinterpret(p[j], ty="uint32")
            g = txl.Select(bits >= m_mid, txl.uint32(1), txl.uint32(0))
            txl.ptx.add.u32(accu, accu, g)
        with txl.if_(ti < 256), txl.then_():
            bits = txl.reinterpret(p[LASTJ], ty="uint32")
            g = txl.Select(bits >= m_mid, txl.uint32(1), txl.uint32(0))
            txl.ptx.add.u32(accu, accu, g)
        _block_u32(accu, partf, partu, bcu, ti, lane, resu)
        with txl.if_(resu >= kk_u), txl.then_():
            txl.assign(m_lo, m_mid)
        with txl.if_(resu < kk_u), txl.then_():
            txl.assign(m_hi, m_mid)
    m_bits = txl.local_scalar("uint32")
    txl.assign(m_bits, m_lo)
    m_f = txl.local_scalar("float32")
    txl.assign(m_f, txl.reinterpret(m_bits, ty="float32"))

    a_s = txl.local_scalar("float32", txl.float32(0.0))
    a_c = txl.local_scalar("float32", txl.float32(0.0))
    txl.assign(accu, txl.uint32(0))
    for j in range(KS):
        if j == LASTJ:
            continue
        gm = txl.Select(p[j] >= m_f, txl.uint32(1), txl.uint32(0))
        txl.ptx.add.u32(accu, accu, gm)
        pm = txl.Select(p[j] >= m_f, p[j], txl.float32(0.0))
        _kahan(a_s, a_c, pm)
    with txl.if_(ti < 256), txl.then_():
        gm = txl.Select(p[LASTJ] >= m_f, txl.uint32(1), txl.uint32(0))
        txl.ptx.add.u32(accu, accu, gm)
        pm = txl.Select(p[LASTJ] >= m_f, p[LASTJ], txl.float32(0.0))
        _kahan(a_s, a_c, pm)
    sa_s = txl.local_scalar("float32")
    sa_c = txl.local_scalar("float32")
    _block_pair(a_s, a_c, partf, bcf, ti, warp, lane, sa_s, sa_c)
    sa64 = txl.local_scalar("float64")
    _pair_to_f64(sa_s, sa_c, sa64)
    cnta = txl.local_scalar("uint32")
    _block_u32(accu, partf, partu, bcu, ti, lane, cnta)

    v_bits = txl.local_scalar("uint32")
    txl.assign(v_bits, m_bits)
    with txl.if_(top_p_ < txl.float32(1.0)), txl.then_():
        c64 = txl.local_scalar("float64")
        pt64 = txl.local_scalar("float64")
        txl.ptx.cvt.f64.f32(pt64, top_p_)
        txl.ptx.fma.rn.f64(c64, pt64, sa64, txl.float64(0.0))
        v_lo = txl.local_scalar("uint32", txl.uint32(0))
        v_hi = txl.local_scalar("uint32", txl.uint32(0x80000000))
        v_mid = txl.local_scalar("uint32")
        v_f = txl.local_scalar("float32")
        accs2 = txl.local_scalar("float32", txl.float32(0.0))
        accc2 = txl.local_scalar("float32", txl.float32(0.0))
        with txl.serial(31) as _it:
            txl.assign(v_mid, (v_lo + v_hi) >> 1)
            txl.assign(v_f, txl.reinterpret(v_mid, ty="float32"))
            txl.assign(accs2, txl.float32(0.0))
            txl.assign(accc2, txl.float32(0.0))
            for j in range(KS):
                if j == LASTJ:
                    continue
                pm = txl.Select(p[j] >= v_f, p[j], txl.float32(0.0))
                _kahan(accs2, accc2, pm)
            with txl.if_(ti < 256), txl.then_():
                pm = txl.Select(p[LASTJ] >= v_f, p[LASTJ], txl.float32(0.0))
                _kahan(accs2, accc2, pm)
            vs_ = txl.local_scalar("float32")
            vc_ = txl.local_scalar("float32")
            _block_pair(accs2, accc2, partf, bcf, ti, warp, lane, vs_, vc_)
            v64 = txl.local_scalar("float64")
            _pair_to_f64(vs_, vc_, v64)
            with txl.if_(v64 >= c64), txl.then_():
                txl.assign(v_lo, v_mid)
            with txl.if_(v64 < c64), txl.then_():
                txl.assign(v_hi, v_mid)
        txl.assign(v_bits, v_lo)

    z_bits = txl.local_scalar("uint32")
    txl.assign(z_bits, txl.Select(top_p_ >= txl.float32(1.0), m_bits, v_bits))
    z_f = txl.local_scalar("float32")
    txl.assign(z_f, txl.reinterpret(z_bits, ty="float32"))

    k_s = txl.local_scalar("float32", txl.float32(0.0))
    k_c = txl.local_scalar("float32", txl.float32(0.0))
    txl.assign(accu, txl.uint32(0))
    for j in range(KS):
        if j == LASTJ:
            continue
        gm = txl.Select(p[j] >= z_f, txl.uint32(1), txl.uint32(0))
        txl.ptx.add.u32(accu, accu, gm)
        pm = txl.Select(p[j] >= z_f, p[j], txl.float32(0.0))
        _kahan(k_s, k_c, pm)
    with txl.if_(ti < 256), txl.then_():
        gm = txl.Select(p[LASTJ] >= z_f, txl.uint32(1), txl.uint32(0))
        txl.ptx.add.u32(accu, accu, gm)
        pm = txl.Select(p[LASTJ] >= z_f, p[LASTJ], txl.float32(0.0))
        _kahan(k_s, k_c, pm)
    sk_s = txl.local_scalar("float32")
    sk_c = txl.local_scalar("float32")
    _block_pair(k_s, k_c, partf, bcf, ti, warp, lane, sk_s, sk_c)
    sk64 = txl.local_scalar("float64")
    _pair_to_f64(sk_s, sk_c, sk64)
    cntk = txl.local_scalar("uint32")
    _block_u32(accu, partf, partu, bcu, ti, lane, cntk)
    cntk_s = txl.local_scalar("int32")
    txl.ptx.mov.b32(cntk_s, cntk)

    u64 = txl.local_scalar("float64")
    txl.ptx.cvt.f64.f32(u64, uu)
    d64 = txl.local_scalar("float64")
    txl.ptx.fma.rn.f64(d64, u64, sk64, txl.float64(0.0))
    d_lo = txl.local_scalar("uint32", txl.uint32(0))
    d_hi = txl.local_scalar("uint32", txl.uint32(N))
    d_mid = txl.local_scalar("uint32")
    accs3 = txl.local_scalar("float32", txl.float32(0.0))
    accc3 = txl.local_scalar("float32", txl.float32(0.0))
    with txl.serial(15) as _it:
        txl.assign(d_mid, (d_lo + d_hi) >> 1)
        mdu = txl.cast(d_mid, "int32")
        txl.assign(accs3, txl.float32(0.0))
        txl.assign(accc3, txl.float32(0.0))
        for j in range(KS):
            if j == LASTJ:
                continue
            idx = ti + (TS * j)
            held = txl.Select(p[j] >= z_f, txl.float32(1.0), txl.float32(0.0))
            seg = txl.Select(idx <= mdu, held, txl.float32(0.0))
            pm = p[j] * seg
            _kahan(accs3, accc3, pm)
        with txl.if_(ti < 256), txl.then_():
            idx = ti + (TS * LASTJ)
            held = txl.Select(p[LASTJ] >= z_f, txl.float32(1.0), txl.float32(0.0))
            seg = txl.Select(idx <= mdu, held, txl.float32(0.0))
            pm = p[LASTJ] * seg
            _kahan(accs3, accc3, pm)
        ps_ = txl.local_scalar("float32")
        pc_ = txl.local_scalar("float32")
        _block_pair(accs3, accc3, partf, bcf, ti, warp, lane, ps_, pc_)
        pre = txl.local_scalar("float64")
        _pair_to_f64(ps_, pc_, pre)
        with txl.if_(pre > d64), txl.then_():
            txl.assign(d_hi, d_mid)
        with txl.if_(pre <= d64), txl.then_():
            txl.assign(d_lo, (d_mid + txl.uint32(1)))

    drawn = txl.local_scalar("int32")
    txl.ptx.mov.b32(drawn, d_hi)
    with txl.if_(ti == 0), txl.then_():
        txl.ptx.st.global_.s32(out.ptr_to([row, 0]), drawn)
        txl.ptx.st.global_.s32(out.ptr_to([row, 1]), cntk_s)
