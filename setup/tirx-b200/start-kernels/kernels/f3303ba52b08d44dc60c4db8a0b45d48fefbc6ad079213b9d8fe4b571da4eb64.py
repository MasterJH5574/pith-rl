import tirx_kernels.tirx_lite as txl

LOG2E = 1.4426950408889634
INV_H = 1.0 / 7168.0
EPS = 1e-5
MASK = 0xFFFFFFFF


def _u32(x):
    return txl.uint32(x)


def _f32u(x):
    return txl.reinterpret(x, ty="float32")


def _widen4(v, w):
    for k in range(4):
        txl.assign(v[2 * k], _f32u(txl.shift_left(w[k], _u32(16))))
        txl.assign(v[2 * k + 1], _f32u(txl.bitwise_and(w[k], _u32(0xFFFF0000))))


def _red5(x):
    u = txl.local_scalar("uint32")
    for off in (16, 8, 4, 2, 1):
        txl.ptx.shfl_sync.bfly.b32(u, txl.reinterpret(x, ty="uint32"),
                                   _u32(off), _u32(31), _u32(MASK))
        txl.ptx.add.rn.f32(x, x, _f32u(u))
    return x


@txl.kernel()
def attention_residual(
    PREFIX: txl.Tensor((2048, 7168), "bfloat16"),
    DELTA: txl.Tensor((2048, 7168), "bfloat16"),
    BLOCKS: txl.Tensor((2048, 2, 7168), "bfloat16"),
    NORM_W: txl.Tensor((7168,), "bfloat16"),
    QK_W: txl.Tensor((7168,), "bfloat16"),
    OUT_W: txl.Tensor((7168,), "bfloat16"),
    OUT: txl.Tensor((2, 2048, 7168), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=256, block=256))

    t = txl.cta_id() * 8 + txl.warp_id()
    lane = txl.lane_id()

    Pb = PREFIX.view(-1).view("uint32")
    Db = DELTA.view(-1).view("uint32")
    Bb = BLOCKS.view(-1).view("uint32")
    Nw = NORM_W.view("uint32")
    Qw = QK_W.view("uint32")
    Ow = OUT_W.view("uint32")
    O = OUT.view(-1).view("uint32")
    Oa = O
    Ob = O

    row = t * 3584
    rowB = (t * 2) * 3584
    rowO1 = 2048 * 3584 + row

    pool = txl.smem_pool()
    wsm = pool.alloc([7168], "float32")

    with txl.if_(txl.warp_id() == 0), txl.then_():
        with txl.serial(28) as j:
            na = txl.alloc_local([4], "uint32")
            qa = txl.alloc_local([4], "uint32")
            nv = txl.alloc_local([8], "float32")
            qv = txl.alloc_local([8], "float32")
            base = j * 128 + lane * 4
            txl.ptx.ld.global_.v4.b32(na[0], na[1], na[2], na[3], Nw.ptr_to([base]))
            txl.ptx.ld.global_.v4.b32(qa[0], qa[1], qa[2], qa[3], Qw.ptr_to([base]))
            _widen4(nv, na)
            _widen4(qv, qa)
            wv = txl.alloc_local([8], "float32")
            for k in range(8):
                txl.ptx.mul.rn.f32(wv[k], nv[k], qv[k])
            txl.ptx.st.shared.v4.f32(wsm.ptr_to([j * 256 + lane * 8]),
                                     wv[0], wv[1], wv[2], wv[3])
            txl.ptx.st.shared.v4.f32(wsm.ptr_to([j * 256 + lane * 8 + 4]),
                                     wv[4], wv[5], wv[6], wv[7])
    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))

    acc0 = txl.local_scalar("float32", 0.0)
    accS0 = txl.local_scalar("float32", 0.0)
    acc1 = txl.local_scalar("float32", 0.0)
    accS1 = txl.local_scalar("float32", 0.0)
    acc2 = txl.local_scalar("float32", 0.0)
    accS2 = txl.local_scalar("float32", 0.0)

    with txl.serial(28) as b:
        base = 128 * b + lane * 4
        w = txl.alloc_local([8], "float32")
        txl.ptx.ld.shared.v4.f32(w[0], w[1], w[2], w[3], wsm.ptr_to([256 * b + lane * 8]))
        txl.ptx.ld.shared.v4.f32(w[4], w[5], w[6], w[7], wsm.ptr_to([256 * b + lane * 8 + 4]))
        pu = txl.alloc_local([4], "uint32")
        du = txl.alloc_local([4], "uint32")
        pv = txl.alloc_local([8], "float32")
        dv = txl.alloc_local([8], "float32")
        txl.ptx.ld.global_.v4.b32(pu[0], pu[1], pu[2], pu[3], Pb.ptr_to([row + base]))
        txl.ptx.ld.global_.v4.b32(du[0], du[1], du[2], du[3], Db.ptr_to([row + base]))
        _widen4(pv, pu)
        _widen4(dv, du)
        pw = txl.alloc_local([4], "uint32")
        for k in range(8):
            txl.ptx.add.rn.f32(pv[k], pv[k], dv[k])
        for k in range(4):
            txl.ptx.cvt.rn.bf16x2.f32(pw[k], pv[2 * k + 1], pv[2 * k])
        _widen4(pv, pw)
        for k in range(8):
            txl.ptx.fma.rn.f32(acc2, pv[k], w[k], acc2)
            txl.ptx.fma.rn.f32(accS2, pv[k], pv[k], accS2)
        txl.ptx.st.global_.v4.b32(Oa.ptr_to([row + base]), pw[0], pw[1], pw[2], pw[3])

        bu = txl.alloc_local([4], "uint32")
        bv = txl.alloc_local([8], "float32")
        txl.ptx.ld.global_.v4.b32(bu[0], bu[1], bu[2], bu[3], Bb.ptr_to([rowB + base]))
        _widen4(bv, bu)
        for k in range(8):
            txl.ptx.fma.rn.f32(acc0, bv[k], w[k], acc0)
            txl.ptx.fma.rn.f32(accS0, bv[k], bv[k], accS0)
        txl.ptx.ld.global_.v4.b32(bu[0], bu[1], bu[2], bu[3], Bb.ptr_to([rowB + 3584 + base]))
        _widen4(bv, bu)
        for k in range(8):
            txl.ptx.fma.rn.f32(acc1, bv[k], w[k], acc1)
            txl.ptx.fma.rn.f32(accS1, bv[k], bv[k], accS1)

    _red5(acc0)
    _red5(accS0)
    _red5(acc1)
    _red5(accS1)
    _red5(acc2)
    _red5(accS2)

    inv0 = txl.local_scalar("float32")
    inv1 = txl.local_scalar("float32")
    inv2 = txl.local_scalar("float32")
    m0 = txl.local_scalar("float32")
    m1 = txl.local_scalar("float32")
    m2 = txl.local_scalar("float32")
    s0 = txl.local_scalar("float32")
    s1 = txl.local_scalar("float32")
    s2 = txl.local_scalar("float32")
    txl.ptx.add.rn.f32(m0, accS0 * INV_H, txl.float32(EPS))
    txl.ptx.add.rn.f32(m1, accS1 * INV_H, txl.float32(EPS))
    txl.ptx.add.rn.f32(m2, accS2 * INV_H, txl.float32(EPS))
    txl.ptx.rsqrt.approx.f32(inv0, m0)
    txl.ptx.rsqrt.approx.f32(inv1, m1)
    txl.ptx.rsqrt.approx.f32(inv2, m2)
    txl.ptx.mul.rn.f32(s0, acc0, inv0)
    txl.ptx.mul.rn.f32(s1, acc1, inv1)
    txl.ptx.mul.rn.f32(s2, acc2, inv2)

    smax = txl.local_scalar("float32")
    txl.assign(smax, txl.max(s0, txl.max(s1, s2)))
    e0 = txl.local_scalar("float32")
    e1 = txl.local_scalar("float32")
    e2 = txl.local_scalar("float32")
    txl.ptx.sub.rn.f32(s0, s0, smax)
    txl.ptx.sub.rn.f32(s1, s1, smax)
    txl.ptx.sub.rn.f32(s2, s2, smax)
    txl.ptx.mul.rn.f32(s0, s0, txl.float32(LOG2E))
    txl.ptx.mul.rn.f32(s1, s1, txl.float32(LOG2E))
    txl.ptx.mul.rn.f32(s2, s2, txl.float32(LOG2E))
    txl.ptx.ex2.approx.f32(e0, s0)
    txl.ptx.ex2.approx.f32(e1, s1)
    txl.ptx.ex2.approx.f32(e2, s2)
    rinv = txl.local_scalar("float32")
    txl.ptx.add.rn.f32(m0, e0, e1)
    txl.ptx.add.rn.f32(m0, m0, e2)
    txl.ptx.rcp.approx.f32(rinv, m0)
    q0 = txl.local_scalar("float32")
    q1 = txl.local_scalar("float32")
    q2 = txl.local_scalar("float32")
    txl.ptx.mul.rn.f32(q0, e0, rinv)
    txl.ptx.mul.rn.f32(q1, e1, rinv)
    txl.ptx.mul.rn.f32(q2, e2, rinv)

    m2acc = txl.local_scalar("float32", 0.0)

    with txl.serial(28) as b:
        base = 128 * b + lane * 4
        bu = txl.alloc_local([4], "uint32")
        cu = txl.alloc_local([4], "uint32")
        pu = txl.alloc_local([4], "uint32")
        bv = txl.alloc_local([8], "float32")
        cv = txl.alloc_local([8], "float32")
        pv = txl.alloc_local([8], "float32")
        txl.ptx.ld.global_.v4.b32(bu[0], bu[1], bu[2], bu[3], Bb.ptr_to([rowB + base]))
        txl.ptx.ld.global_.v4.b32(cu[0], cu[1], cu[2], cu[3], Bb.ptr_to([rowB + 3584 + base]))
        txl.ptx.ld.global_.v4.b32(pu[0], pu[1], pu[2], pu[3], Oa.ptr_to([row + base]))
        _widen4(bv, bu)
        _widen4(cv, cu)
        _widen4(pv, pu)
        for k in range(8):
            mv = txl.local_scalar("float32")
            txl.ptx.fma.rn.f32(mv, pv[k], q2, q0 * bv[k])
            txl.ptx.fma.rn.f32(mv, cv[k], q1, mv)
            txl.ptx.fma.rn.f32(m2acc, mv, mv, m2acc)

    _red5(m2acc)
    invM = txl.local_scalar("float32")
    txl.ptx.add.rn.f32(m0, m2acc * INV_H, txl.float32(EPS))
    txl.ptx.rsqrt.approx.f32(invM, m0)

    with txl.serial(28) as b:
        base = 128 * b + lane * 4
        bu = txl.alloc_local([4], "uint32")
        cu = txl.alloc_local([4], "uint32")
        pu = txl.alloc_local([4], "uint32")
        ou = txl.alloc_local([4], "uint32")
        bv = txl.alloc_local([8], "float32")
        cv = txl.alloc_local([8], "float32")
        pv = txl.alloc_local([8], "float32")
        ov = txl.alloc_local([8], "float32")
        txl.ptx.ld.global_.v4.b32(bu[0], bu[1], bu[2], bu[3], Bb.ptr_to([rowB + base]))
        txl.ptx.ld.global_.v4.b32(cu[0], cu[1], cu[2], cu[3], Bb.ptr_to([rowB + 3584 + base]))
        txl.ptx.ld.global_.v4.b32(pu[0], pu[1], pu[2], pu[3], Oa.ptr_to([row + base]))
        txl.ptx.ld.global_.v4.b32(ou[0], ou[1], ou[2], ou[3], Ow.ptr_to([base]))
        _widen4(bv, bu)
        _widen4(cv, cu)
        _widen4(pv, pu)
        _widen4(ov, ou)
        pw = txl.alloc_local([4], "uint32")
        mv = txl.alloc_local([8], "float32")
        for k in range(8):
            txl.assign(ov[k], ov[k] * invM)
            txl.ptx.fma.rn.f32(mv[k], pv[k], q2, q0 * bv[k])
            txl.ptx.fma.rn.f32(mv[k], cv[k], q1, mv[k])
            txl.ptx.mul.rn.f32(mv[k], mv[k], ov[k])
        for k in range(4):
            txl.ptx.cvt.rn.bf16x2.f32(pw[k], mv[2 * k + 1], mv[2 * k])
        txl.ptx.st.global_.v4.b32(Ob.ptr_to([rowO1 + base]), pw[0], pw[1], pw[2], pw[3])
