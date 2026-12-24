import math
import tirx_kernels.tirx_lite as txl

N, H, D = 32, 16, 128
L2E = 1.4426950408889634
LN2 = 0.6931471805599453
INV16 = 0.0625
INVSQRT128 = 0.08838834764831845
EPS = 1e-6


def _bpu(w):
    lo = txl.local_scalar("uint32")
    hi = txl.local_scalar("uint32")
    txl.ptx.and_.b32(lo, w, txl.uint32(0xFFFF))
    txl.ptx.shr.u32(hi, w, txl.uint32(16))
    flo = txl.local_scalar("float32")
    fhi = txl.local_scalar("float32")
    txl.ptx.cvt.f32.bf16(flo, txl.cast(lo, "uint16"))
    txl.ptx.cvt.f32.bf16(fhi, txl.cast(hi, "uint16"))
    return flo, fhi


def _gate(x, ea, zlo):
    TL = txl.float32(L2E)
    t = txl.local_scalar("float32")
    txl.ptx.mul.f32(t, x, TL)
    hi = txl.float32(126.0) < t
    lo = txl.Not(hi)
    z1 = txl.local_scalar("float32", init=txl.float32(0.0))
    z2 = txl.local_scalar("float32", init=txl.float32(0.0))
    txl.ptx["ex2.approx.ftz.f32"](z1, t, pred=lo)
    txl.ptx["ex2.approx.f32"](z2, t, pred=hi)
    z = txl.Select(hi, z2, z1)
    a1 = txl.local_scalar("float32")
    txl.ptx.add.f32(a1, z, txl.float32(1.0))
    b1 = txl.local_scalar("float32")
    txl.ptx["lg2.approx.ftz.f32"](b1, a1)
    txl.ptx.mul.f32(b1, b1, txl.float32(LN2))
    r1 = txl.local_scalar("float32")
    txl.ptx["rcp.approx.ftz.f32"](r1, z)
    a2 = txl.local_scalar("float32")
    txl.ptx.add.f32(a2, r1, txl.float32(1.0))
    b2 = txl.local_scalar("float32")
    txl.ptx["lg2.approx.ftz.f32"](b2, a2)
    txl.ptx.mul.f32(b2, b2, txl.float32(LN2))
    txl.ptx.add.f32(b2, b2, x)
    sp = txl.Select(x < txl.float32(0.0), b1, b2)
    ya = txl.local_scalar("float32")
    txl.ptx.mul.f32(ya, ea, sp)
    fb = txl.local_scalar("float32")
    txl.ptx.mul.f32(fb, zlo, ea)
    p = txl.local_scalar("float32")
    txl.assign(p, txl.Select(sp == txl.float32(0.0), fb, ya))
    txl.ptx.mul.f32(p, p, txl.float32(-L2E))
    g = txl.local_scalar("float32")
    txl.ptx["ex2.approx.ftz.f32"](g, p)
    return g


@txl.kernel()
def kda_decode(
    Q: txl.Tensor((N, H, D), "bfloat16"),
    K: txl.Tensor((N, H, D), "bfloat16"),
    V: txl.Tensor((N, H, D), "bfloat16"),
    A: txl.Tensor((N, H, D), "bfloat16"),
    B: txl.Tensor((N, H), "bfloat16"),
    A_LOG: txl.Tensor((H,), "float32"),
    DT_BIAS: txl.Tensor((H, D), "float32"),
    S: txl.Tensor((N, H, D, 132), "float32"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=N * H, block=256))
    cta = txl.cta_id()
    tid = txl.thread_id()
    lane = txl.lane_id()
    warp = txl.warp_id()
    h = cta & 15

    q4 = Q.view("uint32").view(-1)
    k4 = K.view("uint32").view(-1)
    v4v = V.view("uint32").view(-1)
    a4 = A.view("uint32").view(-1)
    d4 = DT_BIAS.view("uint32").view(-1)
    b16f = B.view("uint16").view(-1)
    S32 = S.view("uint32").view(-1)
    S32f = S.view("float32").view(-1)

    pool = txl.smem_pool()
    s_w = pool.alloc((48,), "float32")
    s_u = pool.alloc((128,), "float32")
    s_o = pool.alloc((128,), "float32")

    lh = (lane >> 4) & 1
    tc = lane & 15
    row0 = (warp << 4) + (lh << 3)
    col0 = tc << 3
    colw = col0 >> 1
    vtbase = cta * 64 + colw
    dvtbase = h * 128 + col0
    vrow = cta * 64 + (row0 >> 1)
    vrowo = cta * 128 + row0

    gk = txl.alloc_local((8,), "float32")
    gA = txl.alloc_local((8,), "float32")
    xq = txl.alloc_local((8,), "float32")
    xk = txl.alloc_local((8,), "float32")
    ar = txl.alloc_local((8,), "float32")
    dbr = txl.alloc_local((8,), "float32")

    q_v = txl.alloc_local((4,), "uint32", align=16)
    k_v = txl.alloc_local((4,), "uint32", align=16)
    a_v = txl.alloc_local((4,), "uint32", align=16)
    v_v = txl.alloc_local((4,), "uint32", align=16)
    d_v = txl.alloc_local((8,), "uint32", align=16)
    txl.ptx.ld.global_.v4.b32(q_v[0], q_v[1], q_v[2], q_v[3], q4.ptr_to([vtbase]))
    txl.ptx.ld.global_.v4.b32(k_v[0], k_v[1], k_v[2], k_v[3], k4.ptr_to([vtbase]))
    txl.ptx.ld.global_.v4.b32(a_v[0], a_v[1], a_v[2], a_v[3], a4.ptr_to([vtbase]))
    txl.ptx.ld.global_.v4.b32(v_v[0], v_v[1], v_v[2], v_v[3], v4v.ptr_to([vrow]))
    txl.ptx.ld.global_.v4.b32(d_v[0], d_v[1], d_v[2], d_v[3], d4.ptr_to([dvtbase]))
    txl.ptx.ld.global_.v4.b32(d_v[4], d_v[5], d_v[6], d_v[7], d4.ptr_to([dvtbase + 4]))

    st = txl.alloc_local((64,), "float32")
    for r in range(8):
        srow = (vrowo + r) * 132 + col0
        txl.ptx.ld.global_.v2.b32(st[r * 8 + 0], st[r * 8 + 1], S32.ptr_to([srow]))
        txl.ptx.ld.global_.v2.b32(st[r * 8 + 2], st[r * 8 + 3], S32.ptr_to([srow + 2]))
        txl.ptx.ld.global_.v2.b32(st[r * 8 + 4], st[r * 8 + 5], S32.ptr_to([srow + 4]))
        txl.ptx.ld.global_.v2.b32(st[r * 8 + 6], st[r * 8 + 7], S32.ptr_to([srow + 6]))

    sq = txl.local_scalar("float32", init=txl.float32(0.0))
    sk = txl.local_scalar("float32", init=txl.float32(0.0))
    sa = txl.local_scalar("float32", init=txl.float32(0.0))
    for e in range(4):
        xlo, xhi = _bpu(q_v[e])
        txl.ptx.fma.rn.f32(sq, xlo, xlo, sq)
        txl.ptx.fma.rn.f32(sq, xhi, xhi, sq)
        ylo, yhi = _bpu(k_v[e])
        txl.ptx.fma.rn.f32(sk, ylo, ylo, sk)
        txl.ptx.fma.rn.f32(sk, yhi, yhi, sk)
        alo, ahi = _bpu(a_v[e])
        txl.ptx.fma.rn.f32(sa, alo, alo, sa)
        txl.ptx.fma.rn.f32(sa, ahi, ahi, sa)

    for off in (16, 8, 4, 2, 1):
        s0 = txl.local_scalar("uint32")
        s1 = txl.local_scalar("uint32")
        s2 = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(s0, txl.reinterpret(sq, ty="uint32"), txl.uint32(off), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.ptx.shfl_sync.bfly.b32(s1, txl.reinterpret(sk, ty="uint32"), txl.uint32(off), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.ptx.shfl_sync.bfly.b32(s2, txl.reinterpret(sa, ty="uint32"), txl.uint32(off), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.ptx.add.f32(sq, sq, txl.reinterpret(s0, ty="float32"))
        txl.ptx.add.f32(sk, sk, txl.reinterpret(s1, ty="float32"))
        txl.ptx.add.f32(sa, sa, txl.reinterpret(s2, ty="float32"))
    with txl.if_(lane == 31), txl.then_():
        txl.ptx.st.shared.f32(s_w.ptr_to([warp * 3 + 0]), sq)
        txl.ptx.st.shared.f32(s_w.ptr_to([warp * 3 + 1]), sk)
        txl.ptx.st.shared.f32(s_w.ptr_to([warp * 3 + 2]), sa)
    txl.cuda.cta_sync()

    bl = txl.local_scalar("uint16")
    txl.ptx.ld.global_.u16(bl, b16f.ptr_to([cta]))
    bv = txl.local_scalar("float32")
    txl.ptx.cvt.f32.bf16(bv, bl)
    tb = txl.local_scalar("float32")
    txl.ptx.mul.f32(tb, bv, txl.float32(-L2E))
    eb = txl.local_scalar("float32")
    txl.ptx["ex2.approx.ftz.f32"](eb, tb)
    t1 = txl.local_scalar("float32")
    txl.ptx.add.f32(t1, eb, txl.float32(1.0))
    beta = txl.local_scalar("float32")
    txl.ptx["rcp.approx.ftz.f32"](beta, t1)
    clz = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(clz, A_LOG.ptr_to([h]))
    tc2 = txl.local_scalar("float32")
    txl.ptx.mul.f32(tc2, clz, txl.float32(L2E))
    ea = txl.local_scalar("float32")
    txl.ptx["ex2.approx.ftz.f32"](ea, tc2)

    mq = txl.local_scalar("float32", init=txl.float32(0.0))
    mk = txl.local_scalar("float32", init=txl.float32(0.0))
    ma = txl.local_scalar("float32", init=txl.float32(0.0))
    for w in range(8):
        t0 = txl.local_scalar("float32")
        t16 = txl.local_scalar("float32")
        t17 = txl.local_scalar("float32")
        txl.ptx.ld.shared.f32(t0, s_w.ptr_to([w * 3]))
        txl.ptx.ld.shared.f32(t16, s_w.ptr_to([w * 3 + 1]))
        txl.ptx.ld.shared.f32(t17, s_w.ptr_to([w * 3 + 2]))
        txl.ptx.add.f32(mq, mq, t0)
        txl.ptx.add.f32(mk, mk, t16)
        txl.ptx.add.f32(ma, ma, t17)
    txl.ptx.mul.f32(mq, mq, txl.float32(INV16))
    txl.ptx.mul.f32(mk, mk, txl.float32(INV16))
    txl.ptx.add.f32(mq, mq, txl.float32(EPS))
    txl.ptx.add.f32(mk, mk, txl.float32(EPS))
    rq = txl.local_scalar("float32")
    rk = txl.local_scalar("float32")
    txl.ptx["rsqrt.approx.ftz.f32"](rq, mq)
    txl.ptx["rsqrt.approx.ftz.f32"](rk, mk)
    rsq = txl.local_scalar("float32")
    txl.ptx.mul.f32(rsq, rq, txl.float32(INVSQRT128))

    for e in range(4):
        qlo, qhi = _bpu(q_v[e])
        txl.ptx.mul.f32(xq[2 * e], qlo, rsq)
        txl.ptx.mul.f32(xq[2 * e + 1], qhi, rsq)
        klo, khi = _bpu(k_v[e])
        txl.ptx.mul.f32(xk[2 * e], klo, rk)
        txl.ptx.mul.f32(xk[2 * e + 1], khi, rk)
        alo, ahi = _bpu(a_v[e])
        txl.assign(ar[2 * e], alo)
        txl.assign(ar[2 * e + 1], ahi)
        dlo = txl.reinterpret(d_v[2 * e], ty="float32")
        dhi = txl.reinterpret(d_v[2 * e + 1], ty="float32")
        txl.assign(dbr[2 * e], dlo)
        txl.assign(dbr[2 * e + 1], dhi)
        xl = txl.local_scalar("float32")
        xh = txl.local_scalar("float32")
        txl.ptx.add.f32(xl, alo, dlo)
        txl.ptx.add.f32(xh, ahi, dhi)
        z1 = txl.local_scalar("float32")
        z2 = txl.local_scalar("float32")
        tx = txl.local_scalar("float32")
        txl.ptx.mul.f32(tx, xl, txl.float32(L2E))
        txl.ptx["ex2.approx.ftz.f32"](z1, tx)
        txl.ptx.mul.f32(tx, xh, txl.float32(L2E))
        txl.ptx["ex2.approx.ftz.f32"](z2, tx)
        gx = _gate(xl, ea, z1)
        gh = _gate(xh, ea, z2)
        txl.assign(gA[2 * e], gx)
        txl.assign(gA[2 * e + 1], gh)
        txl.ptx.mul.f32(gk[2 * e], gx, xk[2 * e])
        txl.ptx.mul.f32(gk[2 * e + 1], gh, xk[2 * e + 1])

    uPv = txl.alloc_local((8,), "float32")
    for r in range(8):
        txl.ptx.mul.f32(uPv[r], st[r * 8 + 0], gk[0])
        for c in range(1, 8):
            txl.ptx.fma.rn.f32(uPv[r], st[r * 8 + c], gk[c], uPv[r])
    for off in (8, 4, 2, 1):
        for r in range(8):
            tmpu = txl.local_scalar("uint32")
            txl.ptx.shfl_sync.bfly.b32(tmpu, txl.reinterpret(uPv[r], ty="uint32"), txl.uint32(off), txl.uint32(31), txl.uint32(0xFFFFFFFF))
            txl.ptx.add.f32(uPv[r], uPv[r], txl.reinterpret(tmpu, ty="float32"))
    with txl.if_(tc == 0), txl.then_():
        for r in range(8):
            txl.ptx.st.shared.f32(s_u.ptr_to([row0 + r]), uPv[r])
    txl.cuda.cta_sync()

    vv = txl.alloc_local((8,), "float32")
    for pp in range(4):
        vo, vh = _bpu(v_v[pp])
        txl.assign(vv[2 * pp], vo)
        txl.assign(vv[2 * pp + 1], vh)
    dlt = txl.alloc_local((8,), "float32")
    for r in range(8):
        ub = txl.local_scalar("float32")
        txl.ptx.ld.shared.f32(ub, s_u.ptr_to([row0 + r]))
        td = txl.local_scalar("float32")
        txl.ptx.sub.f32(td, vv[r], ub)
        txl.ptx.mul.f32(dlt[r], beta, td)

    oPv = txl.alloc_local((8,), "float32")
    for r in range(8):
        for c in range(8):
            i = r * 8 + c
            t1 = txl.local_scalar("float32")
            txl.ptx.mul.f32(t1, st[i], gA[c])
            txl.ptx.fma.rn.f32(st[i], dlt[r], xk[c], t1)
            if c == 0:
                txl.ptx.mul.f32(oPv[r], st[i], xq[0])
            else:
                txl.ptx.fma.rn.f32(oPv[r], st[i], xq[c], oPv[r])
    for off in (8, 4, 2, 1):
        for r in range(8):
            tmpo = txl.local_scalar("uint32")
            txl.ptx.shfl_sync.bfly.b32(tmpo, txl.reinterpret(oPv[r], ty="uint32"), txl.uint32(off), txl.uint32(31), txl.uint32(0xFFFFFFFF))
            txl.ptx.add.f32(oPv[r], oPv[r], txl.reinterpret(tmpo, ty="float32"))
    with txl.if_(tc == 0), txl.then_():
        for r in range(8):
            txl.ptx.st.shared.f32(s_o.ptr_to([row0 + r]), oPv[r])
    txl.cuda.cta_sync()

    sbase = cta * 128
    with txl.if_((tid & 1) == 0), txl.then_():
        ov = txl.local_scalar("float32")
        txl.ptx.ld.shared.f32(ov, s_o.ptr_to([tid >> 1]))
        txl.ptx.st.global_.f32(S32f.ptr_to([(sbase + (tid >> 1)) * 132 + 128]), ov)
    for r in range(8):
        srow = (vrowo + r) * 132 + col0
        txl.ptx.st.global_.v2.b32(S32.ptr_to([srow]), st[r * 8 + 0], st[r * 8 + 1])
        txl.ptx.st.global_.v2.b32(S32.ptr_to([srow + 2]), st[r * 8 + 2], st[r * 8 + 3])
        txl.ptx.st.global_.v2.b32(S32.ptr_to([srow + 4]), st[r * 8 + 4], st[r * 8 + 5])
        txl.ptx.st.global_.v2.b32(S32.ptr_to([srow + 6]), st[r * 8 + 6], st[r * 8 + 7])
