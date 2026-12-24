import math

import tirx_kernels.tirx_lite as txl

D = 128
P = 132
LOG2E = 1.4426950408889634
LN2 = 0.69314718055994529
INV_SQRT_128 = 0.08838834764831845


def _bf2(p):
    x = txl.local_scalar("uint32")
    lo = txl.local_scalar("uint32")
    hi = txl.local_scalar("uint32")
    txl.ptx.ld.global_.nc.b32(x, p)
    txl.ptx.and_.b32(lo, x, txl.uint32(0xFFFF))
    txl.ptx.shl.b32(lo, lo, txl.uint32(16))
    txl.ptx.and_.b32(hi, x, txl.uint32(0xFFFF0000))
    return txl.reinterpret(lo, ty="float32"), txl.reinterpret(hi, ty="float32")


def _wsum(v):
    for off in (16, 8, 4, 2, 1):
        u = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(
            u,
            txl.reinterpret(v, ty="uint32"),
            txl.uint32(off),
            txl.uint32(31),
            txl.uint32(0xFFFFFFFF),
        )
        v = v + txl.reinterpret(u, ty="float32")
    return v


def _gate(a, dt, lam):
    t = txl.local_scalar("float32")
    txl.assign(t, (a + dt) * LOG2E)
    txl.ptx.ex2.approx.ftz.f32(t, t)
    t1 = txl.local_scalar("float32")
    txl.assign(t1, t + 1.0)
    txl.ptx.lg2.approx.ftz.f32(t1, t1)
    s2 = txl.local_scalar("float32")
    txl.assign(s2, lam * t1 * (-1.0))
    txl.ptx.ex2.approx.ftz.f32(s2, s2)
    return s2


@txl.kernel()
def kda_decode(
    Q: txl.Tensor((32, 16, 128), "bfloat16"),
    K: txl.Tensor((32, 16, 128), "bfloat16"),
    V: txl.Tensor((32, 16, 128), "bfloat16"),
    A: txl.Tensor((32, 16, 128), "bfloat16"),
    B: txl.Tensor((32, 16), "bfloat16"),
    A_LOG: txl.Tensor((16,), "float32"),
    DT_BIAS: txl.Tensor((16, 128), "float32"),
    S: txl.Tensor((32, 16, 128, 132), "float32"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=512, block=256))
    c = txl.cta_id()
    h = c % 16
    n = c // 16
    W = txl.warp_id()
    L = txl.lane_id()
    ubase = (n * 16 + h) * 64

    QW = txl.decl_tensor((32 * 16 * 64,), "uint32", data=Q.data)
    KW = txl.decl_tensor((32 * 16 * 64,), "uint32", data=K.data)
    AW = txl.decl_tensor((32 * 16 * 64,), "uint32", data=A.data)
    VW = txl.decl_tensor((32 * 16 * 64,), "uint32", data=V.data)
    BW = txl.decl_tensor((32 * 8,), "uint32", data=B.data)

    qb = QW.ptr_to([ubase + 2 * L])
    q0, q1 = _bf2(qb)
    q2, q3 = _bf2(QW.ptr_to([ubase + 2 * L + 1]))
    kb = KW.ptr_to([ubase + 2 * L])
    k0, k1 = _bf2(kb)
    k2, k3 = _bf2(KW.ptr_to([ubase + 2 * L + 1]))
    abx = AW.ptr_to([ubase + 2 * L])
    a0, a1 = _bf2(abx)
    a2, a3 = _bf2(AW.ptr_to([ubase + 2 * L + 1]))

    dt = txl.alloc_local((4,), "float32")
    txl.ptx.ld.global_.nc.v4.f32(
        dt[0], dt[1], dt[2], dt[3], DT_BIAS.ptr_to([h, 4 * L])
    )

    al = txl.local_scalar("float32")
    txl.ptx.ld.global_.nc.f32(al, A_LOG.ptr_to([h]))
    lam = txl.local_scalar("float32")
    txl.assign(lam, al * LOG2E)
    txl.ptx.ex2.approx.ftz.f32(lam, lam)

    q2t = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
    k2t = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3
    q2t = _wsum(q2t)
    k2t = _wsum(k2t)
    rq = txl.local_scalar("float32")
    tkq = txl.local_scalar("float32")
    txl.assign(rq, q2t + 1e-6)
    txl.ptx.rsqrt.approx.ftz.f32(rq, rq)
    txl.assign(tkq, k2t + 1e-6)
    txl.ptx.rsqrt.approx.ftz.f32(tkq, tkq)
    q0 = q0 * rq; q1 = q1 * rq; q2 = q2 * rq; q3 = q3 * rq
    k0 = k0 * tkq; k1 = k1 * tkq; k2 = k2 * tkq; k3 = k3 * tkq
    q0 = q0 * INV_SQRT_128
    q1 = q1 * INV_SQRT_128
    q2 = q2 * INV_SQRT_128
    q3 = q3 * INV_SQRT_128

    g0 = _gate(a0, dt[0], lam)
    g1 = _gate(a1, dt[1], lam)
    g2 = _gate(a2, dt[2], lam)
    g3 = _gate(a3, dt[3], lam)

    b32 = txl.local_scalar("uint32")
    txl.ptx.ld.global_.nc.b32(b32, BW.ptr_to([(n * 16 + h) // 2]))
    bval = txl.local_scalar("float32")
    with txl.if_(((n * 16 + h) & 1) == 0):
        with txl.then_():
            t = txl.local_scalar("uint32")
            txl.ptx.and_.b32(t, b32, txl.uint32(0xFFFF))
            txl.ptx.shl.b32(t, t, txl.uint32(16))
            txl.assign(bval, txl.reinterpret(t, ty="float32"))
        with txl.else_():
            t2 = txl.local_scalar("uint32")
            txl.ptx.and_.b32(t2, b32, txl.uint32(0xFFFF0000))
            txl.assign(bval, txl.reinterpret(t2, ty="float32"))
    be = txl.local_scalar("float32")
    txl.assign(be, bval * (-LOG2E))
    txl.ptx.ex2.approx.ftz.f32(be, be)
    beta = txl.local_scalar("float32")
    txl.assign(beta, 1.0)
    bd = txl.local_scalar("float32")
    txl.assign(bd, be + 1.0)
    txl.ptx.rcp.approx.ftz.f32(beta, bd)

    vt = txl.alloc_local((16,), "float32")
    for rr in range(16):
        x = txl.local_scalar("uint32")
        txl.ptx.ld.global_.nc.b32(x, VW.ptr_to([ubase + (W * 16 + rr) // 2]))
        t = txl.local_scalar("uint32")
        if rr % 2 == 0:
            txl.ptx.and_.b32(t, x, txl.uint32(0xFFFF))
            txl.ptx.shl.b32(t, t, txl.uint32(16))
        else:
            txl.ptx.and_.b32(t, x, txl.uint32(0xFFFF0000))
        txl.assign(vt[rr], txl.reinterpret(t, ty="float32"))

    d = txl.alloc_local((4,), "float32")
    sd = txl.alloc_local((4,), "float32")
    nd = txl.alloc_local((4,), "float32")

    with txl.serial(8) as rr:
        for jj in range(2):
            v = W * 16 + rr * 2 + jj
            txl.ptx.ld.global_.v4.f32(
                d[0], d[1], d[2], d[3], S.ptr_to([n, h, v, 4 * L])
            )
            txl.assign(sd[0], d[0] * g0)
            txl.assign(sd[1], d[1] * g1)
            txl.assign(sd[2], d[2] * g2)
            txl.assign(sd[3], d[3] * g3)
            u = sd[0] * k0
            u = u + sd[1] * k1
            u = u + sd[2] * k2
            u = u + sd[3] * k3
            u = _wsum(u)
            dv = txl.local_scalar("float32")
            txl.assign(dv, vt[rr * 2 + jj] - u)
            dl = txl.local_scalar("float32")
            txl.assign(dl, dv * beta)
            txl.assign(nd[0], sd[0] + dl * k0)
            txl.assign(nd[1], sd[1] + dl * k1)
            txl.assign(nd[2], sd[2] + dl * k2)
            txl.assign(nd[3], sd[3] + dl * k3)
            o = nd[0] * q0
            o = o + nd[1] * q1
            o = o + nd[2] * q2
            o = o + nd[3] * q3
            o = _wsum(o)
            with txl.if_(L == 0), txl.then_():
                txl.ptx.st.global_.f32(S.ptr_to([n, h, v, 128]), o)
            txl.ptx.st.global_.v4.f32(
                S.ptr_to([n, h, v, 4 * L]), nd[0], nd[1], nd[2], nd[3]
            )
