import math
import tirx_kernels.tirx_lite as txl

_N = 16
_T = 4
_H = 16
_D = 128
_ROW = 132

_LOG2E = 1.4426950408889634
_MAXLOG2 = 87.5
_QSC = 1.0 / math.sqrt(_D)
_LN2 = 0.6931471805599453


def _bf16_pair_dec(slot, d0, d1):
    t0 = txl.local_scalar("uint32")
    txl.ptx.and_.b32(t0, slot, txl.uint32(0xFFFF0000))
    txl.assign(d1, txl.reinterpret(t0, ty="float32"))
    txl.ptx.and_.b32(t0, slot, txl.uint32(0xFFFF))
    txl.ptx.shl.b32(t0, t0, txl.uint32(16))
    txl.assign(d0, txl.reinterpret(t0, ty="float32"))


def _wsum2(x, o):
    t32 = txl.local_scalar("uint32")
    for off in (16, 8, 4, 2, 1):
        txl.ptx.shfl_sync.bfly.b32(t32, o, txl.uint32(off), txl.uint32(31),
                                   txl.uint32(0xFFFFFFFF))
        txl.assign(o, o + txl.reinterpret(t32, ty="float32"))


def _wsum8(x):
    t32 = txl.local_scalar("uint32")
    for off in (4, 2, 1):
        txl.ptx.shfl_sync.bfly.b32(t32, x, txl.uint32(off), txl.uint32(31),
                                   txl.uint32(0xFFFFFFFF))
        txl.assign(x, x + txl.reinterpret(t32, ty="float32"))


@txl.kernel()
def gdn_verify(
    Q: txl.Tensor((_N, _T, _H, _D), "bfloat16"),
    K: txl.Tensor((_N, _T, _H, _D), "bfloat16"),
    V: txl.Tensor((_N, _T, _H, _D), "bfloat16"),
    A: txl.Tensor((_N, _T, _H), "bfloat16"),
    B: txl.Tensor((_N, _T, _H), "bfloat16"),
    A_LOG: txl.Tensor((_H,), "float32"),
    DT_BIAS: txl.Tensor((_H,), "float32"),
    S0: txl.Tensor((_N, _H, _D, _D), "float32"),
    S: txl.Tensor((_N, _T, _H, _D, _ROW), "float32"),
):
    txl.device_entry(
        launch=txl.cuda.LaunchConfig(grid=_N * _H * (_D // 4) // 4, block=128),
        kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=8))
    c = txl.cta_id()
    grp = c * 4 + txl.warp_id()
    h = grp // (_N * (_D // 4))
    n = (grp // (_D // 4)) % _N
    mt = grp % (_D // 4)
    L = txl.lane_id()
    r = L // 8
    i = L % 8
    v = mt * 4 + r
    col0 = i * 16

    s = txl.alloc_local([16], "float32")
    kp = txl.alloc_local([16], "float32")
    qp = txl.alloc_local([16], "float32")

    zero = txl.float32(0.0)
    for j in range(4):
        a0 = txl.local_scalar("float32")
        a1 = txl.local_scalar("float32")
        a2 = txl.local_scalar("float32")
        a3 = txl.local_scalar("float32")
        txl.ptx.ld.global_.v4.f32(a0, a1, a2, a3, S0.ptr_to([n, h, v, col0 + 4 * j]))
        txl.assign(s[4 * j], a0)
        txl.assign(s[4 * j + 1], a1)
        txl.assign(s[4 * j + 2], a2)
        txl.assign(s[4 * j + 3], a3)

    lam = txl.local_scalar("float32")
    al = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(al, A_LOG.ptr_to([h]))
    txl.assign(al, al * _LOG2E)
    txl.ptx.ex2.approx.f32(lam, al)
    dtb = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(dtb, DT_BIAS.ptr_to([h]))

    for t in range(_T):
        a16 = txl.local_scalar("uint16")
        b16 = txl.local_scalar("uint16")
        txl.ptx.ld.global_.u16(a16, A.ptr_to([n, t, h]))
        txl.ptx.ld.global_.u16(b16, B.ptr_to([n, t, h]))
        for j in range(2):
            k0 = txl.local_scalar("uint32")
            k1 = txl.local_scalar("uint32")
            k2 = txl.local_scalar("uint32")
            k3 = txl.local_scalar("uint32")
            txl.ptx.ld.global_.v4.b32(k0, k1, k2, k3, K.ptr_to([n, t, h, col0 + 8 * j]))
            _bf16_pair_dec(k0, kp[8 * j], kp[8 * j + 1])
            _bf16_pair_dec(k1, kp[8 * j + 2], kp[8 * j + 3])
            _bf16_pair_dec(k2, kp[8 * j + 4], kp[8 * j + 5])
            _bf16_pair_dec(k3, kp[8 * j + 6], kp[8 * j + 7])
            q0 = txl.local_scalar("uint32")
            q1 = txl.local_scalar("uint32")
            q2 = txl.local_scalar("uint32")
            q3 = txl.local_scalar("uint32")
            txl.ptx.ld.global_.v4.b32(q0, q1, q2, q3, Q.ptr_to([n, t, h, col0 + 8 * j]))
            _bf16_pair_dec(q0, qp[8 * j], qp[8 * j + 1])
            _bf16_pair_dec(q1, qp[8 * j + 2], qp[8 * j + 3])
            _bf16_pair_dec(q2, qp[8 * j + 4], qp[8 * j + 5])
            _bf16_pair_dec(q3, qp[8 * j + 6], qp[8 * j + 7])
        vb = txl.local_scalar("uint16")
        txl.ptx.ld.global_.u16(vb, V.ptr_to([n, t, h, v]))

        av = txl.local_scalar("float32")
        bv = txl.local_scalar("float32")
        txl.ptx.cvt.f32.bf16(av, a16)
        txl.ptx.cvt.f32.bf16(bv, b16)
        vf = txl.local_scalar("float32")
        txl.ptx.cvt.f32.bf16(vf, vb)

        xv = av + dtb
        e2 = txl.local_scalar("float32")
        txl.assign(e2, xv * _LOG2E)
        txl.ptx.ex2.approx.ftz.f32(e2, e2)
        lgf = txl.local_scalar("float32")
        txl.assign(lgf, 1.0 + e2)
        txl.ptx.lg2.approx.ftz.f32(lgf, lgf)
        sp = txl.Select(xv <= 20.0, lgf * _LN2, xv)
        g = txl.local_scalar("float32")
        alp = txl.local_scalar("float32")
        txl.assign(alp, lam * sp)
        txl.assign(e2, -alp * _LOG2E)
        txl.ptx.ex2.approx.ftz.f32(g, e2)

        ab = txl.local_scalar("float32")
        txl.ptx.abs.f32(ab, bv)
        txl.assign(ab, -ab * _LOG2E)
        txl.ptx.ex2.approx.ftz.f32(ab, ab)
        beta = txl.local_scalar("float32")
        txl.ptx.rcp.approx.f32(beta, 1.0 + ab)
        txl.ptx.fma.rn.f32(beta, ab, beta, txl.float32(0.0))
        e2 = txl.local_scalar("float32")
        txl.assign(e2, 1.0 - beta)
        beta = txl.Select(bv >= 0.0, e2, beta)

        ks = txl.local_scalar("float32", zero)
        qs = txl.local_scalar("float32", zero)
        for m in range(16):
            txl.ptx.fma.rn.f32(ks, kp[m], kp[m], ks)
            txl.ptx.fma.rn.f32(qs, qp[m], qp[m], qs)
        _wsum8(ks)
        _wsum8(qs)
        kl = txl.local_scalar("float32")
        txl.ptx.rsqrt.approx.f32(kl, ks + 1e-6)
        ql = txl.local_scalar("float32")
        txl.ptx.rsqrt.approx.f32(ql, qs + 1e-6)
        ql = ql * _QSC

        uacc = txl.local_scalar("float32", zero)
        for m in range(16):
            txl.ptx.fma.rn.f32(uacc, s[m], kp[m], uacc)
        _wsum8(uacc)
        u = txl.local_scalar("float32")
        txl.assign(u, g * uacc)
        txl.assign(u, u * kl)

        qacc = txl.local_scalar("float32", zero)
        dpre = txl.local_scalar("float32")
        txl.assign(dpre, (vf - u) * beta)
        txl.assign(dpre, dpre * kl)
        for m in range(16):
            txl.ptx.fma.rn.f32(s[m], g, s[m], dpre * kp[m])
            txl.ptx.fma.rn.f32(qacc, qp[m], s[m], qacc)
        _wsum8(qacc)
        o = qacc * ql

        for j in range(4):
            txl.ptx.st.global_.v4.f32(
                S.ptr_to([n, t, h, v, col0 + 4 * j]),
                s[4 * j], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3])
        with txl.if_(i == 0), txl.then_():
            txl.ptx.st.global_.f32(S.ptr_to([n, t, h, v, 128]), o)
