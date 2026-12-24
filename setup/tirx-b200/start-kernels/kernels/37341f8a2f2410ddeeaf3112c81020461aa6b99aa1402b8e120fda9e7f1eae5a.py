import math
import tirx_kernels.tirx_lite as txl

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
N, T, H, D = 16, 4, 16, 128


def _row_sum(x, acc, lane_bits):
    txl.ptx.shfl_sync.bfly.b32(lane_bits, lane_bits, txl.uint32(1), txl.uint32(31), txl.uint32(0xFFFFFFFF))
    txl.assign(x, x + txl.reinterpret(lane_bits, "float32"))
    txl.ptx.shfl_sync.bfly.b32(lane_bits, lane_bits, txl.uint32(2), txl.uint32(31), txl.uint32(0xFFFFFFFF))
    txl.assign(x, x + txl.reinterpret(lane_bits, "float32"))


@txl.kernel()
def gdn_verify(
    Q: txl.Tensor((N, T, H, D), "bfloat16"),
    K: txl.Tensor((N, T, H, D), "bfloat16"),
    V: txl.Tensor((N, T, H, D), "bfloat16"),
    A: txl.Tensor((N, T, H), "bfloat16"),
    B: txl.Tensor((N, T, H), "bfloat16"),
    A_LOG: txl.Tensor((H,), "float32"),
    DT_BIAS: txl.Tensor((H,), "float32"),
    S0: txl.Tensor((N, H, D, D), "float32"),
    S: txl.Tensor((N, T, H, D, 132), "float32"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=N * H, block=512))
    cta = txl.cta_id()
    n = cta >> 4
    h = cta & 15
    tid = txl.thread_id()
    vrow = tid >> 2
    c = tid & 3
    k0 = 32 * c

    st = txl.alloc_local([32], "float32")
    for j in range(0, 32, 4):
        txl.ptx.ld.global_.v4.f32(st[j], st[j + 1], st[j + 2], st[j + 3], S0.ptr_to([n, h, vrow, k0 + j]))

    alog = txl.local_scalar("float32")
    dtb = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(alog, A_LOG.ptr_to([h]))
    txl.ptx.ld.global_.f32(dtb, DT_BIAS.ptr_to([h]))
    ex = txl.local_scalar("float32")
    txl.assign(ex, alog * LOG2E)
    txl.ptx.ex2.approx.ftz.f32(ex, ex)
    alog2 = txl.local_scalar("float32")
    txl.assign(alog2, ex * LOG2E)

    with txl.serial(T) as t:
        kh = txl.alloc_local([32], "uint16")
        qh = txl.alloc_local([32], "uint16")
        kf = txl.alloc_local([32], "float32")
        qf = txl.alloc_local([32], "float32")
        for j in range(0, 32, 4):
            txl.ptx.ld.global_.v4.b16(kh[j], kh[j + 1], kh[j + 2], kh[j + 3], K.ptr_to([n, t, h, k0 + j]))
            txl.ptx.ld.global_.v4.b16(qh[j], qh[j + 1], qh[j + 2], qh[j + 3], Q.ptr_to([n, t, h, k0 + j]))
        v16 = txl.local_scalar("uint16")
        a16 = txl.local_scalar("uint16")
        b16 = txl.local_scalar("uint16")
        txl.ptx.ld.global_.b16(v16, V.ptr_to([n, t, h, vrow]))
        txl.ptx.ld.global_.b16(a16, A.ptr_to([n, t, h]))
        txl.ptx.ld.global_.b16(b16, B.ptr_to([n, t, h]))
        af = txl.local_scalar("float32")
        vf = txl.local_scalar("float32")
        bf = txl.local_scalar("float32")
        txl.ptx.cvt.f32.bf16(af, a16)
        txl.ptx.cvt.f32.bf16(vf, v16)
        txl.ptx.cvt.f32.bf16(bf, b16)

        ssk = txl.local_scalar("float32")
        ssq = txl.local_scalar("float32")
        txl.assign(ssk, 0.0)
        txl.assign(ssq, 0.0)
        for j in range(32):
            txl.ptx.cvt.f32.bf16(kf[j], kh[j])
            txl.ptx.fma.rz.f32(ssk, kf[j], kf[j], ssk)
            txl.ptx.cvt.f32.bf16(qf[j], qh[j])
            txl.ptx.fma.rz.f32(ssq, qf[j], qf[j], ssq)

        hb = txl.local_scalar("float32")
        txl.ptx.shfl_sync.bfly.b32(hb, ssk, txl.uint32(1), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.assign(ssk, ssk + hb)
        txl.ptx.shfl_sync.bfly.b32(hb, ssk, txl.uint32(2), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.assign(ssk, ssk + hb)
        txl.ptx.shfl_sync.bfly.b32(hb, ssq, txl.uint32(1), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.assign(ssq, ssq + hb)
        txl.ptx.shfl_sync.bfly.b32(hb, ssq, txl.uint32(2), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.assign(ssq, ssq + hb)

        ks = txl.local_scalar("float32")
        qs = txl.local_scalar("float32")
        txl.ptx.rsqrt.approx.f32(ks, ssk + 1e-6)
        txl.ptx.rsqrt.approx.f32(qs, ssq + 1e-6)
        txl.assign(qs, qs * 0.08838834764831845)
        for j in range(32):
            txl.assign(kf[j], kf[j] * ks)
            txl.assign(qf[j], qf[j] * qs)

        xt = txl.local_scalar("float32")
        txl.assign(xt, af + dtb)
        sp = txl.local_scalar("float32")
        p1 = txl.local_scalar("float32")
        txl.assign(p1, -(xt * LOG2E))
        txl.ptx.ex2.approx.ftz.f32(p1, p1)
        txl.ptx.add.rn.f32(p1, p1, 1.0)
        txl.ptx.lg2.approx.ftz.f32(p1, p1)
        txl.assign(sp, xt + LN2 * p1)
        with txl.if_(xt < 0.0), txl.then_():
            m1 = txl.local_scalar("float32")
            txl.assign(m1, xt * LOG2E)
            txl.ptx.ex2.approx.ftz.f32(m1, m1)
            txl.ptx.add.rn.f32(m1, m1, 1.0)
            txl.ptx.lg2.approx.ftz.f32(m1, m1)
            txl.assign(sp, LN2 * m1)
        gw = txl.local_scalar("float32")
        txl.assign(gw, sp * alog2)
        g = txl.local_scalar("float32")
        txl.ptx.ex2.approx.ftz.f32(g, -gw)

        wbeta = txl.local_scalar("float32")
        txl.assign(wbeta, -(bf * LOG2E))
        txl.ptx.ex2.approx.ftz.f32(wbeta, wbeta)
        txl.ptx.add.rn.f32(wbeta, wbeta, 1.0)
        beta = txl.local_scalar("float32")
        txl.ptx.rcp.approx.f32(beta, wbeta)

        for j in range(32):
            txl.assign(st[j], st[j] * g)
        up = txl.local_scalar("float32")
        txl.assign(up, 0.0)
        for j in range(32):
            txl.ptx.fma.rz.f32(up, st[j], kf[j], up)
        txl.ptx.shfl_sync.bfly.b32(hb, up, txl.uint32(1), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.assign(up, up + hb)
        txl.ptx.shfl_sync.bfly.b32(hb, up, txl.uint32(2), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.assign(up, up + hb)
        dv = txl.local_scalar("float32")
        txl.assign(dv, vf - up)
        txl.assign(dv, dv * beta)
        for j in range(32):
            txl.assign(st[j], st[j] + dv * kf[j])

        op = txl.local_scalar("float32")
        txl.assign(op, 0.0)
        for j in range(32):
            txl.ptx.fma.rz.f32(op, st[j], qf[j], op)
        txl.ptx.shfl_sync.bfly.b32(hb, op, txl.uint32(1), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.assign(op, op + hb)
        txl.ptx.shfl_sync.bfly.b32(hb, op, txl.uint32(2), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.assign(op, op + hb)

        for j in range(0, 32, 4):
            txl.ptx.st.global_.v4.f32(S.ptr_to([n, t, h, vrow, 32 * c + j]), st[j], st[j + 1], st[j + 2], st[j + 3])
        txl.ptx.st.global_.f32(S.ptr_to([n, t, h, vrow, 128]), op, pred=(c == 0))
