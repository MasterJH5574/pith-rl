# GDN prefill (gated delta net), variable-length sequences, B200.
#
# Mapping: 48 CTAs = 3 sequences x 16 heads (grid 48). CTA c -> seq n = c//16,
# head h = c%16. Block 256 threads; thread t owns state row v = 2*(t/2),
# k-half s = t%2: 64 registers hold S[v, 64s + 0..63]. K/Q rows live in shared
# f32 (KS, QS); each owner pair reduces u, Kq and O with shfl.bfly xor 1.
# Per packed token tok of the sequence:
#   * threads t<64 load the two bf16 each of K[tok,h,:] and Q[tok,h,:] into
#     smem f32 rows KS, QS; every thread loads V[tok,h,v], A[tok,h], B[tok,h]
#   * cta_sync
#   * x = a + dtb; sp = x>20 ? x : log1p(exp(x));
#     g = exp(-min(exp(alog),1e30)*sp); beta = sigmoid(b)
#   * decay own SK half: SK *= g
#   * u-half = dot(SK, KS); kq-half = dot(KS, QS); u, kq pair-reduced
#   * cb = beta*(V - u)
#   * fused: SK += cb*KS ; o-half += SK*QS ; o pair-reduced
#   * O[tok,h,v] = bf16(o / sqrt(128))  (first 16 MiB of OUT)
# After the loop, store the final state halves as fp32 into OUT beyond 16777216.
#
# Authoring style follows the tirx_lite examples. No external kernel source reused.

import math

import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gdn_prefill(
    Q: txl.Tensor((4096, 16, 128), "bfloat16"),
    K: txl.Tensor((4096, 16, 128), "bfloat16"),
    V: txl.Tensor((4096, 16, 128), "bfloat16"),
    A: txl.Tensor((4096, 16), "bfloat16"),
    B: txl.Tensor((4096, 16), "bfloat16"),
    A_LOG: txl.Tensor((16,), "float32"),
    DT_BIAS: txl.Tensor((16,), "float32"),
    CU_SEQLENS: txl.Tensor((4,), "int32"),
    S0: txl.Tensor((3, 16, 128, 128), "float32"),
    OUT: txl.Tensor((19922944,), "uint8"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=48, block=256))
    cta = txl.cta_id()
    n = cta // 16
    h = cta % 16
    t = txl.thread_id()
    v = t // 2
    s = t % 2

    pool = txl.smem_pool()
    KS = pool.alloc([128], "float32")
    QS = pool.alloc([128], "float32")

    SK = txl.alloc_local([64], "float32")

    b16u = txl.local_scalar("uint16")
    w0 = txl.local_scalar("float32")
    w1 = txl.local_scalar("float32")
    w2 = txl.local_scalar("float32")
    w3 = txl.local_scalar("float32")
    x0 = txl.local_scalar("float32")
    x1 = txl.local_scalar("float32")
    x2 = txl.local_scalar("float32")
    x3 = txl.local_scalar("float32")
    alog = txl.local_scalar("float32")
    dtb = txl.local_scalar("float32")
    vv = txl.local_scalar("float32")
    aa = txl.local_scalar("float32")
    bb = txl.local_scalar("float32")
    gval = txl.local_scalar("float32")
    bet = txl.local_scalar("float32")
    cb = txl.local_scalar("float32")
    ob16 = txl.local_scalar("uint16")
    start = txl.local_scalar("int32")
    end = txl.local_scalar("int32")
    uacc = txl.local_scalar("float32")
    kqacc = txl.local_scalar("float32")
    oacc = txl.local_scalar("float32")
    ksf = txl.local_scalar("float32")
    qsf = txl.local_scalar("float32")

    # initial state: S[v, 64*s + i] for i in 0..63
    with txl.serial(16) as i:
        txl.ptx.ld.global_.v4.f32(w0, w1, w2, w3, S0.ptr_to([n, h, v, 64 * s + 4 * i]))
        txl.assign(SK[4 * i], w0)
        txl.assign(SK[4 * i + 1], w1)
        txl.assign(SK[4 * i + 2], w2)
        txl.assign(SK[4 * i + 3], w3)

    txl.ptx.ld.global_.s32(start, CU_SEQLENS.ptr_to([n]))
    txl.ptx.ld.global_.s32(end, CU_SEQLENS.ptr_to([n + 1]))
    txl.ptx.ld.global_.f32(alog, A_LOG.ptr_to([h]))
    txl.ptx.ld.global_.f32(dtb, DT_BIAS.ptr_to([h]))

    fac = txl.float32(1.0 / math.sqrt(128.0))
    FULL = txl.uint32(0xFFFFFFFF)

    with txl.serial(start, end) as tok:
        # K / Q rows -> smem f32 (threads t<64 load bf16 pairs)
        with txl.if_(t < 64), txl.then_():
            txl.ptx.ld.global_.b16(b16u, K.ptr_to([tok, h, 2 * t]))
            txl.ptx.cvt.f32.bf16(w0, b16u)
            txl.ptx.st.shared.f32(KS.ptr_to([2 * t]), w0)
            txl.ptx.ld.global_.b16(b16u, K.ptr_to([tok, h, 2 * t + 1]))
            txl.ptx.cvt.f32.bf16(w0, b16u)
            txl.ptx.st.shared.f32(KS.ptr_to([2 * t + 1]), w0)
            txl.ptx.ld.global_.b16(b16u, Q.ptr_to([tok, h, 2 * t]))
            txl.ptx.cvt.f32.bf16(w0, b16u)
            txl.ptx.st.shared.f32(QS.ptr_to([2 * t]), w0)
            txl.ptx.ld.global_.b16(b16u, Q.ptr_to([tok, h, 2 * t + 1]))
            txl.ptx.cvt.f32.bf16(w0, b16u)
            txl.ptx.st.shared.f32(QS.ptr_to([2 * t + 1]), w0)

        # V[tok,h,v], A[tok,h], B[tok,h]
        txl.ptx.ld.global_.b16(b16u, V.ptr_to([tok, h, v]))
        txl.ptx.cvt.f32.bf16(w0, b16u)
        txl.assign(vv, w0)
        txl.ptx.ld.global_.b16(b16u, A.ptr_to([tok, h]))
        txl.ptx.cvt.f32.bf16(w0, b16u)
        txl.assign(aa, w0)
        txl.ptx.ld.global_.b16(b16u, B.ptr_to([tok, h]))
        txl.ptx.cvt.f32.bf16(w0, b16u)
        txl.assign(bb, w0)

        txl.cuda.cta_sync()

        # gate and beta
        x = aa + dtb
        sp = txl.Select(x > txl.float32(20.0), x, txl.log1p(txl.exp(x)))
        am = txl.min(txl.exp(alog), txl.float32(1.0e30))
        txl.assign(gval, txl.exp(-(am * sp)))
        txl.assign(bet, txl.sigmoid(bb))

        # decay own half
        with txl.serial(16) as i:
            txl.assign(SK[4 * i], SK[4 * i] * gval)
            txl.assign(SK[4 * i + 1], SK[4 * i + 1] * gval)
            txl.assign(SK[4 * i + 2], SK[4 * i + 2] * gval)
            txl.assign(SK[4 * i + 3], SK[4 * i + 3] * gval)

        # u-half = dot(SK, KS half); kq-half = dot(KS, QS)  (pair-reduced)
        txl.assign(uacc, txl.float32(0.0))
        txl.assign(kqacc, txl.float32(0.0))
        with txl.serial(16) as i:
            for e in range(4):
                k = 4 * i + e
                txl.ptx.ld.shared.f32(ksf, KS.ptr_to([64 * s + k]))
                txl.ptx.ld.shared.f32(qsf, QS.ptr_to([64 * s + k]))
                txl.assign(uacc, uacc + SK[k] * ksf)
                txl.assign(kqacc, kqacc + ksf * qsf)
        txl.ptx.shfl_sync.bfly.b32(x0, uacc, txl.uint32(1), txl.uint32(31), FULL)
        txl.ptx.shfl_sync.bfly.b32(x1, kqacc, txl.uint32(1), txl.uint32(31), FULL)
        txl.assign(uacc, uacc + x0)
        txl.assign(kqacc, kqacc + x1)

        txl.assign(cb, bet * (vv - uacc))

        # fused: SK += cb*KS ; o-half += SK*QS
        txl.assign(oacc, txl.float32(0.0))
        with txl.serial(16) as i:
            for e in range(4):
                k = 4 * i + e
                txl.ptx.ld.shared.f32(ksf, KS.ptr_to([64 * s + k]))
                txl.ptx.ld.shared.f32(qsf, QS.ptr_to([64 * s + k]))
                txl.assign(SK[k], SK[k] + cb * ksf)
                txl.assign(oacc, oacc + SK[k] * qsf)
        txl.ptx.shfl_sync.bfly.b32(x0, oacc, txl.uint32(1), txl.uint32(31), FULL)
        txl.assign(oacc, oacc + x0)

        # O store from even thread of the pair
        with txl.if_(s == 0), txl.then_():
            txl.ptx.cvt.rz.bf16.f32(ob16, oacc * fac)
            txl.ptx.st.global_.b16(OUT.ptr_to([tok * 4096 + h * 256 + 2 * v]), ob16)

    # final state: S[v, 64*s + i]
    with txl.serial(16) as i:
        txl.assign(w0, SK[4 * i])
        txl.assign(w1, SK[4 * i + 1])
        txl.assign(w2, SK[4 * i + 2])
        txl.assign(w3, SK[4 * i + 3])
        txl.ptx.st.global_.v4.f32(
            OUT.ptr_to([16777216 + (cta * 128 + v) * 512 + 256 * s + 16 * i]), w0, w1, w2, w3
        )
