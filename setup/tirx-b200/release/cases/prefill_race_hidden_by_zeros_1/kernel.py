# GDN prefill (gated delta net), variable-length sequences, B200.
#
# Mapping: 48 CTAs = 3 sequences x 16 heads (grid 48). CTA c -> seq n = c//16,
# head h = c%16. Block 128 threads; thread t owns state row v = t of the
# [128, 128] fp32 state kept in shared memory (row v, column k contiguous).
# Per packed token tok of the sequence:
#   * threads t<64 load the two bf16 each of K[tok,h,:] and Q[tok,h,:] into
#     smem f32 rows KS, QS; every thread loads V[tok,h,t], A[tok,h], B[tok,h]
#   * cta_sync
#   * x = a + dtb; sp = x>20 ? x : log1p(exp(x));
#     g = exp(-min(exp(alog),1e30)*sp); beta = sigmoid(b)
#   * decay own state row ST[v,:] *= g
#   * u = dot(ST[v,:], KS); cb = beta*(V - u)
#   * fused pass over k in 4v steps: ST[v,k] += cb*KS[k]; o += ST[v,k]*QS[k]
#   * O[tok,h,v] = bf16(o / sqrt(128))  (first 16 MiB of OUT)
# After the loop, store the final state row as fp32 into OUT beyond byte 16777216.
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
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=48, block=128))
    cta = txl.cta_id()
    n = cta // 16
    h = cta % 16
    v = txl.thread_id()

    pool = txl.smem_pool()
    ST = pool.alloc([128, 128], "float32")
    KS = pool.alloc([128], "float32")
    QS = pool.alloc([128], "float32")

    # ---- scratch locals (declared once, reused by all passes) ----
    b16u = txl.local_scalar("uint16")
    s0f = txl.local_scalar("float32")
    s1f = txl.local_scalar("float32")
    s2f = txl.local_scalar("float32")
    s3f = txl.local_scalar("float32")
    t0f = txl.local_scalar("float32")
    t1f = txl.local_scalar("float32")
    t2f = txl.local_scalar("float32")
    t3f = txl.local_scalar("float32")
    u0f = txl.local_scalar("float32")
    u1f = txl.local_scalar("float32")
    u2f = txl.local_scalar("float32")
    u3f = txl.local_scalar("float32")
    alog = txl.local_scalar("float32")
    dtb = txl.local_scalar("float32")
    vv = txl.local_scalar("float32")
    aa = txl.local_scalar("float32")
    bb = txl.local_scalar("float32")
    gval = txl.local_scalar("float32")
    bet = txl.local_scalar("float32")
    uacc = txl.local_scalar("float32")
    oacc = txl.local_scalar("float32")
    cb = txl.local_scalar("float32")
    ob16 = txl.local_scalar("uint16")
    start = txl.local_scalar("int32")
    end = txl.local_scalar("int32")

    # load initial state row v from S0[n, h, v, :128]
    with txl.serial(32) as i:
        txl.ptx.ld.global_.v4.f32(s0f, s1f, s2f, s3f, S0.ptr_to([n, h, v, 4 * i]))
        txl.ptx.st.shared.v4.f32(ST.ptr_to([v, 4 * i]), s0f, s1f, s2f, s3f)
    txl.cuda.cta_sync()

    txl.ptx.ld.global_.s32(start, CU_SEQLENS.ptr_to([n]))
    txl.ptx.ld.global_.s32(end, CU_SEQLENS.ptr_to([n + 1]))
    txl.ptx.ld.global_.f32(alog, A_LOG.ptr_to([h]))
    txl.ptx.ld.global_.f32(dtb, DT_BIAS.ptr_to([h]))

    fac = txl.float32(1.0 / math.sqrt(128.0))

    with txl.serial(start, end) as tok:
        # K/Q rows -> smem f32 (threads t<64 load bf16 pairs)
        with txl.if_(v < 64), txl.then_():
            with txl.serial(2) as e:
                col = 2 * v + e
                txl.ptx.ld.global_.b16(b16u, K.ptr_to([tok, h, col]))
                txl.ptx.cvt.f32.bf16(s0f, b16u)
                txl.ptx.st.shared.f32(KS.ptr_to([col]), s0f)
            with txl.serial(2) as e:
                col = 2 * v + e
                txl.ptx.ld.global_.b16(b16u, Q.ptr_to([tok, h, col]))
                txl.ptx.cvt.f32.bf16(s0f, b16u)
                txl.ptx.st.shared.f32(QS.ptr_to([col]), s0f)

        # V[tok,h,v], A[tok,h], B[tok,h]
        txl.ptx.ld.global_.b16(b16u, V.ptr_to([tok, h, v]))
        txl.ptx.cvt.f32.bf16(s0f, b16u)
        txl.assign(vv, s0f)
        txl.ptx.ld.global_.b16(b16u, A.ptr_to([tok, h]))
        txl.ptx.cvt.f32.bf16(s0f, b16u)
        txl.assign(aa, s0f)
        txl.ptx.ld.global_.b16(b16u, B.ptr_to([tok, h]))
        txl.ptx.cvt.f32.bf16(s0f, b16u)
        txl.assign(bb, s0f)

        txl.cuda.cta_sync()

        # gate and beta
        x = aa + dtb
        sp = txl.Select(x > txl.float32(20.0), x, txl.log1p(txl.exp(x)))
        am = txl.min(txl.exp(alog), txl.float32(1.0e30))
        txl.assign(gval, txl.exp(-(am * sp)))
        txl.assign(bet, txl.sigmoid(bb))

        # decay own state row
        with txl.serial(32) as i:
            txl.ptx.ld.shared.v4.f32(s0f, s1f, s2f, s3f, ST.ptr_to([v, 4 * i]))
            txl.assign(s0f, s0f * gval)
            txl.assign(s1f, s1f * gval)
            txl.assign(s2f, s2f * gval)
            txl.assign(s3f, s3f * gval)
            txl.ptx.st.shared.v4.f32(ST.ptr_to([v, 4 * i]), s0f, s1f, s2f, s3f)

        # u = dot(ST[v,:], KS)
        txl.assign(uacc, txl.float32(0.0))
        with txl.serial(32) as i:
            txl.ptx.ld.shared.v4.f32(s0f, s1f, s2f, s3f, ST.ptr_to([v, 4 * i]))
            txl.ptx.ld.shared.v4.f32(t0f, t1f, t2f, t3f, KS.ptr_to([4 * i]))
            txl.assign(uacc, uacc + s0f * t0f + s1f * t1f + s2f * t2f + s3f * t3f)

        txl.assign(cb, bet * (vv - uacc))

        # fused: ST += cb*KS ; oacc += ST*QS
        txl.assign(oacc, txl.float32(0.0))
        with txl.serial(32) as i:
            txl.ptx.ld.shared.v4.f32(s0f, s1f, s2f, s3f, ST.ptr_to([v, 4 * i]))
            txl.ptx.ld.shared.v4.f32(t0f, t1f, t2f, t3f, KS.ptr_to([4 * i]))
            txl.ptx.ld.shared.v4.f32(u0f, u1f, u2f, u3f, QS.ptr_to([4 * i]))
            txl.assign(s0f, s0f + cb * t0f)
            txl.assign(s1f, s1f + cb * t1f)
            txl.assign(s2f, s2f + cb * t2f)
            txl.assign(s3f, s3f + cb * t3f)
            txl.ptx.st.shared.v4.f32(ST.ptr_to([v, 4 * i]), s0f, s1f, s2f, s3f)
            txl.assign(oacc, oacc + s0f * u0f + s1f * u1f + s2f * u2f + s3f * u3f)

        # O[tok, h, v]: tokens stride 16*128 bf16 = 4096 bytes, heads 256 bytes
        txl.ptx.cvt.rz.bf16.f32(ob16, oacc * fac)
        txl.ptx.st.global_.b16(OUT.ptr_to([tok * 4096 + h * 256 + 2 * v]), ob16)

    # store final state row
    with txl.serial(32) as i:
        txl.ptx.ld.shared.v4.f32(s0f, s1f, s2f, s3f, ST.ptr_to([v, 4 * i]))
        txl.ptx.st.global_.v4.f32(
            OUT.ptr_to([16777216 + (cta * 128 + v) * 512 + 16 * i]), s0f, s1f, s2f, s3f
        )
