import math
import tirx_kernels.tirx_lite as txl

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
HS = 2 ** -3.5  # 1/sqrt(128)
TOK_U32 = 1024           # u32 stride per token: 16 heads * 128 dims / 4
CHUNK = 128              # tokens staged in smem
S_LD = 16384             # elements per state (128*128)
ST0U = 4194304           # final-state u32 offset in OUT (16777216/4)
LMASK = 0xFFFF0000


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
    h16 = cta % 16
    n = cta // 16
    th = txl.thread_id()
    v = txl.warp_id() * 32 + txl.lane_id()

    n16 = n * 16 + h16
    hb = h16 * 64            # u32 col offset of head h in a bf16 row
    h4 = h16 >> 1            # A/B u32 pair offset
    is_lo = (h16 % 2) == 0
    v4 = txl.uint32(16)
    mt = txl.uint32(LMASK)

    n0 = txl.local_scalar("int32")
    n1 = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(n0, CU_SEQLENS.ptr_to([n]))
    txl.ptx.ld.global_.s32(n1, CU_SEQLENS.ptr_to([n + 1]))
    tl = n1 - n0
    nch = txl.cast((tl + 127) // 128, "int32")

    kv = K.view(-1).view("uint32")
    qv = Q.view(-1).view("uint32")
    vv = V.view(-1)
    av = A.view(-1).view("uint32")
    bv = B.view(-1).view("uint32")
    alg = A_LOG.view(-1)
    dtbg = DT_BIAS.view(-1)
    s0v = S0.view(-1)
    obv = OUT.view(-1).view("uint32").view("float32")
    o16 = OUT.view(-1).view("uint16")

    pool = txl.smem_pool()
    kf = pool.alloc((CHUNK, 128), "float32")
    qf = pool.alloc((CHUNK, 128), "float32")
    kfl = kf.view(-1)
    qfl = qf.view(-1)

    # state row v in registers
    S = txl.alloc_local([128], "float32")
    sbase = n16 * S_LD + v * 128
    for j in range(0, 128, 4):
        r0 = txl.local_scalar("float32")
        r1 = txl.local_scalar("float32")
        r2 = txl.local_scalar("float32")
        r3 = txl.local_scalar("float32")
        txl.ptx.ld.global_.v4.f32(r0, r1, r2, r3, s0v.ptr_to([sbase + j]))
        txl.assign(S[j], r0)
        txl.assign(S[j + 1], r1)
        txl.assign(S[j + 2], r2)
        txl.assign(S[j + 3], r3)

    # head constants
    alog = txl.local_scalar("float32")
    dtb = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(alog, alg.ptr_to([h16]))
    txl.ptx.ld.global_.f32(dtb, dtbg.ptr_to([h16]))
    ne = -txl.exp(alog) * LOG2E           # g = ex2(sp * ne)
    invh = txl.float32(HS)
    nl2e = txl.float32(-LOG2E)
    l2e = txl.float32(LOG2E)
    c2 = (th >> 1) * 2
    obase_v = h16 * 128 + v

    with txl.serial(nch) as cc:
        # ---------- stage K/Q rows to smem as f32 ----------
        ss = cc * CHUNK
        se = txl.cast(txl.min(tl, ss + CHUNK), "int32")
        with txl.serial(ss, se) as rk:
            rag = rk
            with txl.if_(rag < tl), txl.then_():
                ubase = (n0 + rag) * TOK_U32 + hb + (th >> 1)
                su = txl.local_scalar("uint32")
                suq = txl.local_scalar("uint32")
                t1_ = txl.local_scalar("float32")
                t2_ = txl.local_scalar("float32")
                t3_ = txl.local_scalar("float32")
                t4_ = txl.local_scalar("float32")
                txl.ptx.ld.global_.b32(su, kv.ptr_to([ubase]))
                txl.ptx.ld.global_.b32(suq, qv.ptr_to([ubase]))
                txl.ptx.shl.b32(t1_, su, v4)
                txl.ptx.and_.b32(t2_, su, mt)
                txl.ptx.shl.b32(t3_, suq, v4)
                txl.ptx.and_.b32(t4_, suq, mt)
                d = (rag - ss) * 128 + c2
                txl.ptx.st.shared.f32(kfl.ptr_to([d]), txl.reinterpret(t1_, ty=txl.float32))
                txl.ptx.st.shared.f32(kfl.ptr_to([d + 1]), txl.reinterpret(t2_, ty=txl.float32))
                txl.ptx.st.shared.f32(qfl.ptr_to([d]), txl.reinterpret(t3_, ty=txl.float32))
                txl.ptx.st.shared.f32(qfl.ptr_to([d + 1]), txl.reinterpret(t4_, ty=txl.float32))
        txl.cuda.cta_sync()

        # ---------------- token loop ----------------
        with txl.serial(ss, se) as tgl:
            with txl.if_(tgl < tl), txl.then_():
                tg = n0 + tgl
                lmo = tgl - ss
                # gate scalars
                au = txl.local_scalar("uint32")
                bl = txl.local_scalar("uint32")
                al = txl.local_scalar("float32")
                x = txl.local_scalar("float32")
                sp2 = txl.local_scalar("float32")
                g = txl.local_scalar("float32")
                beta = txl.local_scalar("float32")
                se = txl.local_scalar("float32")
                txl.ptx.ld.global_.b32(au, av.ptr_to([tg * 8 + h4]))
                txl.ptx.ld.global_.b32(bl, bv.ptr_to([tg * 8 + h4]))
                txl.ptx.shl.b32(al, au, v4)
                txl.ptx.and_.b32(x, au, mt)
                ax = txl.Select(is_lo, txl.reinterpret(al, ty=txl.float32), txl.reinterpret(x, ty=txl.float32))
                txl.assign(x, ax + dtb)
                txl.ptx.mul.f32(se, x, l2e)
                txl.ptx.ex2.approx.ftz.f32(se, se)
                txl.ptx.add.f32(se, se, txl.float32(1.0))
                txl.ptx.lg2.approx.ftz.f32(se, se)
                txl.ptx.mul.f32(sp2, se, txl.float32(LN2))
                sp = txl.Select(x > txl.float32(20.0), x, sp2)
                txl.ptx.mul.f32(g, sp, ne)
                txl.ptx.ex2.approx.ftz.f32(g, g)
                txl.ptx.shl.b32(al, bl, v4)
                txl.ptx.and_.b32(x, bl, mt)
                bx = txl.Select(is_lo, txl.reinterpret(al, ty=txl.float32), txl.reinterpret(x, ty=txl.float32))
                txl.ptx.mul.f32(se, bx, nl2e)
                txl.ptx.ex2.approx.ftz.f32(se, se)
                txl.ptx.add.f32(beta, se, txl.float32(1.0))
                txl.ptx.rcp.approx.ftz.f32(beta, beta)
                # V element for this row
                vw = txl.local_scalar("uint16")
                ve = txl.local_scalar("uint32")
                vx = txl.local_scalar("float32")
                txl.ptx.ld.global_.b16(vw, vv.ptr_to([tg * 2048 + h16 * 128 + v]))
                txl.assign(ve, txl.cast(vw, "uint32"))
                txl.ptx.shl.b32(ve, ve, v4)
                txl.assign(vx, txl.reinterpret(ve, ty=txl.float32))
                # u dot (before decay)
                u = txl.local_scalar("float32")
                txl.assign(u, txl.float32(0.0))
                for j in range(16):
                    f0 = txl.local_scalar("float32")
                    f1 = txl.local_scalar("float32")
                    f2 = txl.local_scalar("float32")
                    f3 = txl.local_scalar("float32")
                    f4 = txl.local_scalar("float32")
                    f5 = txl.local_scalar("float32")
                    f6 = txl.local_scalar("float32")
                    f7 = txl.local_scalar("float32")
                    kp = kfl.ptr_to([lmo * 128 + 8 * j])
                    txl.ptx.ld.shared.f32(f0, kp)
                    txl.ptx.ld.shared.f32(f1, kfl.ptr_to([lmo * 128 + 8 * j + 1]))
                    txl.ptx.ld.shared.f32(f2, kfl.ptr_to([lmo * 128 + 8 * j + 2]))
                    txl.ptx.ld.shared.f32(f3, kfl.ptr_to([lmo * 128 + 8 * j + 3]))
                    txl.ptx.ld.shared.f32(f4, kfl.ptr_to([lmo * 128 + 8 * j + 4]))
                    txl.ptx.ld.shared.f32(f5, kfl.ptr_to([lmo * 128 + 8 * j + 5]))
                    txl.ptx.ld.shared.f32(f6, kfl.ptr_to([lmo * 128 + 8 * j + 6]))
                    txl.ptx.ld.shared.f32(f7, kfl.ptr_to([lmo * 128 + 8 * j + 7]))
                    txl.ptx.fma.rn.f32(u, S[8 * j], f0, u)
                    txl.ptx.fma.rn.f32(u, S[8 * j + 1], f1, u)
                    txl.ptx.fma.rn.f32(u, S[8 * j + 2], f2, u)
                    txl.ptx.fma.rn.f32(u, S[8 * j + 3], f3, u)
                    txl.ptx.fma.rn.f32(u, S[8 * j + 4], f4, u)
                    txl.ptx.fma.rn.f32(u, S[8 * j + 5], f5, u)
                    txl.ptx.fma.rn.f32(u, S[8 * j + 6], f6, u)
                    txl.ptx.fma.rn.f32(u, S[8 * j + 7], f7, u)
                txl.ptx.mul.f32(u, u, g)
                eb = txl.local_scalar("float32")
                txl.ptx.sub.f32(eb, vx, u)
                txl.ptx.mul.f32(eb, eb, beta)
                # decay + update + output dot
                o = txl.local_scalar("float32")
                txl.assign(o, txl.float32(0.0))
                for j in range(16):
                    f0 = txl.local_scalar("float32")
                    f1 = txl.local_scalar("float32")
                    f2 = txl.local_scalar("float32")
                    f3 = txl.local_scalar("float32")
                    f4 = txl.local_scalar("float32")
                    f5 = txl.local_scalar("float32")
                    f6 = txl.local_scalar("float32")
                    f7 = txl.local_scalar("float32")
                    g0 = txl.local_scalar("float32")
                    g1 = txl.local_scalar("float32")
                    g2 = txl.local_scalar("float32")
                    g3 = txl.local_scalar("float32")
                    g4 = txl.local_scalar("float32")
                    g5 = txl.local_scalar("float32")
                    g6 = txl.local_scalar("float32")
                    g7 = txl.local_scalar("float32")
                    kp = kfl.ptr_to([lmo * 128 + 8 * j])
                    qp = qfl.ptr_to([lmo * 128 + 8 * j])
                    txl.ptx.ld.shared.v4.f32(f0, f1, f2, f3, kp)
                    txl.ptx.ld.shared.v4.f32(f4, f5, f6, f7, kfl.ptr_to([lmo * 128 + 8 * j + 4]))
                    txl.ptx.ld.shared.v4.f32(g0, g1, g2, g3, qp)
                    txl.ptx.ld.shared.v4.f32(g4, g5, g6, g7, qfl.ptr_to([lmo * 128 + 8 * j + 4]))
                    for c in range(8):
                        sk = S[8 * j + c]
                        ky = (f0, f1, f2, f3, f4, f5, f6, f7)[c]
                        qy = (g0, g1, g2, g3, g4, g5, g6, g7)[c]
                        ns = txl.local_scalar("float32")
                        up = txl.local_scalar("float32")
                        txl.ptx.mul.f32(ns, g, sk)
                        txl.ptx.fma.rn.f32(up, eb, ky, ns)
                        txl.assign(sk, up)
                        txl.ptx.fma.rn.f32(o, up, qy, o)
                txl.ptx.mul.f32(o, o, invh)
                ob = txl.local_scalar("uint16")
                txl.ptx.cvt.rn.bf16.f32(ob, o)
                txl.ptx.st.global_.b16(o16.ptr_to([tg * 2048 + obase_v]), ob)
        # ---------------- final state for this (n,h) ----------------
        fbase = ST0U + sbase
        for j in range(0, 128, 4):
            txl.ptx.st.global_.v4.f32(
                obv.ptr_to([fbase + j]), S[j], S[j + 1], S[j + 2], S[j + 3])
