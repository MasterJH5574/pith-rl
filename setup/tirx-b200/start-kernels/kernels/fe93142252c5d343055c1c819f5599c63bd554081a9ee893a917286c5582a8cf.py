import math

import tirx_kernels.tirx_lite as txl

TOK = 4096
HS = 16
DM = 128
O_BYTES = 16777216
SCALE = 1.0 / math.sqrt(128.0)
FLT32 = txl.Ptr("float32")
U16P = txl.Ptr("uint16")
R = 4
SR = DM // R
GPR = 16
KG = DM // GPR


def _fill_tok(qs, ks, vs, skb, sqb, svb, tok, h, stage, thr):
    wid = txl.local_scalar("uint16")
    xf = txl.local_scalar("float32")
    base = (tok * HS + h) * (2 * DM)
    with txl.if_(thr < 128), txl.then_():
        txl.ptx.ld.global_.b16(wid, txl.ptr_byte_offset(ks, base + 2 * thr, ty=U16P))
        txl.ptx.cvt.f32.bf16(xf, wid)
        txl.ptx.st.shared.f32(skb.ptr_to([stage * DM + thr]), xf)
    with txl.if_((128 <= thr) & (thr < 256)), txl.then_():
        e = thr - 128
        txl.ptx.ld.global_.b16(wid, txl.ptr_byte_offset(qs, base + 2 * e, ty=U16P))
        txl.ptx.cvt.f32.bf16(xf, wid)
        txl.ptx.st.shared.f32(sqb.ptr_to([stage * DM + e]), xf)
    with txl.if_((256 <= thr) & (thr < 384)), txl.then_():
        e = thr - 256
        txl.ptx.ld.global_.b16(wid, txl.ptr_byte_offset(vs, base + 2 * e, ty=U16P))
        txl.ptx.cvt.f32.bf16(xf, wid)
        txl.ptx.st.shared.f32(svb.ptr_to([stage * DM + e]), xf)


@txl.kernel()
def gdn_prefill(Q: txl.Tensor((TOK, HS, DM), "bfloat16"),
                K: txl.Tensor((TOK, HS, DM), "bfloat16"),
                V: txl.Tensor((TOK, HS, DM), "bfloat16"),
                A: txl.Tensor((TOK, HS), "bfloat16"),
                B: txl.Tensor((TOK, HS), "bfloat16"),
                A_LOG: txl.Tensor((HS,), "float32"),
                DT_BIAS: txl.Tensor((HS,), "float32"),
                CU_SEQLENS: txl.Tensor((4,), "int32"),
                S0: txl.Tensor((3, HS, DM, DM), "float32"),
                OUT: txl.Tensor((19922944,), "uint8")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=3 * HS * R, block=SR * GPR))
    pool = txl.smem_pool()
    skb = pool.alloc([2 * DM], "float32")
    sqb = pool.alloc([2 * DM], "float32")
    svb = pool.alloc([2 * DM], "float32")

    thr = txl.thread_id()
    cta = txl.cta_id()
    n = cta // (HS * R)
    t32 = cta % (HS * R)
    h = t32 % HS
    pr = t32 // HS
    vv = thr // GPR
    kg = thr - vv * GPR
    k0 = kg * KG
    vabs = pr * (DM // R) + vv

    qs = txl.reinterpret(Q.data, ty=txl.Ptr("uint8"))
    ks = txl.reinterpret(K.data, ty=txl.Ptr("uint8"))
    vs = txl.reinterpret(V.data, ty=txl.Ptr("uint8"))
    asrc = txl.reinterpret(A.data, ty=txl.Ptr("uint8"))
    bsrc = txl.reinterpret(B.data, ty=txl.Ptr("uint8"))
    outb = txl.reinterpret(OUT.data, ty=txl.Ptr("uint8"))

    state = txl.alloc_local((KG,), "float32")
    soff = ((n * HS + h) * DM * DM + vabs * DM + k0) * 4
    pj = txl.ptr_byte_offset(S0.data, soff, ty=FLT32)
    txl.ptx.ld.global_.v4.f32(state[0], state[1], state[2], state[3], pj)
    pj2 = txl.ptr_byte_offset(S0.data, soff + 16, ty=FLT32)
    txl.ptx.ld.global_.v4.f32(state[4], state[5], state[6], state[7], pj2)

    start = txl.local_scalar("int32")
    stop = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(start, CU_SEQLENS.ptr_to([n]))
    txl.ptx.ld.global_.s32(stop, CU_SEQLENS.ptr_to([n + 1]))
    L = stop - start

    alpha = txl.local_scalar("float32")
    dtr = txl.local_scalar("float32")
    alr = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(alr, A_LOG.ptr_to([h]))
    txl.ptx.ld.global_.f32(dtr, DT_BIAS.ptr_to([h]))
    txl.assign(alpha, txl.exp(alr))

    up = txl.local_scalar("float32")
    oa = txl.local_scalar("float32")
    dv = txl.local_scalar("float32")
    gval = txl.local_scalar("float32")
    bval = txl.local_scalar("float32")
    vloc = txl.local_scalar("float32")
    aw = txl.local_scalar("uint16")
    bw = txl.local_scalar("uint16")
    axf = txl.local_scalar("float32")
    bxf = txl.local_scalar("float32")
    ox = txl.local_scalar("float32")
    tk = txl.alloc_local((KG,), "float32")
    tq = txl.alloc_local((KG,), "float32")

    with txl.if_(L > 0), txl.then_():
        _fill_tok(qs, ks, vs, skb, sqb, svb, start, h, 0, thr)
        txl.cuda.cta_sync()
        with txl.serial(L) as tt:
            stg = tt % 2
            stn = stg ^ 1
            with txl.if_(tt + 1 < L), txl.then_():
                _fill_tok(qs, ks, vs, skb, sqb, svb, start + tt + 1, h, stn, thr)
            gbo = tl_ = (start + tt) * (2 * HS) + 2 * h
            txl.ptx.ld.global_.b16(aw, txl.ptr_byte_offset(asrc, gbo, ty=U16P))
            txl.ptx.ld.global_.b16(bw, txl.ptr_byte_offset(bsrc, gbo, ty=U16P))
            txl.ptx.cvt.f32.bf16(axf, aw)
            txl.ptx.cvt.f32.bf16(bxf, bw)
            sp = tl_ = txl.log1p(txl.exp(axf + dtr))
            txl.assign(gval, txl.exp(-(alpha * sp)))
            txl.assign(bval, txl.sigmoid(bxf))
            txl.assign(up, txl.float32(0.0))
            for j0 in range(KG // 4):
                pk = skb.ptr_to([stg * DM + k0 + 4 * j0])
                txl.ptx.ld.shared.v4.f32(tk[4 * j0], tk[4 * j0 + 1],
                                         tk[4 * j0 + 2], tk[4 * j0 + 3], pk)
                for i in range(4):
                    txl.ptx.fma.rn.f32(up, state[j0 * 4 + i], tk[4 * j0 + i], up)
            for stp in range(4):
                xm = txl.uint32(1 << stp)
                txl.ptx.shfl_sync.bfly.b32(ox, up, xm, txl.uint32(31),
                                           txl.uint32(0xFFFFFFFF))
                txl.assign(up, up + ox)
            txl.assign(up, up * gval)
            txl.ptx.ld.shared.f32(vloc, svb.ptr_to([stg * DM + vabs]))
            txl.assign(dv, bval * (vloc - up))
            for j0 in range(KG // 4):
                for i in range(4):
                    ii = j0 * 4 + i
                    txl.ptx.mul.f32(state[ii], state[ii], gval)
                    txl.ptx.fma.rn.f32(state[ii], dv, tk[ii], state[ii])
            txl.assign(oa, txl.float32(0.0))
            for j0 in range(KG // 4):
                pq = sqb.ptr_to([stg * DM + k0 + 4 * j0])
                txl.ptx.ld.shared.v4.f32(tq[4 * j0], tq[4 * j0 + 1],
                                         tq[4 * j0 + 2], tq[4 * j0 + 3], pq)
                for i in range(4):
                    txl.ptx.fma.rn.f32(oa, state[j0 * 4 + i], tq[4 * j0 + i], oa)
            for stp in range(4):
                xm = txl.uint32(1 << stp)
                txl.ptx.shfl_sync.bfly.b32(ox, oa, xm, txl.uint32(31),
                                           txl.uint32(0xFFFFFFFF))
                txl.assign(oa, oa + ox)
            with txl.if_(kg == 0), txl.then_():
                ov = txl.local_scalar("float32")
                txl.assign(ov, oa * SCALE)
                ou16 = txl.local_scalar("uint16")
                txl.assign(ou16, txl.reinterpret(txl.cast(ov, "bfloat16"), ty="uint16"))
                pop = txl.ptr_byte_offset(outb, (start + tt) * 2 * HS * DM + h * 2 * DM + vabs * 2,
                                          ty=U16P)
                txl.ptx.st.global_.b16(pop, ou16)
            txl.cuda.cta_sync()

    foff = O_BYTES + ((n * HS + h) * DM * DM + vabs * DM + k0) * 4
    pj = txl.ptr_byte_offset(OUT.data, foff, ty=FLT32)
    txl.ptx.st.global_.v4.f32(pj, state[0], state[1], state[2], state[3])
    pj2 = txl.ptr_byte_offset(OUT.data, foff + 16, ty=FLT32)
    txl.ptx.st.global_.v4.f32(pj2, state[4], state[5], state[6], state[7])
