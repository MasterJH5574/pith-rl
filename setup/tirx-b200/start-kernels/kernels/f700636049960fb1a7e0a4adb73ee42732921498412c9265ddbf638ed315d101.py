import math

import tirx_kernels.tirx_lite as txl

TOK = 4096
HS = 16
DM = 128
O_BYTES = 16777216
SCALE = 1.0 / math.sqrt(128.0)
FLT32 = txl.Ptr("float32")
U16P = txl.Ptr("uint16")


def _sw(e):
    return (((e >> 2) ^ ((e >> 5) & 3)) << 2) | (e & 3)


def _fill_tok(qs, ks, vs, skb, sqb, svb, tok, h, stage, thr):
    wid = txl.local_scalar("uint16")
    xf = txl.local_scalar("float32")
    base = (tok * 16 + h) * 256
    with txl.if_(thr < 128), txl.then_():
        e = thr
        txl.ptx.ld.global_.b16(wid, txl.ptr_byte_offset(ks, base + 2 * e, ty=U16P))
        txl.ptx.cvt.f32.bf16(xf, wid)
        txl.ptx.st.shared.f32(skb.ptr_to([stage * 128 + _sw(e)]), xf)
    with txl.if_((128 <= thr) & (thr < 256)), txl.then_():
        e = thr - 128
        txl.ptx.ld.global_.b16(wid, txl.ptr_byte_offset(qs, base + 2 * e, ty=U16P))
        txl.ptx.cvt.f32.bf16(xf, wid)
        txl.ptx.st.shared.f32(sqb.ptr_to([stage * 128 + _sw(e)]), xf)
    with txl.if_((256 <= thr) & (thr < 384)), txl.then_():
        e = thr - 256
        txl.ptx.ld.global_.b16(wid, txl.ptr_byte_offset(vs, base + 2 * e, ty=U16P))
        txl.ptx.cvt.f32.bf16(xf, wid)
        txl.ptx.st.shared.f32(svb.ptr_to([stage * 128 + e]), xf)


def _gate_tok(asrc, bsrc, alog, dtb, tok, h, slot, thr, sg, sb, alpha):
    with txl.if_(thr == 0), txl.then_():
        ab = txl.local_scalar("uint16")
        alr = txl.local_scalar("float32")
        dtr = txl.local_scalar("float32")
        txl.ptx.ld.global_.b16(ab, txl.ptr_byte_offset(asrc, (tok * 16 + h) * 2, ty=U16P))
        txl.ptx.ld.global_.f32(alr, alog.ptr_to([h]))
        txl.ptx.ld.global_.f32(dtr, dtb.ptr_to([h]))
        af = txl.local_scalar("float32")
        txl.ptx.cvt.f32.bf16(af, ab)
        txl.assign(alpha, txl.exp(alr))
        xv = af + dtr
        sp = txl.log1p(txl.exp(xv))
        gv = txl.exp(-(alpha * sp))
        txl.ptx.st.shared.f32(sg.ptr_to([slot]), gv)
    with txl.if_(thr == 1), txl.then_():
        bw = txl.local_scalar("uint16")
        txl.ptx.ld.global_.b16(bw, txl.ptr_byte_offset(bsrc, (tok * 16 + h) * 2, ty=U16P))
        bf = txl.local_scalar("float32")
        txl.ptx.cvt.f32.bf16(bf, bw)
        txl.ptx.st.shared.f32(sb.ptr_to([slot]), txl.sigmoid(bf))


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
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=48, block=512))
    pool = txl.smem_pool()
    skb = pool.alloc([256], "float32")
    sqb = pool.alloc([256], "float32")
    svb = pool.alloc([256], "float32")
    sg = pool.alloc([2], "float32")
    sb_ = pool.alloc([2], "float32")

    thr = txl.thread_id()
    cta = txl.cta_id()
    n = cta // 16
    h = cta % 16
    v = thr // 4
    g = thr % 4
    k0 = g * 32

    qs = txl.reinterpret(Q.data, ty=txl.Ptr("uint8"))
    ks = txl.reinterpret(K.data, ty=txl.Ptr("uint8"))
    vs = txl.reinterpret(V.data, ty=txl.Ptr("uint8"))
    asrc = txl.reinterpret(A.data, ty=txl.Ptr("uint8"))
    bsrc = txl.reinterpret(B.data, ty=txl.Ptr("uint8"))
    out16 = txl.reinterpret(OUT.data, ty=txl.Ptr("uint8"))

    state = txl.alloc_local((32,), "float32")
    soff = ((n * HS + h) * DM * DM + v * DM + k0) * 4
    for j0 in range(8):
        pj = txl.ptr_byte_offset(S0.data, soff + j0 * 16, ty=FLT32)
        txl.ptx.ld.global_.v4.f32(state[j0 * 4], state[j0 * 4 + 1],
                                  state[j0 * 4 + 2], state[j0 * 4 + 3], pj)

    start = txl.local_scalar("int32")
    stop = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(start, CU_SEQLENS.ptr_to([n]))
    txl.ptx.ld.global_.s32(stop, CU_SEQLENS.ptr_to([n + 1]))
    L = stop - start

    up = txl.local_scalar("float32")
    oa = txl.local_scalar("float32")
    dv = txl.local_scalar("float32")
    gval = txl.local_scalar("float32")
    bval = txl.local_scalar("float32")
    vloc = txl.local_scalar("float32")
    padc = txl.local_scalar("float32")
    tkw = txl.alloc_local((4,), "float32")
    tqw = txl.alloc_local((4,), "float32")
    alpha = txl.local_scalar("float32")

    with txl.if_(L > 0), txl.then_():
        _fill_tok(qs, ks, vs, skb, sqb, svb, start, h, 0, thr)
        _gate_tok(asrc, bsrc, A_LOG, DT_BIAS, start, h, 0, thr, sg, sb_, alpha)
        txl.cuda.cta_sync()
        with txl.serial(L) as tt:
            ts = tt % 2
            ts1 = ts ^ 1
            txl.ptx.ld.shared.f32(gval, sg.ptr_to([ts]))
            txl.ptx.ld.shared.f32(bval, sb_.ptr_to([ts]))
            txl.assign(up, txl.float32(0.0))
            for j0 in range(8):
                pk = skb.ptr_to([ts * 128 + k0 + 4 * (j0 ^ g)])
                txl.ptx.ld.shared.v4.f32(tkw[0], tkw[1], tkw[2], tkw[3], pk)
                for i in range(4):
                    ii = j0 * 4 + i
                    txl.ptx.mul.f32(state[ii], state[ii], gval)
                    txl.ptx.fma.rn.f32(up, state[ii], tkw[i], up)
            ox = txl.local_scalar("float32")
            txl.ptx.shfl_sync.bfly.b32(ox, up, txl.uint32(1), txl.uint32(31), txl.uint32(0xFFFFFFFF))
            txl.assign(up, up + ox)
            txl.ptx.shfl_sync.bfly.b32(ox, up, txl.uint32(2), txl.uint32(31), txl.uint32(0xFFFFFFFF))
            txl.assign(up, up + ox)
            txl.ptx.ld.shared.f32(vloc, svb.ptr_to([ts * 128 + v]))
            txl.assign(dv, bval * (vloc - up))
            for j0 in range(8):
                pk = skb.ptr_to([ts * 128 + k0 + 4 * (j0 ^ g)])
                txl.ptx.ld.shared.v4.f32(tkw[0], tkw[1], tkw[2], tkw[3], pk)
                for i in range(4):
                    ii = j0 * 4 + i
                    txl.ptx.fma.rn.f32(state[ii], dv, tkw[i], state[ii])
            txl.assign(oa, txl.float32(0.0))
            for j0 in range(8):
                pq = sqb.ptr_to([ts * 128 + k0 + 4 * (j0 ^ g)])
                txl.ptx.ld.shared.v4.f32(tqw[0], tqw[1], tqw[2], tqw[3], pq)
                for i in range(4):
                    ii = j0 * 4 + i
                    txl.ptx.fma.rn.f32(oa, state[ii], tqw[i], oa)
            txl.ptx.shfl_sync.bfly.b32(ox, oa, txl.uint32(1), txl.uint32(31), txl.uint32(0xFFFFFFFF))
            txl.assign(oa, oa + ox)
            txl.ptx.shfl_sync.bfly.b32(ox, oa, txl.uint32(2), txl.uint32(31), txl.uint32(0xFFFFFFFF))
            txl.assign(oa, oa + ox)
            with txl.if_(g == 0), txl.then_():
                ov = txl.local_scalar("float32")
                txl.assign(ov, oa * SCALE)
                ou16 = txl.local_scalar("uint16")
                txl.assign(ou16, txl.reinterpret(txl.cast(ov, "bfloat16"), ty="uint16"))
                pop = txl.ptr_byte_offset(out16, ((start + tt) * 16 + h) * 256 + v * 2, ty=U16P)
                txl.ptx.st.global_.b16(pop, ou16)
            with txl.if_(tt + 1 < L), txl.then_():
                _fill_tok(qs, ks, vs, skb, sqb, svb, start + tt + 1, h, ts1, thr)
                _gate_tok(asrc, bsrc, A_LOG, DT_BIAS, start + tt + 1, h, ts1, thr, sg, sb_, alpha)
            txl.cuda.cta_sync()

    foff = O_BYTES + ((n * HS + h) * DM * DM + v * DM + k0) * 4
    for j0 in range(8):
        pf = txl.ptr_byte_offset(OUT.data, foff + j0 * 16, ty=FLT32)
        txl.ptx.st.global_.v4.f32(pf, state[j0 * 4], state[j0 * 4 + 1],
                                  state[j0 * 4 + 2], state[j0 * 4 + 3])
