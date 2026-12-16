# Causal grouped-query attention prefill for B200 (sm_100a).
# Pattern adapted from tirx_kernels/attention/flash_attention2.py (TIRx authors, Apache-2.0):
# swizzled shared memory, cp.async commit/wait groups, ldmatrix, mma.sync m16n8k16,
# online softmax, bf16 weights x bf16 V PV. Specialized to fixed shapes:
# S=1024, 32 Q / 8 KV heads (G=4), D=128, bf16, causal j <= i. One CTA = (kv head, 16
# positions); 4 sibling Q heads packed into m16 rows (row r = 4*(pos-posb) + h).
from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl

FULL = 0xFFFFFFFF
SCALE = 0.12751743082459868  # log2(e) / sqrt(128)
NEG = -1.0e30


def shfl_bf(v, delta):
    o = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(o, txl.reinterpret(v, ty="uint32"), delta, 31, txl.uint32(FULL))
    return txl.reinterpret(o, ty="float32")


def mma_bf(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1):
    txl.ptx["mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"](
        c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3
    )


def ldsm(p, trans=False):
    w = [txl.local_scalar("uint32") for _ in range(4)]
    if trans:
        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(w[0], w[1], w[2], w[3], p)
    else:
        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(w[0], w[1], w[2], w[3], p)
    return w


def ex2(x):
    r = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(r, x)
    return r


def packf(hi, lo):
    r = txl.local_scalar("uint32")
    txl.ptx.cvt.rn.bf16x2.f32(r, hi, lo)
    return r



W = 8
MT = 1
BN = 96


@txl.kernel()
def gqa_causal_prefill(
    Q: txl.Tensor((1024, 32, 128), "bfloat16"),
    K: txl.Tensor((1024, 8, 128), "bfloat16"),
    V: txl.Tensor((1024, 8, 128), "bfloat16"),
    O: txl.Tensor((1024, 32, 128), "bfloat16"),
):
    BM = 16 * MT * W
    CP = BM // 4
    NBLK = 1024 // CP
    NP_ = BN // 16
    NT = BN // 8
    NT_HR = 32 * W
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=NBLK * 8, block=NT_HR))
    cta = txl.cta_id()
    b = NBLK - 1 - cta // 8
    kh = cta % 8
    lane = txl.lane_id()
    warp = txl.warp_id()
    tid = txl.thread_id()
    posb = CP * b

    pool = txl.smem_pool()
    sq = pool.alloc((BM, 128), "bfloat16", align=128)
    sk = pool.alloc((2 * BN, 128), "bfloat16", align=128)
    sv = pool.alloc((2 * BN, 128), "bfloat16", align=128)

    for off in range(0, BM * 16, NT_HR):
        vec = off + tid
        r = vec // 16
        ch = vec % 16
        src = Q.ptr_to([posb + r // 4, kh * 4 + r % 4, ch * 8])
        dst = sq.ptr_to([r, (ch ^ (r % 8)) * 8])
        txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
    txl.ptx.cp.async_.commit_group()

    def loadxbf(src_t, dstb, it_i, slot):
        for off in range(0, BN * 16, NT_HR):
            vec = off + tid
            r = vec // 16
            ch = vec % 16
            key = it_i * BN + r
            key = T.if_then_else(key < 1024, key, 1023)
            src = src_t.ptr_to([key, kh, ch * 8])
            dst = dstb.ptr_to([slot * BN + r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
        txl.ptx.cp.async_.commit_group()

    nfull = (b * CP) // BN
    ntile = nfull + 1
    loadxbf(K, sk, txl.int32(0), txl.int32(0))
    loadxbf(V, sv, txl.int32(0), txl.int32(0))

    rowbase = warp * (16 * MT)
    g = lane // 4
    t4 = lane % 4
    lim = [[txl.local_scalar("int32", posb + (rowbase + mt * 16 + g + 8 * u) // 4 + 1) for u in range(2)] for mt in range(MT)]
    m_i = [[txl.local_scalar("float32", NEG) for u in range(2)] for mt in range(MT)]
    l_i = [[txl.local_scalar("float32", 0.0) for u in range(2)] for mt in range(MT)]
    acc = [[[txl.local_scalar("float32", 0.0) for e in range(4)] for dt in range(16)] for mt in range(MT)]
    als = [[txl.local_scalar("float32", 0.0) for u in range(2)] for mt in range(MT)]

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)

    qf = [
        [
            ldsm(sq.ptr_to([rowbase + mt * 16 + lane % 16, ((kc * 2 + lane // 16) ^ (lane % 8)) * 8]))
            for kc in range(8)
        ]
        for mt in range(MT)
    ]

    def body(it_i, masked):
        slot = it_i % 2
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        with txl.if_(it_i + 1 < ntile), txl.then_():
            loadxbf(K, sk, it_i + 1, 1 - slot)
        with txl.if_(it_i + 1 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()
        s = [[[txl.local_scalar("float32", 0.0) for e in range(4)] for nt in range(NT)] for mt in range(MT)]
        for kc in range(8):
            for np_ in range(NP_):
                key = slot * BN + np_ * 16 + (lane // 16) * 8 + lane % 8
                ch = kc * 2 + (lane // 8) % 2
                bw = ldsm(sk.ptr_to([key, (ch ^ (lane % 8)) * 8]))
                for mt in range(MT):
                    af = qf[mt][kc]
                    mma_bf(s[mt][2 * np_][0], s[mt][2 * np_][1], s[mt][2 * np_][2], s[mt][2 * np_][3], af[0], af[1], af[2], af[3], bw[0], bw[1])
                    mma_bf(s[mt][2 * np_ + 1][0], s[mt][2 * np_ + 1][1], s[mt][2 * np_ + 1][2], s[mt][2 * np_ + 1][3], af[0], af[1], af[2], af[3], bw[2], bw[3])
        for mt in range(MT):
            for u in range(2):
                if masked:
                    for nt in range(NT):
                        for e in range(2):
                            col = it_i * BN + nt * 8 + t4 * 2 + e
                            x = s[mt][nt][u * 2 + e]
                            txl.assign(x, T.if_then_else(col < lim[mt][u], x, T.cast(NEG, "float32")))
                mx = txl.local_scalar("float32", s[mt][0][u * 2])
                for nt in range(NT):
                    for e in range(2):
                        if nt or e:
                            txl.assign(mx, T.max(mx, s[mt][nt][u * 2 + e]))
                for delta in (1, 2):
                    txl.assign(mx, T.max(mx, shfl_bf(mx, delta)))
                mnew = txl.local_scalar("float32", T.max(m_i[mt][u], mx * SCALE))
                muse = txl.local_scalar("float32", T.if_then_else(mnew > NEG, mnew, 0.0))
                alpha = ex2(m_i[mt][u] - muse)
                txl.assign(m_i[mt][u], mnew)
                rs = txl.local_scalar("float32", 0.0)
                for nt in range(NT):
                    for e in range(2):
                        x = s[mt][nt][u * 2 + e]
                        txl.assign(x, ex2(x * SCALE - muse))
                        txl.assign(rs, rs + x)
                txl.assign(l_i[mt][u], l_i[mt][u] * alpha + rs)
                txl.assign(als[mt][u], alpha)
        for mt in range(MT):
            for dt in range(16):
                txl.assign(acc[mt][dt][0], acc[mt][dt][0] * als[mt][0])
                txl.assign(acc[mt][dt][1], acc[mt][dt][1] * als[mt][0])
                txl.assign(acc[mt][dt][2], acc[mt][dt][2] * als[mt][1])
                txl.assign(acc[mt][dt][3], acc[mt][dt][3] * als[mt][1])
        with txl.if_(it_i + 1 < ntile), txl.then_():
            loadxbf(V, sv, it_i + 1, 1 - slot)
        with txl.if_(it_i + 1 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        pf = [
            [
                packf(s[mt][2 * kc][1], s[mt][2 * kc][0]),
                packf(s[mt][2 * kc][3], s[mt][2 * kc][2]),
                packf(s[mt][2 * kc + 1][1], s[mt][2 * kc + 1][0]),
                packf(s[mt][2 * kc + 1][3], s[mt][2 * kc + 1][2]),
            ]
            for kc in range(NP_)
            for mt in range(MT)
        ]
        for kc in range(NP_):
            for dp in range(8):
                key = slot * BN + kc * 16 + ((lane // 8) % 2) * 8 + lane % 8
                ch = 2 * dp + lane // 16
                bw = ldsm(sv.ptr_to([key, (ch ^ (lane % 8)) * 8]), trans=True)
                for mt in range(MT):
                    p4 = pf[kc * MT + mt]
                    mma_bf(acc[mt][2 * dp][0], acc[mt][2 * dp][1], acc[mt][2 * dp][2], acc[mt][2 * dp][3], p4[0], p4[1], p4[2], p4[3], bw[0], bw[1])
                    mma_bf(acc[mt][2 * dp + 1][0], acc[mt][2 * dp + 1][1], acc[mt][2 * dp + 1][2], acc[mt][2 * dp + 1][3], p4[0], p4[1], p4[2], p4[3], bw[2], bw[3])

    with txl.serial(nfull) as it_i:
        body(it_i, False)
    body(nfull, True)

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)
    for mt in range(MT):
        for u in range(2):
            den = txl.local_scalar("float32", l_i[mt][u])
            for delta in (1, 2):
                txl.assign(den, den + shfl_bf(den, delta))
            inv = T.if_then_else(den > 0, 1.0 / den, 0.0)
            for dt in range(16):
                r = rowbase + mt * 16 + g + 8 * u
                word = packf(acc[mt][dt][u * 2 + 1] * inv, acc[mt][dt][u * 2] * inv)
                txl.ptx.st.shared.b32(sq.ptr_to([r, (dt ^ g) * 8 + t4 * 2]), word)
    txl.ptx.bar.sync(0)
    for off in range(0, BM * 16, NT_HR):
        vec = off + tid
        r = vec // 16
        ch = vec % 16
        w0 = txl.local_scalar("uint32")
        w1 = txl.local_scalar("uint32")
        w2 = txl.local_scalar("uint32")
        w3 = txl.local_scalar("uint32")
        txl.ptx.ld.shared.v4.b32(w0, w1, w2, w3, sq.ptr_to([r, (ch ^ (r % 8)) * 8]))
        txl.ptx.st.global_.v4.b32(O.ptr_to([posb + r // 4, kh * 4 + r % 4, ch * 8]), w0, w1, w2, w3)


__all__ = ["gqa_causal_prefill"]
