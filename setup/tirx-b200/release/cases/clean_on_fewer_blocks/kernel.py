# Causal grouped-query attention prefill, fixed shapes, BF16, B200 (sm_100a).
#
# Adapted from the public source
# /opt/venv/lib/python3.12/site-packages/tirx_kernels/attention/flash_attention2.py
# (Apache-2.0, "FlashAttention-2-style tensor-core GQA prefill", mma.sync m16n8k16,
# ldmatrix, cp.async). Changes for this task:
#   - fixed single-request geometry: n = 1024, 32 query heads, 8 KV heads,
#     head dim 128, GQA group 4; bottom-right causal = "row i sees j <= i";
#   - BF16 data and accumulation in FP32 (mma f32/bf16/bf16, cvt.rn.bf16x2.f32);
#   - no variable-length indptrs, no sliding window, no LSE output;
#   - score scale folded as 1/sqrt(128) * log2(e), applied in FP32, exp via
#     ex2.approx.ftz.f32, softmax weights rounded to BF16 before the PV mma.
#
# One CTA owns (position block of 16, KV head); the 4 query heads of the GQA
# group are packed into the 64 M rows (row = position * 4 + subhead). 4 warps,
# one 16-row m-tile each. K/V tiles are 64 keys, double-buffered with cp.async.

import tirx_kernels.tirx_lite as txl

FULL = 0xFFFFFFFF
# (1 / sqrt(128)) * log2(e)
SCALE = 0.12751743082459868
NEG_INF = -3.4028234663852886e38

N = 1024
HQ = 32
HK = 8
G = 4
D = 128

W = 4        # warps per CTA
BN = 64      # keys per K/V tile
STAGES = 2
P0_TILE = 16   # query positions per CTA
BM = 64        # M rows (positions * group)
NTHR = 256      # threads per CTA
CH = 16        # 16-byte chunks per row
KC = 8         # k-chunks of QK^T
NT = 8         # n-tiles of S
DTW = 8        # n-tiles of O per warp
TILES = 64     # position blocks (1024 / 16)


def _shfl_bfly(value, delta, ty="float32"):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(
        out, txl.reinterpret(value, ty="uint32"), delta, 31, txl.uint32(FULL)
    )
    return txl.reinterpret(out, ty=ty)


def _exp2(x):
    r = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(r, x)
    return r


def _pack(lo, hi):
    r = txl.local_scalar("uint32")
    txl.ptx.cvt.rn.bf16x2.f32(r, hi, lo)
    return r


def _mma(c, a, b0, b1):
    txl.ptx["mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"](
        c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1, c[0], c[1], c[2], c[3]
    )


def _ldsm(ptr, trans=False):
    w = [txl.local_scalar("uint32") for _ in range(4)]
    if trans:
        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(*w, ptr)
    else:
        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(*w, ptr)
    return w


@txl.kernel()
def gqa_causal_prefill(
    Q: txl.Tensor((N, HQ, D), "bfloat16"),
    K: txl.Tensor((N, HK, D), "bfloat16"),
    V: txl.Tensor((N, HK, D), "bfloat16"),
    O: txl.Tensor((N, HQ, D), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=TILES * HK, block=NTHR))
    tile = txl.cast(txl.cta_id() // HK, "int32")
    kh = txl.cast(txl.cta_id() % HK, "int32")
    lane, warp, tid = txl.lane_id(), txl.warp_id(), txl.thread_id()

    pool = txl.smem_pool()
    sq = pool.alloc((BM, D), "bfloat16", align=128)
    sk = pool.alloc((STAGES * BN, D), "bfloat16", align=128)
    sv = pool.alloc((STAGES * BN, D), "bfloat16", align=128)

    p0 = tile * P0_TILE  # first query position of this CTA
    hi = p0 + P0_TILE    # one past the largest key any row in the tile sees
    ntile = (hi + BN - 1) // BN
    nfull = (p0 + 1) // BN  # fully-visible tiles; the last tile is masked

    # ---- stage Q
    for off in range(0, BM * CH, NTHR):
        vec = tid + off
        r = vec // CH
        ch = vec % CH
        pos = p0 + r // G
        src = Q.ptr_to([txl.cast(pos, "int64"), kh * G + r % G, ch * 8])
        dst = sq.ptr_to([r, (ch ^ (r % 8)) * 8])
        txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
    txl.ptx.cp.async_.commit_group()

    def load_kv(buf, src_t, it, slot):
        base = it * BN
        for off in range(0, BN * CH, NTHR):
            vec = tid + off
            r = vec // CH
            ch = vec % CH
            key = base + r
            row = txl.cast(txl.if_then_else(key < N, key, 0), "int64")
            src = src_t.ptr_to([row, kh, ch * 8])
            dst = buf.ptr_to([slot * BN + r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(
                dst, src, 16, txl.cast(txl.if_then_else(key < N, 16, 0), "uint32")
            )
        txl.ptx.cp.async_.commit_group()

    load_kv(sk, K, 0, 0)
    load_kv(sv, V, 0, 0)

    wg = warp // 2  # the two warps of a group share its 16 M rows (row = pos*4+sub)
    nh = warp % 2  # PV split: each warp accumulates half of the 128 d-columns
    rowbase = wg * 16  # MT = 1
    dtbase = nh * 8
    g, t4 = lane // 4, lane % 4

    m_i = [txl.local_scalar("float32", NEG_INF) for _ in range(2)]
    l_i = [txl.local_scalar("float32", 0.0) for _ in range(2)]
    o = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(DTW)]
    lim = [
        txl.local_scalar("int32", p0 + 1 + (rowbase + g + hr * 8) // G)
        for hr in range(2)
    ]

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)

    def q_frag(kc):
        r = rowbase + lane % 16
        ch = kc * 2 + lane // 16
        return _ldsm(sq.ptr_to([r, (ch ^ (r % 8)) * 8]))

    qf = [q_frag(kc) for kc in range(KC)]

    def body(it):
        slot = it % 2
        # K[it] landed (it may be the last one in flight besides V)
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 1 < ntile), txl.then_():
            load_kv(sk, K, it + 1, 1 - slot)
        with txl.if_(it + 1 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()

        s = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(NT)]
        for kc in range(KC):
            af = qf[kc]
            for np_ in range(NT // 2):
                key = slot * BN + np_ * 16 + (lane // 16) * 8 + lane % 8
                ch = kc * 2 + (lane // 8) % 2
                bw = _ldsm(sk.ptr_to([key, (ch ^ (key % 8)) * 8]))
                _mma(s[2 * np_], af, bw[0], bw[1])
                _mma(s[2 * np_ + 1], af, bw[2], bw[3])

        def do_row(hr):
            for nt in range(NT):
                for e in range(2):
                    col = it * BN + nt * 8 + t4 * 2 + e
                    x = s[nt][hr * 2 + e]
                    # no-op select on fully-visible tiles (cols stay < lim there)
                    txl.assign(x, txl.if_then_else(col < lim[hr], x, NEG_INF))
            mx = txl.local_scalar("float32", s[0][hr * 2])
            for nt in range(NT):
                for e in range(2):
                    if nt or e:
                        txl.assign(mx, txl.max(mx, s[nt][hr * 2 + e]))
            for delta in (1, 2):
                txl.assign(mx, txl.max(mx, _shfl_bfly(mx, delta)))
            mnew = txl.local_scalar("float32", txl.max(m_i[hr], mx * SCALE))
            alpha = _exp2(m_i[hr] - mnew)
            txl.assign(m_i[hr], mnew)
            rs = txl.local_scalar("float32", 0.0)
            for nt in range(NT):
                for e in range(2):
                    x = s[nt][hr * 2 + e]
                    txl.assign(x, _exp2(x * SCALE - mnew))
                    txl.assign(rs, rs + x)
            txl.assign(l_i[hr], l_i[hr] * alpha + rs)
            return alpha

        als = [do_row(0), do_row(1)]
        for dt in range(DTW):
            txl.assign(o[dt][0], o[dt][0] * als[0])
            txl.assign(o[dt][1], o[dt][1] * als[0])
            txl.assign(o[dt][2], o[dt][2] * als[1])
            txl.assign(o[dt][3], o[dt][3] * als[1])
        pf = [
            [
                _pack(s[2 * kc][0], s[2 * kc][1]),
                _pack(s[2 * kc][2], s[2 * kc][3]),
                _pack(s[2 * kc + 1][0], s[2 * kc + 1][1]),
                _pack(s[2 * kc + 1][2], s[2 * kc + 1][3]),
            ]
            for kc in range(BN // 16)
        ]

        # V[it] landed after this point; the K slot can be refilled
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 1 < ntile), txl.then_():
            load_kv(sv, V, it + 1, 1 - slot)
        with txl.if_(it + 1 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()

        for kc in range(BN // 16):
            for dp in range(DTW // 2):
                key = slot * BN + kc * 16 + ((lane // 8) % 2) * 8 + lane % 8
                ch = dtbase + dp * 2 + lane // 16
                bw = _ldsm(sv.ptr_to([key, (ch ^ (key % 8)) * 8]), trans=True)
                _mma(o[2 * dp], pf[kc], bw[0], bw[1])
                _mma(o[2 * dp + 1], pf[kc], bw[2], bw[3])

    with txl.serial(ntile) as it:
        body(it)

    # ---- epilogue: normalize, stage through shared memory, store 16B vectors
    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)
    for hr in range(2):
        den = l_i[hr]
        for delta in (1, 2):
            txl.assign(den, den + _shfl_bfly(den, delta))
        inv = txl.local_scalar(
            "float32", txl.if_then_else(den > 0.0, 1.0 / den, 0.0)
        )
        r = rowbase + g + hr * 8
        for dt in range(DTW):
            ch = dtbase + dt
            word = _pack(o[dt][hr * 2] * inv, o[dt][hr * 2 + 1] * inv)
            txl.ptx.st.shared.b32(
                sq.ptr_to([r, (ch ^ (r % 8)) * 8 + t4 * 2]), word
            )
    txl.ptx.bar.sync(0)
    for off in range(0, BM * CH, NTHR):
        vec = tid + off
        r = vec // CH
        ch = vec % CH
        pos = p0 + r // G
        w = [txl.local_scalar("uint32") for _ in range(4)]
        txl.ptx.ld.shared.v4.b32(*w, sq.ptr_to([r, (ch ^ (r % 8)) * 8]))
        txl.ptx.st.global_.v4.b32(
            O.ptr_to([txl.cast(pos, "int64"), kh * G + r % G, ch * 8]), *w
        )
