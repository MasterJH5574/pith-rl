from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl

NPOS = 8192
H_KV = 2
HDIM = 128
GROUP = 4
P = 32
BM = 128
NTHR = 256
BN = 64
CH = 16
KC = 8
NT = 8
DT = 16
NTILE_GRID = 512
SLN2E = 0.12751743082459868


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


def _shfl_bfly(value, delta):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(
        out, txl.reinterpret(value, ty="uint32"), delta, 31, txl.uint32(0xFFFFFFFF)
    )
    return txl.reinterpret(out, ty="float32")


def _exp2(x):
    r = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(r, x)
    return r


def _pack_bf16(lo, hi):
    r = txl.local_scalar("uint32")
    txl.ptx.cvt.rn.bf16x2.f32(r, hi, lo)
    return r


@txl.kernel()
def gqa_window_attention(
    Q: txl.Tensor((NPOS, 8, HDIM), "bfloat16"),
    K: txl.Tensor((NPOS, H_KV, HDIM), "bfloat16"),
    V: txl.Tensor((NPOS, H_KV, HDIM), "bfloat16"),
    O: txl.Tensor((NPOS, 8, HDIM), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=NTILE_GRID, block=NTHR))
    cta = txl.cta_id()
    tile = cta // H_KV
    kh = cta % H_KV
    p0 = tile * P
    lane = txl.lane_id()
    warp = txl.warp_id()
    tid = txl.thread_id()

    pool = txl.smem_pool()
    sq = pool.alloc((BM, HDIM), "bfloat16", align=128)
    sk = pool.alloc((2 * BN, HDIM), "bfloat16", align=128)
    sv = pool.alloc((2 * BN, HDIM), "bfloat16", align=128)

    firstkey = T.max(p0 - 255, 0)
    t0 = firstkey // BN
    t1 = (p0 + 95) // BN
    ntile = t1 - t0

    def load_q():
        for off in range(0, BM * CH, NTHR):
            vec = tid + off
            r = vec // CH
            ch = vec % CH
            pos = p0 + r // GROUP
            head = kh * GROUP + r % GROUP
            src = Q.ptr_to([pos, head, ch * 8])
            dst = sq.ptr_to([r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
        txl.ptx.cp.async_.commit_group()

    def load_kv(buf, src_t, kt, slot):
        base = kt * BN
        for off in range(0, BN * CH, NTHR):
            vec = tid + off
            r = vec // CH
            ch = vec % CH
            key = base + r
            valid = key < NPOS
            safe_key = T.if_then_else(valid, key, 0)
            src = src_t.ptr_to([safe_key, kh, ch * 8])
            dst = buf.ptr_to([slot * BN + r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(
                dst, src, 16, txl.cast(T.if_then_else(valid, 16, 0), "uint32")
            )
        txl.ptx.cp.async_.commit_group()

    g, t4 = lane // 4, lane % 4
    rowbase = warp * 16
    rA = rowbase + g
    rB = rA + 8
    posA = p0 + rA // GROUP
    posB = p0 + rB // GROUP
    headb = kh * GROUP + g % GROUP
    limA = T.min(posA + 1, NPOS)
    limB = T.min(posB + 1, NPOS)
    lowA = T.max(posA - 255, 0)
    lowB = T.max(posB - 255, 0)

    load_q()
    with txl.if_(ntile > 0), txl.then_():
        load_kv(sk, K, t0, 0)
        load_kv(sv, V, t0, 0)

    m_i = [txl.local_scalar("float32", float("-inf")) for _ in range(2)]
    l_i = [txl.local_scalar("float32", 0.0) for _ in range(2)]
    o = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(DT)]

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)

    def q_frag(kc):
        r = rowbase + lane % 16
        ch = kc * 2 + lane // 16
        return _ldsm(sq.ptr_to([r, (ch ^ (r % 8)) * 8]))

    qf = [q_frag(kc) for kc in range(KC)]

    def body(it):
        t = t0 + it
        slot = it % 2
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 1 < ntile), txl.then_():
            load_kv(sk, K, t + 1, 1 - slot)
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

        for hr in range(2):
            lim = limB if hr else limA
            low = lowB if hr else lowA
            full = (t * BN >= low) & (t * BN + BN - 1 < lim)
            with txl.if_(txl.Not(full)), txl.then_():
                for nt in range(NT):
                    for e in range(2):
                        col = t * BN + nt * 8 + t4 * 2 + e
                        seen = (col < lim) & (col >= low)
                        x = s[nt][hr * 2 + e]
                        txl.assign(x, T.if_then_else(seen, x, float("-inf")))
            ty = txl.local_scalar("float32", s[0][hr * 2])
            for nt in range(NT):
                for e in range(2):
                    if nt or e:
                        txl.assign(ty, txl.max(ty, s[nt][hr * 2 + e]))
            for delta in (1, 2):
                txl.assign(ty, txl.max(ty, _shfl_bfly(ty, delta)))
            m = m_i[hr]
            mnew = txl.max(m, ty * SLN2E)
            muse = T.if_then_else(mnew == float("-inf"), 0.0, mnew)
            alpha = _exp2(m - muse)
            txl.assign(m_i[hr], mnew)
            rs = txl.local_scalar("float32", 0.0)
            for nt in range(NT):
                for e in range(2):
                    x = s[nt][hr * 2 + e]
                    pp = _exp2(x * SLN2E - muse)
                    txl.assign(x, pp)
                    txl.assign(rs, rs + pp)
            txl.assign(l_i[hr], l_i[hr] * alpha + rs)
            for dt in range(DT):
                txl.assign(o[dt][hr * 2], o[dt][hr * 2] * alpha)
                txl.assign(o[dt][hr * 2 + 1], o[dt][hr * 2 + 1] * alpha)
        pf = [None] * (BN // 16)
        for kc in range(BN // 16):
            pf[kc] = [
                _pack_bf16(s[2 * kc][0], s[2 * kc][1]),
                _pack_bf16(s[2 * kc][2], s[2 * kc][3]),
                _pack_bf16(s[2 * kc + 1][0], s[2 * kc + 1][1]),
                _pack_bf16(s[2 * kc + 1][2], s[2 * kc + 1][3]),
            ]
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 1 < ntile), txl.then_():
            load_kv(sv, V, t + 1, 1 - slot)
        with txl.if_(it + 1 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()

        for kc in range(BN // 16):
            for dp in range(DT // 2):
                key = slot * BN + kc * 16 + ((lane // 8) % 2) * 8 + lane % 8
                ch = dp * 2 + lane // 16
                bw = _ldsm(sv.ptr_to([key, (ch ^ (key % 8)) * 8]), trans=True)
                _mma(o[2 * dp], pf[kc], bw[0], bw[1])
                _mma(o[2 * dp + 1], pf[kc], bw[2], bw[3])

    with txl.serial(ntile) as it:
        body(it)

    txl.ptx.cp.async_.wait_group(0)
    den_a = l_i[0]
    den_b = l_i[1]
    for delta in (1, 2):
        txl.assign(den_a, den_a + _shfl_bfly(den_a, delta))
        txl.assign(den_b, den_b + _shfl_bfly(den_b, delta))
    inv_a = T.if_then_else(den_a > 0.0, 1.0 / den_a, 0.0)
    inv_b = T.if_then_else(den_b > 0.0, 1.0 / den_b, 0.0)
    for dt in range(DT):
        wordA = _pack_bf16(o[dt][0] * inv_a, o[dt][1] * inv_a)
        wordB = _pack_bf16(o[dt][2] * inv_b, o[dt][3] * inv_b)
        txl.ptx.st.global_.b32(O.ptr_to([posA, headb, dt * 8 + t4 * 2]), wordA)
        txl.ptx.st.global_.b32(O.ptr_to([posB, headb, dt * 8 + t4 * 2]), wordB)
