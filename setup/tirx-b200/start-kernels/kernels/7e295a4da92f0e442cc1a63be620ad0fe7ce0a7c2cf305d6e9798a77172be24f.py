import math
import tirx_kernels.tirx_lite as txl
from tvm_tirx.script import tirx as T

H = 8
HK = 2
D = 128
G = H // HK
WINDOW = 256
W = 6
NTHR = 32 * W
MT = 1
BM = 16 * MT * W
P = BM // G
BN = 64
CH = D // 8
KC = D // 16
NT = BN // 8
DT = D // 8
DS = 1
RG = W
DTW = DT // DS
LOG2E = math.log2(math.e)
FULL = 0xFFFFFFFF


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


def _packb(lo, hi):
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


NQ = 8192


def make_gqa_window_attention():
    @txl.kernel()
    def attn(
        q: txl.Tensor((NQ, H, D), "bfloat16"),
        k: txl.Tensor((NQ, HK, D), "bfloat16"),
        v: txl.Tensor((NQ, HK, D), "bfloat16"),
        o: txl.Tensor((NQ, H, D), "bfloat16"),
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(NQ + P - 1) // P * HK, block=NTHR), kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=3))
        lane = txl.lane_id()
        warp = txl.warp_id()
        tid = txl.thread_id()
        t4 = lane % 4
        gid = (lane // 4).astype("int32")
        cta = txl.cta_id().astype("int32")
        pblk = cta // HK
        kh = cta % HK
        p0 = pblk * P
        pend = T.min(NQ, p0 + P)
        klen = NQ
        shift = klen - NQ
        hi = T.min(klen, shift + pend)
        lo = T.max(0, shift + p0 + 1)
        ntile = (hi + BN - 1) // BN
        nfull = lo // BN
        woff = -WINDOW + 1
        t0 = T.min(T.max(woff + p0, 0) // BN, ntile)
        tb = T.min(T.max((T.max(woff + pend - 1, 0) + BN - 1) // BN, t0), ntile)
        tc = T.min(T.max(nfull, tb), ntile)

        pool = txl.smem_pool()
        sq = pool.alloc((BM, D), "bfloat16", align=128)
        sk = pool.alloc((BN, D), "bfloat16", align=128)
        sv = pool.alloc((BN, D), "bfloat16", align=128)

        for off in range(0, BM * CH, NTHR):
            vec = tid + off
            r = vec // CH
            ch = vec % CH
            pos = p0 + r // G
            valid = pos < pend
            row = T.if_then_else(valid, pos, 0)
            src = q.ptr_to([row, kh * G + r % G, ch * 8])
            dst = sq.ptr_to([r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(
                dst, src, 16, txl.cast(T.if_then_else(valid, 16, 0), "uint32")
            )
        txl.ptx.cp.async_.commit_group()

        def csz(valid):
            return txl.cast(T.if_then_else(valid, 16, 0), "uint32")

        full_kv = (BN * CH) // NTHR * NTHR

        def do_kv(buf, src_t, it, vec):
            r = vec // CH
            ch = vec % CH
            key = it * BN + r
            srcrow = T.if_then_else(key < klen, key, 0)
            src = src_t.ptr_to([srcrow, kh, ch * 8])
            dst = buf.ptr_to([r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(
                dst, src, 16, csz(key < klen)
            )

        def load_kv(buf, src_t, it):
            for off in range(0, full_kv, NTHR):
                do_kv(buf, src_t, it, tid + off)
            for off in range(full_kv, BN * CH, NTHR):
                vec = tid + off
                with txl.if_(vec < BN * CH):
                    with txl.then_():
                        do_kv(buf, src_t, it, vec)
            txl.ptx.cp.async_.commit_group()

        with txl.if_(ntile > t0):
            with txl.then_():
                load_kv(sk, k, t0)
                load_kv(sv, v, t0)
        scale = txl.float32((1.0 / math.sqrt(D)) * LOG2E)
        rowbase = warp * (16 * MT)

        m_i = [txl.local_scalar("float32", -math.inf) for _ in range(2)]
        l_i = [txl.local_scalar("float32", 0.0) for _ in range(2)]
        oacc = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(DTW)]

        lim = []
        for hr in range(2):
            r = rowbase + gid + hr * 8
            pos = p0 + r // G
            lim.append(
                txl.local_scalar("int32", T.min(klen, shift + pos + 1))
            )
        low = []
        for hr in range(2):
            r = rowbase + gid + hr * 8
            pos = p0 + r // G
            low.append(
                txl.local_scalar("int32", woff + pos)
            )

        txl.ptx.cp.async_.wait_group(0)
        txl.ptx.bar.sync(0)

        qf = []
        for kc in range(KC):
            r = rowbase + lane % 16
            ch = kc * 2 + lane // 16
            qf.append(_ldsm(sq.ptr_to([r, (ch ^ (r % 8)) * 8])))

        def body(it, masked):
            txl.ptx.cp.async_.wait_group(0)
            txl.ptx.bar.sync(0)
            with txl.if_(it > t0):
                with txl.then_():
                    load_kv(sv, v, it)
            s = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(NT)]
            alphas = []
            for kc in range(KC):
                af = qf[kc]
                for np_ in range(NT // 2):
                    key = np_ * 16 + (lane // 16) * 8 + lane % 8
                    ch = kc * 2 + (lane // 8) % 2
                    bw = _ldsm(sk.ptr_to([key, (ch ^ (key % 8)) * 8]))
                    _mma(s[2 * np_], af, bw[0], bw[1])
                    _mma(s[2 * np_ + 1], af, bw[2], bw[3])
            pf = []
            for hr in range(2):
                if masked:
                    for nt in range(NT):
                        for e in range(2):
                            col = it * BN + nt * 8 + t4 * 2 + e
                            x = s[nt][hr * 2 + e]
                            seen = (col < lim[hr]) & (col >= low[hr])
                            txl.assign(x, T.if_then_else(seen, x, -math.inf))
                mx = txl.local_scalar("float32", s[0][hr * 2])
                for nt in range(NT):
                    for e in range(2):
                        if nt or e:
                            txl.assign(mx, T.max(mx, s[nt][hr * 2 + e]))
                for delta in (1, 2):
                    txl.assign(mx, T.max(mx, _shfl_bfly(mx, delta)))
                mnew = txl.local_scalar("float32", T.max(m_i[hr], mx * scale))
                muse = txl.local_scalar(
                    "float32", T.if_then_else(mnew == -math.inf, 0.0, mnew)
                )
                alpha = _exp2(m_i[hr] - muse)
                txl.assign(m_i[hr], mnew)
                rs = txl.local_scalar("float32", 0.0)
                for nt in range(NT):
                    for e in range(2):
                        x = s[nt][hr * 2 + e]
                        txl.assign(x, _exp2(x * scale - muse))
                        txl.assign(rs, rs + x)
                txl.assign(l_i[hr], l_i[hr] * alpha + rs)
                alphas.append(alpha)
            for dt in range(DTW):
                for e in range(4):
                    txl.assign(oacc[dt][e], oacc[dt][e] * alphas[e // 2])
            for kc in range(BN // 16):
                pf.append(
                    [
                        _packb(s[2 * kc][0], s[2 * kc][1]),
                        _packb(s[2 * kc][2], s[2 * kc][3]),
                        _packb(s[2 * kc + 1][0], s[2 * kc + 1][1]),
                        _packb(s[2 * kc + 1][2], s[2 * kc + 1][3]),
                    ]
                )
            txl.ptx.cp.async_.wait_group(0)
            txl.ptx.bar.sync(0)
            with txl.if_(it + 1 < ntile):
                with txl.then_():
                    load_kv(sk, k, it + 1)
            for kc in range(BN // 16):
                for dp in range(DTW // 2):
                    key = kc * 16 + ((lane // 8) % 2) * 8 + lane % 8
                    ch = dp * 2 + lane // 16
                    bw = _ldsm(sv.ptr_to([key, (ch ^ (key % 8)) * 8]), trans=True)
                    _mma(oacc[2 * dp], pf[kc], bw[0], bw[1])
                    _mma(oacc[2 * dp + 1], pf[kc], bw[2], bw[3])

        with txl.serial(tb - t0) as it0:
            body(it0 + t0, True)
        with txl.serial(tc - tb) as it:
            body(it + tb, False)
        with txl.serial(ntile - tc) as it2:
            body(it2 + tc, True)

        txl.ptx.cp.async_.wait_group(0)
        txl.ptx.bar.sync(0)
        for hr in range(2):
            den = l_i[hr]
            for delta in (1, 2):
                txl.assign(den, den + _shfl_bfly(den, delta))
            den = txl.local_scalar("float32", den)
            inv = txl.local_scalar("float32", T.if_then_else(den > 0.0, 1.0 / den, 0.0))
            r = rowbase + gid + hr * 8
            for dt in range(DTW):
                ch = dt
                word = _packb(oacc[dt][hr * 2] * inv, oacc[dt][hr * 2 + 1] * inv)
                txl.ptx.st.shared.b32(
                    sq.ptr_to([r, (ch ^ (r % 8)) * 8 + t4 * 2]), word
                )
        txl.ptx.bar.sync(0)
        for off in range(0, BM * CH, NTHR):
            vec = tid + off
            r = vec // CH
            ch = vec % CH
            pos = p0 + r // G
            with txl.if_(pos < pend):
                with txl.then_():
                    w = [txl.local_scalar("uint32") for _ in range(4)]
                    txl.ptx.ld.shared.v4.b32(*w, sq.ptr_to([r, (ch ^ (r % 8)) * 8]))
                    txl.ptx.st.global_.v4.b32(
                        o.ptr_to([pos, kh * G + r % G, ch * 8]), *w
                    )

    return attn


gqa_window_attention = make_gqa_window_attention()
