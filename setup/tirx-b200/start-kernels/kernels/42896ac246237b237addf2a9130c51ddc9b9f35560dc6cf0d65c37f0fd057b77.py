"""Causal GQA prefill B200 (sm_100a), mma.sync FA2-style.

Adapted from tirx_kernels/attention/flash_attention2.py (Apache-2.0, TIRx
authors): FlashAttention-2-style GQA prefill restructured for the fixed
single-request shape Q/O [1024,32,128], K/V [1024,8,128] (pos,head,dim),
BF16, constant scale, no indptr/lse/window, natural CTA order.
"""

import tirx_kernels.tirx_lite as txl
from tvm_tirx.script import tirx as T

_HH = 32
_HK = 8
_GG = 4
_DD = 128
_LL = 1024
_BM = 64
_PP = 16
_BN = 64
_TH = 128
_CH = 16
_KC = 8
_NTT = 8
_DTW = 16
_SCALE = 0.12748817325943154
_NEGI = -3.4028234663852886e38
_FULL = 0xFFFFFFFF


def _shfl(v, d, ty="float32"):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(
        out, txl.reinterpret(v, ty="uint32"), d, 31, txl.uint32(_FULL)
    )
    return txl.reinterpret(out, ty=ty)


def _ldsm(p, t=False):
    w = [txl.local_scalar("uint32") for _ in range(4)]
    if t:
        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(*w, p)
    else:
        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(*w, p)
    return w


def _mma(c, a, b0, b1):
    txl.ptx["mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"](
        c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1, c[0], c[1], c[2], c[3]
    )


def _pk(lo, hi):
    r = txl.local_scalar("uint32")
    txl.ptx.cvt.rn.bf16x2.f32(r, hi, lo)
    return r


def _ex2(x):
    r = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(r, x)
    return r


@txl.kernel()
def gqa_causal_prefill(
    Q: txl.Tensor((_LL, _HH, _DD), "bfloat16"),
    K: txl.Tensor((_LL, _HK, _DD), "bfloat16"),
    V: txl.Tensor((_LL, _HK, _DD), "bfloat16"),
    O: txl.Tensor((_LL, _HH, _DD), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(_LL // _PP) * _HK, block=_TH))
    cta = txl.cta_id()
    tile = cta // _HK
    kh = cta % _HK
    lane, warp, tid = txl.lane_id(), txl.warp_id(), txl.thread_id()

    pool = txl.smem_pool()
    sq = pool.alloc((_BM, _DD), "bfloat16", align=128)
    sk = pool.alloc((2 * _BN, _DD), "bfloat16", align=128)
    sv = pool.alloc((2 * _BN, _DD), "bfloat16", align=128)

    p0 = ((_LL // _PP) - 1 - tile) * _PP  # heavy (widest) blocks first
    ntile = (p0 + _PP + _BN - 1) // _BN
    nfull = (p0 + 1) // _BN

    def loadq():
        for off in range(0, _BM * _CH, _TH):
            vec = tid + off
            r = vec // _CH
            ch = vec % _CH
            src = Q.ptr_to([p0 + r // _GG, kh * _GG + r % _GG, ch * 8])
            dst = sq.ptr_to([r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
        txl.ptx.cp.async_.commit_group()

    def loadkv(b, t, it, sl):
        base = it * _BN
        for off in range(0, _BN * _CH, _TH):
            vec = tid + off
            r = vec // _CH
            ch = vec % _CH
            src = t.ptr_to([base + r, kh, ch * 8])
            dst = b.ptr_to([sl * _BN + r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
        txl.ptx.cp.async_.commit_group()

    loadq()
    loadkv(sk, K, 0, 0)
    loadkv(sv, V, 0, 0)

    rb = warp * 16
    g4, t4 = lane // 4, lane % 4

    mi = [txl.local_scalar("float32", _NEGI) for _ in range(2)]
    li = [txl.local_scalar("float32", 0.0) for _ in range(2)]
    om = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(_DTW)]
    lim = [txl.local_scalar("int32", p0 + (rb + g4 + hr * 8) // _GG + 1) for hr in range(2)]

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)

    def qfr(kc):
        r = rb + lane % 16
        ch = kc * 2 + lane // 16
        return _ldsm(sq.ptr_to([r, (ch ^ (r % 8)) * 8]))

    qf = [qfr(kc) for kc in range(_KC)]

    def body(it, masked):
        slot = it & 1
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 1 < ntile), txl.then_():
            loadkv(sk, K, it + 1, 1 - slot)
        with txl.if_(it + 1 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()
        s = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(_NTT)]
        for kc in range(_KC):
            af = qf[kc]
            for np_ in range(_NTT // 2):
                key = slot * _BN + np_ * 16 + (lane // 16) * 8 + lane % 8
                ch = kc * 2 + (lane // 8) % 2
                bw = _ldsm(sk.ptr_to([key, (ch ^ (key % 8)) * 8]))
                _mma(s[2 * np_], af, bw[0], bw[1])
                _mma(s[2 * np_ + 1], af, bw[2], bw[3])
        al = [txl.local_scalar("float32") for _ in range(2)]
        for hr in range(2):
            if masked:
                for nt in range(_NTT):
                    for e in range(2):
                        col = it * _BN + nt * 8 + t4 * 2 + e
                        x = s[nt][hr * 2 + e]
                        txl.assign(x, T.if_then_else(col < lim[hr], x, _NEGI))
            mx = txl.local_scalar("float32", s[0][hr * 2])
            for nt in range(_NTT):
                for e in range(2):
                    if nt == 0 and e == 0:
                        continue
                    txl.assign(mx, T.max(mx, s[nt][hr * 2 + e]))
            for delta in (1, 2):
                txl.assign(mx, T.max(mx, _shfl(mx, delta)))
            mv = txl.local_scalar("float32", T.max(mi[hr], mx * _SCALE))
            txl.assign(al[hr], _ex2(mi[hr] - mv))
            txl.assign(mi[hr], mv)
            rs = txl.local_scalar("float32", 0.0)
            for nt in range(_NTT):
                for e in range(2):
                    x = s[nt][hr * 2 + e]
                    txl.assign(x, _ex2(x * _SCALE - mv))
                    txl.assign(rs, rs + x)
            txl.assign(li[hr], li[hr] * al[hr] + rs)
        for dt in range(_DTW):
            for e in (0, 2):
                a = al[e // 2]
                txl.assign(om[dt][e], om[dt][e] * a)
                txl.assign(om[dt][e + 1], om[dt][e + 1] * a)
        pf = [
            [
                _pk(s[2 * kc][0], s[2 * kc][1]),
                _pk(s[2 * kc][2], s[2 * kc][3]),
                _pk(s[2 * kc + 1][0], s[2 * kc + 1][1]),
                _pk(s[2 * kc + 1][2], s[2 * kc + 1][3]),
            ]
            for kc in range(_BN // 16)
        ]
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 1 < ntile), txl.then_():
            loadkv(sv, V, it + 1, 1 - slot)
        with txl.if_(it + 1 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()
        for kc in range(_BN // 16):
            for dp in range(_DTW // 2):
                key = slot * _BN + kc * 16 + ((lane // 8) % 2) * 8 + lane % 8
                ch = dp * 2 + lane // 16
                bw = _ldsm(sv.ptr_to([key, (ch ^ (key % 8)) * 8]), True)
                _mma(om[2 * dp], pf[kc], bw[0], bw[1])
                _mma(om[2 * dp + 1], pf[kc], bw[2], bw[3])

    with txl.serial(nfull) as it:
        body(it, False)
    with txl.serial(ntile - nfull) as it2:
        body(nfull + it2, True)

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)
    for hr in range(2):
        den = li[hr]
        for delta in (1, 2):
            txl.assign(den, den + _shfl(den, delta))
        inv = txl.local_scalar(
            "float32", T.if_then_else(den > 0.0, 1.0 / den, 0.0)
        )
        r = rb + g4 + hr * 8
        for dt in range(_DTW):
            word = _pk(om[dt][hr * 2] * inv, om[dt][hr * 2 + 1] * inv)
            txl.ptx.st.shared_.b32(
                sq.ptr_to([r, (dt ^ (r % 8)) * 8 + t4 * 2]), word
            )
    txl.ptx.bar.sync(0)
    for off in range(0, _BM * _CH, _TH):
        vec = tid + off
        r = vec // _CH
        ch = vec % _CH
        w = [txl.local_scalar("uint32") for _ in range(4)]
        txl.ptx.ld.shared.v4.b32(*w, sq.ptr_to([r, (ch ^ (r % 8)) * 8]))
        txl.ptx.st.global_.v4.b32(
            O.ptr_to([p0 + r // _GG, kh * _GG + r % _GG, ch * 8]), *w
        )
