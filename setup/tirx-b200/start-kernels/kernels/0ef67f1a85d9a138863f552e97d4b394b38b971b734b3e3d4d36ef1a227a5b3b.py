from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl

FULL = 0xFFFFFFFF
SCALE = 0.127517430824598687517


def _shfl_bfly(value, delta, ty="float32"):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(
        out, txl.reinterpret(value, ty="uint32"), txl.uint32(delta), 31, txl.uint32(FULL)
    )
    return txl.reinterpret(out, ty=ty)


def _exp2(x):
    r = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(r, x)
    return r


def _pack2(lo, hi):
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
def gqa_window_attention(
    Q: txl.Tensor((8192, 8, 128), "bfloat16"),
    K: txl.Tensor((8192, 2, 128), "bfloat16"),
    V: txl.Tensor((8192, 2, 128), "bfloat16"),
    O: txl.Tensor((8192, 8, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1024, block=128))
    cta = txl.cta_id()
    tile = cta // 2
    kh = cta % 2
    lane = txl.lane_id()
    warp = txl.warp_id()
    tid = txl.thread_id()
    fj = 511 - tile
    p0 = fj * 16
    pend = p0 + 16

    hi = pend
    lo = p0 + 1
    ntile = (hi + 63) // 64
    nfull = lo // 64
    t0 = T.min(T.max(p0 - 255, 0) // 64, ntile)
    tb = T.min(T.max((T.max(pend - 1 - 255, 0) + 63) // 64, t0), ntile)
    tc = T.min(T.max(nfull, tb), ntile)

    pool = txl.smem_pool()
    sq = pool.alloc((64, 128), "bfloat16", align=128)
    sk = pool.alloc((128, 128), "bfloat16", align=128)
    sv = pool.alloc((128, 128), "bfloat16", align=128)

    for off in range(0, 1024, 128):
        vec = tid + off
        r = vec // 16
        ch = vec % 16
        pos = p0 + r // 4
        src = Q.ptr_to([pos, kh * 4 + r % 4, ch * 8])
        dst = sq.ptr_to([r, (ch ^ (r % 8)) * 8])
        txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, 16)
    txl.ptx.cp.async_.commit_group()

    def load_kv(buf, src_t, it, slot):
        base = it * 64
        for off in range(0, 1024, 128):
            vec = tid + off
            r = vec // 16
            ch = vec % 16
            key = base + r
            src = src_t.ptr_to([key, kh, ch * 8])
            dst = buf.ptr_to([slot * 64 + r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, 16)
        txl.ptx.cp.async_.commit_group()

    with txl.if_(ntile > t0), txl.then_():
        load_kv(sk, K, t0, 0)
        load_kv(sv, V, t0, 0)

    rowbase = warp * 16
    g = lane // 4
    t4 = lane % 4
    lim0 = p0 + (rowbase + g) // 4 + 1
    lim1 = p0 + (rowbase + g + 8) // 4 + 1
    low0 = p0 + (rowbase + g) // 4 - 255
    low1 = p0 + (rowbase + g + 8) // 4 - 255

    m0 = txl.local_scalar("float32", float("-inf"))
    m1 = txl.local_scalar("float32", float("-inf"))
    l0 = txl.local_scalar("float32", 0.0)
    l1 = txl.local_scalar("float32", 0.0)
    o = [
        [txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(16)
    ]

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)

    def q_frag(kc):
        r = rowbase + lane % 16
        ch = kc * 2 + lane // 16
        return _ldsm(sq.ptr_to([r, (ch ^ (r % 8)) * 8]))

    qf = [q_frag(kc) for kc in range(8)]

    def body(it, masked):
        slot = (it - t0) % 2
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 1 < ntile), txl.then_():
            load_kv(sk, K, it + 1, 1 - slot)
            load_kv(sv, V, it + 1, 1 - slot)
        with txl.if_(it + 1 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()
            txl.ptx.cp.async_.commit_group()
        s = [
            [txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(8)
        ]
        for kc in range(8):
            af = qf[kc]
            for np_ in range(4):
                key = slot * 64 + np_ * 16 + (lane // 16) * 8 + lane % 8
                ch = kc * 2 + (lane // 8) % 2
                bw = _ldsm(sk.ptr_to([key, (ch ^ (key % 8)) * 8]))
                _mma(s[2 * np_], af, bw[0], bw[1])
                _mma(s[2 * np_ + 1], af, bw[2], bw[3])
        if masked:
            for nt in range(8):
                for e in range(2):
                    c0 = it * 64 + nt * 8 + t4 * 2 + e
                    x0 = s[nt][e]
                    x1 = s[nt][2 + e]
                    txl.assign(
                        x0,
                        T.if_then_else((c0 < lim0) & (c0 >= low0), x0, float("-inf")),
                    )
                    txl.assign(
                        x1,
                        T.if_then_else((c0 < lim1) & (c0 >= low1), x1, float("-inf")),
                    )
        mx0 = txl.local_scalar("float32", s[0][0])
        mx1 = txl.local_scalar("float32", s[0][2])
        for nt in range(8):
            for e in range(2):
                if nt or e:
                    txl.assign(mx0, T.max(mx0, s[nt][e]))
                    txl.assign(mx1, T.max(mx1, s[nt][2 + e]))
        for delta in (1, 2):
            txl.assign(mx0, T.max(mx0, _shfl_bfly(mx0, delta)))
            txl.assign(mx1, T.max(mx1, _shfl_bfly(mx1, delta)))
        mnew0 = txl.local_scalar("float32", T.max(m0, mx0 * SCALE))
        mnew1 = txl.local_scalar("float32", T.max(m1, mx1 * SCALE))
        muse0 = txl.local_scalar(
            "float32", T.if_then_else(mnew0 == float("-inf"), 0.0, mnew0)
        )
        muse1 = txl.local_scalar(
            "float32", T.if_then_else(mnew1 == float("-inf"), 0.0, mnew1)
        )
        a0 = _exp2(m0 - muse0)
        a1 = _exp2(m1 - muse1)
        txl.assign(m0, mnew0)
        txl.assign(m1, mnew1)
        rs0 = txl.local_scalar("float32", 0.0)
        rs1 = txl.local_scalar("float32", 0.0)
        for nt in range(8):
            for e in range(2):
                x0 = s[nt][e]
                x1 = s[nt][2 + e]
                txl.assign(x0, _exp2(x0 * SCALE - muse0))
                txl.assign(x1, _exp2(x1 * SCALE - muse1))
                txl.assign(rs0, rs0 + x0)
                txl.assign(rs1, rs1 + x1)
        txl.assign(l0, l0 * a0 + rs0)
        txl.assign(l1, l1 * a1 + rs1)
        for dt in range(16):
            txl.assign(o[dt][0], o[dt][0] * a0)
            txl.assign(o[dt][1], o[dt][1] * a0)
            txl.assign(o[dt][2], o[dt][2] * a1)
            txl.assign(o[dt][3], o[dt][3] * a1)
        pf = [
            [
                _pack2(s[2 * kc][0], s[2 * kc][1]),
                _pack2(s[2 * kc][2], s[2 * kc][3]),
                _pack2(s[2 * kc + 1][0], s[2 * kc + 1][1]),
                _pack2(s[2 * kc + 1][2], s[2 * kc + 1][3]),
            ]
            for kc in range(4)
        ]
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        for kc in range(4):
            for dp in range(8):
                key = slot * 64 + kc * 16 + ((lane // 8) % 2) * 8 + lane % 8
                ch = dp * 2 + lane // 16
                bw = _ldsm(sv.ptr_to([key, (ch ^ (key % 8)) * 8]), trans=True)
                _mma(o[2 * dp], pf[kc], bw[0], bw[1])
                _mma(o[2 * dp + 1], pf[kc], bw[2], bw[3])

    with txl.serial(tb - t0) as it0:
        body(it0 + t0, True)
    with txl.serial(tc - tb) as it:
        body(it + tb, False)
    with txl.serial(ntile - tc) as it2:
        body(it2 + tc, True)

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)
    den0 = l0
    den1 = l1
    for delta in (1, 2):
        txl.assign(den0, den0 + _shfl_bfly(den0, delta))
        txl.assign(den1, den1 + _shfl_bfly(den1, delta))
    inv0 = txl.local_scalar("float32", T.if_then_else(den0 > 0.0, 1.0 / den0, 0.0))
    inv1 = txl.local_scalar("float32", T.if_then_else(den1 > 0.0, 1.0 / den1, 0.0))
    r0 = rowbase + g
    r1 = rowbase + g + 8
    for dt in range(16):
        w0 = _pack2(o[dt][0] * inv0, o[dt][1] * inv0)
        w1 = _pack2(o[dt][2] * inv1, o[dt][3] * inv1)
        txl.ptx.st.shared.b32(sq.ptr_to([r0, (dt ^ (r0 % 8)) * 8 + t4 * 2]), w0)
        txl.ptx.st.shared.b32(sq.ptr_to([r1, (dt ^ (r1 % 8)) * 8 + t4 * 2]), w1)
    txl.ptx.bar.sync(0)
    for off in range(0, 1024, 128):
        vec = tid + off
        r = vec // 16
        ch = vec % 16
        pos = p0 + r // 4
        w = [txl.local_scalar("uint32") for _ in range(4)]
        txl.ptx.ld.shared.v4.b32(*w, sq.ptr_to([r, (ch ^ (r % 8)) * 8]))
        txl.ptx.st.global_.v4.b32(
            O.ptr_to([pos, kh * 4 + r % 4, ch * 8]), *w
        )
