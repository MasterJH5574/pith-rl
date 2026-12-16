# GQA causal prefill on B200 (sm_100a). FA2-style flash attention:
# mma.sync m16n8k16 (bf16 in, fp32 acc), ldmatrix, 16B cp.async, manually
# swizzled shared memory (chunk ^ row%8). Pattern modeled on
# /opt/venv/.../tirx_kernels/attention/flash_attention2.py (sm120 FA2 kernel).
# One CTA per (query head, 64 query positions); 4 warps; double-buffered K/V.
from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl


def _shfl_bfly(value, delta, ty="float32"):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(
        out, txl.reinterpret(value, ty="uint32"), txl.uint32(delta), txl.uint32(31), txl.uint32(0xFFFFFFFF)
    )
    return txl.reinterpret(out, ty=ty)


def _exp2(x):
    r = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(r, x)
    return r


def _pack_bf16(lo, hi):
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
    Q: txl.Tensor((1024, 32, 128), "bfloat16"),
    K: txl.Tensor((1024, 8, 128), "bfloat16"),
    V: txl.Tensor((1024, 8, 128), "bfloat16"),
    O: txl.Tensor((1024, 32, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(16, 32), block=128))
    tile = txl.cast(txl.cuda.block_idx("x"), "int32")
    h = txl.cast(txl.cuda.block_idx("y"), "int32")
    g = h // 4
    lane = txl.lane_id()
    warp = txl.warp_id()
    tid = txl.thread_id()
    g_id = lane // 4
    t4 = lane % 4

    SCALE = txl.float32(0.12750579043421875)
    NEG = txl.float32(-10000000000.0)
    ZERO = txl.float32(0.0)
    ONE = txl.float32(1.0)

    pool = txl.smem_pool()
    sq = pool.alloc((64, 128), "bfloat16", align=128)
    sk = pool.alloc((192, 128), "bfloat16", align=128)
    sv = pool.alloc((192, 128), "bfloat16", align=128)

    m0 = tile * 64
    nfull = tile
    ntile = tile + 1

    # ---- stage Q: 64 rows * 16 chunks of 8 bf16 (16B) each
    for off in range(0, 1024, 128):
        vec = tid + off
        r = vec // 16
        ch = vec % 16
        src = Q.ptr_to([m0 + r, h, ch * 8])
        dst = sq.ptr_to([r, (ch ^ (r % 8)) * 8])
        txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
    txl.ptx.cp.async_.commit_group()

    def load_kv(buf, src_t, it, slot):
        base = it * 64
        for off in range(0, 1024, 128):
            vec = tid + off
            r = vec // 16
            ch = vec % 16
            src = src_t.ptr_to([base + r, g, ch * 8])
            dst = buf.ptr_to([slot * 64 + r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
        txl.ptx.cp.async_.commit_group()

    load_kv(sk, K, 0, 0)
    load_kv(sk, K, 1, 1)
    load_kv(sv, V, 0, 0)
    load_kv(sv, V, 1, 1)

    m_i = [txl.local_scalar("float32", NEG) for _ in range(2)]
    l_i = [txl.local_scalar("float32", ZERO) for _ in range(2)]
    o = [[txl.local_scalar("float32", ZERO) for _ in range(4)] for _ in range(16)]
    lim = [m0 + warp * 16 + g_id + hr * 8 + 1 for hr in range(2)]

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)
    qf = [
        _ldsm(sq.ptr_to([warp * 16 + lane % 16, ((kc * 2 + lane // 16) ^ ((warp * 16 + lane % 16) % 8)) * 8]))
        for kc in range(8)
    ]

    def body(it, masked):
        slot = it % 3
        txl.ptx.cp.async_.wait_group(2)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 2 < ntile), txl.then_():
            load_kv(sk, K, it + 2, (it + 2) % 3)
        with txl.if_(it + 2 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()

        s = [[txl.local_scalar("float32", ZERO) for _ in range(4)] for _ in range(8)]
        for kc in range(8):
            af = qf[kc]
            for np_ in range(4):
                key = slot * 64 + np_ * 16 + (lane // 16) * 8 + lane % 8
                ch = kc * 2 + (lane // 8) % 2
                bw = _ldsm(sk.ptr_to([key, (ch ^ (key % 8)) * 8]))
                _mma(s[2 * np_], af, bw[0], bw[1])
                _mma(s[2 * np_ + 1], af, bw[2], bw[3])

        alpha0 = txl.local_scalar("float32", ONE)
        alpha1 = txl.local_scalar("float32", ONE)
        for hr in range(2):
            if masked:
                for nt in range(8):
                    for e in range(2):
                        col = it * 64 + nt * 8 + t4 * 2 + e
                        seen = txl.cast(T.if_then_else(col < lim[hr], 1, 0), "float32")
                        x = s[nt][hr * 2 + e]
                        u = txl.float32(1.0) - seen
                        m1 = txl.float32(1.0) * seen
                        nu = txl.local_scalar("float32")
                        txl.ptx.mul.f32(nu, u, NEG)
                        tv = txl.local_scalar("float32")
                        txl.ptx.fma.rn.f32(tv, m1, x, nu)
                        txl.assign(x, tv)
            for nt in range(8):
                for e in range(2):
                    x = s[nt][hr * 2 + e]
                    txl.ptx.mul.f32(x, x, SCALE)
            mx = txl.local_scalar("float32", s[0][hr * 2])
            for nt in range(8):
                for e in range(2):
                    if nt or e:
                        txl.ptx.max.f32(mx, mx, s[nt][hr * 2 + e])
            for delta in (1, 2):
                tv = _shfl_bfly(mx, delta)
                txl.ptx.max.f32(mx, mx, tv)
            dd = txl.local_scalar("float32")
            txl.ptx.sub.f32(dd, m_i[hr], mx)
            txl.ptx.min.f32(dd, dd, ZERO)
            alpha = _exp2(dd)
            txl.ptx.max.f32(m_i[hr], m_i[hr], mx)
            rs = txl.local_scalar("float32", ZERO)
            for nt in range(8):
                for e in range(2):
                    x = s[nt][hr * 2 + e]
                    t1 = txl.local_scalar("float32")
                    txl.ptx.sub.f32(t1, x, m_i[hr])
                    txl.ptx.ex2.approx.ftz.f32(x, t1)
                    txl.ptx.add.f32(rs, rs, x)
            txl.ptx.fma.rn.f32(l_i[hr], l_i[hr], alpha, rs)
            txl.assign(alpha0 if hr == 0 else alpha1, alpha)
        for dt in range(16):
            txl.ptx.mul.f32(o[dt][0], o[dt][0], alpha0)
            txl.ptx.mul.f32(o[dt][1], o[dt][1], alpha0)
            txl.ptx.mul.f32(o[dt][2], o[dt][2], alpha1)
            txl.ptx.mul.f32(o[dt][3], o[dt][3], alpha1)
        pf = [
            [
                _pack_bf16(s[2 * kc][0], s[2 * kc][1]),
                _pack_bf16(s[2 * kc][2], s[2 * kc][3]),
                _pack_bf16(s[2 * kc + 1][0], s[2 * kc + 1][1]),
                _pack_bf16(s[2 * kc + 1][2], s[2 * kc + 1][3]),
            ]
            for kc in range(4)
        ]

        txl.ptx.cp.async_.wait_group(2)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 2 < ntile), txl.then_():
            load_kv(sv, V, it + 2, (it + 2) % 3)
        with txl.if_(it + 2 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()
        for kc in range(4):
            for dp in range(8):
                key = slot * 64 + kc * 16 + ((lane // 8) % 2) * 8 + lane % 8
                ch = dp * 2 + lane // 16
                bw = _ldsm(sv.ptr_to([key, (ch ^ (key % 8)) * 8]), trans=True)
                _mma(o[2 * dp], pf[kc], bw[0], bw[1])
                _mma(o[2 * dp + 1], pf[kc], bw[2], bw[3])

    with txl.serial(nfull) as it:
        body(it, False)
    body(nfull, True)

    # ---- epilogue: normalize by row sum and store bf16 pairs
    for hr in range(2):
        den = txl.local_scalar("float32", l_i[hr])
        for delta in (1, 2):
            tv = _shfl_bfly(den, delta)
            txl.ptx.add.f32(den, den, tv)
        inv = txl.local_scalar("float32")
        txl.ptx.div.rn.f32(inv, ONE, den)
        r = m0 + warp * 16 + g_id + hr * 8
        for dt in range(16):
            col = dt * 8 + t4 * 2
            pr = txl.local_scalar("float32")
            txl.ptx.mul.f32(pr, o[dt][hr * 2], inv)
            pr2 = txl.local_scalar("float32")
            txl.ptx.mul.f32(pr2, o[dt][hr * 2 + 1], inv)
            word = _pack_bf16(pr, pr2)
            txl.ptx.st.global_.b32(O.ptr_to([r, h, col]), word)

