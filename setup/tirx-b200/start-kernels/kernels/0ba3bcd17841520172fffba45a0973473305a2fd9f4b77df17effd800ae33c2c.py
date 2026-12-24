from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl

LOG2E = 1.4426950408889634
SCALE = 0.09016844005556021
FULL = 0xFFFFFFFF
NBL = 64
HK = 8
GRID = 512
NT = 128
ROW_T = 32


def _negf():
    return float("-inf")


def _shfl_bfly(value, delta):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(
        out, txl.reinterpret(value, ty="uint32"), txl.uint32(delta), txl.uint32(31), txl.uint32(FULL)
    )
    return txl.reinterpret(out, ty="float32")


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
def gqa_prefill_d256(
    Q: txl.Tensor((1024, 32, 256), "bfloat16"),
    K: txl.Tensor((1024, 8, 256), "bfloat16"),
    V: txl.Tensor((1024, 8, 256), "bfloat16"),
    O: txl.Tensor((1024, 32, 256), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=GRID, block=NT))
    cta = txl.cta_id()
    b = NBL - 1 - cta // HK
    kh = cta % HK
    lane, warp, tid = txl.lane_id(), txl.warp_id(), txl.thread_id()

    pool = txl.smem_pool()
    sq = pool.alloc((64, 256), "bfloat16", align=128)
    sk = pool.alloc((64, 256), "bfloat16", align=128)
    sv = pool.alloc((64, 256), "bfloat16", align=128)

    for off in range(0, 64 * ROW_T, NT):
        vec = tid + off
        r = vec // ROW_T
        ch = vec % ROW_T
        src = Q.ptr_to([b * 16 + r // 4, kh * 4 + r % 4, ch * 8])
        dst = sq.ptr_to([r, (ch ^ (r % 8)) * 8])
        txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
    txl.ptx.cp.async_.commit_group()

    def load_kv(buf, src_t, it, slot):
        base = it * 32
        for off in range(0, 32 * ROW_T, NT):
            vec = tid + off
            r = vec // ROW_T
            ch = vec % ROW_T
            key = base + r
            src = src_t.ptr_to([key, kh, ch * 8])
            dst = buf.ptr_to([slot * 32 + r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
        txl.ptx.cp.async_.commit_group()

    load_kv(sk, K, 0, 0)
    load_kv(sv, V, 0, 0)

    rowbase = warp * 16
    gl, t4 = lane // 4, lane % 4

    lim0 = txl.local_scalar("int32", b * 16 + (rowbase + gl) // 4 + 1)
    lim1 = txl.local_scalar("int32", b * 16 + (rowbase + gl + 8) // 4 + 1)
    m0 = txl.local_scalar("float32", _negf())
    m1 = txl.local_scalar("float32", _negf())
    l0 = txl.local_scalar("float32", 0.0)
    l1 = txl.local_scalar("float32", 0.0)
    o_acc = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(32)]

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)

    def q_frag(kc):
        r = rowbase + lane % 16
        ch = kc * 2 + lane // 16
        return _ldsm(sq.ptr_to([r, (ch ^ (r % 8)) * 8]))

    qf = [q_frag(kc) for kc in range(16)]

    def body(it, masked):
        slot = it % 2
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 1 < 32), txl.then_():
            load_kv(sk, K, it + 1, 1 - slot)
        with txl.if_(it + 1 >= 32), txl.then_():
            txl.ptx.cp.async_.commit_group()
        s = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(4)]
        for kc in range(16):
            af = qf[kc]
            for np_ in range(2):
                key = slot * 32 + np_ * 16 + (lane // 16) * 8 + lane % 8
                ch = kc * 2 + (lane // 8) % 2
                bw = _ldsm(sk.ptr_to([key, (ch ^ (key % 8)) * 8]))
                _mma(s[2 * np_], af, bw[0], bw[1])
                _mma(s[2 * np_ + 1], af, bw[2], bw[3])
        for hr in range(2):
            mm = m0 if hr == 0 else m1
            ll = l0 if hr == 0 else l1
            if masked:
                lim = lim0 if hr == 0 else lim1
                for nt in range(4):
                    for e in range(2):
                        col = it * 32 + nt * 8 + t4 * 2 + e
                        seen = col < lim
                        x = s[nt][hr * 2 + e]
                        txl.assign(x, T.if_then_else(seen, x, _negf()))
            p0 = T.max(s[0][hr * 2], s[0][hr * 2 + 1])
            p1 = T.max(s[1][hr * 2], s[1][hr * 2 + 1])
            p2 = T.max(s[2][hr * 2], s[2][hr * 2 + 1])
            p3 = T.max(s[3][hr * 2], s[3][hr * 2 + 1])
            q0 = T.max(p0, p1)
            q1 = T.max(p2, p3)
            mx = txl.local_scalar("float32", T.max(q0, q1))
            for delta in (1, 2):
                txl.assign(mx, T.max(mx, _shfl_bfly(mx, delta)))
            mnew = txl.local_scalar("float32", T.max(mm, mx * SCALE))
            muse = txl.local_scalar("float32", T.if_then_else(mnew == _negf(), 0.0, mnew))
            alpha = _exp2(mm - muse)
            txl.assign(mm, mnew)
            e0 = s[0][hr * 2]
            e1 = s[0][hr * 2 + 1]
            e2 = s[1][hr * 2]
            e3 = s[1][hr * 2 + 1]
            e4 = s[2][hr * 2]
            e5 = s[2][hr * 2 + 1]
            e6 = s[3][hr * 2]
            e7 = s[3][hr * 2 + 1]
            txl.assign(e0, _exp2(e0 * SCALE - muse))
            txl.assign(e1, _exp2(e1 * SCALE - muse))
            txl.assign(e2, _exp2(e2 * SCALE - muse))
            txl.assign(e3, _exp2(e3 * SCALE - muse))
            txl.assign(e4, _exp2(e4 * SCALE - muse))
            txl.assign(e5, _exp2(e5 * SCALE - muse))
            txl.assign(e6, _exp2(e6 * SCALE - muse))
            txl.assign(e7, _exp2(e7 * SCALE - muse))
            z0 = e0 + e1
            z1 = e2 + e3
            z2 = e4 + e5
            z3 = e6 + e7
            rs = txl.local_scalar("float32", (z0 + z1) + (z2 + z3))
            txl.assign(ll, ll * alpha + rs)
            if hr == 0:
                a0 = alpha
            else:
                a1 = alpha
        for dt in range(32):
            for e in range(4):
                txl.assign(o_acc[dt][e], o_acc[dt][e] * (a0, a1)[e // 2])
        pf = [
            [
                _pack(s[2 * kc][0], s[2 * kc][1]),
                _pack(s[2 * kc][2], s[2 * kc][3]),
                _pack(s[2 * kc + 1][0], s[2 * kc + 1][1]),
                _pack(s[2 * kc + 1][2], s[2 * kc + 1][3]),
            ]
            for kc in range(2)
        ]
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 1 < 32), txl.then_():
            load_kv(sv, V, it + 1, 1 - slot)
        with txl.if_(it + 1 >= 32), txl.then_():
            txl.ptx.cp.async_.commit_group()
        for kc in range(2):
            for dp in range(16):
                key = slot * 32 + kc * 16 + ((lane // 8) % 2) * 8 + lane % 8
                ch = dp * 2 + lane // 16
                bw = _ldsm(sv.ptr_to([key, (ch ^ (key % 8)) * 8]), trans=True)
                _mma(o_acc[2 * dp], pf[kc], bw[0], bw[1])
                _mma(o_acc[2 * dp + 1], pf[kc], bw[2], bw[3])

    nfull = (b * 16 + 1) // 32
    with txl.serial(nfull) as it:
        body(it, False)
    with txl.serial(32 - nfull) as it2:
        body(it2 + nfull, True)

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)
    for hr in range(2):
        den = l0 if hr == 0 else l1
        for delta in (1, 2):
            txl.assign(den, den + _shfl_bfly(den, delta))
        r = rowbase + gl + hr * 8
        inv = txl.local_scalar("float32", T.if_then_else(den > 0.0, 1.0 / den, 0.0))
        for dt in range(32):
            ch = dt
            word = _pack(o_acc[dt][hr * 2] * inv, o_acc[dt][hr * 2 + 1] * inv)
            txl.ptx.st.shared.b32(sq.ptr_to([r, (ch ^ (r % 8)) * 8 + t4 * 2]), word)
    txl.ptx.bar.sync(0)
    for off in range(0, 64 * ROW_T, NT):
        vec = tid + off
        r = vec // ROW_T
        ch = vec % ROW_T
        w = [txl.local_scalar("uint32") for _ in range(4)]
        txl.ptx.ld.shared.v4.b32(*w, sq.ptr_to([r, (ch ^ (r % 8)) * 8]))
        txl.ptx.st.global_.v4.b32(O.ptr_to([b * 16 + r // 4, kh * 4 + r % 4, ch * 8]), *w)
