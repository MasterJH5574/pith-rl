import math

from tvm_tirx.script import tirx as T

import tirx_kernels.tirx_lite as txl

LOG2E = math.log2(math.e)
SCALE = (1.0 / math.sqrt(192.0)) * LOG2E
FULL = 0xFFFFFFFF


def ld32(tensor, indices):
    value = txl.local_scalar("int32")
    txl.ptx.ld.global_.b32(value, tensor.ptr_to(indices))
    return value


def shfl_bfly(value, delta):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(
        out, txl.reinterpret(value, ty="uint32"), delta, 31, txl.uint32(FULL)
    )
    return txl.reinterpret(out, ty="float32")


def exp2(x):
    r = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(r, x)
    return r


def pack_bf16(lo, hi):
    r = txl.local_scalar("uint32")
    txl.ptx.cvt.rn.bf16x2.f32(r, hi, lo)
    return r


def mma16816(c, a, b0, b1):
    txl.ptx["mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"](
        c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1, c[0], c[1], c[2], c[3]
    )


def ldsm(ptr, trans=False):
    w = [txl.local_scalar("uint32") for _ in range(4)]
    if trans:
        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(*w, ptr)
    else:
        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(*w, ptr)
    return w


def cp16(dst, src, valid):
    txl.ptx.cp.async_.cg.shared.global_(
        dst, src, 16, txl.cast(T.if_then_else(valid, 16, 0), "uint32")
    )


@txl.kernel()
def mla_decode(
    Q_NOPE: txl.Tensor((16, 128, 512), "bfloat16"),
    Q_PE: txl.Tensor((16, 128, 64), "bfloat16"),
    CKV: txl.Tensor((576, 64, 512), "bfloat16"),
    KPE: txl.Tensor((576, 64, 64), "bfloat16"),
    PAGE_TABLE: txl.Tensor((16, 64), "int32"),
    KV_LEN: txl.Tensor((16,), "int32"),
    O: txl.Tensor((16, 128, 512), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=64, block=256))
    cta = txl.cta_id()
    b = cta % 16
    gh = cta // 16
    lane = txl.lane_id()
    warp = txl.warp_id()
    tid = txl.thread_id()
    rg = warp % 2
    dsl = warp // 2
    g = lane // 4
    t4 = lane % 4
    lenv = ld32(KV_LEN, [b])
    nfull = lenv // 32
    ntile = (lenv + 31) // 32

    pool = txl.smem_pool()
    sq = pool.alloc((32, 576), "bfloat16", align=1024)
    sk = pool.alloc((64, 576), "bfloat16", align=1024)
    sv = pool.alloc((64, 512), "bfloat16", align=1024)

    for off in range(0, 2304, 256):
        vec = tid + off
        r = vec // 72
        c = vec % 72
        head = gh * 32 + r
        dst = sq.ptr_to([r, (c ^ (r % 8)) * 8])
        with txl.if_(c < 64), txl.then_():
            cp16(dst, Q_NOPE.ptr_to([b, head, c * 8]), True)
        with txl.if_(c >= 64), txl.then_():
            cp16(dst, Q_PE.ptr_to([b, head, (c - 64) * 8]), True)
    txl.ptx.cp.async_.commit_group()

    def load_k(it, slot):
        pg0 = ld32(PAGE_TABLE, [b, it // 2])
        for off in range(0, 2304, 256):
            vec = tid + off
            r = vec // 72
            c = vec % 72
            key = it * 32 + r
            valid = key < lenv
            rn = T.if_then_else(valid, (it % 2) * 32 + r, 0)
            dst = sk.ptr_to([slot * 32 + r, (c ^ (r % 8)) * 8])
            with txl.if_(c < 64), txl.then_():
                cp16(dst, CKV.ptr_to([pg0, rn, c * 8]), valid)
            with txl.if_(c >= 64), txl.then_():
                cp16(dst, KPE.ptr_to([pg0, rn, (c - 64) * 8]), valid)
        txl.ptx.cp.async_.commit_group()

    def load_v(it, slot):
        pg0 = ld32(PAGE_TABLE, [b, it // 2])
        for off in range(0, 2048, 256):
            vec = tid + off
            r = vec // 64
            c = vec % 64
            key = it * 32 + r
            valid = key < lenv
            rn = T.if_then_else(valid, (it % 2) * 32 + r, 0)
            dst = sv.ptr_to([slot * 32 + r, (c ^ (r % 8)) * 8])
            cp16(dst, CKV.ptr_to([pg0, rn, c * 8]), valid)
        txl.ptx.cp.async_.commit_group()

    load_k(0, 0)
    load_v(0, 0)
    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)

    m_i = [txl.local_scalar("float32", -math.inf) for _ in range(2)]
    l_i = [txl.local_scalar("float32", 0.0) for _ in range(2)]
    o = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(16)]

    def qfrag(kc):
        r = rg * 16 + lane % 16
        c = kc * 2 + lane // 16
        return ldsm(sq.ptr_to([r, (c ^ (r % 8)) * 8]))

    def body(it, masked):
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        slot = it % 2
        with txl.if_(it + 1 < ntile), txl.then_():
            load_k(it + 1, 1 - slot)
        with txl.if_(it + 1 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()
        s = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(4)]
        for kc in range(36):
            af = qfrag(kc)
            for np_ in (0, 1):
                key = slot * 32 + np_ * 16 + (lane // 16) * 8 + lane % 8
                c = kc * 2 + (lane // 8) % 2
                bw = ldsm(sk.ptr_to([key, (c ^ (key % 8)) * 8]))
                mma16816(s[2 * np_], af, bw[0], bw[1])
                mma16816(s[2 * np_ + 1], af, bw[2], bw[3])
        a = []
        for hr in range(2):
            if masked:
                for nt in range(4):
                    for e in range(2):
                        col = it * 32 + nt * 8 + t4 * 2 + e
                        x = s[nt][hr * 2 + e]
                        txl.assign(x, T.if_then_else(col >= lenv, -math.inf, x))
            mxc = txl.local_scalar("float32", s[0][hr * 2])
            for nt in range(4):
                for e in range(2):
                    txl.assign(mxc, T.max(mxc, s[nt][hr * 2 + e]))
            for delta in (1, 2):
                txl.assign(mxc, T.max(mxc, shfl_bfly(mxc, delta)))
            mnew = txl.local_scalar("float32", T.max(m_i[hr], mxc * SCALE))
            muse = txl.local_scalar(
                "float32", T.if_then_else(mnew == -math.inf, 0.0, mnew)
            )
            alpha = exp2(m_i[hr] - muse)
            txl.assign(m_i[hr], mnew)
            rs = txl.local_scalar("float32", 0.0)
            for nt in range(4):
                for e in range(2):
                    x = s[nt][hr * 2 + e]
                    txl.assign(x, exp2(x * SCALE - muse))
                    txl.assign(rs, rs + x)
            txl.assign(l_i[hr], l_i[hr] * alpha + rs)
            a.append(alpha)
        for dt in range(16):
            for e2 in range(2):
                txl.assign(o[dt][e2], o[dt][e2] * a[0])
                txl.assign(o[dt][e2 + 2], o[dt][e2 + 2] * a[1])
        pf = [
            [
                pack_bf16(s[2 * kc][0], s[2 * kc][1]),
                pack_bf16(s[2 * kc][2], s[2 * kc][3]),
                pack_bf16(s[2 * kc + 1][0], s[2 * kc + 1][1]),
                pack_bf16(s[2 * kc + 1][2], s[2 * kc + 1][3]),
            ]
            for kc in (0, 1)
        ]
        txl.ptx.cp.async_.wait_group(1)
        txl.ptx.bar.sync(0)
        with txl.if_(it + 1 < ntile), txl.then_():
            load_v(it + 1, 1 - slot)
        with txl.if_(it + 1 >= ntile), txl.then_():
            txl.ptx.cp.async_.commit_group()
        for kc in (0, 1):
            for dpp in range(8):
                key = slot * 32 + kc * 16 + ((lane // 8) % 2) * 8 + lane % 8
                c = 16 * dsl + dpp * 2 + lane // 16
                bw = ldsm(sv.ptr_to([key, (c ^ (key % 8)) * 8]), trans=True)
                mma16816(o[2 * dpp], pf[kc], bw[0], bw[1])
                mma16816(o[2 * dpp + 1], pf[kc], bw[2], bw[3])

    with txl.serial(nfull) as it:
        body(it, False)
    with txl.serial(ntile - nfull) as it2:
        body(it2 + nfull, True)

    txl.ptx.cp.async_.wait_group(0)
    txl.ptx.bar.sync(0)
    for hr in range(2):
        den = l_i[hr]
        for delta in (1, 2):
            txl.assign(den, den + shfl_bfly(den, delta))
        inv = txl.local_scalar("float32", 1.0 / den)
        head = gh * 32 + rg * 16 + g + hr * 8
        for dt in range(16):
            col = 128 * dsl + dt * 8 + t4 * 2
            w = pack_bf16(o[dt][hr * 2] * inv, o[dt][hr * 2 + 1] * inv)
            txl.ptx.st.global_.b32(O.ptr_to([b, head, col]), w)
