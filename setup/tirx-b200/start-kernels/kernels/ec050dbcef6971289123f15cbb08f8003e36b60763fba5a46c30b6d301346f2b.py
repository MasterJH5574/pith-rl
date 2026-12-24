from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl

SEQLEN = 1024
HQ = 32
HKV = 8
GRP = 4
HDIM = 256
WARP = 4
BN = 32
STAGES = 2
NBLK = 64
BMTILE = 16 * WARP
PBLK = BMTILE // GRP
THREATS = 32 * WARP
CHUNK = HDIM // 8
KC = HDIM // 16
NT = BN // 8
DTW = HDIM // 8
SCALE2 = 0.09016844005556022
FULL = 0xFFFFFFFF
NEGINF = -float("Infinity")


def shfl_bfly(value, delta):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(
        out, txl.reinterpret(value, ty="uint32"), delta, 31, txl.uint32(FULL)
    )
    return txl.reinterpret(out, ty="float32")


def ex2(x):
    r = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(r, x)
    return r


def packbf(lo, hi):
    r = txl.local_scalar("uint32")
    txl.ptx.cvt.rn.bf16x2.f32(r, hi, lo)
    return r


def mma(c, a, b0, b1):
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


def build():
    q_shape = (SEQLEN, HQ, HDIM)
    kv_shape = (SEQLEN, HKV, HDIM)

    @txl.kernel()
    def gqa_prefill_d256(
        q: txl.Tensor(q_shape, "bfloat16"),
        k: txl.Tensor(kv_shape, "bfloat16"),
        v: txl.Tensor(kv_shape, "bfloat16"),
        o: txl.Tensor(q_shape, "bfloat16"),
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=NBLK * HKV, block=THREATS))
        cta = txl.cta_id()
        tile = txl.cast(cta // HKV, "int32")
        fj = (NBLK - 1) - tile
        kh = txl.cast(cta % HKV, "int32")
        lane, warp = txl.lane_id(), txl.warp_id()
        p0 = txl.local_scalar("int32", fj * PBLK)
        ntile = txl.local_scalar("int32", (p0 + PBLK + BN - 1) // BN)
        nfull = txl.local_scalar("int32", (p0 + 1) // BN)

        pool = txl.smem_pool()
        sq = pool.alloc((BMTILE, HDIM), "bfloat16", align=128)
        sk = pool.alloc((STAGES * BN, HDIM), "bfloat16", align=128)
        sv = pool.alloc((STAGES * BN, HDIM), "bfloat16", align=128)

        for off in range(0, BMTILE * CHUNK, THREATS):
            vec = txl.thread_id() + off
            r = vec // CHUNK
            ch = vec % CHUNK
            src = q.ptr_to([p0 + r // GRP, kh * GRP + r % GRP, ch * 8])
            dst = sq.ptr_to([r, (ch ^ (r % 8)) * 8])
            txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
        txl.ptx.cp.async_.commit_group()

        def load_kv(buf, src_t, it, slot):
            for off in range(0, BN * CHUNK, THREATS):
                vec = txl.thread_id() + off
                r = vec // CHUNK
                ch = vec % CHUNK
                key = it * BN + r
                src = src_t.ptr_to([txl.cast(key, "int64"), kh, ch * 8])
                dst = buf.ptr_to([slot * BN + r, (ch ^ (r % 8)) * 8])
                txl.ptx.cp.async_.cg.shared.global_(dst, src, 16, txl.uint32(16))
            txl.ptx.cp.async_.commit_group()

        load_kv(sk, k, 0, 0)
        load_kv(sv, v, 0, 0)

        rowbase = warp * 16
        g, t4 = lane // 4, lane % 4
        m_i = txl.local_scalar("float32", NEGINF)
        m_j = txl.local_scalar("float32", NEGINF)
        l_i = txl.local_scalar("float32", 0.0)
        l_j = txl.local_scalar("float32", 0.0)
        a_i = txl.local_scalar("float32", 1.0)
        a_j = txl.local_scalar("float32", 1.0)
        oacc = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(DTW)]
        lim_i = txl.local_scalar("int32", p0 + (rowbase + g) // GRP + 1)
        lim_j = txl.local_scalar("int32", p0 + (rowbase + g + 8) // GRP + 1)

        txl.ptx.cp.async_.wait_group(0)
        txl.ptx.bar.sync(0)

        def q_frag(kc):
            r = rowbase + lane % 16
            ch = kc * 2 + lane // 16
            return ldsm(sq.ptr_to([r, (ch ^ (r % 8)) * 8]))

        qf = [q_frag(kc) for kc in range(KC)]

        def body(it, masked):
            slot = it % 2
            txl.ptx.cp.async_.wait_group(1)
            txl.ptx.bar.sync(0)
            with txl.if_(it + 1 < ntile), txl.then_():
                load_kv(sk, k, it + 1, 1 - slot)
            with txl.if_(it + 1 >= ntile), txl.then_():
                txl.ptx.cp.async_.commit_group()
            s = [[txl.local_scalar("float32", 0.0) for _ in range(4)] for _ in range(NT)]
            for kc in range(KC):
                af = qf[kc]
                for np_ in range(NT // 2):
                    key = slot * BN + np_ * 16 + (lane // 16) * 8 + lane % 8
                    ch = kc * 2 + (lane // 8) % 2
                    bw = ldsm(sk.ptr_to([key, (ch ^ (key % 8)) * 8]))
                    mma(s[2 * np_], af, bw[0], bw[1])
                    mma(s[2 * np_ + 1], af, bw[2], bw[3])
            smxi = txl.local_scalar("float32", NEGINF)
            smex = txl.local_scalar("float32", NEGINF)
            for itile in range(NT):
                if masked:
                    for e in range(2):
                        col = it * BN + itile * 8 + t4 * 2 + e
                        txl.assign(s[itile][e], T.if_then_else(col < lim_i, s[itile][e], NEGINF))
                        txl.assign(s[itile][e + 2], T.if_then_else(col < lim_j, s[itile][e + 2], NEGINF))
                for e in range(4):
                    src = s[itile][e]
                    dst = smex if e >= 2 else smxi
                    txl.assign(dst, T.max(dst, src))
            for delta in (1, 2):
                txl.assign(smxi, T.max(smxi, shfl_bfly(smxi, delta)))
                txl.assign(smex, T.max(smex, shfl_bfly(smex, delta)))
            mnew_i = txl.local_scalar("float32", T.max(m_i, smxi * SCALE2))
            mnew_j = txl.local_scalar("float32", T.max(m_j, smex * SCALE2))
            muse_i = txl.local_scalar("float32", T.if_then_else(mnew_i == NEGINF, 0.0, mnew_i))
            muse_j = txl.local_scalar("float32", T.if_then_else(mnew_j == NEGINF, 0.0, mnew_j))
            txl.assign(a_i, ex2(m_i - muse_i))
            txl.assign(a_j, ex2(m_j - muse_j))
            txl.assign(m_i, mnew_i)
            txl.assign(m_j, mnew_j)
            rs_i = txl.local_scalar("float32", 0.0)
            rs_j = txl.local_scalar("float32", 0.0)
            for itile in range(NT):
                for e in range(4):
                    me = muse_j if e >= 2 else muse_i
                    txl.assign(s[itile][e], ex2(s[itile][e] * SCALE2 - me))
                    if e < 2:
                        txl.assign(rs_i, rs_i + s[itile][e])
                    else:
                        txl.assign(rs_j, rs_j + s[itile][e])
            txl.assign(l_i, l_i * a_i + rs_i)
            txl.assign(l_j, l_j * a_j + rs_j)
            for dt in range(DTW):
                txl.assign(oacc[dt][0], oacc[dt][0] * a_i)
                txl.assign(oacc[dt][1], oacc[dt][1] * a_i)
                txl.assign(oacc[dt][2], oacc[dt][2] * a_j)
                txl.assign(oacc[dt][3], oacc[dt][3] * a_j)
            pf00 = packbf(s[0][0], s[0][1])
            pf01 = packbf(s[0][2], s[0][3])
            pf02 = packbf(s[1][0], s[1][1])
            pf03 = packbf(s[1][2], s[1][3])
            pf10 = packbf(s[2][0], s[2][1])
            pf11 = packbf(s[2][2], s[2][3])
            pf12 = packbf(s[3][0], s[3][1])
            pf13 = packbf(s[3][2], s[3][3])
            txl.ptx.cp.async_.wait_group(1)
            txl.ptx.bar.sync(0)
            with txl.if_(it + 1 < ntile), txl.then_():
                load_kv(sv, v, it + 1, 1 - slot)
            with txl.if_(it + 1 >= ntile), txl.then_():
                txl.ptx.cp.async_.commit_group()
            for kc, (b0, b1, b2, b3) in (
                (0, (pf00, pf01, pf02, pf03)),
                (1, (pf10, pf11, pf12, pf13)),
            ):
                for dp in range(DTW // 2):
                    key = slot * BN + kc * 16 + ((lane // 8) % 2) * 8 + lane % 8
                    ch = dp * 2 + lane // 16
                    bw = ldsm(sv.ptr_to([key, (ch ^ (key % 8)) * 8]), trans=True)
                    mma(oacc[2 * dp], [b0, b1, b2, b3], bw[0], bw[1])
                    mma(oacc[2 * dp + 1], [b0, b1, b2, b3], bw[2], bw[3])

        with txl.serial(nfull) as it:
            body(it, False)
        with txl.serial(nfull, ntile) as it2:
            body(it2, True)

        txl.ptx.cp.async_.wait_group(0)
        txl.ptx.bar.sync(0)
        den_i = txl.local_scalar("float32", l_i)
        den_j = txl.local_scalar("float32", l_j)
        for delta in (1, 2):
            txl.assign(den_i, den_i + shfl_bfly(den_i, delta))
            txl.assign(den_j, den_j + shfl_bfly(den_j, delta))
        inv_i = txl.local_scalar("float32", T.if_then_else(den_i > 0.0, 1.0 / den_i, 0.0))
        inv_j = txl.local_scalar("float32", T.if_then_else(den_j > 0.0, 1.0 / den_j, 0.0))
        for hw in range(2):
            r = rowbase + g + hw * 8
            rv = txl.local_scalar("int32", (r + t4 * 2) % 8)
            for dt in range(DTW):
                sw = (dt ^ (r % 8)) * 8 + t4 * 2
                inv = inv_j if hw else inv_i
                word = packbf(oacc[dt][hw * 2] * inv, oacc[dt][hw * 2 + 1] * inv)
                txl.ptx.st.shared.b32(sq.ptr_to([r, sw]), word)
        txl.ptx.bar.sync(0)
        for off in range(0, BMTILE * CHUNK, THREATS):
            vec = txl.thread_id() + off
            r = vec // CHUNK
            ch = vec % CHUNK
            w = [txl.local_scalar("uint32") for _ in range(4)]
            txl.ptx.ld.shared.v4.b32(*w, sq.ptr_to([r, (ch ^ (r % 8)) * 8]))
            txl.ptx.st.global_.cs.v4.b32(
                o.ptr_to([p0 + r // GRP, kh * GRP + r % GRP, ch * 8]), *w
            )

    return gqa_prefill_d256


gqa_prefill_d256 = build()
