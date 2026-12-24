import math
import tirx_kernels.tirx_lite as txl

S = 8192
LOG2E = 1.4426950408889634
SCALE = 0.08838834764831845  # 1/sqrt(128)


@txl.kernel()
def gqa_window_attention(
    Q: txl.Tensor((S, 8, 128), "bfloat16"),
    K: txl.Tensor((S, 2, 128), "bfloat16"),
    V: txl.Tensor((S, 2, 128), "bfloat16"),
    O: txl.Tensor((S, 8, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=S * 8, block=256))
    T = txl.thread_id()
    LANE = txl.lane_id()
    CTA = txl.cta_id()
    i = CTA // 8
    h = CTA % 8
    g = h // 4

    pool = txl.smem_pool()
    qsm = pool.alloc([128], "float32")
    ssm = pool.alloc([256], "float32")
    psm = pool.alloc([256], "float32")
    wmax = pool.alloc([8], "float32")
    wsum = pool.alloc([8], "float32")

    i0 = txl.Select((i - 255) < 0, 0, i - 255)
    nkeys = i - i0 + 1
    j = i0 + T
    inwin = T < nkeys

    # -inf via ex2 overflow
    big = txl.local_scalar("float32", init=None)
    txl.ptx.mov.b32(big, txl.uint32(0x4E000000))  # 2^20
    txl.ptx.ex2.approx.ftz.f32(big, big)  # 2^(2^20) -> +inf
    NEG_INF = txl.local_scalar("float32")
    txl.ptx.sub.f32(NEG_INF, txl.float32(0.0), big)
    NEG_INF_B = txl.local_scalar("float32", init=-float("inf"))

    # ---------- load Q row (f32) to smem ----------
    qh = txl.local_scalar("uint16")
    xf = txl.local_scalar("float32")
    with txl.if_(T < 128), txl.then_():
        txl.ptx.ld.global_.b16(qh, Q.ptr_to([i, h, T]))
        txl.ptx.cvt.f32.bf16(xf, qh)
        txl.ptx.st.shared.f32(qsm.ptr_to([T]), xf)
    txl.cuda.cta_sync()

    # ---------- scores: thread T owns key j = i0 + T ----------
    part = txl.local_scalar("float32")
    with txl.if_(inwin), txl.then_():
        txl.ptx.mov.b32(part, txl.uint32(0))
        with txl.serial(8) as k8:
            r = [txl.local_scalar("uint32") for _ in range(4)]
            txl.ptx.ld.global_.v4.b32(r[0], r[1], r[2], r[3], K.ptr_to([j, g, 8 * k8]))
            for d0 in range(0, 8, 2):
                ri = d0 // 2
                lv = txl.local_scalar("uint16")
                tmp = txl.local_scalar("uint32")
                txl.ptx.and_.b32(tmp, r[ri // 2], txl.uint32(0xFFFF))
                txl.assign(lv, txl.cast(tmp, "uint16"))
                txl.ptx.cvt.f32.bf16(xf, lv)
                q0 = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(q0, qsm.ptr_to([8 * k8 + d0]))
                txl.ptx.fma.rn.f32(part, xf, q0, part)
                sh = txl.local_scalar("uint32")
                txl.ptx.shr.b32(sh, r[ri // 2], txl.uint32(16))
                txl.assign(lv, txl.cast(sh, "uint16"))
                txl.ptx.cvt.f32.bf16(xf, lv)
                q1 = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(q1, qsm.ptr_to([8 * k8 + d0 + 1]))
                txl.ptx.fma.rn.f32(part, xf, q1, part)
    ssc = txl.local_scalar("float32")
    txl.ptx.mul.f32(ssc, part, txl.float32(SCALE))
    store_val = txl.local_scalar("float32")
    txl.ptx.mov.b32(store_val, NEG_INF)
    with txl.if_(inwin), txl.then_():
        txl.ptx.mov.b32(store_val, ssc)
    txl.ptx.st.shared.f32(ssm.ptr_to([T]), store_val)
    txl.cuda.cta_sync()

    # ---------- block max over ssm ----------
    WARP = T // 32
    acc = txl.local_scalar("float32", init=-float("inf"))
    for s8 in range(8):
        v = txl.local_scalar("float32", init=-float("inf"))
        txl.ptx.ld.shared.f32(v, ssm.ptr_to([32 * WARP + 8 * s8 + LANE]))
        txl.ptx.max.f32(acc, acc, v)
    for off in (16, 8, 4, 2, 1):
        o = txl.local_scalar("float32")
        txl.ptx.shfl_sync.bfly.b32(o, acc, txl.uint32(off), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.ptx.max.f32(acc, acc, o)
    with txl.if_(LANE == 0), txl.then_():
        txl.ptx.st.shared.f32(wmax.ptr_to([WARP]), acc)
    txl.cuda.cta_sync()
    m = txl.local_scalar("float32", init=-float("inf"))
    for w8 in range(8):
        v = txl.local_scalar("float32")
        txl.ptx.ld.shared.f32(v, wmax.ptr_to([w8]))
        txl.ptx.max.f32(m, m, v)

    # ---------- probabilities ----------
    p = txl.local_scalar("float32")
    with txl.if_(inwin), txl.then_():
        tv = txl.local_scalar("float32")
        txl.ptx.ld.shared.f32(tv, ssm.ptr_to([T]))
        mm = txl.local_scalar("float32")
        txl.ptx.mul.f32(mm, m, txl.float32(LOG2E))
        negmm = txl.local_scalar("float32")
        txl.ptx.sub.f32(negmm, txl.float32(0.0), mm)
        z = txl.local_scalar("float32")
        txl.ptx.fma.rn.f32(z, tv, txl.float32(LOG2E), negmm)
        txl.ptx.ex2.approx.ftz.f32(p, z)
        txl.ptx.st.shared.f32(psm.ptr_to([T]), p)
    with txl.if_(txl.Not(inwin) & (T < 256)), txl.then_():
        txl.ptx.st.shared.f32(psm.ptr_to([T]), txl.float32(0.0))
    # warp partial sum
    lacc = txl.local_scalar("float32")
    with txl.if_(inwin), txl.then_():
        txl.ptx.mov.b32(lacc, p)
    with txl.if_(txl.Not(inwin) & (T < 256)), txl.then_():
        txl.ptx.mov.b32(lacc, txl.uint32(0))
    for off in (16, 8, 4, 2, 1):
        o = txl.local_scalar("float32")
        txl.ptx.shfl_sync.bfly.b32(o, lacc, txl.uint32(off), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.ptx.add.f32(lacc, lacc, o)
    with txl.if_(LANE == 0), txl.then_():
        txl.ptx.st.shared.f32(wsum.ptr_to([WARP]), lacc)
    txl.cuda.cta_sync()
    Lv = txl.local_scalar("float32")
    txl.ptx.mov.b32(Lv, txl.uint32(0))
    for w8 in range(8):
        v = txl.local_scalar("float32")
        txl.ptx.ld.shared.f32(v, wsum.ptr_to([w8]))
        txl.ptx.add.f32(Lv, Lv, v)

    # ---------- O = sum_j p_j V[j] / L ----------
    with txl.if_(T < 128), txl.then_():
        o = [txl.local_scalar("float32", init=0.0) for _ in range(8)]
        with txl.serial(32) as jj:
            jk = jj * 8 + (T % 8)
            pj = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(pj, psm.ptr_to([jk]))
            r = [txl.local_scalar("uint32") for _ in range(4)]
            txl.ptx.ld.global_.v4.b32(r[0], r[1], r[2], r[3], V.ptr_to([i0 + jk, g, 8 * (T // 8)]))
            for ri in range(4):
                lev = txl.local_scalar("uint16")
                tmp = txl.local_scalar("uint32")
                txl.ptx.and_.b32(tmp, r[ri], txl.uint32(0xFFFF))
                txl.assign(lev, txl.cast(tmp, "uint16"))
                txl.ptx.cvt.f32.bf16(xf, lev)
                txl.ptx.mul.f32(xf, xf, pj)
                txl.ptx.add.f32(o[2 * ri], o[2 * ri], xf)
                sh = txl.local_scalar("uint32")
                txl.ptx.shr.b32(sh, r[ri], txl.uint32(16))
                txl.assign(lev, txl.cast(sh, "uint16"))
                txl.ptx.cvt.f32.bf16(xf, lev)
                txl.ptx.mul.f32(xf, xf, pj)
                txl.ptx.add.f32(o[2 * ri + 1], o[2 * ri + 1], xf)
        out = O.view("uint32")
        for ri in range(4):
            txl.ptx.div.rn.f32(o[2 * ri], o[2 * ri], Lv)
            txl.ptx.div.rn.f32(o[2 * ri + 1], o[2 * ri + 1], Lv)
            bw = txl.local_scalar("uint32")
            txl.ptx.cvt.rn.bf16x2.f32(bw, o[2 * ri], o[2 * ri + 1])
            txl.ptx.st.global_.b32(out.ptr_to([i, h, 4 * (T // 8) + ri]), bw)

    return
