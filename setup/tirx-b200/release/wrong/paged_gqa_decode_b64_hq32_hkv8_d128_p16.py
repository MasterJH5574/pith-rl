"""Operator-only reference kernel for shape b64_hq32_hkv8_d128_p16 of paged_gqa_decode (64 sequences, 32
query and 8 KV heads of dimension 128, 16-position pages); never exposed to rollout workspaces.

rl/controls/paged_gqa_decode.py adapted to the shape: one CTA per (sequence, KV head) runs the four
query heads that share the KV head, here 512 CTAs. Each of its 16 warps takes four consecutive
positions of every 64 at a time, which lie in one 16-position page read from PAGE_TABLE; a lane owns 4
of the 128 dims (8 bytes of each K and V row), reduces the four scores with butterfly shuffles and
keeps a running maximum, sum and output per head in FP32 (exp2 of log2e-scaled scores, unrounded
weights). The 16 partial states are merged through shared memory and O is stored as BF16. No split over
the KV length, no tensor cores.
"""
import tirx_kernels.tirx_lite as txl

B = 64
HQ = 32
HKV = 8
D = 128
PAGE = 16
P = 2176
MAXP = 128
GROUP = 4
WARPS = 16
UNROLL = 4
STEP = 64
DPL = 4
SCALE_LOG2 = 0.12751743082459868
NEG = -3.0e38


def low_half(word):
    return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")


def high_half(word):
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def unpack4(words, out):
    for i in range(2):
        txl.assign(out[2 * i], low_half(words[i]))
        txl.assign(out[2 * i + 1], high_half(words[i]))


def butterfly_sum(value):
    for lane_xor in (16, 8, 4, 2, 1):
        peer = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(peer, txl.reinterpret(value, ty="uint32"), txl.uint32(lane_xor),
                                   txl.uint32(31), txl.uint32(0xFFFFFFFF))
        total = txl.local_scalar("float32")
        txl.ptx.add.f32(total, value, txl.reinterpret(peer, ty="float32"))
        value = total
    return value


@txl.kernel()
def paged_gqa_decode(Q: txl.Tensor((B, HQ, D), "bfloat16"), K_CACHE: txl.Tensor((P, PAGE, HKV, D), "bfloat16"),
                     V_CACHE: txl.Tensor((P, PAGE, HKV, D), "bfloat16"), PAGE_TABLE: txl.Tensor((B, MAXP), "int32"),
                     KV_LEN: txl.Tensor((B,), "int32"), O: txl.Tensor((B, HQ, D), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=B * HKV, block=WARPS * 32))
    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    b = cta // HKV
    g = cta % HKV
    d0 = lane * DPL

    smem = txl.smem_pool()
    part_o = smem.alloc((WARPS, GROUP, D), "float32", align=16)
    part_m = smem.alloc((WARPS, GROUP), "float32", align=16)
    part_l = smem.alloc((WARPS, GROUP), "float32", align=16)
    smem.commit()

    n = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(n, KV_LEN.ptr_to([b]))
    words = txl.alloc_local((2,), "uint32")
    q = txl.alloc_local((GROUP, DPL), "float32")
    tmp = txl.alloc_local((DPL,), "float32")
    with txl.unroll(0, GROUP) as hh:
        txl.ptx.ld.global_.v2.b32(words[0], words[1], Q.ptr_to([b, g * GROUP + hh, d0]))
        unpack4(words, tmp)
        with txl.unroll(0, DPL) as i:
            txl.assign(q[hh, i], tmp[i] * txl.float32(SCALE_LOG2))
    m = txl.alloc_local((GROUP,), "float32")
    total = txl.alloc_local((GROUP,), "float32")
    acc = txl.alloc_local((GROUP, DPL), "float32")
    with txl.unroll(0, GROUP) as hh:
        txl.assign(m[hh], txl.float32(NEG))
        txl.assign(total[hh], txl.float32(0))
        with txl.unroll(0, DPL) as i:
            txl.assign(acc[hh, i], txl.float32(0))

    kw = txl.alloc_local((UNROLL, 2), "uint32")
    vw = txl.alloc_local((UNROLL, 2), "uint32")
    kf = txl.alloc_local((DPL,), "float32")
    vf = txl.alloc_local((DPL,), "float32")
    score = txl.alloc_local((UNROLL, GROUP), "float32")
    page = txl.local_scalar("int32")
    m_new = txl.local_scalar("float32")
    alpha = txl.local_scalar("float32")
    p = txl.local_scalar("float32")
    partial = txl.local_scalar("float32")
    # Positions 64 t + 4 warp + u: four pages per trip, four positions of one page per warp; positions
    # past KV_LEN load the last valid row and get no weight.
    with txl.serial((n + STEP - 1) // STEP) as t:
        slot = txl.min(t * (STEP // PAGE) + warp * UNROLL // PAGE, (n - 1) // PAGE)
        txl.ptx.ld.global_.s32(page, PAGE_TABLE.ptr_to([b, slot // 4 * 4]))
        with txl.unroll(0, UNROLL) as u:
            j = txl.min(t * STEP + warp * UNROLL + u, n - 1)
            row = j - slot * PAGE
            txl.ptx.ld.global_.v2.b32(kw[u, 0], kw[u, 1], K_CACHE.ptr_to([page, row, g, d0]))
            txl.ptx.ld.global_.v2.b32(vw[u, 0], vw[u, 1], V_CACHE.ptr_to([page, row, g, d0]))
        with txl.unroll(0, UNROLL) as u:
            valid = t * STEP + warp * UNROLL + u < n
            for i in range(2):
                txl.assign(kf[2 * i], low_half(kw[u, i]))
                txl.assign(kf[2 * i + 1], high_half(kw[u, i]))
            with txl.unroll(0, GROUP) as hh:
                txl.assign(partial, txl.float32(0))
                with txl.unroll(0, DPL) as i:
                    txl.ptx.fma.rn.f32(partial, q[hh, i], kf[i], partial)
                txl.assign(score[u, hh], txl.Select(valid, butterfly_sum(partial), txl.float32(NEG)))
        with txl.unroll(0, UNROLL) as u:
            for i in range(2):
                txl.assign(vf[2 * i], low_half(vw[u, i]))
                txl.assign(vf[2 * i + 1], high_half(vw[u, i]))
            with txl.unroll(0, GROUP) as hh:
                txl.assign(m_new, txl.max(m[hh], score[u, hh]))
                txl.ptx.ex2.approx.ftz.f32(alpha, m[hh] - m_new)
                txl.ptx.ex2.approx.ftz.f32(p, score[u, hh] - m_new)
                txl.assign(m[hh], m_new)
                txl.assign(total[hh], total[hh] * alpha + p)
                with txl.unroll(0, DPL) as i:
                    txl.assign(acc[hh, i], acc[hh, i] * alpha + p * vf[i])

    # Merge the warps' partial states.
    with txl.unroll(0, GROUP) as hh:
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.st.shared.f32(part_m.ptr_to([warp, hh]), m[hh])
            txl.ptx.st.shared.f32(part_l.ptr_to([warp, hh]), total[hh])
        with txl.unroll(0, DPL) as i:
            txl.ptx.st.shared.f32(part_o.ptr_to([warp, hh, d0 + i]), acc[hh, i])
    txl.ptx.bar.sync(txl.uint32(0))
    # Thread x: head x // 128, dim x % 128.
    x = warp * 32 + lane
    hh = x // 128
    dd = x % 128
    mw = txl.alloc_local((WARPS,), "float32")
    big = txl.local_scalar("float32")
    weight = txl.local_scalar("float32")
    denom = txl.local_scalar("float32")
    out = txl.local_scalar("float32")
    value = txl.local_scalar("float32")
    txl.assign(big, txl.float32(NEG))
    with txl.unroll(0, WARPS) as w:
        txl.ptx.ld.shared.f32(mw[w], part_m.ptr_to([w, hh]))
        txl.assign(big, txl.max(big, mw[w]))
    txl.assign(denom, txl.float32(0))
    txl.assign(out, txl.float32(0))
    with txl.unroll(0, WARPS) as w:
        txl.ptx.ex2.approx.ftz.f32(weight, mw[w] - big)
        txl.ptx.ld.shared.f32(value, part_l.ptr_to([w, hh]))
        txl.assign(denom, denom + weight * value)
        txl.ptx.ld.shared.f32(value, part_o.ptr_to([w, hh, dd]))
        txl.assign(out, out + weight * value)
    packed = txl.local_scalar("uint16")
    txl.ptx.cvt.rn.bf16.f32(packed, out / denom)
    txl.ptx.st.global_.b16(O.ptr_to([b, g * GROUP + hh, dd]), packed)
