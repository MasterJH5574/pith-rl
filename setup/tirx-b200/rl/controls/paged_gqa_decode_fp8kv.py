"""Operator-only reference kernel for paged_gqa_decode_fp8kv; never exposed to rollout workspaces.

rl/controls/paged_gqa_decode.py for an E4M3 cache, with the pages loaded ahead: one CTA per (sequence, KV head) runs the
four query heads that share the KV head. A producer warp reads PAGE_TABLE and keeps up to four pages in flight; TMA
brings the 64 rows of a page's K and V for one KV head into shared memory. Each of 16 warps takes four of the 64
positions; a lane owns 8 of the 256 dims, converts their codes to BF16, which holds them exactly, widens these to FP32,
reduces the four scores with butterfly shuffles and keeps a running maximum, sum and output per head in FP32. The 16
partial states are merged through shared memory. K_SCALE goes into the scaled queries and V_SCALE into the normalized
output. No split over the KV length, no tensor cores.
"""
import tirx_kernels.tirx_lite as txl

B = 16
HQ = 16
HKV = 4
D = 256
PAGE = 64
P = 576
MAXP = 64
GROUP = 4
WARPS = 16
UNROLL = 4
DPL = 8
STAGES = 4
SCALE_LOG2 = 0.09016844005556021
NEG = -3.0e38
TMA_LOAD = "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"


def low_half(word):
    return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")


def high_half(word):
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def unpack8(words, out):
    for i in range(4):
        txl.assign(out[2 * i], low_half(words[i]))
        txl.assign(out[2 * i + 1], high_half(words[i]))


def decode8(codes, out):
    """out[0..7]: the values of eight E4M3 codes in two words."""
    pair = txl.local_scalar("uint32")
    for i in range(4):
        half = txl.shift_right(codes[i // 2], txl.uint32(16 * (i % 2)))
        txl.ptx.cvt.rn.bf16x2.e4m3x2(pair, txl.cast(txl.bitwise_and(half, txl.uint32(0xFFFF)), "uint16"))
        txl.assign(out[2 * i], low_half(pair))
        txl.assign(out[2 * i + 1], high_half(pair))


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
def paged_gqa_decode_fp8kv(Q: txl.Tensor((B, HQ, D), "bfloat16"), K_CACHE: txl.Tensor((P, PAGE, HKV, D), "uint8"),
                           V_CACHE: txl.Tensor((P, PAGE, HKV, D), "uint8"), K_SCALE: txl.Tensor((1,), "float32"),
                           V_SCALE: txl.Tensor((1,), "float32"), PAGE_TABLE: txl.Tensor((B, MAXP), "int32"),
                           KV_LEN: txl.Tensor((B,), "int32"), O: txl.Tensor((B, HQ, D), "bfloat16")):
    # 3-D maps (dim, KV head, row of the cache) with boxes of 256 dims x 1 head x 64 rows.
    maps = [txl.stack_alloca("tensormap", 1) for _ in range(2)]
    for cache_map, cache in zip(maps, (K_CACHE, V_CACHE)):
        txl.cu_tensor_map_encode_tiled(cache_map, "uint8", 3, cache.data, D, HKV, P * PAGE, D, D * HKV, D, 1, PAGE,
                                       1, 1, 1, 0, 0, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=B * HKV, block=(WARPS + 1) * 32))
    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    b = cta // HKV
    g = cta % HKV
    d0 = lane * DPL

    smem = txl.smem_pool()
    tiles = smem.alloc((STAGES, 2, PAGE, D // 4), "uint32", align=128)
    part_o = smem.alloc((WARPS, GROUP, D), "float32", align=16)
    part_m = smem.alloc((WARPS, GROUP), "float32", align=16)
    part_l = smem.alloc((WARPS, GROUP), "float32", align=16)
    full = smem.alloc((STAGES,), "uint64", align=8)
    empty = smem.alloc((STAGES,), "uint64", align=8)
    smem.commit()

    with txl.if_(txl.And(warp == WARPS, lane == 0)), txl.then_():
        with txl.unroll(0, STAGES) as s:
            txl.ptx.mbarrier.init.shared.b64(full.ptr_to([s]), txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(empty.ptr_to([s]), txl.uint32(WARPS * 32))
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.ptx.bar.sync(txl.uint32(0))

    n = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(n, KV_LEN.ptr_to([b]))
    pages = (n + PAGE - 1) // PAGE

    with txl.if_(warp == WARPS), txl.then_():
        page = txl.local_scalar("int32")
        with txl.serial(pages) as t:
            stage = t % STAGES
            txl.cuda.mbarrier_wait(empty.ptr_to([stage]), ((t // STAGES) & 1) ^ 1)
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.ld.global_.s32(page, PAGE_TABLE.ptr_to([b, t]))
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([stage]), txl.uint32(2 * PAGE * D))
                for i in range(2):
                    txl.ptx[TMA_LOAD](tiles.ptr_to([stage, i, 0, 0]), txl.address_of(maps[i]), txl.int32(0),
                                      txl.cast(g, "int32"), txl.cast(page * PAGE, "int32"), full.ptr_to([stage]))

    with txl.if_(warp < WARPS), txl.then_():
        k_scale = txl.local_scalar("float32")
        words = txl.alloc_local((4,), "uint32")
        q = txl.alloc_local((GROUP, DPL), "float32")
        tmp = txl.alloc_local((DPL,), "float32")
        txl.ptx.ld.global_.f32(k_scale, K_SCALE.ptr_to([0]))
        with txl.unroll(0, GROUP) as hh:
            txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], Q.ptr_to([b, g * GROUP + hh, d0]))
            unpack8(words, tmp)
            with txl.unroll(0, DPL) as i:
                txl.assign(q[hh, i], tmp[i] * (k_scale * txl.float32(SCALE_LOG2)))
        m = txl.alloc_local((GROUP,), "float32")
        total = txl.alloc_local((GROUP,), "float32")
        acc = txl.alloc_local((GROUP, DPL), "float32")
        with txl.unroll(0, GROUP) as hh:
            txl.assign(m[hh], txl.float32(NEG))
            txl.assign(total[hh], txl.float32(0))
            with txl.unroll(0, DPL) as i:
                txl.assign(acc[hh, i], txl.float32(0))

        codes = txl.alloc_local((2,), "uint32")
        kf = txl.alloc_local((DPL,), "float32")
        vf = txl.alloc_local((DPL,), "float32")
        score = txl.alloc_local((UNROLL, GROUP), "float32")
        m_new = txl.local_scalar("float32")
        alpha = txl.local_scalar("float32")
        p = txl.local_scalar("float32")
        partial = txl.local_scalar("float32")
        # Positions 64 t + 4 warp + u; those past KV_LEN get no weight.
        with txl.serial(pages) as t:
            stage = t % STAGES
            txl.cuda.mbarrier_wait(full.ptr_to([stage]), (t // STAGES) & 1)
            with txl.unroll(0, UNROLL) as u:
                valid = t * PAGE + warp * UNROLL + u < n
                txl.ptx.ld.shared.v2.b32(codes[0], codes[1], tiles.ptr_to([stage, 0, warp * UNROLL + u, lane * 2]))
                decode8(codes, kf)
                with txl.unroll(0, GROUP) as hh:
                    txl.assign(partial, txl.float32(0))
                    with txl.unroll(0, DPL) as i:
                        txl.ptx.fma.rn.f32(partial, q[hh, i], kf[i], partial)
                    txl.assign(score[u, hh], txl.Select(valid, butterfly_sum(partial), txl.float32(NEG)))
            with txl.unroll(0, UNROLL) as u:
                txl.ptx.ld.shared.v2.b32(codes[0], codes[1], tiles.ptr_to([stage, 1, warp * UNROLL + u, lane * 2]))
                decode8(codes, vf)
                with txl.unroll(0, GROUP) as hh:
                    txl.assign(m_new, txl.max(m[hh], score[u, hh]))
                    txl.ptx.ex2.approx.ftz.f32(alpha, m[hh] - m_new)
                    txl.ptx.ex2.approx.ftz.f32(p, score[u, hh] - m_new)
                    txl.assign(m[hh], m_new)
                    txl.assign(total[hh], total[hh] * alpha + p)
                    with txl.unroll(0, DPL) as i:
                        txl.assign(acc[hh, i], acc[hh, i] * alpha + p * vf[i])
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.ptx.mbarrier.arrive.shared.b64(empty.ptr_to([stage]), txl.uint32(1))

        # The warps' partial states, for the merge.
        with txl.unroll(0, GROUP) as hh:
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.st.shared.f32(part_m.ptr_to([warp, hh]), m[hh])
                txl.ptx.st.shared.f32(part_l.ptr_to([warp, hh]), total[hh])
            with txl.unroll(0, DPL) as i:
                txl.ptx.st.shared.f32(part_o.ptr_to([warp, hh, d0 + i]), acc[hh, i])
    txl.ptx.bar.sync(txl.uint32(0))

    with txl.if_(warp < WARPS), txl.then_():
        # Thread x: head x // 128, dims 2 (x % 128) .. +1.
        x = warp * 32 + lane
        hh = x // 128
        dd = (x % 128) * 2
        v_scale = txl.local_scalar("float32")
        mw = txl.alloc_local((WARPS,), "float32")
        big = txl.local_scalar("float32")
        weight = txl.local_scalar("float32")
        denom = txl.local_scalar("float32")
        out = txl.alloc_local((2,), "float32")
        value = txl.local_scalar("float32")
        txl.ptx.ld.global_.f32(v_scale, V_SCALE.ptr_to([0]))
        txl.assign(big, txl.float32(NEG))
        with txl.unroll(0, WARPS) as w:
            txl.ptx.ld.shared.f32(mw[w], part_m.ptr_to([w, hh]))
            txl.assign(big, txl.max(big, mw[w]))
        txl.assign(denom, txl.float32(0))
        txl.assign(out[0], txl.float32(0))
        txl.assign(out[1], txl.float32(0))
        with txl.unroll(0, WARPS) as w:
            txl.ptx.ex2.approx.ftz.f32(weight, mw[w] - big)
            txl.ptx.ld.shared.f32(value, part_l.ptr_to([w, hh]))
            txl.assign(denom, denom + weight * value)
            with txl.unroll(0, 2) as i:
                txl.ptx.ld.shared.f32(value, part_o.ptr_to([w, hh, dd + i]))
                txl.assign(out[i], out[i] + weight * value)
        packed = txl.local_scalar("uint32")
        txl.ptx.cvt.rn.bf16x2.f32(packed, out[1] / denom * v_scale, out[0] / denom * v_scale)
        txl.ptx.st.global_.b32(O.ptr_to([b, g * GROUP + hh, dd]), packed)
