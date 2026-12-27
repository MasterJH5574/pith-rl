"""Operator-only reference kernel for paged_gqa_decode_fp8kv; never exposed to rollout workspaces.

FP32 attention as in rl/controls/paged_gqa_decode.py, with the positions of a sequence split over blocks. A cluster of
four CTAs computes one KV head (four query heads) of two sequences: every CTA reads KV_LEN and ranks it, and the cluster
of pair p takes the p-th longest and the p-th shortest sequence. The pages of the two, in a row, are divided evenly over
the four CTAs, so a CTA's share holds a part (or all, or none) of each. In a CTA, a producer warp reads its page numbers
and streams the pages' keys, then their values, through a ring of tiles in shared memory (TMA), and 16 warps work in
two teams on alternate pages:

- scores: a lane owns 8 of the 256 dims and holds the partial dot products of 8 positions with the 4 heads; five
  exchange-and-add steps (31 shuffles) turn these 32 values into one finished score per lane;
- weights: the largest score of the CTA's part is known before any value is read, so each weight is computed once, in
  FP32, and nothing is rescaled later;
- values: the weighted sum, again 8 dims per lane; the 16 warps' sums are added through the emptied ring.

Every CTA leaves (largest score, sum of weights, weighted sums) of its parts in shared memory; after a cluster barrier
the four CTAs merge them, each for a quarter of the outputs, over shared::cluster loads. K_SCALE goes into the scaled
queries and V_SCALE into the normalized output. No tensor cores.
"""
import tirx_kernels.tirx_lite as txl

B = 16
HQ = 16
HKV = 4
D = 256
PAGE = 64
P = 576
MAXP = 64
GROUP = HQ // HKV
CLUSTER = 4
PAIRS = B // 2
SHARE = 2 * MAXP // CLUSTER  # the most pages of a CTA
WARPS = 16
TEAM = 8                     # warps on one page
UNROLL = PAGE // TEAM        # positions of a page per warp
DPL = D // 32
STAGES = 8
WORKERS = 1                  # the barrier of the 16 warps, without the producer
SCALE_LOG2 = 0.09016844005556021
NEG = -3.0e38
FULL = 0xFFFFFFFF
TMA_LOAD = "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"


def low_half(word):
    return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")


def high_half(word):
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def decode8(codes, out):
    """out[0..7]: the values of eight E4M3 codes in two words."""
    pair = txl.local_scalar("uint32")
    for i in range(4):
        half = txl.shift_right(codes[i // 2], txl.uint32(16 * (i % 2)))
        txl.ptx.cvt.rn.bf16x2.e4m3x2(pair, txl.cast(txl.bitwise_and(half, txl.uint32(0xFFFF)), "uint16"))
        txl.assign(out[2 * i], low_half(pair))
        txl.assign(out[2 * i + 1], high_half(pair))


def exchange(value, lane_xor):
    peer = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(peer, txl.reinterpret(value, ty="uint32"), txl.uint32(lane_xor), txl.uint32(31),
                               txl.uint32(FULL))
    return txl.reinterpret(peer, ty="float32")


def transpose_sum(x, lane):
    """The sum over the lanes of x[lane]: after each step a lane holds half as many sums, over twice as many lanes."""
    values = [x[i] for i in range(32)]
    for half in (16, 8, 4, 2, 1):
        upper = txl.bitwise_and(lane, half) != 0
        kept = []
        for i in range(half):
            send = txl.local_scalar("float32", init=txl.Select(upper, values[i], values[i + half]))
            keep = txl.local_scalar("float32", init=txl.Select(upper, values[i + half], values[i]))
            kept.append(txl.local_scalar("float32", init=keep + exchange(send, half)))
        values = kept
    return values[0]


def per_head(value, combine):
    """`value` combined over the lanes of the same lane % 4."""
    for lane_xor in (16, 8, 4):
        value = txl.local_scalar("float32", init=combine(value, exchange(value, lane_xor)))
    return value


def workers_sync():
    txl.ptx.bar.sync(txl.uint32(WORKERS), txl.uint32(WARPS * 32))


def cluster_sync():
    txl.ptx.barrier.cluster.arrive.release.aligned()
    txl.ptx.barrier.cluster.wait.acquire.aligned()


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
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=PAIRS * HKV * CLUSTER, block=(WARPS + 1) * 32, cluster=CLUSTER))
    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    rank = cta % CLUSTER
    g = cta // CLUSTER % HKV
    pair = cta // (CLUSTER * HKV)

    smem = txl.smem_pool()
    tiles = smem.alloc((STAGES, PAGE, D // 4), "uint32", align=128)
    weights = smem.alloc((SHARE, PAGE, GROUP), "float32", align=16)  # the scores first
    warp_m = smem.alloc((2, WARPS, GROUP), "float32", align=16)
    warp_l = smem.alloc((2, WARPS, GROUP), "float32", align=16)
    cta_o = smem.alloc((2 * GROUP * D,), "float32", align=16)
    cta_m = smem.alloc((2 * GROUP,), "float32", align=16)
    cta_l = smem.alloc((2 * GROUP,), "float32", align=16)
    full = smem.alloc((STAGES,), "uint64", align=8)
    empty = smem.alloc((STAGES,), "uint64", align=8)
    smem.commit()

    with txl.if_(txl.And(warp == WARPS, lane == 0)), txl.then_():
        with txl.unroll(0, STAGES) as s:
            txl.ptx.mbarrier.init.shared.b64(full.ptr_to([s]), txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(empty.ptr_to([s]), txl.uint32(TEAM * 32))
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.ptx.bar.sync(txl.uint32(0))

    # Lanes l and l + 16 find how many sequences come before sequence l when the longest is first.
    own = lane % B
    length = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(length, KV_LEN.ptr_to([own]))
    lengths = txl.alloc_local((B,), "int32")
    for i in range(0, B, 4):
        txl.ptx.ld.global_.v4.s32(lengths[i], lengths[i + 1], lengths[i + 2], lengths[i + 3], KV_LEN.ptr_to([i]))
    before = txl.local_scalar("int32", init=0)
    for i in range(B):
        longer = txl.Or(lengths[i] > length, txl.And(lengths[i] == length, own > i))
        txl.assign(before, before + txl.Select(longer, txl.int32(1), txl.int32(0)))
    seqs, ns, counts = [], [], []
    for place in (pair, B - 1 - pair):
        found, seq, n = txl.local_scalar("uint32"), txl.local_scalar("uint32"), txl.local_scalar("uint32")
        txl.ptx.vote_sync.ballot.b32(found, txl.local_scalar("bool", init=before == place), txl.uint32(FULL))
        txl.ptx.bfind.u32(seq, txl.bitwise_and(found, txl.uint32(0xFFFF)))
        txl.ptx.shfl_sync.idx.b32(n, txl.reinterpret(length, ty="uint32"), seq, txl.uint32(31), txl.uint32(FULL))
        seqs.append(txl.local_scalar("int32", init=txl.cast(seq, "int32")))
        ns.append(txl.local_scalar("int32", init=txl.cast(n, "int32")))
        counts.append(txl.local_scalar("int32", init=(ns[-1] + PAGE - 1) // PAGE))
    pages = counts[0] + counts[1]
    first = txl.local_scalar("int32", init=pages * rank // CLUSTER)
    share = txl.local_scalar("int32", init=pages * (rank + 1) // CLUSTER - first)
    # The CTA's pages 0 .. split - 1 belong to the first sequence, split .. share - 1 to the second.
    split = txl.local_scalar("int32", init=txl.min(txl.max(counts[0] - first, 0), share))
    bounds = ((txl.int32(0), split), (split, share))
    # Its page j holds the positions from 64 (j + shift) of its sequence on.
    shifts = (first, first - counts[0])

    with txl.if_(warp == WARPS), txl.then_():
        page = txl.local_scalar("int32", init=0)
        with txl.if_(lane < share), txl.then_():
            second = lane >= split
            txl.ptx.ld.global_.s32(page, PAGE_TABLE.ptr_to([txl.Select(second, seqs[1], seqs[0]),
                                                            lane + txl.Select(second, shifts[1], shifts[0])]))
        for i in range(2):  # item t of the ring: the keys of page t, then the values of page t - share
            with txl.serial(share) as j:
                t = j + i * share
                stage = t % STAGES
                txl.cuda.mbarrier_wait(empty.ptr_to([stage]), ((t // STAGES) & 1) ^ 1)
                with txl.if_(lane == j), txl.then_():
                    txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([stage]), txl.uint32(PAGE * D))
                    txl.ptx[TMA_LOAD](tiles.ptr_to([stage, 0, 0]), txl.address_of(maps[i]), txl.int32(0),
                                      txl.cast(g, "int32"), txl.cast(page * PAGE, "int32"), full.ptr_to([stage]))

    with txl.if_(warp < WARPS), txl.then_():
        team = warp // TEAM
        row0 = warp % TEAM * UNROLL
        head = lane % GROUP
        codes = txl.alloc_local((2,), "uint32")
        kv = txl.alloc_local((DPL,), "float32")

        def my_pages(i, item0):
            """The pages j of part i whose items item0 + j are this team's: (the first, how many)."""
            begin, end = bounds[i]
            j0 = txl.local_scalar("int32", init=begin + (begin + item0 + team) % 2)
            return j0, txl.max(end - j0 + 1, 0) // 2

        def item(t, visit):
            """visit(u, this lane's 8 numbers of row row0 + u) for the tile of item t, which is then given back."""
            stage = t % STAGES
            txl.cuda.mbarrier_wait(full.ptr_to([stage]), (t // STAGES) & 1)
            for u in range(UNROLL):
                txl.ptx.ld.shared.v2.b32(codes[0], codes[1], tiles.ptr_to([stage, row0 + u, lane * 2]))
                decode8(codes, kv)
                visit(u)
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.ptx.mbarrier.arrive.shared.b64(empty.ptr_to([stage]), txl.uint32(1))

        # Scores, in units of log2.
        k_scale = txl.local_scalar("float32")
        txl.ptx.ld.global_.f32(k_scale, K_SCALE.ptr_to([0]))
        words = txl.alloc_local((4,), "uint32")
        q = txl.alloc_local((GROUP, DPL), "float32")
        x = txl.alloc_local((32,), "float32")
        for i in range(2):
            most = txl.local_scalar("float32", init=txl.float32(NEG))
            with txl.if_(bounds[i][0] < bounds[i][1]), txl.then_():
                for hh in range(GROUP):
                    txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3],
                                              Q.ptr_to([seqs[i], g * GROUP + hh, lane * DPL]))
                    for d in range(DPL):
                        half = high_half(words[d // 2]) if d % 2 else low_half(words[d // 2])
                        txl.assign(q[hh, d], half * (k_scale * txl.float32(SCALE_LOG2)))
                j0, count = my_pages(i, 0)
                with txl.serial(count) as step:
                    j = j0 + 2 * step

                    def score(u):
                        for hh in range(GROUP):
                            txl.assign(x[u * GROUP + hh], q[hh, 0] * kv[0])
                            for d in range(1, DPL):
                                txl.ptx.fma.rn.f32(x[u * GROUP + hh], q[hh, d], kv[d], x[u * GROUP + hh])
                    item(j, score)
                    row = row0 + lane // GROUP
                    valid = (j + shifts[i]) * PAGE + row < ns[i]
                    s = txl.local_scalar("float32", init=txl.Select(valid, transpose_sum(x, lane), txl.float32(NEG)))
                    txl.assign(most, txl.max(most, s))
                    txl.ptx.st.shared.f32(weights.ptr_to([j, row, head]), s)
            most = per_head(most, txl.max)
            with txl.if_(lane < GROUP), txl.then_():
                txl.ptx.st.shared.f32(warp_m.ptr_to([i, warp, head]), most)
        workers_sync()

        # Weights 2^(s - m), m the largest score of the CTA's part; those of positions past KV_LEN are 0.
        value = txl.local_scalar("float32")
        largest = []
        for i in range(2):
            m = txl.local_scalar("float32", init=txl.float32(NEG))
            for w in range(WARPS):
                txl.ptx.ld.shared.f32(value, warp_m.ptr_to([i, w, head]))
                txl.assign(m, txl.max(m, value))
            largest.append(m)
            total = txl.local_scalar("float32", init=txl.float32(0))
            j0, count = my_pages(i, 0)
            with txl.serial(count) as step:
                place = weights.ptr_to([j0 + 2 * step, row0 + lane // GROUP, head])
                weight = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(value, place)
                txl.ptx.ex2.approx.ftz.f32(weight, value - m)
                txl.ptx.st.shared.f32(place, weight)
                txl.assign(total, total + weight)
            total = per_head(total, lambda a, b: a + b)
            with txl.if_(lane < GROUP), txl.then_():
                txl.ptx.st.shared.f32(warp_l.ptr_to([i, warp, head]), total)
        workers_sync()

        # Weighted sums of the values.
        acc = txl.alloc_local((2, GROUP, DPL), "float32")
        p = txl.alloc_local((GROUP,), "float32")
        for i in range(2):
            for hh in range(GROUP):
                for d in range(DPL):
                    txl.assign(acc[i, hh, d], txl.float32(0))
            j0, count = my_pages(i, share)
            with txl.serial(count) as step:
                j = j0 + 2 * step

                def add(u):
                    txl.ptx.ld.shared.v4.f32(p[0], p[1], p[2], p[3], weights.ptr_to([j, row0 + u, 0]))
                    for hh in range(GROUP):
                        for d in range(DPL):
                            txl.ptx.fma.rn.f32(acc[i, hh, d], p[hh], kv[d], acc[i, hh, d])
                item(share + j, add)
        workers_sync()

        # The ring is empty now and holds the warps' sums: 16 x (2 parts, 4 heads, 256 dims).
        sums = tiles.view(WARPS, 2, GROUP, D)
        for i in range(2):
            for hh in range(GROUP):
                for d in range(0, DPL, 4):
                    txl.ptx.st.shared.v4.b32(sums.ptr_to([warp, i, hh, lane * DPL + d]),
                                             *(txl.reinterpret(acc[i, hh, d + e], ty="uint32") for e in range(4)))
        workers_sync()
        flat = tiles.view(WARPS, 2 * GROUP * D)
        at = (warp * 32 + lane) * 4
        out = txl.alloc_local((4,), "float32")
        for e in range(4):
            txl.assign(out[e], txl.float32(0))
        for w in range(WARPS):
            txl.ptx.ld.shared.v4.b32(words[0], words[1], words[2], words[3], flat.ptr_to([w, at]))
            for e in range(4):
                txl.assign(out[e], out[e] + txl.reinterpret(words[e], ty="float32"))
        txl.ptx.st.shared.v4.f32(cta_o.ptr_to([at]), out[0], out[1], out[2], out[3])
        with txl.if_(txl.And(warp == 0, lane < 2 * GROUP)), txl.then_():
            total = txl.local_scalar("float32", init=txl.float32(0))
            for w in range(WARPS):
                txl.ptx.ld.shared.f32(value, warp_l.ptr_to([lane // GROUP, w, head]))
                txl.assign(total, total + value)
            txl.ptx.st.shared.f32(cta_m.ptr_to([lane]), txl.Select(lane < GROUP, largest[0], largest[1]))
            txl.ptx.st.shared.f32(cta_l.ptr_to([lane]), total)
    cluster_sync()

    with txl.if_(warp < 2 * GROUP * D // (2 * 32 * CLUSTER)), txl.then_():
        # Thread y of the cluster: dims 2 (y % 128) and the next, of part and head y // 128.
        y = rank * (2 * GROUP * D // (2 * CLUSTER)) + warp * 32 + lane
        which = y // (D // 2)
        dim = y % (D // 2) * 2
        v_scale = txl.local_scalar("float32")
        txl.ptx.ld.global_.f32(v_scale, V_SCALE.ptr_to([0]))
        m = txl.alloc_local((CLUSTER,), "float32")
        l = txl.alloc_local((CLUSTER,), "float32")
        o = txl.alloc_local((CLUSTER, 2), "float32")
        for r in range(CLUSTER):
            remote = [txl.local_scalar("uint32") for _ in range(3)]
            for address, local in zip(remote, (cta_m.ptr_to([which]), cta_l.ptr_to([which]),
                                               cta_o.ptr_to([which * D + dim]))):
                txl.ptx.mapa.shared__cluster.u32(address, txl.cuda.cvta_generic_to_shared(local), txl.uint32(r))
            txl.ptx.ld.shared__cluster.f32(m[r], remote[0])
            txl.ptx.ld.shared__cluster.f32(l[r], remote[1])
            txl.ptx.ld.shared__cluster.v2.f32(o[r, 0], o[r, 1], remote[2])
        top = txl.max(txl.max(m[0], m[1]), txl.max(m[2], m[3]))
        big = txl.local_scalar("float32", init=top)
        denom = txl.local_scalar("float32", init=txl.float32(0))
        num = txl.alloc_local((2,), "float32")
        for e in range(2):
            txl.assign(num[e], txl.float32(0))
        weight = txl.local_scalar("float32")
        for r in range(CLUSTER):
            txl.ptx.ex2.approx.ftz.f32(weight, m[r] - big)
            txl.assign(denom, denom + weight * l[r])
            for e in range(2):
                txl.assign(num[e], num[e] + weight * o[r, e])
        packed = txl.local_scalar("uint32")
        txl.ptx.cvt.rn.bf16x2.f32(packed, num[1] / denom * v_scale, num[0] / denom * v_scale)
        txl.ptx.st.global_.b32(O.ptr_to([txl.Select(which < GROUP, seqs[0], seqs[1]), g * GROUP + which % GROUP, dim]),
                               packed)
    # No CTA may end while another still reads its shared memory.
    cluster_sync()
