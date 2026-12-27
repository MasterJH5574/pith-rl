"""Operator-only reference kernel for top_k_varlen; never exposed to rollout workspaces.

Written for the task in TIRx-lite. One CTA of 32 warps selects from one row. A score's bits, mapped to an integer that
orders like its value, are searched from the top in three rounds of histograms in shared memory (11, 11 and 10 bits;
the radix selection of tirx_kernels 0.1.3 ported/flashinfer/topk/radix_topk_single_cta.py, which uses 8-bit digits, as
rl/controls/top_k_top_p.py does): that finds the K-th largest value and how many scores are larger. Then every thread
counts the larger and the equal scores among 64 consecutive ones, two exclusive scans over the threads give each its
place in the output and its share of the equal ones, lowest positions first, and it writes its positions there in order.
"""
import tirx_kernels.tirx_lite as txl

B = 64
S = 65536
K = 2048
THREADS = 1024
BINS = 2048
CHUNK = S // THREADS
FULL = 0xFFFFFFFF
ROUNDS = ((21, 11), (10, 11), (0, 10))  # (shift, bits) of each round's digit
PREFIX, ABOVE = range(2)  # words of the selection's state in shared memory


def barrier():
    txl.ptx.bar.sync(txl.uint32(0))


def load_shared(array, index):
    word = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(word, array.ptr_to([index]))
    return word


def ordered(word):
    """An FP32 value's bits as an unsigned integer that orders like the value."""
    return txl.if_then_else(word >= txl.uint32(0x80000000), txl.bitwise_not(word),
                            txl.bitwise_or(word, txl.uint32(0x80000000)))


def exclusive_scan(value, lane):
    """The sum of the lower lanes' values."""
    total = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.up.b32(total, value, txl.uint32(1), txl.uint32(0), txl.uint32(FULL))
    txl.assign(total, txl.if_then_else(lane >= 1, total, txl.uint32(0)))
    for step in (1, 2, 4, 8, 16):
        lower = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.up.b32(lower, total, txl.uint32(step), txl.uint32(0), txl.uint32(FULL))
        txl.assign(total, total + txl.if_then_else(lane >= step, lower, txl.uint32(0)))
    return total


def first_lane(found):
    """The lowest lane whose `found` holds."""
    lowest = txl.local_scalar("uint32", init=txl.if_then_else(found, txl.cast(txl.lane_id(), "uint32"), txl.uint32(32)))
    for lane_xor in (1, 2, 4, 8, 16):
        peer = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(peer, lowest, txl.uint32(lane_xor), txl.uint32(31), txl.uint32(FULL))
        txl.assign(lowest, txl.min(lowest, peer))
    return lowest


@txl.kernel()
def top_k_varlen(SCORES: txl.Tensor((B, S), "float32"), SEQ_LEN: txl.Tensor((B,), "int32"),
                 OUT: txl.Tensor((B, K), "int32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=B, block=THREADS))
    row = txl.cta_id()
    tid = txl.thread_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    smem = txl.smem_pool()
    counts = smem.alloc((BINS,), "uint32", align=16)
    larger = smem.alloc((THREADS,), "uint32", align=16)
    equal = smem.alloc((THREADS,), "uint32", align=16)
    bases = smem.alloc((64,), "uint32", align=16)
    state = smem.alloc((4,), "uint32", align=16)
    smem.commit()

    length = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(length, SEQ_LEN.ptr_to([row]))
    words = txl.alloc_local((4,), "uint32")

    with txl.if_(length <= K), txl.then_():
        # Every position is chosen.
        for i in range(K // THREADS):
            place = i * THREADS + tid
            txl.ptx.st.global_.s32(OUT.ptr_to([row, place]), txl.if_then_else(place < length, place, txl.int32(-1)))

    with txl.if_(length > K), txl.then_():
        for shift, bits in ROUNDS:
            for i in range(BINS // THREADS):
                txl.ptx.st.shared.u32(counts.ptr_to([i * THREADS + tid]), txl.uint32(0))
            if shift == ROUNDS[0][0]:
                with txl.if_(tid < 2), txl.then_():
                    txl.ptx.st.shared.u32(state.ptr_to([tid]), txl.uint32(0))
            barrier()
            # Read here: warp 0 writes these words after the next barrier.
            prefix, above = load_shared(state, PREFIX), load_shared(state, ABOVE)
            with txl.serial((length + 4 * THREADS - 1) // (4 * THREADS)) as i:
                first = (i * THREADS + tid) * 4
                with txl.if_(first < length), txl.then_():
                    txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], SCORES.ptr_to([row, first]))
                    for j in range(4):
                        key = txl.local_scalar("uint32", init=ordered(words[j]))
                        same = True if shift + bits == 32 else txl.shift_right(key, txl.uint32(shift + bits)) == prefix
                        inside = first + j <= length
                        with txl.if_(inside if same is True else txl.And(inside, same)), txl.then_():
                            slot = txl.local_scalar("int32", init=txl.cast(txl.bitwise_and(
                                txl.shift_right(key, txl.uint32(shift)), txl.uint32((1 << bits) - 1)), "int32"))
                            txl.ptx.red.shared.add.u32(counts.ptr_to([slot]), txl.uint32(1))
            barrier()
            with txl.if_(warp == 0), txl.then_():
                # Lane l owns the bins from the top one less 64 l (32 l in the last round) downwards.
                own = (1 << bits) // 32
                top = (1 << bits) - 1 - lane * own
                count = txl.local_scalar("uint32", init=txl.uint32(0))
                with txl.serial(own) as i:
                    txl.assign(count, count + load_shared(counts, top - i))
                txl.assign(count, exclusive_scan(count, lane) + above)
                found = txl.local_scalar("bool", init=False)
                digit = txl.local_scalar("uint32", init=txl.uint32(0))
                before = txl.local_scalar("uint32", init=txl.uint32(0))
                with txl.serial(own) as i:
                    after = txl.local_scalar("uint32", init=count + load_shared(counts, top - i))
                    here = txl.local_scalar("bool", init=txl.And(txl.Not(found), after >= txl.uint32(K)))
                    txl.assign(digit, txl.if_then_else(here, txl.cast(top - i, "uint32"), digit))
                    txl.assign(before, txl.if_then_else(here, count, before))
                    txl.assign(found, txl.Or(found, here))
                    txl.assign(count, after)
                lowest = first_lane(found)
                with txl.if_(txl.cast(lane, "uint32") == lowest), txl.then_():
                    txl.ptx.st.shared.u32(state.ptr_to([PREFIX]), txl.shift_left(prefix, txl.uint32(bits)) + digit)
                    txl.ptx.st.shared.u32(state.ptr_to([ABOVE]), before)
            barrier()
        value, above = load_shared(state, PREFIX), load_shared(state, ABOVE)
        ties = txl.local_scalar("uint32", init=txl.uint32(K) - above)  # how many scores equal to `value` are chosen

        def scores(visit):
            """visit(position, key) for this thread's scores, in the order of their positions."""
            with txl.serial(CHUNK // 4) as i:
                first = tid * CHUNK + i * 4
                with txl.if_(first < length), txl.then_():
                    txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], SCORES.ptr_to([row, first]))
                    for j in range(4):
                        with txl.if_(first + j < length), txl.then_():
                            visit(first + j, txl.local_scalar("uint32", init=ordered(words[j])))

        more = txl.local_scalar("uint32", init=txl.uint32(0))
        same = txl.local_scalar("uint32", init=txl.uint32(0))

        def tally(position, key):
            txl.assign(more, more + txl.if_then_else(key > value, txl.uint32(1), txl.uint32(0)))
            txl.assign(same, same + txl.if_then_else(key == value, txl.uint32(1), txl.uint32(0)))
        scores(tally)
        txl.ptx.st.shared.u32(larger.ptr_to([tid]), more)
        txl.ptx.st.shared.u32(equal.ptr_to([tid]), same)
        barrier()
        with txl.if_(warp == 0), txl.then_():
            # The counts of the warps before warp l.
            for which, array in enumerate((larger, equal)):
                total = txl.local_scalar("uint32", init=txl.uint32(0))
                with txl.serial(32) as i:
                    txl.assign(total, total + load_shared(array, lane * 32 + i))
                txl.ptx.st.shared.u32(bases.ptr_to([which * 32 + lane]), exclusive_scan(total, lane))
        barrier()
        place = txl.local_scalar("uint32", init=exclusive_scan(more, lane) + load_shared(bases, warp))
        rank = txl.local_scalar("uint32", init=exclusive_scan(same, lane) + load_shared(bases, 32 + warp))
        txl.assign(place, place + txl.min(rank, ties))

        def write(position, key):
            chosen = txl.Or(key > value, txl.And(key == value, rank < ties))
            with txl.if_(chosen), txl.then_():
                txl.ptx.st.global_.s32(OUT.ptr_to([row, txl.cast(place, "int32")]), position)
                txl.assign(place, place + txl.uint32(1))
            txl.assign(rank, rank + txl.if_then_else(key == value, txl.uint32(1), txl.uint32(0)))
        scores(write)
