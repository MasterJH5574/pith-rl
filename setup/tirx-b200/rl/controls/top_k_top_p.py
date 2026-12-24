"""Operator-only reference kernel for top_k_top_p; never exposed to rollout workspaces.

Written for the task in TIRx-lite. One CTA of 32 warps samples one row. A probability's bits, read as an
integer, order like its value and are at most 0x3F800000, so three rounds of 1024-bin histograms (bits 29-20,
19-10, 9-0; the radix selection of tirx_kernels 0.1.3 ported/flashinfer/topk/radix_topk_single_cta.py uses
8-bit digits) find one value exactly:
- each round counts the row's tokens that share the bits found so far, and adds up their probabilities in
  fixed point (units of 2^-31, which a 32-bit word holds for a row that sums to 1), with shared-memory
  reductions; warp 0 scans the bins from the top for the one that crosses the bound;
- the first search crosses the count k and gives the mass of the top-k tokens, the second (rows with
  TOP_P < 1) crosses TOP_P x that mass;
- then every thread adds up the kept tokens of 128 consecutive ones, warp 0 finds the thread in whose range
  the sum passes U x the kept mass, and that thread finds the token.
"""
import tirx_kernels.tirx_lite as txl

B = 64
V = 32000
THREADS = 1024
BINS = 1024
VECTORS = V // 4
CHUNK = 128
CHUNKS = V // CHUNK
UNIT = 2147483648.0
FULL = 0xFFFFFFFF
# Words of the selection's state in shared memory.
PREFIX, COUNT, MASS, NEXT_COUNT, NEXT_MASS = range(5)


def barrier():
    txl.ptx.bar.sync(txl.uint32(0))


def load_shared(array, index):
    word = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(word, array.ptr_to([index]))
    return word


def fixed(word):
    """A probability (its bits) in units of 2^-31, rounded to the nearest."""
    scaled = txl.local_scalar("float32")
    txl.ptx.mul.f32(scaled, txl.reinterpret(word, ty="float32"), txl.float32(UNIT))
    unit = txl.local_scalar("uint32")
    txl.ptx.cvt.rni.u32.f32(unit, scaled)
    return unit


def share(fraction, mass):
    """fraction x mass in the same units, rounded up."""
    value = txl.local_scalar("float32")
    txl.ptx.cvt.rn.f32.u32(value, mass)
    txl.ptx.mul.f32(value, value, fraction)
    out = txl.local_scalar("uint32")
    txl.ptx.cvt.rpi.u32.f32(out, value)
    return out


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
def top_k_top_p(PROBS: txl.Tensor((B, V), "float32"), TOP_K: txl.Tensor((B,), "int32"),
                TOP_P: txl.Tensor((B,), "float32"), U: txl.Tensor((B,), "float32"),
                OUT: txl.Tensor((B, 2), "int32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=B, block=THREADS))
    row = txl.cta_id()
    tid = txl.thread_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    smem = txl.smem_pool()
    counts = smem.alloc((BINS,), "uint32", align=16)
    masses = smem.alloc((BINS,), "uint32", align=16)
    state = smem.alloc((8,), "uint32", align=16)
    smem.commit()

    k = txl.local_scalar("uint32")
    top_p = txl.local_scalar("float32")
    draw = txl.local_scalar("float32")
    txl.ptx.ld.global_.u32(k, TOP_K.ptr_to([row]))
    txl.ptx.ld.global_.f32(top_p, TOP_P.ptr_to([row]))
    txl.ptx.ld.global_.f32(draw, U.ptr_to([row]))
    words = txl.alloc_local((4,), "uint32")

    def search(target, by_mass):
        """Leave in `state` the largest value (PREFIX) for which the count, or the mass, of the tokens at or above
        it reaches target, with that count and mass (NEXT_COUNT, NEXT_MASS)."""
        for shift in (20, 10, 0):
            txl.ptx.st.shared.u32(counts.ptr_to([tid]), txl.uint32(0))
            txl.ptx.st.shared.u32(masses.ptr_to([tid]), txl.uint32(0))
            if shift == 20:
                with txl.if_(tid < 3), txl.then_():
                    txl.ptx.st.shared.u32(state.ptr_to([tid]), txl.uint32(0))
            barrier()
            # Read here: warp 0 writes these words after the next barrier.
            prefix, count_above, mass_above = (load_shared(state, word) for word in (PREFIX, COUNT, MASS))
            with txl.serial((VECTORS + THREADS - 1) // THREADS) as i:
                vector = i * THREADS + tid
                with txl.if_(vector < VECTORS), txl.then_():
                    txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], PROBS.ptr_to([row, vector * 4]))
                    for j in range(4):
                        with txl.if_(txl.shift_right(words[j], txl.uint32(shift + 10)) == prefix), txl.then_():
                            bin_ = txl.bitwise_and(txl.shift_right(words[j], txl.uint32(shift)), txl.uint32(BINS - 1))
                            slot = txl.local_scalar("int32", init=txl.cast(bin_, "int32"))
                            txl.ptx.red.shared.add.u32(counts.ptr_to([slot]), txl.uint32(1))
                            txl.ptx.red.shared.add.u32(masses.ptr_to([slot]), fixed(words[j]))
            barrier()
            with txl.if_(warp == 0), txl.then_():
                # Lane l owns the bins 1023 - 32 l down to 992 - 32 l.
                count = txl.local_scalar("uint32", init=txl.uint32(0))
                mass = txl.local_scalar("uint32", init=txl.uint32(0))
                with txl.serial(32) as i:
                    slot = BINS - 1 - (lane * 32 + i)
                    txl.assign(count, count + load_shared(counts, slot))
                    txl.assign(mass, mass + load_shared(masses, slot))
                txl.assign(count, exclusive_scan(count, lane) + count_above)
                txl.assign(mass, exclusive_scan(mass, lane) + mass_above)
                found = txl.local_scalar("bool", init=False)
                kept = txl.alloc_local((5,), "uint32")
                for word in range(5):
                    txl.assign(kept[word], txl.uint32(0))
                with txl.serial(32) as i:
                    slot = BINS - 1 - (lane * 32 + i)
                    next_count = txl.local_scalar("uint32", init=count + load_shared(counts, slot))
                    next_mass = txl.local_scalar("uint32", init=mass + load_shared(masses, slot))
                    here = txl.local_scalar("bool", init=txl.And(
                        txl.Not(found), (next_mass if by_mass else next_count) >= target))
                    values = (txl.shift_left(prefix, txl.uint32(10)) + txl.cast(slot, "uint32"), count, mass,
                              next_count, next_mass)
                    for word in range(5):
                        txl.assign(kept[word], txl.if_then_else(here, values[word], kept[word]))
                    txl.assign(found, txl.Or(found, here))
                    txl.assign(count, next_count)
                    txl.assign(mass, next_mass)
                lowest = first_lane(found)
                with txl.if_(txl.cast(lane, "uint32") == lowest), txl.then_():
                    for word in range(5):
                        txl.ptx.st.shared.u32(state.ptr_to([word]), kept[word])
            barrier()

    search(k, by_mass=False)
    with txl.if_(top_p < txl.float32(1.0)), txl.then_():
        target = share(top_p, load_shared(state, NEXT_MASS))
        barrier()
        search(target, by_mass=True)
    value = load_shared(state, PREFIX)
    kept_count = load_shared(state, NEXT_COUNT)

    def kept_units(j):
        return txl.if_then_else(words[j] >= value, fixed(words[j]), txl.uint32(0))

    # The kept mass of each run of 128 tokens, one run per thread.
    total = txl.local_scalar("uint32", init=txl.uint32(0))
    with txl.if_(tid < CHUNKS), txl.then_():
        with txl.serial(CHUNK // 4) as i:
            txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], PROBS.ptr_to([row, tid * CHUNK + i * 4]))
            for j in range(4):
                txl.assign(total, total + kept_units(j))
    txl.ptx.st.shared.u32(masses.ptr_to([tid]), total)
    barrier()
    target = txl.local_scalar("uint32", init=share(draw, load_shared(state, NEXT_MASS)))
    with txl.if_(warp == 0), txl.then_():
        mass = txl.local_scalar("uint32", init=txl.uint32(0))
        with txl.serial(32) as i:
            txl.assign(mass, mass + load_shared(masses, lane * 32 + i))
        txl.assign(mass, exclusive_scan(mass, lane))
        found = txl.local_scalar("bool", init=False)
        chunk = txl.local_scalar("uint32", init=txl.uint32(0))
        before = txl.local_scalar("uint32", init=txl.uint32(0))
        with txl.serial(32) as i:
            after = txl.local_scalar("uint32", init=mass + load_shared(masses, lane * 32 + i))
            here = txl.local_scalar("bool", init=txl.And(txl.Not(found), after > target))
            txl.assign(chunk, txl.if_then_else(here, txl.cast(lane * 32 + i, "uint32"), chunk))
            txl.assign(before, txl.if_then_else(here, mass, before))
            txl.assign(found, txl.Or(found, here))
            txl.assign(mass, after)
        lowest = first_lane(found)
        with txl.if_(txl.cast(lane, "uint32") == lowest), txl.then_():
            txl.ptx.st.shared.u32(state.ptr_to([COUNT]), chunk)
            txl.ptx.st.shared.u32(state.ptr_to([MASS]), before)
    barrier()
    with txl.if_(txl.cast(tid, "uint32") == load_shared(state, COUNT)), txl.then_():
        mass = txl.local_scalar("uint32", init=load_shared(state, MASS))
        token = txl.local_scalar("int32", init=txl.int32(-1))
        with txl.serial(CHUNK // 4) as i:
            first = tid * CHUNK + i * 4
            txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], PROBS.ptr_to([row, first]))
            for j in range(4):
                txl.assign(mass, mass + kept_units(j))
                here = txl.And(token < 0, mass > target)
                txl.assign(token, txl.if_then_else(here, first + j, token))
        txl.ptx.st.global_.v2.b32(OUT.ptr_to([row, 0]), txl.reinterpret(token, ty="uint32"), kept_count)
