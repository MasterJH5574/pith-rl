"""A TMEM round trip: registers -> tcgen05.st -> tcgen05.mma with A in TMEM -> tcgen05.ld -> registers.

D [128, 32] FP32 = A [128, 16] @ B [32, 16].T, A and B BF16 with K contiguous. Each thread t (warp w, lane
t % 32) stores row t of A into TMEM lane t with tcgen05.st.32x32b.x8 at columns 32..39: one 32-bit column
holds two BF16 elements, k = 2 c in the low half and k = 2 c + 1 in the high half, which is the byte order of
the row in memory. Every warp waits for its stores (tcgen05.wait::st) and the CTA synchronizes with the
tcgen05 fence pair before one thread issues the kind::f16 MMA that reads A from TMEM (the [a-tmem] form:
a uint32 TMEM address in place of the A descriptor) and B from shared memory, K-major without swizzle as in
tcgen05_mma_tile.py. The MMA's commit completes an mbarrier; then each warp reads its lane quadrant of D.
"""
import tirx_kernels.tirx_lite as txl

MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"

@txl.kernel()
def example_tmem_round_trip(A: txl.Tensor((128, 16), "bfloat16"), B: txl.Tensor((32, 16), "bfloat16"),
                            D: txl.Tensor((128, 32), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=128))
    t, warp = txl.thread_id(), txl.warp_id()
    pool = txl.smem_pool()
    b_s = pool.alloc([1024], "uint8", align=128)
    bar, slot = pool.alloc([1], "uint64", align=8), pool.alloc([1], "uint32", align=4)
    v = txl.alloc_local((8,), "uint32")
    for h in range(2):  # thread t < 32 copies row t of B, K columns 8 h .. 8 h + 7, into its core matrix
        txl.ptx.ld.global_.v4.b32(v[0], v[1], v[2], v[3], B.ptr_to([t, 8 * h]), pred=t < 32)
        txl.ptx.st.shared.v4.b32(b_s.ptr_to([(t // 8) * 256 + h * 128 + (t % 8) * 16]), v[0], v[1], v[2], v[3],
                                 pred=t < 32)
    for h in range(2):  # row t of A into registers: 8 words, two BF16 each
        txl.ptx.ld.global_.v4.b32(v[4 * h], v[4 * h + 1], v[4 * h + 2], v[4 * h + 3], A.ptr_to([t, 8 * h]))
    with txl.if_(warp == 0), txl.then_():
        with txl.if_(t == 0), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](txl.address_of(slot[0]), txl.uint32(64))
    txl.ptx["fence.proxy.async.shared::cta"]()  # the st.shared data becomes visible to the MMA
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    tmem = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(tmem, slot.ptr_to([0]))
    quadrant = tmem + txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16))  # warp-uniform address
    txl.ptx["tcgen05.st.sync.aligned.32x32b.x8.b32"](quadrant + 32, *[v[j] for j in range(8)])
    txl.ptx.tcgen05.wait__st.sync.aligned()  # this warp's stores are complete
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    with txl.if_(t == 0), txl.then_():  # columns 0..31 D, 32..39 A
        idesc = txl.alloc_local((1,), "uint32")
        txl.cuda.tcgen05.encode_instr_descriptor(txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16",
                                                 b_dtype="bfloat16", M=128, N=32, K=16, trans_a=False, trans_b=False)
        b_desc = txl.SmemDescriptor()
        b_desc.init(b_s.ptr_to([0]), ldo=8, sdo=16, swizzle=0)
        txl.ptx[MMA](tmem, tmem + 32, b_desc.desc, idesc[0], 0, 0, 0, 0, False)
        txl.ptx[COMMIT](bar.ptr_to([0]))
    txl.cuda.mbarrier_wait(bar.ptr_to([0]), 0)
    txl.ptx.tcgen05.fence__after_thread_sync()
    acc = txl.alloc_local((32,), "uint32")
    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](*[acc[j] for j in range(32)], quadrant)
    txl.ptx.tcgen05.wait__ld.sync.aligned()
    for j in range(8):
        txl.ptx.st.global_.v4.b32(D.ptr_to([t, 4 * j]), *[acc[4 * j + i] for i in range(4)])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 0), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(64))
