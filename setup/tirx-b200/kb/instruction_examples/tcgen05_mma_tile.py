"""One tcgen05.mma tile: D [128, 128] FP32 = A [128, 16] @ B [128, 16].T, A and B BF16 with K contiguous.

Shared memory holds A and B K-major without swizzle, in core matrices of 8 rows x 16 bytes: element
(r, k) at byte (r // 8) * 256 + (k // 8) * 128 + (r % 8) * 16 + (k % 8) * 2, so the descriptors' leading
byte offset (next core matrix along K) is 128 B and the stride byte offset (next 8 rows) 256 B, in
16-byte units. Warp 0 allocates 128 TMEM columns; one thread issues the MMA (M 128, N 128, K 16, D
overwritten) and commits it to an mbarrier; warp w reads TMEM lanes 32 w .. 32 w + 31 with tcgen05.ld.
"""
import tirx_kernels.tirx_lite as txl

MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"

@txl.kernel()
def tcgen05_tile(A: txl.Tensor((128, 16), "bfloat16"), B: txl.Tensor((128, 16), "bfloat16"),
                 D: txl.Tensor((128, 128), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=128))
    t, warp = txl.thread_id(), txl.warp_id()
    pool = txl.smem_pool()
    a_s, b_s = pool.alloc([4096], "uint8", align=128), pool.alloc([4096], "uint8", align=128)
    bar, slot = pool.alloc([1], "uint64", align=8), pool.alloc([1], "uint32", align=4)
    v = txl.alloc_local((4,), "uint32")
    for src, dst in ((A, a_s), (B, b_s)):
        for h in range(2):  # thread t copies row t, K columns 8 h .. 8 h + 7: one 16-byte core-matrix row
            txl.ptx.ld.global_.v4.b32(v[0], v[1], v[2], v[3], src.ptr_to([t, 8 * h]))
            txl.ptx.st.shared.v4.b32(dst.ptr_to([(t // 8) * 256 + h * 128 + (t % 8) * 16]), v[0], v[1], v[2], v[3])
    with txl.if_(warp == 0), txl.then_():
        with txl.if_(t == 0), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](txl.address_of(slot[0]), txl.uint32(128))
    txl.ptx["fence.proxy.async.shared::cta"]()  # the st.shared data becomes visible to the MMA
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    tmem = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(tmem, slot.ptr_to([0]))
    with txl.if_(t == 0), txl.then_():
        idesc = txl.alloc_local((1,), "uint32")
        txl.cuda.tcgen05.encode_instr_descriptor(txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16",
                                                 b_dtype="bfloat16", M=128, N=128, K=16, trans_a=False, trans_b=False, n_cta_groups=1)
        a_desc, b_desc = txl.SmemDescriptor(), txl.SmemDescriptor()
        a_desc.init(a_s.ptr_to([0]), ldo=8, sdo=16, swizzle=0)
        b_desc.init(b_s.ptr_to([0]), ldo=8, sdo=16, swizzle=0)
        txl.ptx[MMA](tmem, a_desc.desc, b_desc.desc, idesc[0], 0, 0, 0, 0, False)
        txl.ptx[COMMIT](bar.ptr_to([0]))
    txl.cuda.mbarrier_wait(bar.ptr_to([0]), 0)
    txl.ptx.tcgen05.fence__after_thread_sync()
    acc = txl.alloc_local((32,), "uint32")
    for c in range(4):  # TMEM address: lane in the upper 16 bits, column in the lower 16
        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
            *[acc[j] for j in range(32)], tmem + txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16)) + c * 32)
        txl.ptx.tcgen05.wait__ld.sync.aligned()
        for j in range(8):
            txl.ptx.st.global_.v4.b32(D.ptr_to([t, c * 32 + 4 * j]), *[acc[4 * j + i] for i in range(4)])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 0), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(128))
