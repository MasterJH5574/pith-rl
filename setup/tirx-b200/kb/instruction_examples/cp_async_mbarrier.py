"""cp.async into shared memory, completed through an mbarrier.

Each of 64 threads copies one 16-byte chunk (4 floats) of X [256] into a shared buffer with
cp.async.ca.shared.global (copy size 16 and source size 16 bytes: a plain copy).
cp.async.mbarrier.arrive.noinc makes that thread's arrival on the barrier happen only once its
earlier cp.async copies have completed; the barrier was initialized for 64 arrivals, so phase 0
completes after every copy has landed. After mbarrier_wait on phase
0 any thread may read any chunk: thread t writes chunk 63 - t to Y, so Y is X with its 16-byte
chunks in reverse order.
"""
import tirx_kernels.tirx_lite as txl

THREADS = 64


@txl.kernel()
def cp_async_chunks(X: txl.Tensor((256,), "float32"), Y: txl.Tensor((256,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=THREADS))
    pool = txl.smem_pool()
    buffer = pool.alloc([256], "float32", align=16)
    bar = pool.alloc([1], "uint64", align=8)
    t = txl.thread_id()
    with txl.if_(t == 0), txl.then_():
        txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(THREADS))
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.cuda.cta_sync()
    txl.ptx["cp.async.ca.shared.global"](buffer.ptr_to([4 * t]), X.ptr_to([4 * t]), txl.uint32(16),
                                         txl.uint32(16))
    txl.ptx["cp.async.mbarrier.arrive.noinc.shared.b64"](bar.ptr_to([0]))
    txl.cuda.mbarrier_wait(bar.ptr_to([0]), 0)
    v = txl.alloc_local((4,), "float32")
    txl.ptx.ld.shared.v4.f32(v[0], v[1], v[2], v[3], buffer.ptr_to([4 * (THREADS - 1 - t)]))
    txl.ptx.st.global_.v4.f32(Y.ptr_to([4 * t]), v[0], v[1], v[2], v[3])
