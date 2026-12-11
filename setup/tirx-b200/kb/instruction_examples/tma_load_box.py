"""A TMA load (cp.async.bulk.tensor) of one 2-D box into shared memory, completed by an mbarrier.

The kernel encodes a tensor map over X [64, 64] FP32 (row-major, row stride 256 bytes, no swizzle)
with a box of 32 columns x 16 rows; dimensions, strides and box sizes are given innermost first.
One thread arms the barrier with the box's byte count (mbarrier.arrive.expect_tx) and issues the
load at coordinates (column 32, row 16), again innermost first. The copied bytes complete phase 0
of the barrier; every thread waits on it, then the box is copied from shared memory to Y, so
Y = X[16:32, 32:64].
"""
import tirx_kernels.tirx_lite as txl

TMA_LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
ROWS = 16
COLS = 32


@txl.kernel()
def tma_box(X: txl.Tensor((64, 64), "float32"), Y: txl.Tensor((ROWS, COLS), "float32")):
    x_map = txl.stack_alloca("tensormap", 1)
    txl.cu_tensor_map_encode_tiled(x_map, "float32", 2, X.data, 64, 64, 64 * 4, COLS, ROWS, 1, 1, 0, 0, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=128))
    pool = txl.smem_pool()
    box = pool.alloc([ROWS, COLS], "float32", align=128)
    bar = pool.alloc([1], "uint64", align=8)
    t = txl.thread_id()
    with txl.if_(t == 0), txl.then_():
        txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.cuda.cta_sync()
    with txl.if_(t == 0), txl.then_():
        txl.ptx.mbarrier.arrive.expect_tx.shared.b64(bar.ptr_to([0]), txl.uint32(ROWS * COLS * 4))
        txl.ptx[TMA_LOAD](box.ptr_to([0, 0]), txl.address_of(x_map), txl.cast(32, "int32"),
                          txl.cast(16, "int32"), bar.ptr_to([0]))
    txl.cuda.mbarrier_wait(bar.ptr_to([0]), 0)
    x = txl.local_scalar("float32")
    for i in range(ROWS * COLS // 128):
        e = t + 128 * i
        txl.ptx.ld.shared.f32(x, box.ptr_to([e // COLS, e % COLS]))
        txl.ptx.st.global_.f32(Y.ptr_to([e // COLS, e % COLS]), x)
