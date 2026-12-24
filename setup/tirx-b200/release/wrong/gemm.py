"""Operator-only reference kernel for gemm; never exposed to rollout workspaces.

The trusted 128x128x128 timing reference of the judge, setup/tirx-b200/native_reference.py,
unchanged below this docstring: an inline native kernel under the same source contract as any
submission (no public factory import).
"""
from tvm_tirx.script import tirx as T
from tvm_tirx.backend.cuda.lang import SMEMPool
from tvm_tirx.backend.cuda.layout import mma_shared_layout

@T.function
def gemm(A: T.Tensor((128, 128), "bfloat16"), B: T.Tensor((128, 128), "bfloat16"), C: T.Tensor((128, 128), "bfloat16")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))
    warp = T.cuda.warp_id()
    tid = T.cuda.thread_idx("x")
    pool = SMEMPool()
    addr = pool.alloc((1,), "uint32")
    bar = pool.alloc((1,), "uint64", align=8)
    pool.move_base_to(1024)
    As = pool.alloc((128, 128), "bfloat16", layout=mma_shared_layout("bfloat16", 3, (128, 128)))
    Bs = pool.alloc((128, 128), "bfloat16", layout=mma_shared_layout("bfloat16", 3, (128, 128)))
    pool.commit()
    if tid == 0:
        T.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), T.uint32(1))
    if warp == 0:
        T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(addr.ptr_to([0]), T.uint32(128))
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    for k in T.serial(128):
        As[tid, k] = A[tid, k]
        Bs[tid, k] = B[tid, k]
    T.ptx.fence.proxy.async_.shared__cta()
    T.cuda.cta_sync()
    da = T.alloc_local((1,), "uint64")
    db = T.alloc_local((1,), "uint64")
    di = T.alloc_local((1,), "uint32")
    if tid == 0:
        T.cuda.tcgen05.encode_matrix_descriptor(da.ptr_to([0]), As.ptr_to([0, 0]), ldo=1024, sdo=64, swizzle=3)
        T.cuda.tcgen05.encode_matrix_descriptor(db.ptr_to([0]), Bs.ptr_to([0, 0]), ldo=1024, sdo=64, swizzle=3)
        T.cuda.tcgen05.encode_instr_descriptor(di.ptr_to([0]), d_dtype="float32", a_dtype="bfloat16", b_dtype="bfloat16", M=128, N=128, K=16, trans_a=False, trans_b=False, n_cta_groups=1)
    for ko in T.serial(2):
        if tid == 0:
            for ki in T.unroll(4):
                T.ptx["tcgen05.mma.cta_group::1.kind::f16"](addr[0], da[0] + T.cast(ko * 1024 + ki * 2, "uint64"), db[0] + T.cast(ko * 1024 + ki * 2, "uint64"), di[0], 0, 0, 0, 0, T.ptx.pred(ko * 4 + ki > 0))
            T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(bar.ptr_to([0]))
        T.cuda.mbarrier_wait(bar.ptr_to([0]), ko % 2)
        T.cuda.cta_sync()
    T.ptx.tcgen05.fence__after_thread_sync()
    out = T.alloc_local((1,), "uint32")
    for n in T.serial(128):
        T.ptx["tcgen05.ld.sync.aligned.32x32b.x1.b32"](out[0], addr[0] + T.uint32(warp * 32 * 65536 + n))
        T.ptx.tcgen05.wait__ld.sync.aligned()
        C[tid, n] = T.cast(T.reinterpret(out[0], ty=T.float32) * T.float32(2.0), "bfloat16")
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
        T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(addr[0], T.uint32(128))
