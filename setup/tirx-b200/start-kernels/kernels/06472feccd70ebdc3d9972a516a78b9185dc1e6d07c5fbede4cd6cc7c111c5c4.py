import tirx_kernels.tirx_lite as txl

_IDESC = 0x8200490
_MMA = "tcgen05.mma.cta_group::1.kind::f16"
_COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
_TMA_LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
_STAGES = 4
_KT = 64
_STAGE_BYTES = 128 * _KT * 2 * 2


@txl.kernel()
def gemm_mlp(A: txl.Tensor((256, 4096), "bfloat16"),
             B: txl.Tensor((8192, 4096), "bfloat16"),
             C: txl.Tensor((256, 8192), "bfloat16")):
    a_map = txl.stack_alloca("tensormap", 1)
    b_map = txl.stack_alloca("tensormap", 1)
    txl.cu_tensor_map_encode_tiled(a_map, "bfloat16", 2, A.data, 4096, 256, 8192, _KT, 128, 1, 1, 0, 3, 0, 0)
    txl.cu_tensor_map_encode_tiled(b_map, "bfloat16", 2, B.data, 4096, 8192, 8192, _KT, 128, 1, 1, 0, 3, 0, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=128, block=128))
    t = txl.thread_id()
    warp = txl.warp_id()
    cta = txl.cta_id()
    m0 = (cta // 64) * 128
    n0 = (cta % 64) * 128

    pool = txl.smem_pool()
    a_t = pool.alloc([_STAGES, 128, _KT], "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
    b_t = pool.alloc([_STAGES, 128, _KT], "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
    full = pool.alloc([_STAGES], "uint64", align=8)
    empty = pool.alloc([_STAGES], "uint64", align=8)
    done = pool.alloc([1], "uint64", align=8)
    slot = pool.alloc([1], "uint32", align=4)

    with txl.if_(t == 0), txl.then_():
        for s in range(_STAGES):
            txl.ptx.mbarrier.init.shared.b64(full.ptr_to([s]), txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(empty.ptr_to([s]), txl.uint32(1))
        txl.ptx.mbarrier.init.shared.b64(done.ptr_to([0]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
    with txl.if_(warp == 0), txl.then_():
        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](txl.address_of(slot[0]), txl.uint32(128))
    txl.ptx["fence.proxy.async.shared::cta"]()
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    tmem = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(tmem, slot.ptr_to([0]))

    def fill(j):
        s = j % _STAGES
        txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([s]), txl.uint32(_STAGE_BYTES))
        txl.ptx[_TMA_LOAD](a_t[s].ptr_to(0, 0), txl.address_of(a_map),
                           txl.cast(j * _KT, "int32"), txl.cast(m0, "int32"), full.ptr_to([s]))
        txl.ptx[_TMA_LOAD](b_t[s].ptr_to(0, 0), txl.address_of(b_map),
                           txl.cast(j * _KT, "int32"), txl.cast(n0, "int32"), full.ptr_to([s]))

    with txl.if_(t == 0), txl.then_():
        fill(0)
        fill(1)
        fill(2)
    with txl.if_(t == 0), txl.then_():
        txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([3]), txl.uint32(_STAGE_BYTES))
        txl.ptx[_TMA_LOAD](a_t[3].ptr_to(0, 0), txl.address_of(a_map),
                           txl.cast(3 * _KT, "int32"), txl.cast(m0, "int32"), full.ptr_to([3]))
        txl.ptx[_TMA_LOAD](b_t[3].ptr_to(0, 0), txl.address_of(b_map),
                           txl.cast(3 * _KT, "int32"), txl.cast(n0, "int32"), full.ptr_to([3]))
        txl.cuda.mbarrier_wait(full.ptr_to([0]), 0)
        txl.idioms.mma_chain(_MMA, tmem, a=a_t[0], b=b_t[0], idesc=_IDESC,
                             pred=None, accumulate=False, guard="pred")
        txl.ptx[_COMMIT](empty.ptr_to([0]))

    with txl.serial(1, 64) as i:
        with txl.if_(t == 0), txl.then_():
            with txl.if_((i + 3) < 64), txl.then_():
                txl.cuda.mbarrier_wait(empty.ptr_to([(i + 3) % _STAGES]), ((i - 1) // _STAGES) % 2)
                fill(i + 3)
            txl.cuda.mbarrier_wait(full.ptr_to([i % _STAGES]), (i // _STAGES) % 2)
            txl.idioms.mma_chain(_MMA, tmem, a=a_t[i % _STAGES], b=b_t[i % _STAGES], idesc=_IDESC,
                                 pred=None, accumulate=True, guard="pred")
            txl.ptx[_COMMIT](empty.ptr_to([i % _STAGES]))

    with txl.if_(t == 0), txl.then_():
        txl.ptx[_COMMIT](done.ptr_to([0]))
    txl.cuda.mbarrier_wait(done.ptr_to([0]), 0)
    txl.ptx.tcgen05.fence__after_thread_sync()
    lane = txl.lane_id()
    acc = txl.alloc_local((32,), "float32")
    b16 = txl.alloc_local((16,), "uint32")
    for j in range(32):
        txl.assign(acc[j], txl.float32(0))
    for j in range(16):
        txl.assign(b16[j], txl.uint32(0))
    for c in range(4):
        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
            *[acc[j] for j in range(32)],
            tmem + c * 32)
        txl.ptx.tcgen05.wait__ld.sync.aligned()
        for h in range(16):
            txl.ptx.cvt.rn.bf16x2.f32(b16[h], acc[2 * h + 1], acc[2 * h])
        for h in range(4):
            txl.ptx.st.global_.v4.b32(C.ptr_to([m0 + warp * 32 + lane, n0 + c * 32 + 8 * h]),
                                      b16[4 * h], b16[4 * h + 1], b16[4 * h + 2], b16[4 * h + 3])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 0), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(128))
