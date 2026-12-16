import tirx_kernels.tirx_lite as txl

S = 1024
HQ = 32
HKV = 8
D = 128
GROUP = 4
BLOCK = 128
QT = 8
THREADS = 192
STAGES = 2
TILE_BYTES = 32768
SCALE_LOG2 = 0.12751743074101903
NEG_INF = -3.0e38
S_COL = 0
P_COL = 128
O_COL = 256
TMEM_COLS = 512
TMA_LOAD = "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
LD32 = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
ST16 = "tcgen05.st.sync.aligned.32x32b.x16.b32"
IDESC_QK = 0x8200490
IDESC_PV = 0x8210490


def wait(bar, phase):
    txl.cuda.mbarrier_wait(bar, phase)


def issue_qk(it, tmem, q_desc, k_desc, k_tile, bars):
    k_full, k_empty, _, _, s_full, _, _ = bars
    stage = it % STAGES
    wait(k_full.ptr_to([stage]), (it // STAGES) & 1)
    txl.ptx.tcgen05.fence__after_thread_sync()
    k_desc.init(k_tile[stage].ptr_to(0, 0), ldo=1024, sdo=64, swizzle=3)
    for ki in range(D // 16):
        off = txl.cast((ki % 4) * 2 + (ki // 4) * 1024, "uint64")
        txl.ptx[MMA](tmem + txl.uint32(S_COL), q_desc.desc + off, k_desc.desc + off, txl.uint32(IDESC_QK),
                     txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.uint32(0), ki != 0)
    txl.ptx[COMMIT](s_full.ptr_to([0]))
    txl.ptx[COMMIT](k_empty.ptr_to([stage]))


def issue_pv(it, tmem, v_desc, v_tile, bars):
    _, _, v_full, v_empty, _, p_full, o_done = bars
    stage = it % STAGES
    wait(p_full.ptr_to([0]), it & 1)
    txl.ptx.tcgen05.fence__after_thread_sync()
    wait(v_full.ptr_to([stage]), (it // STAGES) & 1)
    v_desc.init(v_tile[stage].ptr_to(0, 0), ldo=1024, sdo=64, swizzle=3)
    for ki in range(BLOCK // 16):
        txl.ptx[MMA](tmem + txl.uint32(O_COL), tmem + txl.uint32(P_COL + ki * 8),
                     v_desc.desc + txl.cast(ki * 128, "uint64"), txl.uint32(IDESC_PV),
                     txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.Or(it > 0, ki > 0))
    txl.ptx[COMMIT](o_done.ptr_to([0]))
    txl.ptx[COMMIT](v_empty.ptr_to([stage]))


@txl.kernel()
def gqa_causal_prefill(Q: txl.Tensor((S, HQ, D), "bfloat16"), K: txl.Tensor((S, HKV, D), "bfloat16"),
                       V: txl.Tensor((S, HKV, D), "bfloat16"), O: txl.Tensor((S, HQ, D), "bfloat16")):
    q_map = txl.stack_alloca("tensormap", 1)
    k_map = txl.stack_alloca("tensormap", 1)
    v_map = txl.stack_alloca("tensormap", 1)
    txl.cu_tensor_map_encode_tiled(q_map, "bfloat16", 3, Q.data, 64, S, HQ * 2, HQ * D * 2, 128,
                                   64, BLOCK, 2, 1, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(k_map, "bfloat16", 3, K.data, 64, S, HKV * 2, HKV * D * 2, 128,
                                   64, BLOCK, 2, 1, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(v_map, "bfloat16", 3, V.data, 64, S, HKV * 2, HKV * D * 2, 128,
                                   64, BLOCK, 2, 1, 1, 1, 0, 3, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=QT * HQ, block=THREADS))

    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    qtile = cta // HQ
    head = cta % HQ
    group = head // GROUP
    q0 = qtile * BLOCK
    ntiles = qtile + 1
    first = 0

    smem = txl.smem_pool()
    q_tile = smem.alloc((BLOCK, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    k_tile = smem.alloc((STAGES, BLOCK, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    v_tile = smem.alloc((STAGES, BLOCK, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    q_full = smem.alloc((1,), "uint64", align=8)
    k_full = smem.alloc((STAGES,), "uint64", align=8)
    v_full = smem.alloc((STAGES,), "uint64", align=8)
    k_empty = smem.alloc((STAGES,), "uint64", align=8)
    v_empty = smem.alloc((STAGES,), "uint64", align=8)
    s_full = smem.alloc((1,), "uint64", align=8)
    p_full = smem.alloc((1,), "uint64", align=8)
    o_done = smem.alloc((1,), "uint64", align=8)
    tmem_slot = smem.alloc((1,), "uint32", align=4)
    smem.commit()

    with txl.if_(warp == 1), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(q_full.ptr_to([0]), txl.uint32(1))
            with txl.unroll(0, STAGES) as s:
                txl.ptx.mbarrier.init.shared.b64(k_full.ptr_to([s]), txl.uint32(1))
                txl.ptx.mbarrier.init.shared.b64(v_full.ptr_to([s]), txl.uint32(1))
                txl.ptx.mbarrier.init.shared.b64(k_empty.ptr_to([s]), txl.uint32(1))
                txl.ptx.mbarrier.init.shared.b64(v_empty.ptr_to([s]), txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(s_full.ptr_to([0]), txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(p_full.ptr_to([0]), txl.uint32(128))
            txl.ptx.mbarrier.init.shared.b64(o_done.ptr_to([0]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
            txl.address_of(tmem_slot[0]), txl.uint32(TMEM_COLS))
        txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    tmem = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(tmem, tmem_slot.ptr_to([0]))

    with txl.if_(warp == 0), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(q_full.ptr_to([0]), txl.uint32(TILE_BYTES))
            txl.ptx[TMA_LOAD](q_tile.ptr_to(0, 0), txl.address_of(q_map), txl.int32(0), txl.cast(q0, "int32"),
                              txl.cast(head * 2, "int32"), q_full.ptr_to([0]))
            with txl.serial(ntiles) as it:
                stage = it % STAGES
                phase = ((it // STAGES) & 1) ^ 1
                row = txl.cast((first + it) * BLOCK, "int32")
                wait(k_empty.ptr_to([stage]), phase)
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(k_full.ptr_to([stage]), txl.uint32(TILE_BYTES))
                txl.ptx[TMA_LOAD](k_tile[stage].ptr_to(0, 0), txl.address_of(k_map), txl.int32(0), row,
                                  txl.cast(group * 2, "int32"), k_full.ptr_to([stage]))
                wait(v_empty.ptr_to([stage]), phase)
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(v_full.ptr_to([stage]), txl.uint32(TILE_BYTES))
                txl.ptx[TMA_LOAD](v_tile[stage].ptr_to(0, 0), txl.address_of(v_map), txl.int32(0), row,
                                  txl.cast(group * 2, "int32"), v_full.ptr_to([stage]))

    with txl.if_(warp == 1), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            q_desc = txl.SmemDescriptor()
            k_desc = txl.SmemDescriptor()
            v_desc = txl.SmemDescriptor()
            q_desc.init(q_tile.ptr_to(0, 0), ldo=1024, sdo=64, swizzle=3)

            wait(q_full.ptr_to([0]), 0)
            txl.ptx.tcgen05.fence__after_thread_sync()
            bars = (k_full, k_empty, v_full, v_empty, s_full, p_full, o_done)
            issue_qk(0, tmem, q_desc, k_desc, k_tile, bars)
            with txl.serial(ntiles - 1) as i:
                issue_pv(i, tmem, v_desc, v_tile, bars)
                issue_qk(i + 1, tmem, q_desc, k_desc, k_tile, bars)
            issue_pv(ntiles - 1, tmem, v_desc, v_tile, bars)

    with txl.if_(warp >= 2), txl.then_():
        quadrant = warp % 4
        row = q0 + quadrant * 32 + lane
        lanes = txl.shift_left(txl.cast(quadrant * 32, "uint32"), txl.uint32(16))
        x = txl.alloc_local((BLOCK,), "float32")
        packed = txl.alloc_local((BLOCK // 2,), "uint32")
        o = txl.alloc_local((32,), "float32")
        ob = txl.alloc_local((16,), "uint32")
        m = txl.local_scalar("float32")
        m_new = txl.local_scalar("float32")
        m_use = txl.local_scalar("float32")
        alpha = txl.local_scalar("float32")
        total = txl.local_scalar("float32")
        txl.assign(m, txl.float32(NEG_INF))
        txl.assign(total, txl.float32(0))
        with txl.serial(ntiles) as it:
            key0 = (first + it) * BLOCK
            wait(s_full.ptr_to([0]), it & 1)
            txl.ptx.tcgen05.fence__after_thread_sync()
            with txl.unroll(0, BLOCK // 32) as c:
                txl.ptx[LD32](*[x[c * 32 + j] for j in range(32)],
                              tmem + lanes + txl.cast(S_COL + c * 32, "uint32"))
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            txl.assign(m_new, m)
            with txl.unroll(0, BLOCK) as j:
                key = key0 + j
                txl.assign(x[j], txl.Select(key <= row, x[j] * txl.float32(SCALE_LOG2),
                                            txl.float32(NEG_INF)))
                txl.assign(m_new, txl.max(m_new, x[j]))
            txl.assign(m_use, txl.Select(m_new > txl.float32(-1.0e38), m_new, txl.float32(0)))
            txl.ptx.ex2.approx.ftz.f32(alpha, m - m_use)
            txl.assign(m, m_new)
            txl.assign(total, total * alpha)
            with txl.unroll(0, BLOCK) as j:
                txl.ptx.ex2.approx.ftz.f32(x[j], x[j] - m_use)
                txl.assign(total, total + x[j])
            with txl.unroll(0, BLOCK // 2) as j:
                txl.ptx.cvt.rn.bf16x2.f32(packed[j], x[2 * j + 1], x[2 * j])
            with txl.if_(it > 0), txl.then_():
                wait(o_done.ptr_to([0]), (it - 1) & 1)
                txl.ptx.tcgen05.fence__after_thread_sync()
                with txl.serial(D // 32) as c:
                    txl.ptx[LD32](*[o[j] for j in range(32)], tmem + lanes + txl.cast(O_COL + c * 32, "uint32"))
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    with txl.unroll(0, 32) as j:
                        txl.assign(o[j], o[j] * alpha)
                    txl.ptx[ST16](tmem + lanes + txl.cast(O_COL + c * 32, "uint32"), *[o[j] for j in range(16)])
                    txl.ptx[ST16](tmem + lanes + txl.cast(O_COL + c * 32 + 16, "uint32"),
                                  *[o[16 + j] for j in range(16)])
            with txl.unroll(0, BLOCK // 32) as c:
                txl.ptx[ST16](tmem + lanes + txl.cast(P_COL + c * 16, "uint32"), *[packed[c * 16 + j] for j in range(16)])
            txl.ptx.tcgen05.wait__st.sync.aligned()
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.ptx.mbarrier.arrive.shared.b64(p_full.ptr_to([0]), txl.uint32(1))
        wait(o_done.ptr_to([0]), (ntiles - 1) & 1)
        txl.ptx.tcgen05.fence__after_thread_sync()
        inverse = txl.local_scalar("float32")
        txl.assign(inverse, txl.float32(1) / total)
        with txl.serial(D // 32) as c:
            txl.ptx[LD32](*[o[j] for j in range(32)], tmem + lanes + txl.cast(O_COL + c * 32, "uint32"))
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            with txl.unroll(0, 16) as j:
                txl.ptx.cvt.rn.bf16x2.f32(ob[j], o[2 * j + 1] * inverse, o[2 * j] * inverse)
            with txl.unroll(0, 4) as j:
                txl.ptx.st.global_.v4.b32(O.ptr_to([row, head, c * 32 + j * 8]), ob[4 * j], ob[4 * j + 1],
                                          ob[4 * j + 2], ob[4 * j + 3])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 1), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TMEM_COLS))
