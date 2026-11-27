"""Operator-only reference kernel for gqa_window_attention; never exposed to rollout workspaces.

Written for the task (the row has no tirx_kernels source) after the instruction sequence of the
public FlashAttention-4 port in tirx_kernels 0.1.3, ported/flashattention/flash_attention4.py:
128B-swizzled TMA loads of Q, K and V over 3-D maps whose middle dimension splits the 128-wide
head into two 64-element halves (its q_map/k_map/v_map), S = Q K^T by tcgen05.mma kind::f16 into
tensor memory (both operands K-major), one softmax thread per tensor-memory lane reading its row
with tcgen05.ld 32x32b, exp2 of log2e-scaled scores, BF16 weights P written back to tensor memory
with tcgen05.st and consumed as the A operand of O += P V (the ts form, V MN-major), O rescaled
in tensor memory by each key tile's correction factor, and an epilogue dividing by the row sum.
Simplified for a control: one CTA per (128 query rows, query head), no warp-specialized overlap
of QK^T with the softmax (each tile's QK^T waits for the previous tile's P), no GQA packing, no
LPT scheduler, no exp2 emulation, O stored straight from registers to global memory. The
sliding window takes the three key tiles max(0, t-2)..t of query tile t, masked per element.
"""
import tirx_kernels.tirx_lite as txl

S = 8192
HQ = 8
HKV = 2
D = 128
W = 256
GROUP = 4
BLOCK = 128
QT = 64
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
# kind::f16 instruction descriptors (PTX ISA): F32 accumulator (bit 4), BF16 A and B (bits 7, 10),
# N >> 3 at bits 17-22, M >> 4 at bits 24-28; PV also transposes B (bit 16: V is MN-major).
IDESC_QK = 0x8200490
IDESC_PV = 0x8210490


def wait(bar, phase):
    txl.cuda.mbarrier_wait(bar, phase)


def issue_qk(it, tmem, q_desc, k_desc, k_tile, bars):
    """S = Q K^T for key tile `it` (8 MMAs of K = 16), then release its K stage."""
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
    """O += P V for key tile `it` once its P is in tensor memory, then release its V stage."""
    _, _, v_full, v_empty, _, p_full, o_done = bars
    stage = it % STAGES
    wait(p_full.ptr_to([0]), it & 1)
    txl.ptx.tcgen05.fence__after_thread_sync()
    wait(v_full.ptr_to([stage]), (it // STAGES) & 1)
    # MN-major V: 64-wide N halves 16 KiB apart (LBO), 8-key groups 1 KiB (SBO); a K step of 16
    # keys is 16 rows of 128 B (+128 in 16-byte units).
    v_desc.init(v_tile[stage].ptr_to(0, 0), ldo=1024, sdo=64, swizzle=3)
    for ki in range(BLOCK // 16):
        txl.ptx[MMA](tmem + txl.uint32(O_COL), tmem + txl.uint32(P_COL + ki * 8),
                     v_desc.desc + txl.cast(ki * 128, "uint64"), txl.uint32(IDESC_PV),
                     txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.Or(it > 0, ki > 0))
    txl.ptx[COMMIT](o_done.ptr_to([0]))
    txl.ptx[COMMIT](v_empty.ptr_to([stage]))


@txl.kernel()
def gqa_window_attention(Q: txl.Tensor((S, HQ, D), "bfloat16"), K: txl.Tensor((S, HKV, D), "bfloat16"),
                         V: txl.Tensor((S, HKV, D), "bfloat16"), O: txl.Tensor((S, HQ, D), "bfloat16")):
    q_map = txl.stack_alloca("tensormap", 1)
    k_map = txl.stack_alloca("tensormap", 1)
    v_map = txl.stack_alloca("tensormap", 1)
    # (64 dims, positions, heads x 2 halves): strides H*D*2 bytes per position, 128 bytes per half.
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
    # Key tiles max(0, t-2) .. t cover positions q0-255 .. q0+127.
    ntiles = txl.min(qtile, 2) + 1
    first = qtile - ntiles + 1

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
        # Producer: Q once, then K and V of each key tile through two-stage rings.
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
        # MMA issuer: S = Q K^T for a tile once the previous tile's P is in tensor memory, and
        # O += P V for that previous tile first.
        with txl.if_(lane == 0), txl.then_():
            q_desc = txl.SmemDescriptor()
            k_desc = txl.SmemDescriptor()
            v_desc = txl.SmemDescriptor()
            # K-major 128B-swizzled [128, 128] tiles: two 64-column halves 16 KiB apart (16-byte
            # units: K step of 16 = +2 inside a half, +1024 to the next half); 8-row groups 1 KiB.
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
        # Softmax: thread = one query row = one tensor-memory lane of its warp's quadrant.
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
                txl.assign(x[j], txl.Select(txl.And(key <= row, key > row - W), x[j] * txl.float32(SCALE_LOG2),
                                            txl.float32(NEG_INF)))
                txl.assign(m_new, txl.max(m_new, x[j]))
            # A tile with no allowed key for this row leaves the maximum at NEG_INF: its weights are 0.
            txl.assign(m_use, txl.Select(m_new > txl.float32(-1.0e38), m_new, txl.float32(0)))
            txl.ptx.ex2.approx.ftz.f32(alpha, m - m_use)
            txl.assign(m, m_new)
            txl.assign(total, total * alpha)
            with txl.unroll(0, BLOCK) as j:
                txl.ptx.ex2.approx.ftz.f32(x[j], x[j] - m_use)
                txl.assign(total, total + x[j])
            with txl.unroll(0, BLOCK // 2) as j:
                txl.ptx.cvt.rn.bf16x2.f32(packed[j], x[2 * j + 1], x[2 * j])
            # The previous P.V must be done before P is overwritten and O rescaled.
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
        # Epilogue: O / total, BF16, straight to global memory (256 contiguous bytes per row).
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
