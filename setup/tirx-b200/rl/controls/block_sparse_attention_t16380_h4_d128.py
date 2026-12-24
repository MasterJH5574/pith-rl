"""Operator-only reference kernel for block_sparse_attention; never exposed to rollout workspaces.

rl/controls/gqa_varlen_prefill.py's instruction sequence (its source is the FlashAttention-4 port of tirx_kernels)
over lists of key blocks: one CTA per (query block, head). A step takes the next two blocks of 64 keys on the list
into one 128-key tile, each half of a row by its own TMA load. An odd list ends with its last block twice, the second
time masked. Keys past the last token are masked, and rows past it are not written. An empty list writes zeros.

S is free again as soon as it is read, so P V of the last tile and S of the next one run while the softmax works.
The softmax keeps PARTS partial maxima and sums, and masks only the tiles that lack keys.
Shape t16380_h4_d128: 16380 tokens, 4 heads.
"""
import tirx_kernels.tirx_lite as txl

T = 16380
H = 4
D = 128
CAP = 2048
KB = 64
QN = (T + 127) // 128
BLOCK = 128
PARTS = 8
THREADS = 192
K_STAGES = 2
V_STAGES = 3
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
    """S = Q K^T for key tile `it` (8 MMAs of K = 16) once S of the tile before is read, then release its K stage."""
    k_full, k_empty, _, _, s_full, s_empty, _, _ = bars
    stage = it % K_STAGES
    wait(k_full.ptr_to([stage]), (it // K_STAGES) & 1)
    with txl.if_(it > 0), txl.then_():
        wait(s_empty.ptr_to([0]), (it - 1) & 1)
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
    _, _, v_full, v_empty, _, _, p_full, o_done = bars
    stage = it % V_STAGES
    wait(p_full.ptr_to([0]), it & 1)
    wait(v_full.ptr_to([stage]), (it // V_STAGES) & 1)
    txl.ptx.tcgen05.fence__after_thread_sync()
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
def block_sparse_attention(Q: txl.Tensor((T, H, D), "bfloat16"), K: txl.Tensor((T, H, D), "bfloat16"),
                           V: txl.Tensor((T, H, D), "bfloat16"), BLOCK_OFFSETS: txl.Tensor((QN + 1,), "int32"),
                           BLOCK_INDICES: txl.Tensor((CAP,), "int32"), O: txl.Tensor((T, H, D), "bfloat16")):
    q_map = txl.stack_alloca("tensormap", 1)
    k_map = txl.stack_alloca("tensormap", 1)
    v_map = txl.stack_alloca("tensormap", 1)
    # (64 dims, tokens, heads x 2 halves): strides H*D*2 bytes per token, 128 bytes per half. Tokens past T read 0.
    txl.cu_tensor_map_encode_tiled(q_map, "bfloat16", 3, Q.data, 64, T, H * 2, H * D * 2, 128,
                                   64, BLOCK, 2, 1, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(k_map, "bfloat16", 3, K.data, 64, T, H * 2, H * D * 2, 128,
                                   64, KB, 1, 1, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(v_map, "bfloat16", 3, V.data, 64, T, H * 2, H * D * 2, 128,
                                   64, KB, 1, 1, 1, 1, 0, 3, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=QN * H, block=THREADS))

    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    head = cta % H
    q0 = cta // H * BLOCK
    begin = txl.local_scalar("int32")
    end = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(begin, BLOCK_OFFSETS.ptr_to([cta // H]))
    txl.ptx.ld.global_.s32(end, BLOCK_OFFSETS.ptr_to([cta // H + 1]))
    steps = (end - begin + 1) // 2

    def listed(it, slot):
        """The block in half `slot` of step `it`, the last one again past the end of the list."""
        block = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(block, BLOCK_INDICES.ptr_to([txl.min(begin + it * 2 + slot, end - 1)]))
        return block

    smem = txl.smem_pool()
    q_tile = smem.alloc((BLOCK, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    k_tile = smem.alloc((K_STAGES, BLOCK, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    v_tile = smem.alloc((V_STAGES, BLOCK, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    q_full = smem.alloc((1,), "uint64", align=8)
    k_full = smem.alloc((K_STAGES,), "uint64", align=8)
    v_full = smem.alloc((V_STAGES,), "uint64", align=8)
    k_empty = smem.alloc((K_STAGES,), "uint64", align=8)
    v_empty = smem.alloc((V_STAGES,), "uint64", align=8)
    s_full = smem.alloc((1,), "uint64", align=8)
    s_empty = smem.alloc((1,), "uint64", align=8)
    p_full = smem.alloc((1,), "uint64", align=8)
    o_done = smem.alloc((1,), "uint64", align=8)
    tmem_slot = smem.alloc((1,), "uint32", align=4)
    smem.commit()

    with txl.if_(warp == 1), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(q_full.ptr_to([0]), txl.uint32(1))
            for stages, bars in ((K_STAGES, (k_full, k_empty)), (V_STAGES, (v_full, v_empty)), (1, (s_full, o_done))):
                for stage in range(stages):
                    for bar in bars:
                        txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([stage]), txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(s_empty.ptr_to([0]), txl.uint32(128))
            txl.ptx.mbarrier.init.shared.b64(p_full.ptr_to([0]), txl.uint32(128))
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
        # Producer: Q once, then K and V of each step through their rings.
        with txl.if_(txl.And(lane == 0, steps > 0)), txl.then_():
            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(q_full.ptr_to([0]), txl.uint32(TILE_BYTES))
            txl.ptx[TMA_LOAD](q_tile.ptr_to(0, 0), txl.address_of(q_map), txl.int32(0), txl.cast(q0, "int32"),
                              txl.cast(head * 2, "int32"), q_full.ptr_to([0]))
            with txl.serial(steps) as it:
                rows = [txl.local_scalar("int32", init=listed(it, slot) * KB) for slot in range(2)]
                for stages, tile, tensor_map, full, empty in ((K_STAGES, k_tile, k_map, k_full, k_empty),
                                                              (V_STAGES, v_tile, v_map, v_full, v_empty)):
                    stage = it % stages
                    wait(empty.ptr_to([stage]), ((it // stages) & 1) ^ 1)
                    txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([stage]), txl.uint32(TILE_BYTES))
                    for slot in range(2):
                        for half in range(2):
                            txl.ptx[TMA_LOAD](tile[stage].ptr_to(slot * KB, half * 64), txl.address_of(tensor_map),
                                              txl.int32(0), rows[slot], txl.cast(head * 2 + half, "int32"),
                                              full.ptr_to([stage]))

    with txl.if_(warp == 1), txl.then_():
        # MMA issuer: S of a tile as soon as the softmax has read the one before, then O += P V of that one.
        with txl.if_(txl.And(lane == 0, steps > 0)), txl.then_():
            q_desc = txl.SmemDescriptor()
            k_desc = txl.SmemDescriptor()
            v_desc = txl.SmemDescriptor()
            # K-major 128B-swizzled [128, 128] tiles: two 64-column halves 16 KiB apart (16-byte
            # units: K step of 16 = +2 inside a half, +1024 to the next half); 8-row groups 1 KiB.
            q_desc.init(q_tile.ptr_to(0, 0), ldo=1024, sdo=64, swizzle=3)

            wait(q_full.ptr_to([0]), 0)
            txl.ptx.tcgen05.fence__after_thread_sync()
            bars = (k_full, k_empty, v_full, v_empty, s_full, s_empty, p_full, o_done)
            issue_qk(0, tmem, q_desc, k_desc, k_tile, bars)
            with txl.serial(steps - 1) as i:
                issue_qk(i + 1, tmem, q_desc, k_desc, k_tile, bars)
                issue_pv(i, tmem, v_desc, v_tile, bars)
            issue_pv(steps - 1, tmem, v_desc, v_tile, bars)

    with txl.if_(warp >= 2), txl.then_():
        # Softmax: thread = one query row = one tensor-memory lane of its warp's quadrant.
        quadrant = warp % 4
        row = q0 + quadrant * 32 + lane
        lanes = txl.shift_left(txl.cast(quadrant * 32, "uint32"), txl.uint32(16))
        x = txl.alloc_local((BLOCK,), "float32")
        packed = txl.alloc_local((BLOCK // 2,), "uint32")
        o = txl.alloc_local((D,), "float32")
        ob = txl.alloc_local((16,), "uint32")
        m = txl.local_scalar("float32")
        m_new = txl.local_scalar("float32")
        part = txl.alloc_local((PARTS,), "float32")

        def join(combine):
            """The PARTS partial results as one."""
            parts = [part[j] for j in range(PARTS)]
            while len(parts) > 1:
                parts = [combine(a, b) for a, b in zip(parts[::2], parts[1::2])]
            return parts[0]

        alpha = txl.local_scalar("float32")
        total = txl.local_scalar("float32")
        txl.assign(m, txl.float32(NEG_INF))
        txl.assign(total, txl.float32(0))
        with txl.serial(steps) as it:
            # The keys of each half that count: none of a block taken twice, and only those before T.
            keys = [txl.local_scalar("int32", init=txl.Select(begin + it * 2 + slot < end, T - listed(it, slot) * KB,
                                                              txl.int32(0))) for slot in range(2)]
            wait(s_full.ptr_to([0]), it & 1)
            txl.ptx.tcgen05.fence__after_thread_sync()
            with txl.unroll(0, BLOCK // 32) as c:
                txl.ptx[LD32](*[x[c * 32 + j] for j in range(32)],
                              tmem + lanes + txl.cast(S_COL + c * 32, "uint32"))
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.ptx.mbarrier.arrive.shared.b64(s_empty.ptr_to([0]), txl.uint32(1))
            with txl.if_(txl.min(keys[0], keys[1]) < KB), txl.then_():
                with txl.unroll(0, BLOCK) as j:
                    txl.assign(x[j], txl.Select(j % KB < txl.Select(j < KB, keys[0], keys[1]), x[j],
                                                    txl.float32(NEG_INF)))
            for j in range(BLOCK):
                txl.assign(part[j % PARTS], x[j] if j < PARTS else txl.max(part[j % PARTS], x[j]))
            txl.assign(m_new, txl.max(m, join(txl.max) * txl.float32(SCALE_LOG2)))
            txl.ptx.ex2.approx.ftz.f32(alpha, m - m_new)
            txl.assign(m, m_new)
            for j in range(BLOCK):
                txl.ptx.fma.rn.f32(x[j], x[j], txl.float32(SCALE_LOG2), -m)
                txl.ptx.ex2.approx.ftz.f32(x[j], x[j])
                txl.assign(part[j % PARTS], x[j] if j < PARTS else part[j % PARTS] + x[j])
            txl.assign(total, total * alpha + join(lambda a, b: a + b))
            with txl.unroll(0, BLOCK // 2) as j:
                txl.ptx.cvt.rn.bf16x2.f32(packed[j], x[2 * j + 1], x[2 * j])
            # The previous P V must be done before P is overwritten and O rescaled.
            with txl.if_(it > 0), txl.then_():
                wait(o_done.ptr_to([0]), (it - 1) & 1)
                txl.ptx.tcgen05.fence__after_thread_sync()
                with txl.unroll(0, D // 32) as c:
                    txl.ptx[LD32](*[o[c * 32 + j] for j in range(32)],
                                  tmem + lanes + txl.cast(O_COL + c * 32, "uint32"))
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                with txl.unroll(0, D) as j:
                    txl.assign(o[j], o[j] * alpha)
                with txl.unroll(0, D // 16) as c:
                    txl.ptx[ST16](tmem + lanes + txl.cast(O_COL + c * 16, "uint32"),
                                  *[o[c * 16 + j] for j in range(16)])
            with txl.unroll(0, BLOCK // 32) as c:
                txl.ptx[ST16](tmem + lanes + txl.cast(P_COL + c * 16, "uint32"),
                              *[packed[c * 16 + j] for j in range(16)])
            txl.ptx.tcgen05.wait__st.sync.aligned()
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.ptx.mbarrier.arrive.shared.b64(p_full.ptr_to([0]), txl.uint32(1))
        # Epilogue: O / total, BF16, straight to global memory (256 contiguous bytes per row).
        inverse = txl.local_scalar("float32", init=txl.float32(1) / total)
        with txl.if_(steps > 0), txl.then_():
            wait(o_done.ptr_to([0]), (steps - 1) & 1)
            txl.ptx.tcgen05.fence__after_thread_sync()
        with txl.serial(D // 32) as c:
            with txl.if_(steps > 0):
                with txl.then_():
                    txl.ptx[LD32](*[o[j] for j in range(32)], tmem + lanes + txl.cast(O_COL + c * 32, "uint32"))
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    with txl.unroll(0, 16) as j:
                        txl.ptx.cvt.rn.bf16x2.f32(ob[j], o[2 * j + 1] * inverse, o[2 * j] * inverse)
                with txl.else_():
                    with txl.unroll(0, 16) as j:
                        txl.assign(ob[j], txl.uint32(0))
            with txl.if_(row < T), txl.then_():
                with txl.unroll(0, 4) as j:
                    txl.ptx.st.global_.v4.b32(O.ptr_to([row, head, c * 32 + j * 8]), ob[4 * j], ob[4 * j + 1],
                                              ob[4 * j + 2], ob[4 * j + 3])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 1), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TMEM_COLS))
