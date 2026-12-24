"""Operator-only reference kernel for mla_decode; never exposed to rollout workspaces.

Written for the task: the library's MLA kernels are sparse (block indices), and FlashInfer's dense
batch MLA (include/flashinfer/attention/mla.cuh) defines the math, not the code. The instruction
sequence is rl/controls/gqa_causal_prefill.py's, after the FlashAttention-4 port of tirx_kernels:
TMA loads, S = Q K^T by tcgen05.mma kind::f16, one softmax thread per tensor-memory lane, BF16
weights written back with tcgen05.st, O += P V in tensor memory. One CTA per (sequence, half of the
512 output channels) runs all 128 heads: its Q tile [128, 576] stays in shared memory, and each half
page of the sequence (32 keys, [32, 576]) passes through a two-stage ring, read as K by Q K^T and,
its first 512 channels, as V by P V. No split over the cache length, no overlap of a tile's Q K^T
with the previous tile's softmax.
"""
import tirx_kernels.tirx_lite as txl

B = 16
H = 128
DC = 512
DP = 64
P = 576
PAGE = 64
MAXP = 64
KEYS = 32
GROUPS = 9
VDIM = 256
THREADS = 192
STAGES = 2
Q_BYTES = H * (DC + DP) * 2
K_BYTES = KEYS * (DC + DP) * 2
SCALE_LOG2 = 0.10411754627697264
NEG_INF = -3.0e38
S_COL = 0
P_COL = 32
O_COL = 64
TMEM_COLS = 512
TMA_3D = "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
TMA_2D = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
LD32 = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
ST16 = "tcgen05.st.sync.aligned.32x32b.x16.b32"
# kind::f16 instruction descriptors (PTX ISA): F32 accumulator (bit 4), BF16 A and B (bits 7, 10),
# N >> 3 at bits 17-22, M >> 4 at bits 24-28; PV also transposes B (bit 16: V is MN-major).
IDESC_QK = 0x8080490
IDESC_PV = 0x8410490


def wait(bar, phase):
    txl.cuda.mbarrier_wait(bar, phase)


def mma(col, a, b, idesc, accumulate):
    txl.ptx[MMA](col, a, b, txl.uint32(idesc), txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.uint32(0),
                 accumulate)


@txl.kernel()
def mla_decode(Q_NOPE: txl.Tensor((B, H, DC), "bfloat16"), Q_PE: txl.Tensor((B, H, DP), "bfloat16"),
               CKV: txl.Tensor((P, PAGE, DC), "bfloat16"), KPE: txl.Tensor((P, PAGE, DP), "bfloat16"),
               PAGE_TABLE: txl.Tensor((B, MAXP), "int32"), KV_LEN: txl.Tensor((B,), "int32"),
               O: txl.Tensor((B, H, DC), "bfloat16")):
    q_map = txl.stack_alloca("tensormap", 1)
    qp_map = txl.stack_alloca("tensormap", 1)
    k_map = txl.stack_alloca("tensormap", 1)
    kp_map = txl.stack_alloca("tensormap", 1)
    # Content channels as (64 channels, rows, 8 groups of 64): 1024 bytes per row, 128 per group.
    txl.cu_tensor_map_encode_tiled(q_map, "bfloat16", 3, Q_NOPE.data, 64, B * H, DC // 64, DC * 2, 128,
                                   64, H, DC // 64, 1, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(k_map, "bfloat16", 3, CKV.data, 64, P * PAGE, DC // 64, DC * 2, 128,
                                   64, KEYS, DC // 64, 1, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(qp_map, "bfloat16", 2, Q_PE.data, DP, B * H, DP * 2, DP, H, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(kp_map, "bfloat16", 2, KPE.data, DP, P * PAGE, DP * 2, DP, KEYS, 1, 1, 0, 3, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=B * (DC // VDIM), block=THREADS))

    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    b = cta // 2
    half = cta % 2
    n = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(n, KV_LEN.ptr_to([b]))
    ntiles = (n + KEYS - 1) // KEYS

    smem = txl.smem_pool()
    # The nine 64-channel groups one after the other, the positional one last.
    q_tile = smem.alloc((GROUPS * H, 64), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    k_tile = smem.alloc((STAGES, GROUPS * KEYS, 64), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    q_full = smem.alloc((1,), "uint64", align=8)
    k_full = smem.alloc((STAGES,), "uint64", align=8)
    k_empty = smem.alloc((STAGES,), "uint64", align=8)
    s_full = smem.alloc((1,), "uint64", align=8)
    p_full = smem.alloc((1,), "uint64", align=8)
    o_done = smem.alloc((1,), "uint64", align=8)
    tmem_slot = smem.alloc((1,), "uint32", align=4)
    smem.commit()

    with txl.if_(warp == 1), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            for bar in (q_full.ptr_to([0]), k_full.ptr_to([0]), k_full.ptr_to([1]), k_empty.ptr_to([0]),
                        k_empty.ptr_to([1]), s_full.ptr_to([0]), o_done.ptr_to([0])):
                txl.ptx.mbarrier.init.shared.b64(bar, txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(p_full.ptr_to([0]), txl.uint32(H))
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
        # Producer: Q once, then each half page of the sequence.
        with txl.if_(lane == 0), txl.then_():
            zero = txl.int32(0)
            page = txl.local_scalar("int32")
            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(q_full.ptr_to([0]), txl.uint32(Q_BYTES))
            txl.ptx[TMA_3D](q_tile.ptr_to(0, 0), txl.address_of(q_map), zero, txl.cast(b * H, "int32"), zero,
                            q_full.ptr_to([0]))
            txl.ptx[TMA_2D](q_tile.ptr_to(8 * H, 0), txl.address_of(qp_map), zero, txl.cast(b * H, "int32"),
                            q_full.ptr_to([0]))
            with txl.serial(ntiles) as it:
                stage = it % STAGES
                wait(k_empty.ptr_to([stage]), ((it // STAGES) & 1) ^ 1)
                txl.ptx.ld.global_.s32(page, PAGE_TABLE.ptr_to([b, it * KEYS // PAGE]))
                row = page * PAGE + it * KEYS % PAGE
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(k_full.ptr_to([stage]), txl.uint32(K_BYTES))
                txl.ptx[TMA_3D](k_tile[stage].ptr_to(0, 0), txl.address_of(k_map), zero, row, zero,
                                k_full.ptr_to([stage]))
                txl.ptx[TMA_2D](k_tile[stage].ptr_to(8 * KEYS, 0), txl.address_of(kp_map), zero, row,
                                k_full.ptr_to([stage]))

    with txl.if_(warp == 1), txl.then_():
        # MMA issuer: S = Q K^T of a tile, then, once its P is in tensor memory, O += P V.
        with txl.if_(lane == 0), txl.then_():
            q_desc = txl.SmemDescriptor()
            k_desc = txl.SmemDescriptor()
            v_desc = txl.SmemDescriptor()
            # Offsets in 16-byte units: a K step of 16 channels is +2 inside a group; the next group is 16 KiB
            # (Q) or 4 KiB (K) further; groups of eight rows are 1 KiB apart.
            q_desc.init(q_tile.ptr_to(0, 0), ldo=1024, sdo=64, swizzle=3)
            wait(q_full.ptr_to([0]), 0)
            txl.ptx.tcgen05.fence__after_thread_sync()
            with txl.serial(ntiles) as it:
                stage = it % STAGES
                wait(k_full.ptr_to([stage]), (it // STAGES) & 1)
                txl.ptx.tcgen05.fence__after_thread_sync()
                k_desc.init(k_tile[stage].ptr_to(0, 0), ldo=256, sdo=64, swizzle=3)
                for ki in range((DC + DP) // 16):
                    mma(tmem + txl.uint32(S_COL), q_desc.desc + txl.cast((ki % 4) * 2 + (ki // 4) * 1024, "uint64"),
                        k_desc.desc + txl.cast((ki % 4) * 2 + (ki // 4) * 256, "uint64"), IDESC_QK, ki != 0)
                txl.ptx[COMMIT](s_full.ptr_to([0]))
                wait(p_full.ptr_to([0]), it & 1)
                txl.ptx.tcgen05.fence__after_thread_sync()
                # MN-major V: the CTA's four 64-channel groups are 4 KiB apart; 16 keys are 2 KiB.
                v_desc.init(k_tile[stage].ptr_to(half * 4 * KEYS, 0), ldo=256, sdo=64, swizzle=3)
                for ki in range(KEYS // 16):
                    mma(tmem + txl.uint32(O_COL), tmem + txl.uint32(P_COL + ki * 8),
                        v_desc.desc + txl.cast(ki * 128, "uint64"), IDESC_PV, txl.Or(it > 0, ki > 0))
                txl.ptx[COMMIT](o_done.ptr_to([0]))
                txl.ptx[COMMIT](k_empty.ptr_to([stage]))

    with txl.if_(warp >= 2), txl.then_():
        # Softmax: thread = one head = one tensor-memory lane of its warp's quadrant.
        quadrant = warp % 4
        head = quadrant * 32 + lane
        lanes = txl.shift_left(txl.cast(quadrant * 32, "uint32"), txl.uint32(16))
        x = txl.alloc_local((KEYS,), "float32")
        packed = txl.alloc_local((KEYS // 2,), "uint32")
        o = txl.alloc_local((32,), "float32")
        ob = txl.alloc_local((16,), "uint32")
        m = txl.local_scalar("float32")
        m_new = txl.local_scalar("float32")
        alpha = txl.local_scalar("float32")
        total = txl.local_scalar("float32")
        txl.assign(m, txl.float32(NEG_INF))
        txl.assign(total, txl.float32(0))
        with txl.serial(ntiles) as it:
            wait(s_full.ptr_to([0]), it & 1)
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx[LD32](*[x[j] for j in range(KEYS)], tmem + lanes + txl.uint32(S_COL))
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            txl.assign(m_new, m)
            with txl.unroll(0, KEYS) as j:
                # Rows of the last page past the length get no weight.
                txl.assign(x[j], txl.Select(it * KEYS + j < n, x[j] * txl.float32(SCALE_LOG2), txl.float32(NEG_INF)))
                txl.assign(m_new, txl.max(m_new, x[j]))
            txl.ptx.ex2.approx.ftz.f32(alpha, m - m_new)
            txl.assign(m, m_new)
            txl.assign(total, total * alpha)
            with txl.unroll(0, KEYS) as j:
                txl.ptx.ex2.approx.ftz.f32(x[j], x[j] - m_new)
                txl.assign(total, total + x[j])
            with txl.unroll(0, KEYS // 2) as j:
                txl.ptx.cvt.rn.bf16x2.f32(packed[j], x[2 * j + 1], x[2 * j])
            # The previous P V must be done before P is overwritten and O rescaled.
            with txl.if_(it > 0), txl.then_():
                wait(o_done.ptr_to([0]), (it - 1) & 1)
                txl.ptx.tcgen05.fence__after_thread_sync()
                with txl.serial(VDIM // 32) as c:
                    txl.ptx[LD32](*[o[j] for j in range(32)], tmem + lanes + txl.cast(O_COL + c * 32, "uint32"))
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    with txl.unroll(0, 32) as j:
                        txl.assign(o[j], o[j] * alpha)
                    txl.ptx[ST16](tmem + lanes + txl.cast(O_COL + c * 32, "uint32"), *[o[j] for j in range(16)])
                    txl.ptx[ST16](tmem + lanes + txl.cast(O_COL + c * 32 + 16, "uint32"),
                                  *[o[16 + j] for j in range(16)])
            txl.ptx[ST16](tmem + lanes + txl.uint32(P_COL), *[packed[j] for j in range(16)])
            txl.ptx.tcgen05.wait__st.sync.aligned()
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.ptx.mbarrier.arrive.shared.b64(p_full.ptr_to([0]), txl.uint32(1))
        # Epilogue: O / total, BF16, straight to global memory.
        with txl.if_(ntiles > 0), txl.then_():
            wait(o_done.ptr_to([0]), (ntiles - 1) & 1)
        txl.ptx.tcgen05.fence__after_thread_sync()
        inverse = txl.local_scalar("float32")
        txl.assign(inverse, txl.float32(1) / total)
        with txl.serial(VDIM // 32) as c:
            txl.ptx[LD32](*[o[j] for j in range(32)], tmem + lanes + txl.cast(O_COL + c * 32, "uint32"))
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            with txl.unroll(0, 16) as j:
                txl.ptx.cvt.rn.bf16x2.f32(ob[j], o[2 * j + 1] * inverse, o[2 * j] * inverse)
            with txl.unroll(0, 4) as j:
                txl.ptx.st.global_.v4.b32(O.ptr_to([b, head, half * VDIM + c * 32 + j * 8]), ob[4 * j], ob[4 * j + 1],
                                          ob[4 * j + 2], ob[4 * j + 3])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 1), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TMEM_COLS))
