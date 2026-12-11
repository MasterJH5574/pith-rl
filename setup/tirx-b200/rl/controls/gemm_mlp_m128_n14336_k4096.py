"""Operator-only reference kernel for shape m128_n14336_k4096 of gemm_mlp (Llama 3.1 8B: the MLP gate
(or up) projection, hidden 4096 to intermediate 14336, of a 128-token chunk); never exposed to
rollout workspaces. rl/controls/gemm_mlp.py with this shape's constants; its docstring follows.

Operator-only reference kernel for gemm_mlp (256x8192x4096); never exposed to rollout workspaces.

Adapted from the public TK kernel tirx_kernels 0.1.3 gemm/fp16_bf16_gemm.py (the GEMM
task's judge baseline, zoo_reference.py), keeping its instruction sequence: TMA loads of K-major BF16
A/B tiles (64 K, 128B swizzle) completing on a full mbarrier, tcgen05.mma kind::f16 with an FP32
accumulator in tensor memory (K=16 per MMA, the descriptor advanced 32 bytes per step),
tcgen05.commit to free a stage and to publish the accumulator, and a tcgen05.ld 32x32b epilogue
converting pairs with cvt.rn.bf16x2.f32.
Changes for the task contract (entry gemm_mlp(A, B, C)): no 2-CTA cluster, no CLC persistent
scheduler and no TMA store: one CTA per 128x128 output tile (UMMA M=128, N=128, cta_group::1),
a 4-stage pipeline, and BF16 rows stored straight to global memory.
"""
import tirx_kernels.tirx_lite as txl

M = 128
N = 14336
K = 4096
BM = 128
BN = 128
BK = 64
KT = 64
NT = 112
STAGES = 4
THREADS = 192
STAGE_BYTES = 32768
TMEM_COLS = 128
TMA_LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"


@txl.kernel()
def gemm_mlp(A: txl.Tensor((M, K), "bfloat16"), B: txl.Tensor((N, K), "bfloat16"), C: txl.Tensor((M, N), "bfloat16")):
    a_map = txl.stack_alloca("tensormap", 1)
    b_map = txl.stack_alloca("tensormap", 1)
    # 2-D maps: inner K (row stride 2K bytes), boxes of 64 K x 128 rows, 128B swizzle.
    txl.cu_tensor_map_encode_tiled(a_map, "bfloat16", 2, A.data, K, M, K * 2, BK, BM, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(b_map, "bfloat16", 2, B.data, K, N, K * 2, BK, BN, 1, 1, 0, 3, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(M // BM) * NT, block=THREADS))

    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    m0 = (cta // NT) * BM
    n0 = (cta % NT) * BN

    smem = txl.smem_pool()
    a_tile = smem.alloc((STAGES, BM, BK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    b_tile = smem.alloc((STAGES, BN, BK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    full = smem.alloc((STAGES,), "uint64", align=8)
    empty = smem.alloc((STAGES,), "uint64", align=8)
    done = smem.alloc((1,), "uint64", align=8)
    tmem_slot = smem.alloc((1,), "uint32", align=4)
    smem.commit()

    with txl.if_(warp == 1), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            with txl.unroll(0, STAGES) as s:
                txl.ptx.mbarrier.init.shared.b64(full.ptr_to([s]), txl.uint32(1))
                txl.ptx.mbarrier.init.shared.b64(empty.ptr_to([s]), txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(done.ptr_to([0]), txl.uint32(1))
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
        # Producer: one lane issues both TMA loads of a stage once the MMA has freed it.
        with txl.serial(KT) as kb:
            stage = kb % STAGES
            txl.cuda.mbarrier_wait(empty.ptr_to([stage]), ((kb // STAGES) & 1) ^ 1)
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([stage]), txl.uint32(STAGE_BYTES))
                txl.ptx[TMA_LOAD](a_tile[stage].ptr_to(0, 0), txl.address_of(a_map),
                                  txl.cast(kb * BK, "int32"), txl.cast(m0, "int32"), full.ptr_to([stage]))
                txl.ptx[TMA_LOAD](b_tile[stage].ptr_to(0, 0), txl.address_of(b_map),
                                  txl.cast(kb * BK, "int32"), txl.cast(n0, "int32"), full.ptr_to([stage]))

    with txl.if_(warp == 1), txl.then_():
        # MMA issuer: one elected lane issues four K=16 MMAs per stage.
        elected = txl.local_scalar("uint32")
        elected_lane = txl.local_scalar("uint32")
        txl.ptx.elect_sync(elected_lane, elected, txl.uint32(0xFFFFFFFF))
        idesc = txl.alloc_local((1,), "uint32")
        txl.cuda.tcgen05.encode_instr_descriptor(txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16",
                                                 b_dtype="bfloat16", M=BM, N=BN, K=16, trans_a=False,
                                                 trans_b=False, n_cta_groups=1)
        a_desc = txl.SmemDescriptor()
        b_desc = txl.SmemDescriptor()
        with txl.serial(KT) as kb:
            stage = kb % STAGES
            txl.cuda.mbarrier_wait(full.ptr_to([stage]), (kb // STAGES) & 1)
            txl.ptx.tcgen05.fence__after_thread_sync()
            # K-major 128B-swizzled tiles: 8-row core groups 1024 B apart (SBO 64 x 16 B).
            a_desc.init(a_tile[stage].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            b_desc.init(b_tile[stage].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            with txl.unroll(0, BK // 16) as ki:
                # One K=16 step is 32 bytes inside the swizzle atom: +2 in 16-byte units.
                txl.ptx[MMA](tmem, a_desc.desc + txl.cast(2 * ki, "uint64"), b_desc.desc + txl.cast(2 * ki, "uint64"),
                             idesc[0], 0, 0, 0, 0, txl.Or(ki > 0, kb > 0), pred=elected)
            txl.ptx[COMMIT](empty.ptr_to([stage]), pred=elected)
        txl.ptx[COMMIT](done.ptr_to([0]), pred=elected)

    with txl.if_(warp >= 2), txl.then_():
        # Epilogue: warp w reads TMEM lanes 32 (w % 4) .. +31, one output row per thread.
        quadrant = warp % 4
        row = m0 + quadrant * 32 + lane
        acc = txl.alloc_local((32,), "uint32")
        packed = txl.alloc_local((16,), "uint32")
        txl.cuda.mbarrier_wait(done.ptr_to([0]), 0)
        txl.ptx.tcgen05.fence__after_thread_sync()
        with txl.serial(BN // 32) as c:
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                *[acc[j] for j in range(32)],
                tmem + txl.shift_left(txl.cast(quadrant * 32, "uint32"), txl.uint32(16)) + txl.cast(c * 32, "uint32"))
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            with txl.unroll(0, 16) as j:
                txl.ptx.cvt.rn.bf16x2.f32(packed[j], txl.reinterpret(acc[2 * j + 1], ty="float32"),
                                          txl.reinterpret(acc[2 * j], ty="float32"))
            with txl.unroll(0, 4) as j:
                txl.ptx.st.global_.v4.b32(C.ptr_to([row, n0 + c * 32 + j * 8]), packed[4 * j], packed[4 * j + 1],
                                          packed[4 * j + 2], packed[4 * j + 3])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 1), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TMEM_COLS))
