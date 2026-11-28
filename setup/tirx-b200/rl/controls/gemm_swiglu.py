"""Operator-only reference kernel for gemm_swiglu; never exposed to rollout workspaces.

Adapted from the public cuDNN port in tirx_kernels 0.1.3,
tirx_kernels/ported/cudnn/swiglu/dense_gemm_persistent_swiglu.py (dense GEMM with a SwiGLU
epilogue), keeping its instruction sequence: TMA loads of K-major BF16 tiles (64 K, 128B swizzle)
completing on a full mbarrier, tcgen05.mma kind::f16 into FP32 tensor-memory accumulators for the
gate and the up projection, tcgen05.commit to free a stage and to publish the accumulators, and an
epilogue that reads both accumulators with tcgen05.ld 32x32b and computes
up * gate * rcp.approx(1 + ex2.approx(-gate * log2(e))) in FP32 before cvt.rn.bf16x2.f32 (the
port's apply_swiglu with alpha = 1).
Changes for the task contract (entry gemm_swiglu(X, W, Y)): the gate and up weights are the two
halves of W (rows n and N + n) instead of the port's interleaved 32-column blocks, so each stage
loads two B tiles and issues two MMAs per K step; no 2-CTA cluster, no persistent scheduler, no
AB12 output and no TMA store: one CTA per 128x128 output tile (UMMA M=128, N=128, cta_group::1,
two accumulators in 256 tensor-memory columns), a 4-stage pipeline, and BF16 rows stored straight
to global memory. The structure is that of rl/controls/gemm_2048.py.
"""
import tirx_kernels.tirx_lite as txl

M = 4096
N = 1024
K = 2048
BM = 128
BN = 128
BK = 64
KT = 32
NT = 8
STAGES = 4
THREADS = 192
STAGE_BYTES = 49152
TMEM_COLS = 256
UP_COL = 128
TMA_LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
NEG_LOG2E = -1.4426950408889634


@txl.kernel()
def gemm_swiglu(X: txl.Tensor((M, K), "bfloat16"), W: txl.Tensor((2 * N, K), "bfloat16"),
                Y: txl.Tensor((M, N), "bfloat16")):
    x_map = txl.stack_alloca("tensormap", 1)
    w_map = txl.stack_alloca("tensormap", 1)
    # 2-D maps: inner K (row stride 2K bytes), boxes of 64 K x 128 rows, 128B swizzle.
    txl.cu_tensor_map_encode_tiled(x_map, "bfloat16", 2, X.data, K, M, K * 2, BK, BM, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(w_map, "bfloat16", 2, W.data, K, 2 * N, K * 2, BK, BN, 1, 1, 0, 3, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(M // BM) * NT, block=THREADS))

    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    m0 = (cta // NT) * BM
    n0 = (cta % NT) * BN

    smem = txl.smem_pool()
    x_tile = smem.alloc((STAGES, BM, BK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    gate_tile = smem.alloc((STAGES, BN, BK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    up_tile = smem.alloc((STAGES, BN, BK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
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
        # Producer: one lane issues the stage's three TMA loads once the MMA has freed it.
        with txl.serial(KT) as kb:
            stage = kb % STAGES
            txl.cuda.mbarrier_wait(empty.ptr_to([stage]), ((kb // STAGES) & 1) ^ 1)
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([stage]), txl.uint32(STAGE_BYTES))
                txl.ptx[TMA_LOAD](x_tile[stage].ptr_to(0, 0), txl.address_of(x_map),
                                  txl.cast(kb * BK, "int32"), txl.cast(m0, "int32"), full.ptr_to([stage]))
                txl.ptx[TMA_LOAD](gate_tile[stage].ptr_to(0, 0), txl.address_of(w_map),
                                  txl.cast(kb * BK, "int32"), txl.cast(n0, "int32"), full.ptr_to([stage]))
                txl.ptx[TMA_LOAD](up_tile[stage].ptr_to(0, 0), txl.address_of(w_map),
                                  txl.cast(kb * BK, "int32"), txl.cast(N + n0, "int32"), full.ptr_to([stage]))

    with txl.if_(warp == 1), txl.then_():
        # MMA issuer: one elected lane issues four K=16 MMAs per stage into each accumulator.
        elected = txl.local_scalar("uint32")
        elected_lane = txl.local_scalar("uint32")
        txl.ptx.elect_sync(elected_lane, elected, txl.uint32(0xFFFFFFFF))
        idesc = txl.alloc_local((1,), "uint32")
        txl.cuda.tcgen05.encode_instr_descriptor(txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16",
                                                 b_dtype="bfloat16", M=BM, N=BN, K=16, trans_a=False,
                                                 trans_b=False, n_cta_groups=1)
        x_desc = txl.SmemDescriptor()
        gate_desc = txl.SmemDescriptor()
        up_desc = txl.SmemDescriptor()
        with txl.serial(KT) as kb:
            stage = kb % STAGES
            txl.cuda.mbarrier_wait(full.ptr_to([stage]), (kb // STAGES) & 1)
            txl.ptx.tcgen05.fence__after_thread_sync()
            # K-major 128B-swizzled tiles: 8-row core groups 1024 B apart (SBO 64 x 16 B).
            x_desc.init(x_tile[stage].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            gate_desc.init(gate_tile[stage].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            up_desc.init(up_tile[stage].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            with txl.unroll(0, BK // 16) as ki:
                # One K=16 step is 32 bytes inside the swizzle atom: +2 in 16-byte units.
                txl.ptx[MMA](tmem, x_desc.desc + txl.cast(2 * ki, "uint64"), gate_desc.desc + txl.cast(2 * ki, "uint64"),
                             idesc[0], 0, 0, 0, 0, txl.Or(ki > 0, kb > 0), pred=elected)
                txl.ptx[MMA](tmem + txl.uint32(UP_COL), x_desc.desc + txl.cast(2 * ki, "uint64"),
                             up_desc.desc + txl.cast(2 * ki, "uint64"), idesc[0], 0, 0, 0, 0,
                             txl.Or(ki > 0, kb > 0), pred=elected)
            txl.ptx[COMMIT](empty.ptr_to([stage]), pred=elected)
        txl.ptx[COMMIT](done.ptr_to([0]), pred=elected)

    with txl.if_(warp >= 2), txl.then_():
        # Epilogue: warp w reads TMEM lanes 32 (w % 4) .. +31, one output row per thread.
        quadrant = warp % 4
        row = m0 + quadrant * 32 + lane
        lanes = txl.shift_left(txl.cast(quadrant * 32, "uint32"), txl.uint32(16))
        gate = txl.alloc_local((32,), "uint32")
        up = txl.alloc_local((32,), "uint32")
        sigmoid = txl.alloc_local((32,), "float32")
        result = txl.alloc_local((32,), "float32")
        packed = txl.alloc_local((16,), "uint32")
        txl.cuda.mbarrier_wait(done.ptr_to([0]), 0)
        txl.ptx.tcgen05.fence__after_thread_sync()
        with txl.serial(BN // 32) as c:
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                *[gate[j] for j in range(32)], tmem + lanes + txl.cast(c * 32, "uint32"))
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                *[up[j] for j in range(32)], tmem + lanes + txl.cast(UP_COL + c * 32, "uint32"))
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            with txl.unroll(0, 32) as j:
                # silu(g) * u = u * g / (1 + 2^(-g log2 e)), approximate exp2 and reciprocal.
                txl.ptx.ex2.approx.ftz.f32(sigmoid[j], txl.reinterpret(gate[j], ty="float32") * txl.float32(NEG_LOG2E))
                txl.assign(sigmoid[j], txl.float32(1.0) + sigmoid[j])
                txl.ptx.rcp.approx.ftz.f32(sigmoid[j], sigmoid[j])
                txl.assign(result[j], txl.reinterpret(up[j], ty="float32") * txl.reinterpret(gate[j], ty="float32")
                           * sigmoid[j])
            with txl.unroll(0, 16) as j:
                txl.ptx.cvt.rn.bf16x2.f32(packed[j], result[2 * j + 1], result[2 * j])
            with txl.unroll(0, 4) as j:
                txl.ptx.st.global_.v4.b32(Y.ptr_to([row, n0 + c * 32 + j * 8]), packed[4 * j], packed[4 * j + 1],
                                          packed[4 * j + 2], packed[4 * j + 3])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 1), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TMEM_COLS))
