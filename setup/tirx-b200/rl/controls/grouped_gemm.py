"""Operator-only reference kernel for grouped_gemm; never exposed to rollout workspaces.

The row has no tirx_kernels port (FlashInfer's segment GEMM is a reference for the math only), so
this is rl/controls/gemm_2048.py (the TK fp16_bf16_gemm adaptation: TMA loads of K-major BF16
tiles with 128B swizzle, tcgen05.mma kind::f16 into an FP32 tensor-memory accumulator, a
tcgen05.ld 32x32b epilogue) extended to segments: the grid covers every (128-row tile, 128-column
tile, group) triple, a CTA whose rows do not intersect its group's segment
[M_INDPTR[g], M_INDPTR[g+1]) exits at once, the others multiply the full tile by W[g] (rows
g * N + n0 of W viewed as [G * N, K]) and store only the rows of their group. A tile straddling a
boundary is thus computed once per group it touches.
"""
import tirx_kernels.tirx_lite as txl

G = 4
M = 4096
N = 2048
K = 2048
BM = 128
BN = 128
BK = 64
KT = 32
NT = 16
STAGES = 4
THREADS = 192
STAGE_BYTES = 32768
TMEM_COLS = 128
TMA_LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"


@txl.kernel()
def grouped_gemm(X: txl.Tensor((M, K), "bfloat16"), W: txl.Tensor((G, N, K), "bfloat16"),
                 M_INDPTR: txl.Tensor((G + 1,), "int32"), Y: txl.Tensor((M, N), "bfloat16")):
    a_map = txl.stack_alloca("tensormap", 1)
    b_map = txl.stack_alloca("tensormap", 1)
    # 2-D maps: inner K (row stride 2K bytes), boxes of 64 K x 128 rows, 128B swizzle.
    txl.cu_tensor_map_encode_tiled(a_map, "bfloat16", 2, X.data, K, M, K * 2, BK, BM, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(b_map, "bfloat16", 2, W.data, K, G * N, K * 2, BK, BN, 1, 1, 0, 3, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(M // BM) * NT * G, block=THREADS))

    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    group = cta % G
    tile = cta // G
    m0 = (tile // NT) * BM
    n0 = (tile % NT) * BN
    start = txl.local_scalar("int32")
    end = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(start, M_INDPTR.ptr_to([group]))
    txl.ptx.ld.global_.s32(end, M_INDPTR.ptr_to([group + 1]))

    # A tile that does not meet this group's segment has nothing to compute or store.
    with txl.if_(txl.And(start < end, txl.And(start < m0 + BM, end > m0))), txl.then_():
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
                                      txl.cast(kb * BK, "int32"), txl.cast(group * N + n0, "int32"), full.ptr_to([stage]))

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
                # Only this group's rows; the tile's other rows belong to a neighbouring segment.
                with txl.if_(txl.And(row >= start, row < end)), txl.then_():
                    with txl.unroll(0, 4) as j:
                        txl.ptx.st.global_.v4.b32(Y.ptr_to([row, n0 + c * 32 + j * 8]), packed[4 * j], packed[4 * j + 1],
                                                  packed[4 * j + 2], packed[4 * j + 3])
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.ptx.bar.sync(txl.uint32(0))
        with txl.if_(warp == 1), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TMEM_COLS))
