"""Operator-only reference kernel for gemm_bf16_nvfp4 (1024x4096x4096); never exposed to rollout workspaces.

Built from rl/controls/gemm_mlp.py (itself adapted from tirx_kernels gemm/fp16_bf16_gemm.py): TMA loads of the
K-major BF16 A tiles, tcgen05.mma kind::f16 with an FP32 accumulator in tensor memory, and a tcgen05.ld 32x32b
epilogue. The weights take one step more: a TMA load brings the packed E2M1 codes and their E4M3 scales into shared
memory as they are, and warps 2.. write code * scale, which BF16 holds exactly, into the swizzled B tile
(cvt.rn.f16x2.e2m1x2 and cvt.rn.f16x2.e4m3x2 as in ported/msa/sparse_atten_fwd_nvfp4_kv.py). The epilogue divides the
FP32 sums by GB before the only rounding.
"""
import tirx_kernels.tirx_lite as txl

M = 1024
N = 4096
K = 4096
BM = 256
BN = 128
HALVES = BM // 128  # an MMA takes at most 128 rows
BK = 64
MT = (M + BM - 1) // BM
NT = N // BN
KT = K // BK
STAGES = 3
DECODERS = BN // 32
THREADS = 32 * (2 + DECODERS)
A_BYTES = BM * BK * 2
CODE_BYTES = BK // 2
SCALE_BYTES = 16  # the scales of 256 K, the smallest TMA box: four stages read the same one
TMEM_COLS = HALVES * BN
TMA_LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"


@txl.kernel()
def gemm_bf16_nvfp4(A: txl.Tensor((M, K), "bfloat16"), B: txl.Tensor((N, K // 2), "uint8"),
                    SFB: txl.Tensor((N, K // 16), "uint8"), GB: txl.Tensor((1,), "float32"),
                    D: txl.Tensor((M, N), "bfloat16")):
    a_map = txl.stack_alloca("tensormap", 1)
    b_map = txl.stack_alloca("tensormap", 1)
    s_map = txl.stack_alloca("tensormap", 1)
    # 2-D maps: A in boxes of 64 K x 256 rows, 128B swizzle; codes and scales in plain boxes of BN rows.
    txl.cu_tensor_map_encode_tiled(a_map, "bfloat16", 2, A.data, K, M, K * 2, BK, BM, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(b_map, "uint8", 2, B.data, K // 2, N, K // 2, CODE_BYTES, BN, 1, 1, 0, 0, 2, 0)
    txl.cu_tensor_map_encode_tiled(s_map, "uint8", 2, SFB.data, K // 16, N, K // 16, SCALE_BYTES, BN, 1, 1, 0, 0, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=MT * NT, block=THREADS))

    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    m0 = (cta // NT) * BM
    n0 = (cta % NT) * BN

    smem = txl.smem_pool()
    a_tile = smem.alloc((STAGES, BM, BK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    b_tile = smem.alloc((STAGES, BN, BK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    codes = smem.alloc((STAGES, BN, CODE_BYTES // 4), "uint32", align=128)
    scales = smem.alloc((STAGES, BN, SCALE_BYTES // 4), "uint32", align=128)
    a_full = smem.alloc((STAGES,), "uint64", align=8)
    raw_full = smem.alloc((STAGES,), "uint64", align=8)
    raw_empty = smem.alloc((STAGES,), "uint64", align=8)
    b_full = smem.alloc((STAGES,), "uint64", align=8)
    empty = smem.alloc((STAGES,), "uint64", align=8)
    done = smem.alloc((1,), "uint64", align=8)
    tmem_slot = smem.alloc((1,), "uint32", align=4)
    smem.commit()

    with txl.if_(warp == 1), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            with txl.unroll(0, STAGES) as s:
                txl.ptx.mbarrier.init.shared.b64(a_full.ptr_to([s]), txl.uint32(1))
                txl.ptx.mbarrier.init.shared.b64(raw_full.ptr_to([s]), txl.uint32(1))
                txl.ptx.mbarrier.init.shared.b64(raw_empty.ptr_to([s]), txl.uint32(BN))
                txl.ptx.mbarrier.init.shared.b64(b_full.ptr_to([s]), txl.uint32(BN))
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
        # Producer: A once the MMA has freed the stage, the packed weights once the decoders have read theirs.
        with txl.serial(KT) as kb:
            stage = kb % STAGES
            free = ((kb // STAGES) & 1) ^ 1
            txl.cuda.mbarrier_wait(raw_empty.ptr_to([stage]), free)
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(raw_full.ptr_to([stage]),
                                                             txl.uint32(BN * (CODE_BYTES + SCALE_BYTES)))
                txl.ptx[TMA_LOAD](codes.ptr_to([stage, 0, 0]), txl.address_of(b_map),
                                  txl.cast(kb * CODE_BYTES, "int32"), txl.cast(n0, "int32"), raw_full.ptr_to([stage]))
                txl.ptx[TMA_LOAD](scales.ptr_to([stage, 0, 0]), txl.address_of(s_map),
                                  txl.cast((kb // 4) * SCALE_BYTES, "int32"), txl.cast(n0, "int32"),
                                  raw_full.ptr_to([stage]))
            txl.cuda.mbarrier_wait(empty.ptr_to([stage]), free)
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(a_full.ptr_to([stage]), txl.uint32(A_BYTES))
                txl.ptx[TMA_LOAD](a_tile[stage].ptr_to(0, 0), txl.address_of(a_map),
                                  txl.cast(kb * BK, "int32"), txl.cast(m0, "int32"), a_full.ptr_to([stage]))

    with txl.if_(warp == 1), txl.then_():
        # MMA issuer: one elected lane issues four K=16 MMAs per stage and half of the rows.
        elected = txl.local_scalar("uint32")
        elected_lane = txl.local_scalar("uint32")
        txl.ptx.elect_sync(elected_lane, elected, txl.uint32(0xFFFFFFFF))
        idesc = txl.alloc_local((1,), "uint32")
        txl.cuda.tcgen05.encode_instr_descriptor(txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16",
                                                 b_dtype="bfloat16", M=128, N=BN, K=16, trans_a=False,
                                                 trans_b=False, n_cta_groups=1)
        a_desc = txl.SmemDescriptor()
        b_desc = txl.SmemDescriptor()
        with txl.serial(KT) as kb:
            stage = kb % STAGES
            phase = (kb // STAGES) & 1
            txl.cuda.mbarrier_wait(a_full.ptr_to([stage]), phase)
            txl.cuda.mbarrier_wait(b_full.ptr_to([stage]), phase)
            txl.ptx.tcgen05.fence__after_thread_sync()
            # K-major 128B-swizzled tiles: 8-row core groups 1024 B apart (SBO 64 x 16 B).
            a_desc.init(a_tile[stage].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            b_desc.init(b_tile[stage].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            for part in range(HALVES):
                # The second 128 rows lie 128 * 128 bytes on in A's tile and BN columns on in tensor memory.
                with txl.unroll(0, BK // 16) as ki:
                    # One K=16 step is 32 bytes inside the swizzle atom: +2 in 16-byte units.
                    txl.ptx[MMA](tmem + txl.uint32(part * BN), a_desc.desc + txl.cast(1024 * part + 2 * ki, "uint64"),
                                 b_desc.desc + txl.cast(2 * ki, "uint64"), idesc[0], 0, 0, 0, 0,
                                 txl.Or(ki > 0, kb > 0), pred=elected)
            txl.ptx[COMMIT](empty.ptr_to([stage]), pred=elected)
        txl.ptx[COMMIT](done.ptr_to([0]), pred=elected)

    with txl.if_(warp >= 2), txl.then_():
        # Decoders: one weight row per thread, 16 elements (one scale) at a time.
        n_row = (warp - 2) * 32 + lane
        word = txl.alloc_local((CODE_BYTES // 4,), "uint32")
        out = txl.alloc_local((8,), "uint32")
        scale_word = txl.local_scalar("uint32")
        factor = txl.local_scalar("uint32")
        half = txl.alloc_local((1,), "uint32")
        with txl.serial(KT) as kb:
            stage = kb % STAGES
            phase = (kb // STAGES) & 1
            txl.cuda.mbarrier_wait(raw_full.ptr_to([stage]), phase)
            for i in range(CODE_BYTES // 16):
                txl.ptx.ld.shared.v4.u32(word[4 * i], word[4 * i + 1], word[4 * i + 2], word[4 * i + 3],
                                         codes.ptr_to([stage, n_row, 4 * i]))
            txl.ptx.ld.shared.u32(scale_word, scales.ptr_to([stage, n_row, kb % 4]))
            # The next TMA load may overwrite these bytes once this thread has read them.
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.ptx.mbarrier.arrive.shared.b64(raw_empty.ptr_to([stage]), txl.uint32(1))
            txl.cuda.mbarrier_wait(empty.ptr_to([stage]), phase ^ 1)
            # The MMA read the last tile through the async proxy; order that before the stores that replace it.
            txl.ptx.fence.proxy.async_.shared__cta()
            for block in range(BK // 16):
                code = txl.bitwise_and(txl.shift_right(scale_word, txl.uint32(8 * block)), txl.uint32(0xFF))
                txl.ptx.cvt.rn.f16x2.e4m3x2(factor, txl.cast(code * txl.uint32(0x0101), "uint16"))
                for pair in range(8):
                    byte = txl.shift_right(word[2 * block + pair // 4], txl.uint32(8 * (pair % 4)))
                    txl.ptx.cvt.rn.f16x2.e2m1x2(half[0], txl.cast(byte, "uint8"))
                    txl.ptx.mul.rn.f16x2(half[0], half[0], factor)
                    low = txl.reinterpret(txl.cast(txl.bitwise_and(half[0], txl.uint32(0xFFFF)), "uint16"), ty="float16")
                    high = txl.reinterpret(txl.cast(txl.shift_right(half[0], txl.uint32(16)), "uint16"), ty="float16")
                    txl.ptx.cvt.rn.bf16x2.f32(out[pair], txl.cast(high, "float32"), txl.cast(low, "float32"))
                for part in range(2):
                    txl.ptx.st.shared.v4.b32(b_tile[stage].ptr_to(n_row, 16 * block + 8 * part), out[4 * part],
                                             out[4 * part + 1], out[4 * part + 2], out[4 * part + 3])
            # These stores must be visible to the MMA, which reads through the async proxy.
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.ptx.mbarrier.arrive.shared.b64(b_full.ptr_to([stage]), txl.uint32(1))

    with txl.if_(txl.And(warp >= 2, warp < 6)), txl.then_():
        # Epilogue: warp w reads TMEM lanes 32 (w % 4) .. +31 of each half, one output row of it per thread.
        quadrant = warp % 4
        acc = txl.alloc_local((32,), "uint32")
        packed = txl.alloc_local((16,), "uint32")
        gb = txl.local_scalar("float32")
        alpha = txl.local_scalar("float32")
        txl.ptx.ld.global_.f32(gb, GB.ptr_to([0]))
        txl.ptx.div.rn.f32(alpha, txl.float32(1.0), gb)
        txl.cuda.mbarrier_wait(done.ptr_to([0]), 0)
        txl.ptx.tcgen05.fence__after_thread_sync()
        for part in range(HALVES):
            row = m0 + part * 128 + quadrant * 32 + lane
            with txl.serial(BN // 32) as c:
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *[acc[j] for j in range(32)],
                    tmem + txl.shift_left(txl.cast(quadrant * 32, "uint32"), txl.uint32(16))
                    + txl.cast(part * BN + c * 32, "uint32"))
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                with txl.unroll(0, 16) as j:
                    txl.ptx.cvt.rn.bf16x2.f32(packed[j], txl.reinterpret(acc[2 * j + 1], ty="float32") * alpha,
                                              txl.reinterpret(acc[2 * j], ty="float32") * alpha)
                with txl.unroll(0, 4) as j:
                    txl.ptx.st.global_.v4.b32(D.ptr_to([row, n0 + c * 32 + j * 8]), packed[4 * j], packed[4 * j + 1],
                                              packed[4 * j + 2], packed[4 * j + 3])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 1), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TMEM_COLS))
