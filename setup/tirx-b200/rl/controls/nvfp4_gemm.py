"""Operator-only reference kernel for nvfp4_gemm; never exposed to rollout workspaces.

rl/controls/mxfp8_gemm.py (after the public DeepGEMM port in tirx_kernels 0.1.3,
ported/deepgemm/_sm100_fp8_fp4_gemm_1d1d/kernel.py, one CTA per 128x128 output tile) with NVFP4
operands; the MMA variant and the scale columns follow tirx_kernels 0.1.3 gemm/nvfp4_gemm.py. For the
entry nvfp4_gemm(A, SFA, GA, B, SFB, GB, D):
- a 128-byte K tile holds 256 packed E2M1 elements: four K = 64 MMAs, tcgen05.mma
  kind::mxf4nvf4.block_scale.scale_vec::4X with UE4M3 scales, each 32 bytes further along the tile;
- a K tile has 16 scales per row of A and of B, four 32-bit words of the plain row-major scale
  matrices; the producer warp loads them with 16-byte loads and stages one UTCCP matrix (32 rows x
  16 bytes, word `lane * 4 + i` <- row `i * 32 + lane`) per K = 64 step, copied to four tensor-memory
  columns each;
- the epilogue multiplies the FP32 accumulator by 1 / (GA * GB) before the BF16 conversion.
"""
import tirx_kernels.tirx_lite as txl

M = 2048
N = 4096
K = 4096
BLOCK = 128
STEPS = 4
KB = 16
MB = 16
BN = 128
STAGES = 4
THREADS = 192
TILE_BYTES = 16384
SFA_COL = 128
SFB_COL = 144
TMEM_COLS = 256
TMA_LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X"
UTCCP = "tcgen05.cp.cta_group::1.32x128b.warpx4"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
# Instruction descriptor for kind::mxf4nvf4 (PTX ISA, instruction descriptor table): A and B E2M1
# (atype = 1 at bit 7, btype = 1 at bit 10), K-major (no transpose), N >> 3 at bits 17-22, UE4M3 scales
# (bits 23-24 zero), M >> 7 at bits 27-28, scale ids 0:
# 1 << 7 | 1 << 10 | (128 >> 3) << 17 | (128 >> 7) << 27.
IDESC = 0x8200480


def wait(bar, phase):
    txl.cuda.mbarrier_wait(bar, phase)


@txl.kernel()
def nvfp4_gemm(A: txl.Tensor((M, K // 2), "uint8"), SFA: txl.Tensor((M, K // 16), "uint8"),
               GA: txl.Tensor((1,), "float32"), B: txl.Tensor((N, K // 2), "uint8"),
               SFB: txl.Tensor((N, K // 16), "uint8"), GB: txl.Tensor((1,), "float32"),
               D: txl.Tensor((M, N), "bfloat16")):
    a_map = txl.stack_alloca("tensormap", 1)
    b_map = txl.stack_alloca("tensormap", 1)
    # 2-D maps over the packed bytes: inner K (stride K / 2 bytes), boxes of 128 bytes x 128 rows, 128B swizzle.
    txl.cu_tensor_map_encode_tiled(a_map, "uint8", 2, A.data, K // 2, M, K // 2, BLOCK, BLOCK, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(b_map, "uint8", 2, B.data, K // 2, N, K // 2, BLOCK, BN, 1, 1, 0, 3, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=MB * (N // BN), block=THREADS))

    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    m0 = (cta // (N // BN)) * BLOCK
    n0 = (cta % (N // BN)) * BN

    smem = txl.smem_pool()
    a_tile = smem.alloc((STAGES, BLOCK, BLOCK), "uint8", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    b_tile = smem.alloc((STAGES, BN, BLOCK), "uint8", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    sfa = smem.alloc((STAGES, STEPS, BLOCK), "uint32", align=16)
    sfb = smem.alloc((STAGES, STEPS, BN), "uint32", align=16)
    full = smem.alloc((STAGES,), "uint64", align=8)
    scaled = smem.alloc((STAGES,), "uint64", align=8)
    empty = smem.alloc((STAGES,), "uint64", align=8)
    done = smem.alloc((1,), "uint64", align=8)
    tmem_slot = smem.alloc((1,), "uint32", align=4)
    smem.commit()

    with txl.if_(warp == 1), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            with txl.unroll(0, STAGES) as s:
                txl.ptx.mbarrier.init.shared.b64(full.ptr_to([s]), txl.uint32(1))
                txl.ptx.mbarrier.init.shared.b64(scaled.ptr_to([s]), txl.uint32(32))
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
        # Producer: TMA for the packed E2M1 tiles, then the whole warp stages both scale matrices.
        words = txl.alloc_local((16,), "uint32")
        with txl.serial(KB) as kb:
            stage = kb % STAGES
            wait(empty.ptr_to([stage]), ((kb // STAGES) & 1) ^ 1)
            # The stage's scale words were last read by tcgen05.cp (async proxy); order that
            # read before these generic-proxy stores reuse the bytes (the port's transpose warp).
            txl.ptx.fence.proxy.async_.shared__cta()
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([stage]), txl.uint32(2 * TILE_BYTES))
                txl.ptx[TMA_LOAD](a_tile[stage].ptr_to(0, 0), txl.address_of(a_map),
                                  txl.cast(kb * BLOCK, "int32"), txl.cast(m0, "int32"), full.ptr_to([stage]))
                txl.ptx[TMA_LOAD](b_tile[stage].ptr_to(0, 0), txl.address_of(b_map),
                                  txl.cast(kb * BLOCK, "int32"), txl.cast(n0, "int32"),
                                  full.ptr_to([stage]))
            # UTCCP word lane * 4 + i holds row i * 32 + lane (32x128b, broadcast to 4 quadrants).
            # The word of K step s holds the scales of its four 16-element blocks, in order from byte 0.
            for scales, first, staged in ((SFA, m0, sfa), (SFB, n0, sfb)):
                with txl.unroll(0, 4) as i:
                    txl.ptx.ld.global_.v4.u32(words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3],
                                              scales.ptr_to([first + i * 32 + lane, kb * 16]))
                with txl.unroll(0, STEPS) as s:
                    txl.ptx.st.shared.v4.u32(staged.ptr_to([stage, s, lane * 4]), words[s], words[4 + s],
                                             words[8 + s], words[12 + s])
            # Generic-proxy stores must be visible to the tcgen05.cp (async proxy) reads.
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.ptx.mbarrier.arrive.shared.b64(scaled.ptr_to([stage]), txl.uint32(1))

    with txl.if_(warp == 1), txl.then_():
        # MMA issuer: one elected lane issues the scale copies and four K=64 MMAs per K tile.
        elected = txl.local_scalar("uint32")
        elected_lane = txl.local_scalar("uint32")
        txl.ptx.elect_sync(elected_lane, elected, txl.uint32(0xFFFFFFFF))
        a_desc = txl.SmemDescriptor()
        b_desc = txl.SmemDescriptor()
        sfa_desc = txl.SmemDescriptor()
        sfb_desc = txl.SmemDescriptor()
        with txl.serial(KB) as kb:
            stage = kb % STAGES
            phase = (kb // STAGES) & 1
            wait(full.ptr_to([stage]), phase)
            wait(scaled.ptr_to([stage]), phase)
            txl.ptx.tcgen05.fence__after_thread_sync()
            # K-major 128B-swizzled tiles: 8-row core groups 1024 B apart (SBO 64 x 16 B).
            a_desc.init(a_tile[stage].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            b_desc.init(b_tile[stage].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            # Unswizzled 32 rows x 16 B scale matrices (SBO 8 x 16 B), as the port's make_sf_desc.
            with txl.unroll(0, STEPS) as s:
                sfa_desc.init(sfa.ptr_to([stage, s, 0]), ldo=0, sdo=8, swizzle=0)
                sfb_desc.init(sfb.ptr_to([stage, s, 0]), ldo=0, sdo=8, swizzle=0)
                txl.ptx[UTCCP](tmem + txl.cast(SFA_COL + 4 * s, "uint32"), sfa_desc.desc, pred=elected)
                txl.ptx[UTCCP](tmem + txl.cast(SFB_COL + 4 * s, "uint32"), sfb_desc.desc, pred=elected)
            with txl.unroll(0, STEPS) as ki:
                # One K=64 step is 32 bytes inside the swizzle atom: +2 in 16-byte units.
                txl.ptx[MMA](tmem, a_desc.desc + txl.cast(2 * ki, "uint64"), b_desc.desc + txl.cast(2 * ki, "uint64"),
                             txl.uint32(IDESC), tmem + txl.cast(SFA_COL + 4 * ki, "uint32"),
                             tmem + txl.cast(SFB_COL + 4 * ki, "uint32"),
                             txl.Or(ki > 0, kb > 0), pred=elected)
            txl.ptx[COMMIT](empty.ptr_to([stage]), pred=elected)
        txl.ptx[COMMIT](done.ptr_to([0]), pred=elected)

    with txl.if_(warp >= 2), txl.then_():
        # Epilogue: warp w reads TMEM lanes 32 (w % 4) .. +31, one output row per thread.
        quadrant = warp % 4
        row = m0 + quadrant * 32 + lane
        acc = txl.alloc_local((32,), "uint32")
        packed = txl.alloc_local((16,), "uint32")
        ga = txl.local_scalar("float32")
        gb = txl.local_scalar("float32")
        alpha = txl.local_scalar("float32")
        txl.ptx.ld.global_.f32(ga, GA.ptr_to([0]))
        txl.ptx.ld.global_.f32(gb, GB.ptr_to([0]))
        txl.ptx.div.rn.f32(alpha, txl.float32(1.0), ga * gb)
        wait(done.ptr_to([0]), 0)
        txl.ptx.tcgen05.fence__after_thread_sync()
        with txl.serial(BN // 32) as c:
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                *[acc[j] for j in range(32)],
                tmem + txl.shift_left(txl.cast(quadrant * 32, "uint32"), txl.uint32(16)) + txl.cast(c * 32, "uint32"))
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
