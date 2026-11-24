"""Operator-only reference kernel for grouped_fp8_gemm; never exposed to rollout workspaces.

Adapted from the public DeepGEMM port in tirx_kernels 0.1.3,
  tirx_kernels/ported/deepgemm/m_grouped_fp8_gemm_contiguous.py and its shared template
  tirx_kernels/ported/deepgemm/_sm100_fp8_fp4_gemm_1d1d/kernel.py (sm100_fp8_fp4_gemm_1d1d),
keeping its instruction sequence: TMA loads of 128x128 E4M3 A/B tiles (128B swizzle) completing on
a full mbarrier, scale factors staged in shared memory in the UTCCP layout (the transpose warp's
`lane * 4 + i` <- row `i * 32 + lane`) and copied to tensor memory with
tcgen05.cp.cta_group::1.32x128b.warpx4, tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale
.scale_vec::1X (UE8M0 scales, FP32 accumulator in tensor memory), tcgen05.commit to free a stage
and to publish the accumulator, and a tcgen05.ld 32x32b epilogue converting pairs with
cvt.rn.bf16x2.f32. The group of a 128-row block is M_INDICES at its first row, as in the port's
`_load_grouped_layout(expert, grouped_layout, m_idx)`.
Changes for the task contract (entry grouped_fp8_gemm(A, SFA, B, SFB, M_INDICES, D)):
- no swap-AB, no 2-CTA cluster, no persistent scheduler: one CTA per 128x128 output tile
  (UMMA M=128, N=128), M alignment 128 (DeepGEMM's legacy contiguous alignment);
- scales are float32 powers of two (SFA per row and 128 K, SFB per 128x128 block): the producer
  warp reads them with ordinary loads and writes the UE8M0 code (the float32 exponent field) into
  byte 0 of each UTCCP word, so every MMA uses scale id 0 (no 4-K-block packing);
- a padding block (M_INDICES -1 at its first row) does nothing instead of computing with group 0;
- the epilogue stores BF16 rows straight to global memory instead of through a TMA store;
- the tensor maps are encoded in the kernel's host prelude; PDL is off.
"""
import tirx_kernels.tirx_lite as txl

G = 4
M = 16384
N = 512
K = 1024
BLOCK = 128
KB = 8
NB = 4
MB = 128
BN = 128
STAGES = 4
THREADS = 192
TILE_BYTES = 16384
SFA_COL = 128
SFB_COL = 132
TMEM_COLS = 256
TMA_LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X"
UTCCP = "tcgen05.cp.cta_group::1.32x128b.warpx4"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
# Instruction descriptor for kind::mxf8f6f4 (PTX ISA, instruction descriptor table): A and B E4M3
# (atype = btype = 0), K-major (no transpose), N >> 3 at bits 17-22, UE8M0 scale type (bit 23),
# M >> 4 at bits 24-28, scale ids 0: (128 >> 3) << 17 | 1 << 23 | (128 >> 4) << 24.
IDESC = 0x8A00000


def ue8m0_code(value):
    # A power-of-two float32 scale 2^e is the UE8M0 code e + 127: its exponent field.
    return txl.bitwise_and(txl.shift_right(txl.reinterpret(value, ty="uint32"), txl.uint32(23)), txl.uint32(255))


def wait(bar, phase):
    txl.cuda.mbarrier_wait(bar, phase)


@txl.kernel()
def grouped_fp8_gemm(A: txl.Tensor((M, K), "uint8"), SFA: txl.Tensor((M, KB), "float32"),
                     B: txl.Tensor((G, N, K), "uint8"), SFB: txl.Tensor((G, NB, KB), "float32"),
                     M_INDICES: txl.Tensor((M,), "int32"), D: txl.Tensor((M, N), "bfloat16")):
    a_map = txl.stack_alloca("tensormap", 1)
    b_map = txl.stack_alloca("tensormap", 1)
    # 2-D maps over the uint8 codes: inner K (stride K bytes), boxes of 128 K x 128 rows, 128B swizzle.
    txl.cu_tensor_map_encode_tiled(a_map, "uint8", 2, A.data, K, M, K, BLOCK, BLOCK, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(b_map, "uint8", 2, B.data, K, G * N, K, BLOCK, BN, 1, 1, 0, 3, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=MB * (N // BN), block=THREADS))

    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    m0 = (cta // (N // BN)) * BLOCK
    n_block = cta % (N // BN)
    n0 = n_block * BN

    smem = txl.smem_pool()
    a_tile = smem.alloc((STAGES, BLOCK, BLOCK), "float8_e4m3fn", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    b_tile = smem.alloc((STAGES, BN, BLOCK), "float8_e4m3fn", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    sfa = smem.alloc((STAGES, BLOCK), "uint32", align=16)
    sfb = smem.alloc((STAGES, BN), "uint32", align=16)
    full = smem.alloc((STAGES,), "uint64", align=8)
    scaled = smem.alloc((STAGES,), "uint64", align=8)
    empty = smem.alloc((STAGES,), "uint64", align=8)
    done = smem.alloc((1,), "uint64", align=8)
    tmem_slot = smem.alloc((1,), "uint32", align=4)
    smem.commit()

    group = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(group, M_INDICES.ptr_to([m0]))
    # A padding block (first row -1) is all padding: nothing to compute or store.
    with txl.if_(group >= 0), txl.then_():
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
            # Producer: TMA for the E4M3 tiles, then the whole warp stages both scale vectors.
            codes = txl.alloc_local((4,), "uint32")
            value = txl.local_scalar("float32")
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
                                      txl.cast(kb * BLOCK, "int32"), txl.cast(group * N + n0, "int32"),
                                      full.ptr_to([stage]))
                # UTCCP word lane * 4 + i holds row i * 32 + lane (32x128b, broadcast to 4 quadrants).
                with txl.unroll(0, 4) as i:
                    txl.ptx.ld.global_.f32(value, SFA.ptr_to([m0 + i * 32 + lane, kb]))
                    txl.assign(codes[i], ue8m0_code(value))
                txl.ptx.st.shared.v4.u32(sfa.ptr_to([stage, lane * 4]), codes[0], codes[1], codes[2], codes[3])
                txl.ptx.ld.global_.f32(value, SFB.ptr_to([group, n_block, kb]))
                txl.assign(codes[0], ue8m0_code(value))
                txl.ptx.st.shared.v4.u32(sfb.ptr_to([stage, lane * 4]), codes[0], codes[0], codes[0], codes[0])
                # Generic-proxy stores must be visible to the tcgen05.cp (async proxy) reads.
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.mbarrier.arrive.shared.b64(scaled.ptr_to([stage]), txl.uint32(1))

        with txl.if_(warp == 1), txl.then_():
            # MMA issuer: one elected lane issues the scale copies and four K=32 MMAs per K block.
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
                sfa_desc.init(sfa.ptr_to([stage, 0]), ldo=0, sdo=8, swizzle=0)
                sfb_desc.init(sfb.ptr_to([stage, 0]), ldo=0, sdo=8, swizzle=0)
                txl.ptx[UTCCP](tmem + txl.uint32(SFA_COL), sfa_desc.desc, pred=elected)
                txl.ptx[UTCCP](tmem + txl.uint32(SFB_COL), sfb_desc.desc, pred=elected)
                with txl.unroll(0, BLOCK // 32) as ki:
                    # One K=32 step is 32 bytes inside the swizzle atom: +2 in 16-byte units.
                    txl.ptx[MMA](tmem, a_desc.desc + txl.cast(2 * ki, "uint64"), b_desc.desc + txl.cast(2 * ki, "uint64"),
                                 txl.uint32(IDESC), tmem + txl.uint32(SFA_COL), tmem + txl.uint32(SFB_COL),
                                 txl.Or(ki > 0, kb > 0), pred=elected)
                txl.ptx[COMMIT](empty.ptr_to([stage]), pred=elected)
            txl.ptx[COMMIT](done.ptr_to([0]), pred=elected)

        with txl.if_(warp >= 2), txl.then_():
            # Epilogue: warp w reads TMEM lanes 32 (w % 4) .. +31, one output row per thread.
            quadrant = warp % 4
            row = m0 + quadrant * 32 + lane
            acc = txl.alloc_local((32,), "uint32")
            packed = txl.alloc_local((16,), "uint32")
            wait(done.ptr_to([0]), 0)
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
                    txl.ptx.st.global_.v4.b32(D.ptr_to([row, n0 + c * 32 + j * 8]), packed[4 * j], packed[4 * j + 1],
                                              packed[4 * j + 2], packed[4 * j + 3])
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.ptx.bar.sync(txl.uint32(0))
        with txl.if_(warp == 1), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TMEM_COLS))
