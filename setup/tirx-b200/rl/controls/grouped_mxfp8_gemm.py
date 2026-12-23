"""Operator-only reference kernel for grouped_mxfp8_gemm; never exposed to rollout workspaces.

rl/controls/mxfp8_gemm.py (TMA loads of the E4M3 tiles, the plain scale words staged for
tcgen05.cp, four K = 32 tcgen05.mma kind::mxf8f6f4.block_scale per K tile, a tcgen05.ld epilogue)
over the segments of rl/controls/grouped_gemm.py: the grid covers every (128-row tile, 256-column
tile, group) triple, a CTA whose rows do not meet its group's segment [M_INDPTR[g], M_INDPTR[g+1])
exits at once, the others multiply the full tile by B[g] (rows g * N + n0 of B viewed as [G * N, K])
and store only the rows of their group. The tile has 256 columns instead of 128, so the scale words
of B take two 32x128b copies per K tile, in adjacent tensor-memory columns.
"""
import tirx_kernels.tirx_lite as txl

G = 4
M = 2048
N = 2048
K = 7168
BLOCK = 128
KB = 56
MB = 16
BN = 256
NT = 8
STAGES = 4
THREADS = 192
STAGE_BYTES = 49152
SFA_COL = 256
SFB_COL = 260
TMEM_COLS = 512
TMA_LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X"
UTCCP = "tcgen05.cp.cta_group::1.32x128b.warpx4"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
# Instruction descriptor for kind::mxf8f6f4 (PTX ISA, instruction descriptor table): A and B E4M3
# (atype = btype = 0), K-major (no transpose), N >> 3 at bits 17-22, UE8M0 scale type (bit 23),
# M >> 4 at bits 24-28: (256 >> 3) << 17 | 1 << 23 | (128 >> 4) << 24. The byte of the scale words that an
# MMA uses is the scale factor ID of B (bits 4-5) and of A (bits 29-30).
IDESC = 0x8C00000
SCALE_ID = (1 << 4) | (1 << 29)


def wait(bar, phase):
    txl.cuda.mbarrier_wait(bar, phase)


@txl.kernel()
def grouped_mxfp8_gemm(A: txl.Tensor((M, K), "uint8"), SFA: txl.Tensor((M, K // 32), "uint8"),
                       B: txl.Tensor((G, N, K), "uint8"), SFB: txl.Tensor((G, N, K // 32), "uint8"),
                       M_INDPTR: txl.Tensor((G + 1,), "int32"), D: txl.Tensor((M, N), "bfloat16")):
    a_map = txl.stack_alloca("tensormap", 1)
    b_map = txl.stack_alloca("tensormap", 1)
    # 2-D maps over the uint8 codes: inner K (stride K bytes), boxes of 128 K x 128 or 256 rows, 128B swizzle.
    txl.cu_tensor_map_encode_tiled(a_map, "uint8", 2, A.data, K, M, K, BLOCK, BLOCK, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(b_map, "uint8", 2, B.data, K, G * N, K, BLOCK, BN, 1, 1, 0, 3, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=MB * NT * G, block=THREADS))

    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    group = cta % G
    tile = cta // G
    m0 = (tile // NT) * BLOCK
    n0 = (tile % NT) * BN
    start = txl.local_scalar("int32")
    end = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(start, M_INDPTR.ptr_to([group]))
    txl.ptx.ld.global_.s32(end, M_INDPTR.ptr_to([group + 1]))

    # A tile that does not meet this group's segment has nothing to compute or store.
    with txl.if_(txl.And(start < end, txl.And(start < m0 + BLOCK, end > m0))), txl.then_():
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
            # Producer: TMA for the E4M3 tiles, then the whole warp stages both scale matrices.
            words = txl.alloc_local((4,), "uint32")
            with txl.serial(KB) as kb:
                stage = kb % STAGES
                wait(empty.ptr_to([stage]), ((kb // STAGES) & 1) ^ 1)
                # The stage's scale words were last read by tcgen05.cp (async proxy); order that
                # read before these generic-proxy stores reuse the bytes (the port's transpose warp).
                txl.ptx.fence.proxy.async_.shared__cta()
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([stage]), txl.uint32(STAGE_BYTES))
                    txl.ptx[TMA_LOAD](a_tile[stage].ptr_to(0, 0), txl.address_of(a_map),
                                      txl.cast(kb * BLOCK, "int32"), txl.cast(m0, "int32"), full.ptr_to([stage]))
                    txl.ptx[TMA_LOAD](b_tile[stage].ptr_to(0, 0), txl.address_of(b_map),
                                      txl.cast(kb * BLOCK, "int32"), txl.cast(group * N + n0, "int32"),
                                      full.ptr_to([stage]))
                # UTCCP word lane * 4 + i holds row i * 32 + lane (32x128b, broadcast to 4 quadrants).
                # Its byte j is the scale of the tile's K block j (the four UE8M0 codes are contiguous).
                for scales, first, staged, part in ((SFA, [m0], sfa, 0), (SFB, [group, n0], sfb, 0),
                                                    (SFB, [group, n0], sfb, BLOCK)):
                    with txl.unroll(0, 4) as i:
                        txl.ptx.ld.global_.u32(words[i], scales.ptr_to([*first[:-1], first[-1] + part + i * 32 + lane, kb * 4]))
                    txl.ptx.st.shared.v4.u32(staged.ptr_to([stage, part + lane * 4]), words[0], words[1], words[2], words[3])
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
            sfb_high = txl.SmemDescriptor()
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
                sfb_high.init(sfb.ptr_to([stage, BLOCK]), ldo=0, sdo=8, swizzle=0)
                txl.ptx[UTCCP](tmem + txl.uint32(SFA_COL), sfa_desc.desc, pred=elected)
                txl.ptx[UTCCP](tmem + txl.uint32(SFB_COL), sfb_desc.desc, pred=elected)
                txl.ptx[UTCCP](tmem + txl.uint32(SFB_COL + 4), sfb_high.desc, pred=elected)
                with txl.unroll(0, BLOCK // 32) as ki:
                    # One K=32 step is 32 bytes inside the swizzle atom: +2 in 16-byte units.
                    txl.ptx[MMA](tmem, a_desc.desc + txl.cast(2 * ki, "uint64"), b_desc.desc + txl.cast(2 * ki, "uint64"),
                                 txl.uint32(IDESC) + txl.cast(ki, "uint32") * txl.uint32(SCALE_ID), tmem + txl.uint32(SFA_COL), tmem + txl.uint32(SFB_COL),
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
                # Only this group's rows; the tile's other rows belong to a neighbouring segment.
                with txl.if_(txl.And(row >= start, row < end)), txl.then_():
                    with txl.unroll(0, 4) as j:
                        txl.ptx.st.global_.v4.b32(D.ptr_to([row, n0 + c * 32 + j * 8]), packed[4 * j], packed[4 * j + 1],
                                                  packed[4 * j + 2], packed[4 * j + 3])
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.ptx.bar.sync(txl.uint32(0))
        with txl.if_(warp == 1), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TMEM_COLS))
