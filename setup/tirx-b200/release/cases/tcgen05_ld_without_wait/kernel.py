# Dense MXFP8 GEMM on B200 (sm_100a), D = A @ B.T, M=2048 N=4096 K=2048, bf16 out.
# Based on the TIRx port of the cuDNN MXFP8 projection GEMM at
# tirx_kernels/ported/cudnn/proj_rope_mxfp8/gemm_proj_rope_mxfp8_mxfp8in.py
# (see /opt/venv/lib/python3.12/site-packages/tirx_kernels/ported/cudnn/proj_rope_mxfp8/).
# Changes: plain row-major UE8M0 scale matrices consumed directly (no swizzle),
# N tile 128 instead of 192, no RoPE/dual-MXFP8-output epilogue (plain bf16 D
# written with st.global), K=2048 (16 x 128 K stages), 2048x4096 grid
# scheduled persistently over 148 CTAs, 4 shared-memory stages.

import math
import tirx_kernels.tirx_lite as txl
from tvm_tirx.backend.cuda.lang import SMEMPool
from tvm_tirx.backend.cuda.layout import mma_shared_layout

_M = 2048
_N = 4096
_K = 2048
_TILE_M = 128
_TILE_N = 128
_K_TILE = 128
_SF_BLOCKS = _K // 32
_KTILES = _K // _K_TILE
_AB_STAGES = 4
_ACC_STAGES = 2
_M_TILES = _M // _TILE_M
_N_TILES = _N // _TILE_N
_TOTAL_WORK = _M_TILES * _N_TILES

_AB_STAGE_BYTES = _TILE_M * _K_TILE
_SF_STAGE_BYTES = 512
_TMEM_DEALLOC_OFFSET = 96
_TMEM_PTR_OFFSET = 104
_TMEM_COLUMNS = 512
_TMEM_SFA_COL = 256
_TMEM_SFB_COL = 260
_A_OFFSET = 128
_B_OFFSET = _A_OFFSET + _AB_STAGES * _AB_STAGE_BYTES
_SFA_OFFSET = _B_OFFSET + _AB_STAGES * _AB_STAGE_BYTES
_SFB_OFFSET = _SFA_OFFSET + _AB_STAGES * _SF_STAGE_BYTES
_SHARED_BYTES = _SFB_OFFSET + _AB_STAGES * _SF_STAGE_BYTES

_AB_DESC_BASE = 0x4000404000010000
_SF_DESC_BASE = 0x400800010000
_IDESC_BASE = 0x08A00000
_TMA_G2S_2D = (
    "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
)
_MMA_MXFP8 = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32"
_MAX_ACTIVE_CLUSTERS = 148
_TRY_WAIT_TICKS = 10_000_000


def _descriptor_with_address(base, shared_address):
    address_field = txl.cast(
        txl.bitwise_and(txl.shift_right(shared_address, txl.uint32(4)), txl.uint32(0x3FFF)),
        "uint64",
    )
    return txl.bitwise_or(txl.uint64(base), address_field)


def _advance(state):
    state.advance()


def _wait_plain(barrier, phase):
    ready = txl.local_scalar("uint32", init=txl.uint32(0))
    with txl.while_(ready == txl.uint32(0)):
        txl.ptx.mbarrier.try_wait.parity.shared.b64(
            ready, barrier, txl.cast(phase, "uint32"), txl.uint32(_TRY_WAIT_TICKS)
        )


def _elected():
    elected_lane = txl.local_scalar("uint32")
    elected_pred = txl.local_scalar("uint32")
    txl.ptx.elect_sync(elected_lane, elected_pred, txl.uint32(0xFFFFFFFF))
    return elected_pred == txl.uint32(1)


def make_kernel():
    def prepare_host(params):
        params["a_code"]
        a_map = txl.stack_alloca("tensormap", 1)
        b_map = txl.stack_alloca("tensormap", 1)
        txl.call_packed(
            "runtime.cuTensorMapEncodeTiled",
            a_map,
            "float8_e4m3fn",
            2,
            params["a_code"].data,
            _K,
            _M,
            _K,
            _K_TILE,
            _TILE_M,
            1,
            1,
            0,
            3,
            2,
            0,
        )
        txl.call_packed(
            "runtime.cuTensorMapEncodeTiled",
            b_map,
            "float8_e4m3fn",
            2,
            params["b_code"].data,
            _K,
            _N,
            _K,
            _K_TILE,
            _TILE_N,
            1,
            1,
            0,
            3,
            2,
            0,
        )
        return a_map, b_map

    def kernel(a_code, sfa, b_code, sfb, dout):
        host = prepare_host(
            {
                "a_code": a_code,
                "sfa": sfa,
                "b_code": b_code,
                "sfb": sfb,
                "dout": dout,
            }
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(block=14 * 32, grid=(1, 1, _MAX_ACTIVE_CLUSTERS)),
        )

        a_map, b_map = host
        _block_x, _block_y, cluster_work_id = txl.cta_id()
        del _block_x, _block_y
        warp = txl.warp_id()
        lane = txl.lane_id()

        roles = txl.specialize(chain_dispatch=True)
        epilogue_role = roles.role("epilogue", warps=list(range(12)))
        mma_role = roles.role("mma", warps=[12])
        tma_role = roles.role("tma", warps=[13])

        smem = txl.alloc_tensor((_SHARED_BYTES,), "uint8", scope="shared.dyn", align=1024)
        protocol_pool = txl.smem_pool(base=smem)
        ab_pipe = txl.Pipeline(
            protocol_pool,
            _AB_STAGES,
            full="tma",
            empty="tcgen05",
            init_empty=1,
            leader=txl.bool(False),
        )
        acc_pipe = txl.Pipeline(
            protocol_pool,
            _ACC_STAGES,
            full="tcgen05",
            empty="mbar",
            init_empty=4,
            leader=txl.bool(False),
        )
        if protocol_pool.bytes != _TMEM_DEALLOC_OFFSET:
            raise AssertionError("pipeline protocol layout changed")
        protocol_pool.alloc((1,), "uint64", align=8)
        tmem_slot = protocol_pool.alloc((1,), "uint32", align=4)
        if protocol_pool.bytes != _TMEM_PTR_OFFSET + 4:
            raise AssertionError("TMEM protocol layout changed")

        with tma_role:
            txl.ptx.prefetch.tensormap(txl.address_of(a_map))
            txl.ptx.prefetch.tensormap(txl.address_of(b_map))

        with txl.if_(warp == 0):
            with txl.then_():
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, _AB_STAGES) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                ab_pipe.full.ptr_to([stage]), txl.uint32(1)
                            )
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, _AB_STAGES) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                ab_pipe.empty.ptr_to([stage]), txl.uint32(1)
                            )
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.bar.sync(txl.uint32(0), txl.uint32(448))
        with txl.if_(warp == 0):
            with txl.then_():
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, _ACC_STAGES) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                acc_pipe.full.ptr_to([stage]), txl.uint32(1)
                            )
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, _ACC_STAGES) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                acc_pipe.empty.ptr_to([stage]), txl.uint32(4)
                            )
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.bar.sync(txl.uint32(0), txl.uint32(448))

        smem_base = txl.local_scalar("uint32")
        txl.assign(smem_base, txl.cuda.cvta_generic_to_shared(smem.ptr_to([0])))
        a_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(_AB_DESC_BASE, smem_base + _A_OFFSET)
        )
        b_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(_AB_DESC_BASE, smem_base + _B_OFFSET)
        )
        sfa_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(_SF_DESC_BASE, smem_base + _SFA_OFFSET)
        )
        sfb_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(_SF_DESC_BASE, smem_base + _SFB_OFFSET)
        )

        def scheduler_coords(work):
            head_minor = work % _N_TILES
            quotient = work // _N_TILES
            m_idx = quotient
            n_idx = head_minor
            return m_idx, n_idx

        def advance_work(work):
            txl.assign(work, work + _MAX_ACTIVE_CLUSTERS)

        with txl.if_(warp < txl.uint32(13)):
            with txl.then_():
                with txl.if_(warp == 0):
                    with txl.then_():
                        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                            tmem_slot.ptr_to([0]), txl.uint32(_TMEM_COLUMNS)
                        )
                txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))

        with tma_role:
            tma_state = txl.PipelineState(_AB_STAGES, phase=1)
            work = txl.local_scalar("int32", init=cluster_work_id)
            sfa_words = txl.alloc_local((4,), "uint32")
            sfb_words = txl.alloc_local((4,), "uint32")
            with txl.while_(work < _TOTAL_WORK):
                m_idx, n_idx = scheduler_coords(work)
                with txl.serial(_KTILES) as k_tile:
                    handle_stage = txl.local_scalar("int32", init=tma_state.stage)
                    handle_phase = txl.local_scalar("int32", init=tma_state.phase)
                    _wait_plain(ab_pipe.empty.ptr_to([handle_stage]), handle_phase)
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    _advance(tma_state)

                    scale_word = k_tile * 4
                    sfa_row = m_idx * _TILE_M + lane
                    for row_block in range(4):
                        txl.ptx.ld.global_.b32(
                            sfa_words[row_block],
                            sfa.ptr_to([(sfa_row + row_block * 32) * _SF_BLOCKS + scale_word]),
                        )
                    txl.ptx.st.shared.v4.b32(
                        smem.ptr_to([_SFA_OFFSET + handle_stage * _SF_STAGE_BYTES + lane * 16]),
                        sfa_words[0],
                        sfa_words[1],
                        sfa_words[2],
                        sfa_words[3],
                    )

                    sfb_row = n_idx * _TILE_N + lane
                    for row_block in range(4):
                        txl.ptx.ld.global_.b32(
                            sfb_words[row_block],
                            sfb.ptr_to([(sfb_row + row_block * 32) * _SF_BLOCKS + scale_word]),
                        )
                    txl.ptx.st.shared.v4.b32(
                        smem.ptr_to([_SFB_OFFSET + handle_stage * _SF_STAGE_BYTES + lane * 16]),
                        sfb_words[0],
                        sfb_words[1],
                        sfb_words[2],
                        sfb_words[3],
                    )
                    txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    with txl.if_(_elected()):
                        with txl.then_():
                            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                                ab_pipe.full.ptr_to([handle_stage]),
                                txl.uint32(2 * _AB_STAGE_BYTES),
                            )
                            txl.ptx[_TMA_G2S_2D](
                                smem_base + _A_OFFSET + handle_stage * _AB_STAGE_BYTES,
                                txl.address_of(a_map),
                                txl.cast(k_tile * _K_TILE, "int32"),
                                txl.cast(m_idx * _TILE_M, "int32"),
                                ab_pipe.full.ptr_to([handle_stage]),
                                txl.uint64(0),
                            )
                            txl.ptx[_TMA_G2S_2D](
                                smem_base + _B_OFFSET + handle_stage * _AB_STAGE_BYTES,
                                txl.address_of(b_map),
                                txl.cast(k_tile * _K_TILE, "int32"),
                                txl.cast(n_idx * _TILE_N, "int32"),
                                ab_pipe.full.ptr_to([handle_stage]),
                                txl.uint64(0),
                            )
                advance_work(work)
            with txl.unroll(0, _AB_STAGES) as stage:
                _wait_plain(ab_pipe.empty.ptr_to([stage]), tma_state.phase)
            _advance(tma_state)
            for _ in range(_AB_STAGES - 1):
                _wait_plain(ab_pipe.empty.ptr_to([tma_state.stage]), tma_state.phase)
                _advance(tma_state)

        with mma_role:
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            mma_state = txl.PipelineState(_AB_STAGES, phase=0)
            acc_state = txl.PipelineState(_ACC_STAGES, phase=1)
            work = txl.local_scalar("int32", init=cluster_work_id)
            accumulate = txl.local_scalar("uint32")
            with txl.while_(work < _TOTAL_WORK):
                acc_stage = txl.local_scalar("int32", init=acc_state.stage)
                acc_phase = txl.local_scalar("int32", init=acc_state.phase)
                _wait_plain(acc_pipe.empty.ptr_to([acc_stage]), acc_phase)
                _advance(acc_state)
                sfb_mma_base = txl.local_scalar(
                    "uint32", init=tmem_base + _TMEM_SFB_COL
                )
                txl.assign(accumulate, txl.uint32(0))
                with txl.serial(_KTILES) as _k_tile:
                    handle_stage = txl.local_scalar("int32", init=mma_state.stage)
                    handle_phase = txl.local_scalar("int32", init=mma_state.phase)
                    _wait_plain(ab_pipe.full.ptr_to([handle_stage]), handle_phase)
                    _advance(mma_state)
                    with txl.if_(_elected()):
                        with txl.then_():
                            txl.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](
                                txl.cast(tmem_base + _TMEM_SFA_COL, "uint32"),
                                sfa_descriptor
                                + txl.cast(handle_stage * (_SF_STAGE_BYTES // 16), "uint64"),
                            )
                            txl.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](
                                txl.cast(tmem_base + _TMEM_SFB_COL, "uint32"),
                                sfb_descriptor
                                + txl.cast(handle_stage * (_SF_STAGE_BYTES // 16), "uint64"),
                            )
                    for kphase in range(4):
                        selector = txl.uint32(kphase * 0x40000000)
                        sfa_tmem_addr = txl.cast(
                            tmem_base + _TMEM_SFA_COL + selector, "uint32"
                        )
                        sfb_tmem_addr = txl.cast(sfb_mma_base + selector, "uint32")
                        runtime_instr_desc = txl.bitwise_and(
                            txl.uint32(_IDESC_BASE), txl.uint32(0x9FFFFFCF)
                        )
                        runtime_instr_desc = txl.bitwise_or(
                            runtime_instr_desc,
                            txl.bitwise_and(
                                txl.shift_right(sfa_tmem_addr, txl.uint32(1)),
                                txl.uint32(0x60000000),
                            ),
                        )
                        runtime_instr_desc = txl.bitwise_or(
                            runtime_instr_desc,
                            txl.bitwise_and(
                                txl.shift_right(sfb_tmem_addr, txl.uint32(26)), txl.uint32(0x30)
                            ),
                        )
                        with txl.if_(_elected()):
                            with txl.then_():
                                txl.ptx[_MMA_MXFP8](
                                    txl.cast(tmem_base + acc_stage * 128, "uint32"),
                                    a_descriptor
                                    + txl.cast(
                                        handle_stage * (_AB_STAGE_BYTES // 16)
                                        + kphase * 2,
                                        "uint64",
                                    ),
                                    b_descriptor
                                    + txl.cast(
                                        handle_stage * (_AB_STAGE_BYTES // 16)
                                        + kphase * 2,
                                        "uint64",
                                    ),
                                    runtime_instr_desc,
                                    sfa_tmem_addr,
                                    sfb_tmem_addr,
                                    txl.ptx.pred(txl.cast(accumulate, "bool")),
                                )
                        txl.assign(accumulate, txl.uint32(1))
                    with txl.if_(_elected()):
                        with txl.then_():
                            txl.ptx[
                                "tcgen05.commit.cta_group::1.mbarrier::arrive::one."
                                "shared::cluster.b64"
                            ](ab_pipe.empty.ptr_to([handle_stage]))
                with txl.if_(_elected()):
                    with txl.then_():
                        txl.ptx[
                            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
                        ](acc_pipe.full.ptr_to([acc_stage]))
                advance_work(work)
            _advance(acc_state)
            _wait_plain(acc_pipe.empty.ptr_to([acc_state.stage]), acc_state.phase)

        with epilogue_role:
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            acc_state = txl.PipelineState(_ACC_STAGES, phase=0)
            work = txl.local_scalar("int32", init=cluster_work_id)
            drain = txl.alloc_local((8,), "float32")
            staged = txl.alloc_local((4,), "uint32")

            with txl.while_(work < _TOTAL_WORK):
                m_idx, n_idx = scheduler_coords(work)
                with txl.if_(warp < 4):
                    with txl.then_():
                        acc_stage = txl.local_scalar("int32", init=acc_state.stage)
                        acc_phase = txl.local_scalar("int32", init=acc_state.phase)
                        _wait_plain(acc_pipe.full.ptr_to([acc_stage]), acc_phase)
                        _advance(acc_state)
                        row = m_idx * _TILE_M + warp * 32 + lane
                        with txl.serial(16) as chunk:
                            tmem_address = txl.cast(
                                tmem_base
                                + (warp << 21)
                                + acc_stage * 128
                                + chunk * 8,
                                "uint32",
                            )
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](
                                *[drain[index] for index in range(8)], tmem_address
                            )
                            with txl.unroll(0, 4) as pair:
                                txl.ptx.cvt.rn.bf16x2.f32(
                                    staged[pair],
                                    drain[pair * 2 + 1],
                                    drain[pair * 2],
                                )
                            txl.ptx.st.global_.v4.b32(
                                dout.ptr_to([row * _N + n_idx * _TILE_N + chunk * 8]),
                                staged[0],
                                staged[1],
                                staged[2],
                                staged[3],
                            )
                        with txl.if_(_elected()):
                            with txl.then_():
                                txl.ptx.mbarrier.arrive.shared.b64(
                                    acc_pipe.empty.ptr_to([acc_stage]), txl.uint32(1)
                                )

                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(384))
                advance_work(work)

            with txl.if_(warp == 0):
                with txl.then_():
                    txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
                    txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                        tmem_base, txl.uint32(_TMEM_COLUMNS)
                    )

    kernel.__annotations__ = {
        "a_code": txl.Tensor((_M * _K,), "uint8"),
        "sfa": txl.Tensor((_M * _SF_BLOCKS,), "uint8"),
        "b_code": txl.Tensor((_N * _K,), "uint8"),
        "sfb": txl.Tensor((_N * _SF_BLOCKS,), "uint8"),
        "dout": txl.Tensor((_M * _N,), "bfloat16"),
    }
    return txl.kernel()(kernel)


mxfp8_gemm = make_kernel()
