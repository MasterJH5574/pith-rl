import tirx_kernels.tirx_lite as txl

_M_DIM = 2048
_N_DIM = 4096
_K_DIM = 2048
_SF_STRIDE = 64
_TILE = 128
_K_TILE = 128
_AB_STAGES = 3
_ACC_STAGES = 2
_MAX_ACTIVE_CLUSTERS = 148
_TRY_WAIT_TICKS = 10_000_000

_A_OFFSET = 128
_A_STAGE_BYTES = _TILE * _K_TILE
_B_OFFSET = _A_OFFSET + _AB_STAGES * _A_STAGE_BYTES
_SF_STAGE_BYTES = _TILE * 4
_SFA_OFFSET = _B_OFFSET + _AB_STAGES * _A_STAGE_BYTES
_SFB_OFFSET = _SFA_OFFSET + _AB_STAGES * _SF_STAGE_BYTES
_SHARED_BYTES = _SFB_OFFSET + _AB_STAGES * _SF_STAGE_BYTES
_TMEM_DEALLOC_OFFSET = 80
_TMEM_PTR_OFFSET = 88
_TMEM_COLUMNS = 512
_SFA_TMEM_COLUMN = 384
_SFB_TMEM_COLUMN = 400
_AB_DESC_BASE = 0x4000404000010000
_SF_DESC_BASE = 0x400800010000
_MMA_INSTR_BASE = 0x08A00000
_TMA_G2S_2D = (
    "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
)
_MMA_MXFP8 = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32"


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


def _make_conditions_map(a_code, b_code):
    a_map = txl.stack_alloca("tensormap", 1)
    b_map = txl.stack_alloca("tensormap", 1)
    txl.call_packed(
        "runtime.cuTensorMapEncodeTiled",
        a_map,
        "float8_e4m3fn",
        2,
        a_code.data,
        _K_DIM,
        _M_DIM,
        _K_DIM,
        _K_TILE,
        _TILE,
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
        b_code.data,
        _K_DIM,
        _N_DIM,
        _K_DIM,
        _K_TILE,
        _TILE,
        1,
        1,
        0,
        3,
        2,
        0,
    )
    return a_map, b_map


def _make():
    def kernel(a_code, a_scale, b_code, b_scale, out):
        host = _make_conditions_map(a_code, b_code)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(block=6 * 32, grid=(1, 1, _MAX_ACTIVE_CLUSTERS)),
        )

        _bx, _by, cluster_work_id = txl.cta_id()
        del _bx, _by
        warp = txl.warp_id()
        lane = txl.lane_id()

        total_work = (_M_DIM // _TILE) * (_N_DIM // _TILE)
        num_clusters = 148
        swizzle_group = 16

        roles = txl.specialize(chain_dispatch=True)
        epilogue_role = roles.role("epilogue", warps=list(range(4)))
        mma_role = roles.role("mma", warps=[4])
        tma_role = roles.role("tma", warps=[5])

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
            txl.ptx.prefetch.tensormap(txl.address_of(host[0]))
            txl.ptx.prefetch.tensormap(txl.address_of(host[1]))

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
        txl.ptx.bar.sync(txl.uint32(0), txl.uint32(192))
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
        txl.ptx.bar.sync(txl.uint32(0), txl.uint32(192))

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
            head_minor = work % swizzle_group
            quotient = work // swizzle_group
            m_idx = quotient % 16
            head_major = quotient // 16
            return m_idx, head_major * swizzle_group + head_minor

        with txl.if_(warp < txl.uint32(6)):
            with txl.then_():
                with txl.if_(warp == 0):
                    with txl.then_():
                        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                            tmem_slot.ptr_to([0]), txl.uint32(_TMEM_COLUMNS)
                        )
                txl.ptx.bar.sync(txl.uint32(2), txl.uint32(192))

        with tma_role:
            tma_state = txl.PipelineState(_AB_STAGES, phase=1)
            work = txl.local_scalar("int32", init=cluster_work_id)
            sfa_words = txl.alloc_local((4,), "uint32")
            sfb_words = txl.alloc_local((4,), "uint32")
            with txl.while_(work < total_work):
                m_idx, n_idx = scheduler_coords(work)
                with txl.serial(_K_DIM // _K_TILE) as k_tile:
                    handle_stage = txl.local_scalar("int32", init=tma_state.stage)
                    handle_phase = txl.local_scalar("int32", init=tma_state.phase)
                    _wait_plain(ab_pipe.empty.ptr_to([handle_stage]), handle_phase)
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    _advance(tma_state)

                    scale_word = k_tile * 4
                    sfa_row = m_idx * _TILE + lane
                    for row_block in range(4):
                        scale_offset = (sfa_row + row_block * 32) * _SF_STRIDE
                        txl.ptx.ld.global_.b32(
                            sfa_words[row_block], a_scale.ptr_to([scale_offset + scale_word])
                        )
                    txl.ptx.st.shared.v4.b32(
                        smem.ptr_to([_SFA_OFFSET + handle_stage * _SF_STAGE_BYTES + lane * 16]),
                        sfa_words[0],
                        sfa_words[1],
                        sfa_words[2],
                        sfa_words[3],
                    )
                    sfb_row = n_idx * _TILE + lane
                    for row_block in range(4):
                        scale_offset = (sfb_row + row_block * 32) * _SF_STRIDE
                        txl.ptx.ld.global_.b32(
                            sfb_words[row_block], b_scale.ptr_to([scale_offset + scale_word])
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
                                ab_pipe.full.ptr_to([handle_stage]), txl.uint32(32_768)
                            )
                            txl.ptx[_TMA_G2S_2D](
                                smem_base + _A_OFFSET + handle_stage * _A_STAGE_BYTES,
                                txl.address_of(host[0]),
                                txl.cast(k_tile * _K_TILE, "int32"),
                                txl.cast(m_idx * _TILE, "int32"),
                                ab_pipe.full.ptr_to([handle_stage]),
                                txl.uint64(0),
                            )
                    with txl.if_(_elected()):
                        with txl.then_():
                            txl.ptx[_TMA_G2S_2D](
                                smem_base + _B_OFFSET + handle_stage * _A_STAGE_BYTES,
                                txl.address_of(host[1]),
                                txl.cast(k_tile * _K_TILE, "int32"),
                                txl.cast(n_idx * _TILE, "int32"),
                                ab_pipe.full.ptr_to([handle_stage]),
                                txl.uint64(0),
                            )
                txl.assign(work, work + num_clusters)
            for _ in range(_AB_STAGES):
                _wait_plain(ab_pipe.empty.ptr_to([tma_state.stage]), tma_state.phase)
                _advance(tma_state)

        with mma_role:
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            mma_state = txl.PipelineState(_AB_STAGES, phase=0)
            acc_state = txl.PipelineState(_ACC_STAGES, phase=1)
            work = txl.local_scalar("int32", init=cluster_work_id)
            accumulate = txl.local_scalar("uint32")
            with txl.while_(work < total_work):
                acc_stage = txl.local_scalar("int32", init=acc_state.stage)
                acc_phase = txl.local_scalar("int32", init=acc_state.phase)
                _wait_plain(acc_pipe.empty.ptr_to([acc_stage]), acc_phase)
                _advance(acc_state)
                txl.assign(accumulate, txl.uint32(0))
                with txl.serial(_K_DIM // _K_TILE) as _k_tile:
                    handle_stage = txl.local_scalar("int32", init=mma_state.stage)
                    handle_phase = txl.local_scalar("int32", init=mma_state.phase)
                    _wait_plain(ab_pipe.full.ptr_to([handle_stage]), handle_phase)
                    _advance(mma_state)
                    with txl.if_(_elected()):
                        with txl.then_():
                            txl.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](
                                txl.cast(tmem_base + _SFA_TMEM_COLUMN, "uint32"),
                                sfa_descriptor
                                + txl.cast(handle_stage * (_SF_STAGE_BYTES // 16), "uint64"),
                            )
                            txl.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](
                                txl.cast(tmem_base + _SFB_TMEM_COLUMN, "uint32"),
                                sfb_descriptor
                                + txl.cast(handle_stage * (_SF_STAGE_BYTES // 16), "uint64"),
                            )
                    for kphase in range(4):
                        selector = txl.uint32(kphase * 0x40000000)
                        sfa_tmem_addr = txl.cast(tmem_base + _SFA_TMEM_COLUMN + selector, "uint32")
                        sfb_tmem_addr = txl.cast(tmem_base + _SFB_TMEM_COLUMN + selector, "uint32")
                        runtime_instr_desc = txl.bitwise_and(
                            txl.uint32(_MMA_INSTR_BASE), txl.uint32(0x9FFFFFCF)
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
                                    txl.cast(tmem_base + acc_stage * _TILE, "uint32"),
                                    a_descriptor
                                    + txl.cast(
                                        handle_stage * (_A_STAGE_BYTES // 16) + kphase * 2, "uint64"
                                    ),
                                    b_descriptor
                                    + txl.cast(
                                        handle_stage * (_A_STAGE_BYTES // 16) + kphase * 2, "uint64"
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
                txl.assign(work, work + num_clusters)
            _advance(acc_state)
            _wait_plain(acc_pipe.empty.ptr_to([acc_state.stage]), acc_state.phase)

        with epilogue_role:
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            acc_state = txl.PipelineState(_ACC_STAGES, phase=0)
            work = txl.local_scalar("int32", init=cluster_work_id)
            drain = txl.alloc_local((32,), "float32")
            staged_words = txl.alloc_local((16,), "uint32")

            with txl.while_(work < total_work):
                m_idx, n_idx = scheduler_coords(work)
                token_base = m_idx * _TILE
                with txl.if_(warp < txl.uint32(4)):
                    with txl.then_():
                        acc_stage = txl.local_scalar("int32", init=acc_state.stage)
                        acc_phase = txl.local_scalar("int32", init=acc_state.phase)
                        _wait_plain(acc_pipe.full.ptr_to([acc_stage]), acc_phase)
                        _advance(acc_state)
                        row = warp * 32 + lane
                        n_base = n_idx * _TILE
                        for group in range(4):
                            tmem_address = txl.cast(
                                tmem_base + (warp << 21) + acc_stage * _TILE + group * 32,
                                "uint32",
                            )
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                *[drain[index] for index in range(32)], tmem_address
                            )
                            for pair in range(16):
                                txl.ptx.cvt.rn.bf16x2.f32(
                                    staged_words[pair], drain[pair * 2 + 1], drain[pair * 2]
                                )
                            out_word = (token_base + row) * _N_DIM + n_base + group * 32
                            for word in range(16):
                                word_off = out_word + 2 * word
                                txl.ptx.st.global_.b32(
                                    out.ptr_to([word_off]), staged_words[word]
                                )
                            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                        with txl.if_(_elected()):
                            with txl.then_():
                                txl.ptx.mbarrier.arrive.shared.b64(
                                    acc_pipe.empty.ptr_to([acc_stage]), txl.uint32(1)
                                )
                txl.assign(work, work + num_clusters)
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))

            with txl.if_(warp == 0):
                with txl.then_():
                    txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
                    txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                        tmem_base, txl.uint32(_TMEM_COLUMNS)
                    )

    kernel.__annotations__ = {
        "a_code": txl.Tensor((_M_DIM * _K_DIM,), "uint8"),
        "a_scale": txl.Tensor((_M_DIM * _SF_STRIDE,), "uint8"),
        "b_code": txl.Tensor((_N_DIM * _K_DIM,), "uint8"),
        "b_scale": txl.Tensor((_N_DIM * _SF_STRIDE,), "uint8"),
        "out": txl.Tensor((_M_DIM * _N_DIM,), "bfloat16"),
    }
    return txl.kernel()(kernel)


mxfp8_gemm = _make()
