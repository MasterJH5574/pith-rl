# BF16 GEMM + fused SwiGLU epilogue for B200 (sm_100a).
# Y[m,n] = bf16( silu(g) * u ); g = X[m,:] @ W[n,:]; u = X[m,:] @ W[1024+n,:]
# tcgen05 m128n128k16 BF16->FP32, TMA 4-stage pipeline, single driver thread.
# Patterns from tirx-lite examples (tcgen05_mma_tile, tma_load_box,
# cp_async_mbarrier) and tirx_kernels/gemm/fp16_bf16_gemm.py.
import tirx_kernels.tirx_lite as txl

MMA = "tcgen05.mma.cta_group::1.kind::f16"
TMA2D = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
TMEM_LD = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
ALLOC = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
DEALLOC = "tcgen05.dealloc.cta_group::1.sync.aligned.b32"
RELINQ = "tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned"

M_TILE = 128
N_TILE = 128
K_STAGE = 64
PIPE = 4
N_STAGES = 32                       # 2048 / K_STAGE
STAGE_BYTES = 49152                 # 3 x 128 x 64 x 2 bytes
STAGE_UNITS = 1024                  # one ring slot, in 16 B descriptor units
LOG2E = 1.4426950408889634


def make_kernel():
    @txl.kernel()
    def gemm_swiglu(
        X: txl.Tensor((4096, 2048), "bfloat16"),
        W: txl.Tensor((2048, 2048), "bfloat16"),
        Y: txl.Tensor((4096, 1024), "bfloat16"),
    ):
        # host preamble: tensor maps (box 64 k x 128 rows, 128 B swizzle)
        xmap = txl.stack_alloca("tensormap", 1)
        wmap = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(xmap, "bfloat16", 2, X.data, 2048, 4096, 4096,
                                       K_STAGE, M_TILE, 1, 1, 0, 3, 2, 0)
        txl.cu_tensor_map_encode_tiled(wmap, "bfloat16", 2, W.data, 2048, 2048, 4096,
                                       K_STAGE, M_TILE, 1, 1, 0, 3, 2, 0)

        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=256, block=128))
        smem = txl.smem_pool()
        pipe = txl.Pipeline(smem, PIPE, full="tma", empty="tcgen05",
                            init_full=1, init_empty=1)
        done = txl.TCGen05Bar(smem, 1)
        done.init(1)
        tmem_slot = smem.alloc((1,), "uint32", align=4)
        A = smem.alloc((PIPE, M_TILE, K_STAGE), "bfloat16",
                       swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
        Bg = smem.alloc((PIPE, N_TILE, K_STAGE), "bfloat16",
                        swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
        Bu = smem.alloc((PIPE, N_TILE, K_STAGE), "bfloat16",
                        swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)

        t = txl.thread_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        cta = txl.cta_id()
        m0 = (cta // 8) * M_TILE
        n0 = (cta % 8) * N_TILE

        with txl.if_(t == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        # tensor memory: 256 columns (g acc 0..127, u acc 128..255)
        with txl.if_(warp == 0), txl.then_():
            txl.ptx[ALLOC](txl.address_of(tmem_slot[0]), txl.uint32(256))
        txl.cuda.cta_sync()
        tmem = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(tmem, tmem_slot.ptr_to([0]))

        with txl.if_(t == 0), txl.then_():
            idesc = txl.alloc_local((1,), "uint32")
            txl.cuda.tcgen05.encode_instr_descriptor(
                txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16",
                b_dtype="bfloat16", M=128, N=128, K=16,
                trans_a=False, trans_b=False, n_cta_groups=1)
            da, _ = A[0].encode(major="k", mma_k=16)
            dbg, _ = Bg[0].encode(major="k", mma_k=16)
            dbu, _ = Bu[0].encode(major="k", mma_k=16)

            def tma_of(tile, slot):
                return tile[slot].ptr_to(0, 0)

            def load_stage(slot, k_off):
                # slot: constant python int for precharge, traced otherwise
                pipe.full.arrive(slot, tx_count=STAGE_BYTES)
                bar = pipe.full.ptr_to([slot])
                txl.ptx[TMA2D](tma_of(A, slot), txl.address_of(xmap),
                               txl.cast(k_off, "int32"), txl.cast(m0, "int32"), bar)
                txl.ptx[TMA2D](tma_of(Bg, slot), txl.address_of(wmap),
                               txl.cast(k_off, "int32"), txl.cast(n0, "int32"), bar)
                txl.ptx[TMA2D](tma_of(Bu, slot), txl.address_of(wmap),
                               txl.cast(k_off, "int32"), txl.cast(n0 + 1024, "int32"),
                               bar)

            for slot in range(PIPE):
                load_stage(slot, slot * K_STAGE)

            # per-iteration constants: consuming stage `it` from slot `it%PIPE`;
            # full[slot] wait is the (it//4+1)-th arrival, empty[slot] wait is
            # the (it//4+1)-th commit completion; the reload of that slot for
            # stage it+4 goes after the commit frees it.
            for it in range(N_STAGES):
                slot = it % PIPE
                fp = it // PIPE
                pipe.full.wait(slot, fp % 2)
                for kp in range(4):
                    off = slot * STAGE_UNITS + kp * 2
                    keep = (it > 0) or (kp > 0)
                    txl.ptx[MMA](tmem, da + off, dbg + off, idesc[0],
                                 0, 0, 0, 0, keep)
                    txl.ptx[MMA](tmem + 128, da + off, dbu + off, idesc[0],
                                 0, 0, 0, 0, keep)
                pipe.empty.arrive(slot)
                if it + PIPE < N_STAGES:
                    pipe.empty.wait(slot, fp % 2)
                    load_stage(slot, (it + PIPE) * K_STAGE)
            done.arrive(0)

        done.wait(0, 0)
        txl.ptx.tcgen05.fence__after_thread_sync()

        # epilogue: warp w owns tmem lanes 32 w .. 32 w + 31, all 128 columns
        row = m0 + warp * 32 + lane
        base = txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16))
        for c in range(4):
            tg = txl.alloc_local((32,), "float32")
            tu = txl.alloc_local((32,), "float32")
            txl.ptx[TMEM_LD](*[tg[j] for j in range(32)], tmem + base + c * 32)
            txl.ptx[TMEM_LD](*[tu[j] for j in range(32)], tmem + base + 128 + c * 32)
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            pk = txl.alloc_local((16,), "uint32")
            for j in range(16):
                e0 = txl.local_scalar("float32")
                e1 = txl.local_scalar("float32")
                r0 = txl.local_scalar("float32")
                r1 = txl.local_scalar("float32")
                y0 = txl.local_scalar("float32")
                y1 = txl.local_scalar("float32")
                txl.assign(e0, -LOG2E * tg[2 * j])
                txl.ptx.ex2.approx.ftz.f32(e0, e0)
                txl.assign(e1, -LOG2E * tg[2 * j + 1])
                txl.ptx.ex2.approx.ftz.f32(e1, e1)
                txl.assign(r0, txl.float32(1.0) + e0)
                txl.assign(r1, txl.float32(1.0) + e1)
                txl.ptx.rcp.approx.f32(r0, r0)
                txl.ptx.rcp.approx.f32(r1, r1)
                txl.assign(y0, tg[2 * j] * r0 * tu[2 * j])
                txl.assign(y1, tg[2 * j + 1] * r1 * tu[2 * j + 1])
                txl.ptx["cvt.rn.bf16x2.f32"](pk[j], y1, y0)
            col = n0 + c * 32
            for q in range(4):
                txl.ptx.st.global_.v4.b32(Y.ptr_to([row, col + q * 8]),
                                          pk[q * 4], pk[q * 4 + 1], pk[q * 4 + 2],
                                          pk[q * 4 + 3])

        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx[RELINQ]()
            txl.ptx[DEALLOC](tmem, txl.uint32(256))

    return gemm_swiglu


gemm_swiglu = make_kernel()
