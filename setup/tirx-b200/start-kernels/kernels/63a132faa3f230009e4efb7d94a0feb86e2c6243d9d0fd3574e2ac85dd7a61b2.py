# M-grouped FP8 GEMM, contiguous (DeepGEMM-style) layout, B200 (sm_100a).
# Per CTA: 128 M-rows (one aligned group) x 128 N tile. 128 threads; thread
# tid owns row m0+tid. Per 128-K chunk c (8 total): TMA loads A/B 128x128
# e4m3 tiles (128B-swizzled smem); 4x tcgen05.mma f8f6f4 m128n128k32 writes
# the UNSCALED chunk product into a single 128-col TMEM region; all threads
# tcgen05.ld 32x32b.x32 x4 it and fold into a resident fp32 accumulator with
# the power-of-two scale SFA[row][c]*SFB[g][nb][c]; final bf16 epilogue.
# Barriers: full_mma(1/cnt1) expect_tx+commit; tmem_empty(1/cnt128) consumer
# arrives post tcgen05.ld; smem_empty(2/cnt1) commits; exact parities below.

import tirx_kernels.tirx_lite as txl

_MMA = "tcgen05.mma.cta_group::1.kind::f8f6f4"
_TL = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
_TMA_A = "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::1"
_TMA_B = "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::1"


@txl.kernel()
def grouped_fp8_gemm(
    A: txl.Tensor((16384, 1024), "uint8"),
    SFA: txl.Tensor((16384, 8), "float32"),
    B: txl.Tensor((4, 512, 1024), "uint8"),
    SFB: txl.Tensor((4, 4, 8), "float32"),
    M_INDICES: txl.Tensor((16384,), "int32"),
    D: txl.Tensor((16384, 512), "bfloat16"),
):
    amap = txl.stack_alloca("tensormap", 1)
    bmap = txl.stack_alloca("tensormap", 1)
    txl.cu_tensor_map_encode_tiled(
        amap, "uint8", 3, A.data,
        128, 8, 16384, 128, 1024, 128, 1, 128, 1, 1, 1, 0, 3, 2, 0,
    )
    txl.cu_tensor_map_encode_tiled(
        bmap, "uint8", 3, B.data,
        1024, 512, 4, 1024, 524288, 128, 128, 1, 1, 1, 1, 0, 3, 2, 0,
    )

    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=[128, 4, 1], block=128))

    m0 = txl.cuda.block_idx("x") * 128
    nb = txl.cuda.block_idx("y")
    tid = txl.thread_id()
    warp = tid >> 5
    row = m0 + tid

    gid = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(gid, M_INDICES.ptr_to([m0]))
    with txl.if_(gid != txl.int32(-1)), txl.then_():

        smem = txl.smem_pool()
        tmem_slot = smem.alloc((1,), "uint32")
        smem_full = txl.TCGen05Bar(smem.pool, 4)
        mma_done = txl.TCGen05Bar(smem.pool, 4)
        tmem_empty = txl.MBarrier(smem.pool, 1)
        smem_empty = txl.TCGen05Bar(smem.pool, 2)
        with txl.if_(tid == 0), txl.then_():
            smem_full.init(1)
            mma_done.init(1)
            tmem_empty.init(128)
            smem_empty.init(1)
        smem.alloc((1, 932), "uint8")
        a_sm = smem.alloc((2, 128, 128), "uint8", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        b_sm = smem.alloc((2, 128, 128), "uint8", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)

        idesc = txl.local_scalar("uint32")
        with txl.if_(warp == 0), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                txl.address_of(tmem_slot[0]), txl.uint32(512)
            )
            txl.cuda.tcgen05.encode_instr_descriptor(
                txl.address_of(idesc),
                d_dtype="float32", a_dtype="float8_e4m3fn", b_dtype="float8_e4m3fn",
                M=128, N=128, K=32, trans_a=False, trans_b=False, n_cta_groups=1,
            )
        txl.cuda.cta_sync()
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()

        taddr = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(taddr, tmem_slot.ptr_to([0]))

        acc = txl.alloc_local((128,), "float32")
        for j in range(128):
            txl.ptx.mov.f32(acc[j], txl.float32(0.0))

        sca = txl.local_scalar("float32")
        scb = txl.local_scalar("float32")
        scal = txl.local_scalar("float32")

        with txl.serial(8) as c:
            s = c & 1
            fslot = c & 3
            fpar = (c >> 2) & 1
            # ---- loader: thread 0 ----
            with txl.if_(tid == 0), txl.then_():
                with txl.if_(c >= 2), txl.then_():
                    txl.cuda.mbarrier_wait(smem_empty.ptr_to([s]), ((c - 2) >> 1) & 1)
                mbar_a = txl.cuda.cvta_generic_to_shared(smem_full.ptr_to([fslot]))
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(mbar_a, txl.uint32(32768))
                txl.ptx[_TMA_A](
                    a_sm[s].ptr_to(0, 0), txl.address_of(amap),
                    txl.int32(0), txl.cast(c, ty="int32"), txl.cast(m0, ty="int32"), mbar_a,
                )
                txl.ptx[_TMA_B](
                    b_sm[s].ptr_to(0, 0), txl.address_of(bmap),
                    txl.cast(c * 128, ty="int32"), txl.cast(nb * 128, ty="int32"),
                    txl.cast(gid, ty="int32"), mbar_a,
                )
            # ---- MMA: lane 0 only (tcgen05.mma is single-lane issued) ----
            with txl.if_(tid == 0), txl.then_():
                with txl.if_(c >= 1), txl.then_():
                    tmem_empty.wait(0, (c - 1) & 1)
                smem_full.wait(fslot, fpar)
                desc_a = a_sm[s].mma_desc("k")
                desc_b = b_sm[s].mma_desc("k")
                for ki in range(4):
                    txl.ptx[_MMA](
                        taddr,
                        desc_a + 2 * ki, desc_b + 2 * ki, idesc,
                        0, 0, 0, 0,
                        (ki > 0),
                    )
                mma_done.arrive(fslot)
                smem_empty.arrive(s)
            # ---- consumer: all threads ----
            smem_full.wait(fslot, fpar)
            mma_done.wait(fslot, fpar)
            txl.ptx.ld.global_.f32(sca, SFA.ptr_to([row, c]))
            txl.ptx.ld.global_.f32(scb, SFB.ptr_to([gid, nb, c]))
            txl.ptx.mul.f32(scal, sca, scb)
            for j in range(4):
                r32 = txl.alloc_local((32,), "float32")
                txl.ptx[_TL](*[r32[k] for k in range(32)], txl.cast(taddr + j * 32, ty="uint32"))
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                for k in range(32):
                    txl.ptx.fma.rn.f32(acc[j * 32 + k], scal, r32[k], acc[j * 32 + k])
            tmem_empty.arrive(0)

        # ---- epilogue ----
        ok = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(ok, M_INDICES.ptr_to([row]))
        with txl.if_(ok != txl.int32(-1)), txl.then_():
            for j in range(16):
                u = txl.alloc_local((4,), "uint32")
                for k in range(4):
                    txl.ptx.cvt.rn.bf16x2.f32(
                        u[k], acc[j * 8 + 2 * k + 1], acc[j * 8 + 2 * k]
                    )
                txl.ptx.st.global_.v4.b32(
                    D.ptr_to([row, nb * 128 + j * 8]), u[0], u[1], u[2], u[3]
                )

        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](taddr, txl.uint32(512))
