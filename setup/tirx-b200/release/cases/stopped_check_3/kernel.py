import tirx_kernels.tirx_lite as txl

MMA = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X"
ST4 = "tcgen05.st.sync.aligned.32x32b.x4.b32"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
LD64 = "tcgen05.ld.sync.aligned.32x32b.x64.b32"
ALLOC = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
DEALLOC = "tcgen05.dealloc.cta_group::1.sync.aligned.b32"
TM2D = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"

MT, NT, KB = 128, 128, 256
DS = 6
NB = 16  # 16 stages per tile (K = 16 * 256)
ABY = MT * (KB // 2)  # 16384 bytes
TXA = 2 * ABY         # 32768 TMA tx bytes per stage
NCOLS = 512
GRID = 148
NPING = 512
SFA_BASE = 256
SFB_BASE = 260


@txl.kernel()
def nvfp4_gemm(A: txl.Tensor((2048, 2048), "uint8"), SFA: txl.Tensor((2048, 256), "uint8"),
               GA: txl.Tensor((1,), "float32"), B: txl.Tensor((4096, 2048), "uint8"),
               SFB: txl.Tensor((4096, 256), "uint8"), GB: txl.Tensor((1,), "float32"),
               D: txl.Tensor((2048, 4096), "bfloat16")):
    a_map = txl.stack_alloca("tensormap", 1)
    b_map = txl.stack_alloca("tensormap", 1)
    txl.cu_tensor_map_encode_tiled(a_map, "uint8", 2, A.data, 2048, 2048, 2048, 128, 128, 1, 1, 0, 3, 0, 0)
    txl.cu_tensor_map_encode_tiled(b_map, "uint8", 2, B.data, 2048, 2048, 2048, 128, 128, 1, 1, 0, 3, 0, 0)

    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=GRID, block=256))
    t = txl.thread_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    cta = txl.cta_id()

    pool = txl.smem_pool()
    a_s = pool.alloc([ABY // 4 * DS], "uint32", align=128)
    b_s = pool.alloc([ABY // 4 * DS], "uint32", align=128)
    full = pool.alloc([DS], "uint64", align=8)
    empty = pool.alloc([DS], "uint64", align=8)
    slot = pool.alloc([1], "uint32", align=4)
    alpha_s = pool.alloc([1], "float32", align=4)

    sw = txl.alloc_local((4,), "uint32")
    ga_f = txl.local_scalar("float32")
    gb_f = txl.local_scalar("float32")
    alpha = txl.local_scalar("float32")

    with txl.if_(warp == 0), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            for i in range(DS):
                txl.ptx.mbarrier.init.shared.b64(full.ptr_to([i]), txl.uint32(1))
                txl.ptx.mbarrier.init.shared.b64(empty.ptr_to([i]), txl.uint32(1))
                txl.ptx.mbarrier.arrive.shared.b64(empty.ptr_to([i]))
            txl.ptx.fence.mbarrier_init.release.cluster()
            txl.ptx.ld.global_.f32(ga_f, GA.ptr_to([0]))
            txl.ptx.ld.global_.f32(gb_f, GB.ptr_to([0]))
            g1 = txl.local_scalar("float32")
            g2 = txl.local_scalar("float32")
            txl.ptx.rcp.approx.f32(g1, ga_f)
            txl.ptx.rcp.approx.f32(g2, gb_f)
            txl.ptx.mul.rn.f32(alpha, g1, g2)
            txl.ptx.st.shared.f32(alpha_s.ptr_to([0]), alpha)
    with txl.if_(warp == 0), txl.then_():
        txl.ptx[ALLOC](txl.address_of(slot[0]), txl.uint32(NCOLS))
    txl.ptx.bar.sync(txl.uint32(0))
    tmem = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(tmem, slot.ptr_to([0]))
    txl.ptx.ld.shared.f32(alpha, alpha_s.ptr_to([0]))
    idesc = txl.alloc_local((1,), "uint32")
    a_desc, b_desc = txl.SmemDescriptor(), txl.SmemDescriptor()
    with txl.if_(lane == 0), txl.then_():
        txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
            txl.address_of(idesc[0]), d_dtype="float32", a_dtype="float4_e2m1fn",
            b_dtype="float4_e2m1fn", sfa_dtype="float8_e4m3fn", sfb_dtype="float8_e4m3fn",
            M=128, N=128, K=64, trans_a=False, trans_b=False)
        a_desc.init(a_s.ptr_to([0]), ldo=0, sdo=32, swizzle=3)
        b_desc.init(b_s.ptr_to([0]), ldo=0, sdo=32, swizzle=3)
    txl.ptx.bar.sync(txl.uint32(0))
    acc = txl.alloc_local((64,), "uint32")

    for d in range(4):
        tile = d * GRID + cta
        with txl.if_(tile < NPING), txl.then_():
            m0 = (tile // 32) * MT
            n0 = (tile % 32) * NT
            abase = (d & 1) * 128
            for g in range(NB):
                stg = g % DS
                pha = (3 * d + g // DS) % 2
                with txl.if_(warp == 0), txl.then_():
                    with txl.if_(lane == 0), txl.then_():
                        txl.cuda.mbarrier_wait(empty.ptr_to([stg]), pha)
                        txl.ptx.mbarrier.arrive.expect_tx.b64(
                            txl.reinterpret(full.ptr_to([stg]), ty="handle"), txl.uint32(TXA))
                        for c1 in range(4):
                            txl.ptx[TM2D](txl.reinterpret(a_s.ptr_to([stg * 4096 + c1 * 1024]), ty="handle"),
                                          txl.address_of(a_map), txl.int32(g * 128), txl.int32(m0) + 32 * c1,
                                          txl.cuda.cvta_generic_to_shared(txl.reinterpret(full.ptr_to([stg]), ty="handle")))
                            txl.ptx[TM2D](txl.reinterpret(b_s.ptr_to([stg * 4096 + c1 * 1024]), ty="handle"),
                                          txl.address_of(b_map), txl.int32(g * 128), txl.int32(n0) + 32 * c1,
                                          txl.cuda.cvta_generic_to_shared(txl.reinterpret(full.ptr_to([stg]), ty="handle")))
                pg = d * NB + g - 1
                if pg >= 0:
                    s_prev = pg % DS
                    par_s = ((pg - s_prev) // DS + 1) % 2
                    txl.cuda.mbarrier_wait(empty.ptr_to([s_prev]), par_s)
                txl.cuda.mbarrier_wait(full.ptr_to([stg]), pha)
                with txl.if_(warp < 4), txl.then_():
                    for c in range(4):
                        txl.ptx.ld.global_.u32(sw[c], SFA.ptr_to([m0 + 32 * c + lane, g * 4]))
                    txl.ptx[ST4](tmem + SFA_BASE + txl.shift_left(txl.cast(32 * (warp % 4), "uint32"),
                                                                  txl.uint32(16)),
                                 sw[0], sw[1], sw[2], sw[3])
                with txl.if_(warp >= 4), txl.then_():
                    for c in range(4):
                        txl.ptx.ld.global_.u32(sw[c], SFB.ptr_to([n0 + 32 * c + lane, g * 4]))
                    txl.ptx[ST4](tmem + SFB_BASE + txl.shift_left(txl.cast(32 * (warp % 4), "uint32"),
                                                                  txl.uint32(16)),
                                 sw[0], sw[1], sw[2], sw[3])
                txl.ptx.tcgen05.wait__st.sync.aligned()
                txl.ptx.bar.sync(txl.uint32(0))
                with txl.if_(warp == 0), txl.then_():
                    with txl.if_(lane == 0), txl.then_():
                        for k in range(4):
                            da = a_desc.add_16B_offset(stg * MT * KB // 32 + k * 2)
                            db = b_desc.add_16B_offset(stg * NT * KB // 32 + k * 2)
                            txl.ptx[MMA](tmem + abase, da, db, idesc[0],
                                         tmem + SFA_BASE, tmem + SFB_BASE, g > 0)
                        txl.ptx[COMMIT](empty.ptr_to([stg]))
            with txl.if_(warp < 4), txl.then_():
                txl.cuda.mbarrier_wait(empty.ptr_to([3]), 1)
                out_row = m0 + (warp % 4) * 32 + lane
                for s in (0, 1):
                    txl.ptx[LD64](*[acc[j] for j in range(64)],
                                  tmem + abase + s * 64 + txl.shift_left(txl.cast(32 * (warp % 4), "uint32"),
                                                                         txl.uint32(16)))
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    for i in range(8):
                        f0 = alpha * txl.reinterpret(acc[8 * i + 0], ty="float32")
                        f1 = alpha * txl.reinterpret(acc[8 * i + 1], ty="float32")
                        f2 = alpha * txl.reinterpret(acc[8 * i + 2], ty="float32")
                        f3 = alpha * txl.reinterpret(acc[8 * i + 3], ty="float32")
                        f4 = alpha * txl.reinterpret(acc[8 * i + 4], ty="float32")
                        f5 = alpha * txl.reinterpret(acc[8 * i + 5], ty="float32")
                        f6 = alpha * txl.reinterpret(acc[8 * i + 6], ty="float32")
                        f7 = alpha * txl.reinterpret(acc[8 * i + 7], ty="float32")
                        p0 = txl.local_scalar("uint32")
                        p1 = txl.local_scalar("uint32")
                        p2 = txl.local_scalar("uint32")
                        p3 = txl.local_scalar("uint32")
                        txl.ptx.cvt.rn.bf16x2.f32(p0, f1, f0)
                        txl.ptx.cvt.rn.bf16x2.f32(p1, f3, f2)
                        txl.ptx.cvt.rn.bf16x2.f32(p2, f5, f4)
                        txl.ptx.cvt.rn.bf16x2.f32(p3, f7, f6)
                        txl.ptx.st.global_.v4.b32(D.ptr_to([out_row, n0 + s * 64 + 8 * i]), p0, p1, p2, p3)
    with txl.if_(warp == 0), txl.then_():
        txl.ptx[DEALLOC](tmem, txl.uint32(NCOLS))
