import tirx_kernels.tirx_lite as txl

MMA = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X"
ST4 = "tcgen05.st.sync.aligned.32x32b.x4.b32"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
LD64 = "tcgen05.ld.sync.aligned.32x32b.x64.b32"
ALLOC = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
DEALLOC = "tcgen05.dealloc.cta_group::1.sync.aligned.b32"

MT, NT, KT = 128, 128, 64
NB = 4096 // KT
NTILES = 512
GRID = 256
TP = 4
TP = 2
SFA_BASE, SFB_BASE = 128, 132
NCOLS = 512


@txl.kernel()
def nvfp4_gemm(A: txl.Tensor((2048, 2048), "uint8"), SFA: txl.Tensor((2048, 256), "uint8"),
               GA: txl.Tensor((1,), "float32"), B: txl.Tensor((4096, 2048), "uint8"),
               SFB: txl.Tensor((4096, 256), "uint8"), GB: txl.Tensor((1,), "float32"),
               D: txl.Tensor((2048, 4096), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=GRID, block=256))
    t = txl.thread_id()
    warp = txl.warp_id()
    lane = t % 32
    cta = txl.cta_id()

    pool = txl.smem_pool()
    a_s = pool.alloc([4096], "uint8", align=128)
    b_s = pool.alloc([4096], "uint8", align=128)
    bar = pool.alloc([2], "uint64", align=8)
    slot = pool.alloc([1], "uint32", align=4)
    alpha_s = pool.alloc([1], "float32", align=4)
    a4 = txl.alloc_local((4,), "uint32")
    b4 = txl.alloc_local((4,), "uint32")
    sw = txl.alloc_local((4,), "uint32")
    ga_v = txl.local_scalar("float32")
    gb_v = txl.local_scalar("float32")
    alpha = txl.local_scalar("float32")

    with txl.if_(warp == 0), txl.then_():
        for i in range(2):
            txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([i]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.ld.global_.f32(ga_v, GA.ptr_to([0]))
            txl.ptx.ld.global_.f32(gb_v, GB.ptr_to([0]))
            g1 = txl.local_scalar("float32")
            g2 = txl.local_scalar("float32")
            txl.ptx.rcp.approx.f32(g1, ga_v)
            txl.ptx.rcp.approx.f32(g2, gb_v)
            txl.ptx.mul.rn.f32(alpha, g1, g2)
            txl.ptx.st.shared.f32(alpha_s.ptr_to([0]), alpha)
    with txl.if_(warp == 0), txl.then_():
        txl.ptx[ALLOC](txl.address_of(slot[0]), txl.uint32(NCOLS))
    txl.ptx["fence.proxy.async.shared::cta"]()
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    tmem = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(tmem, slot.ptr_to([0]))
    txl.ptx.ld.shared.f32(alpha, alpha_s.ptr_to([0]))

    idesc = txl.alloc_local((1,), "uint32")
    a_desc, b_desc = txl.SmemDescriptor(), txl.SmemDescriptor()
    with txl.if_(warp == 0), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
                txl.address_of(idesc[0]), d_dtype="float32", a_dtype="float4_e2m1fn",
                b_dtype="float4_e2m1fn", sfa_dtype="float8_e4m3fn", sfb_dtype="float8_e4m3fn",
                M=128, N=128, K=64, trans_a=False, trans_b=False)
            a_desc.init(a_s.ptr_to([0]), ldo=8, sdo=16, swizzle=0)
            b_desc.init(b_s.ptr_to([0]), ldo=8, sdo=16, swizzle=0)

    for tp in range(TP):
        tile = tp * GRID + cta
        m0 = (tile // 32) * MT
        n0 = (tile % 32) * NT
        for jb in range(NB):
            for h in (0, 1):
                txl.ptx.ld.global_.v4.b32(a4[0], a4[1], a4[2], a4[3],
                                          A.ptr_to([m0 + t // 2, jb * 32 + 16 * h]))
                txl.ptx.ld.global_.v4.b32(b4[0], b4[1], b4[2], b4[3],
                                          B.ptr_to([n0 + t // 2, jb * 32 + 16 * h]))
                off = ((t // 2) // 8) * 256 + h * 128 + ((t // 2) % 8) * 16
                txl.ptx.st.shared.v4.b32(a_s.ptr_to([off]), a4[0], a4[1], a4[2], a4[3])
                txl.ptx.st.shared.v4.b32(b_s.ptr_to([off]), b4[0], b4[1], b4[2], b4[3])

            with txl.if_(warp < 4), txl.then_():
                for c in range(4):
                    txl.ptx.ld.global_.u32(sw[c], SFA.ptr_to([m0 + 32 * c + lane, jb * 4]))
                txl.ptx[ST4](tmem + SFA_BASE + txl.shift_left(txl.cast(32 * (warp % 4), "uint32"),
                                                              txl.uint32(16)),
                             sw[0], sw[1], sw[2], sw[3])
            with txl.if_(warp >= 4), txl.then_():
                for c in range(4):
                    txl.ptx.ld.global_.u32(sw[c], SFB.ptr_to([n0 + 32 * c + lane, jb * 4]))
                txl.ptx[ST4](tmem + SFB_BASE + txl.shift_left(txl.cast(32 * (warp % 4), "uint32"),
                                                              txl.uint32(16)),
                             sw[0], sw[1], sw[2], sw[3])
            txl.ptx.tcgen05.wait__st.sync.aligned()

            txl.ptx["fence.proxy.async.shared::cta"]()
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.ptx.bar.sync(txl.uint32(0))
            txl.ptx.tcgen05.fence__after_thread_sync()
            with txl.if_(warp == 0), txl.then_():
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx[MMA](tmem, a_desc.desc, b_desc.desc, idesc[0],
                                 tmem + SFA_BASE, tmem + SFB_BASE, jb > 0)
                    txl.ptx[COMMIT](bar.ptr_to([(tp * 64 + jb) % 2]))
            if jb < NB - 1 or tp < TP - 1:
                with txl.if_(warp == 0), txl.then_():
                    with txl.if_(lane == 0), txl.then_():
                        txl.cuda.mbarrier_wait(bar.ptr_to([(tp * 64 + jb) % 2]), ((tp * 64 + jb) >> 1) % 2)
                txl.ptx.tcgen05.fence__after_thread_sync()
                txl.ptx.bar.sync(txl.uint32(0))
                txl.ptx["fence.proxy.async.shared::cta"]()
                txl.ptx.tcgen05.fence__before_thread_sync()

        with txl.if_(warp == 0), txl.then_():
            with txl.if_(lane == 0), txl.then_():
                txl.cuda.mbarrier_wait(bar.ptr_to([1]), 1)
        txl.ptx.bar.sync(txl.uint32(0))
        with txl.if_(warp < 4), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            acc = txl.alloc_local((64,), "uint32")
            out_row = m0 + 32 * warp + lane
            for s in (0, 1):
                txl.ptx[LD64](*[acc[j] for j in range(64)],
                              tmem + s * 64 + txl.shift_left(txl.cast(32 * warp, "uint32"), txl.uint32(16)))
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
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.ptx.bar.sync(txl.uint32(0))

    with txl.if_(warp == 0), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx[DEALLOC](tmem, txl.uint32(NCOLS))
