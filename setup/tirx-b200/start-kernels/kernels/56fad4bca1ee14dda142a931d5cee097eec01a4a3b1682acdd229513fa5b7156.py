import tirx_kernels.tirx_lite as txl

MMA = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X"
ST4 = "tcgen05.st.sync.aligned.32x32b.x4.b32"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
LD64 = "tcgen05.ld.sync.aligned.32x32b.x64.b32"
ALLOC = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
DEALLOC = "tcgen05.dealloc.cta_group::1.sync.aligned.b32"

TICKS = txl.uint32(0x989680)
S = 4
ABB = 12288
SFA_BASE = 256
SFB_BASE = 272
NCOLS = 512
GRID = 256


def _wait(bar, phase):
    done = txl.local_scalar("uint32", init=txl.uint32(0))
    with txl.while_(done == txl.uint32(0)):
        txl.ptx.mbarrier.try_wait.parity.acquire.cta.shared__cta.b64(
            done, bar, txl.cast(phase, "uint32"), TICKS)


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
    a_b = pool.alloc([S, ABB], "uint8", align=128)
    full = pool.alloc([S], "uint64", align=8)
    free = pool.alloc([S], "uint64", align=8)
    done = pool.alloc([1], "uint64", align=8)
    slot = pool.alloc([1], "uint32", align=4)
    alpha_s = pool.alloc([1], "float32", align=4)
    pool.commit(pool.bytes + 128)

    a4 = txl.alloc_local((4,), "uint32")
    b4 = txl.alloc_local((4,), "uint32")
    sw = txl.alloc_local((4,), "uint32")
    sw2 = txl.alloc_local((4,), "uint32")
    ga_v = txl.local_scalar("float32")
    gb_v = txl.local_scalar("float32")
    alpha = txl.local_scalar("float32")
    st64 = txl.local_scalar("uint64")

    with txl.if_(warp == 0), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            for i in range(S):
                txl.ptx.mbarrier.init.shared.b64(full.ptr_to([i]), txl.uint32(256))
                txl.ptx.mbarrier.init.shared.b64(free.ptr_to([i]), txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(done.ptr_to([0]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
            for i in range(S):
                txl.ptx.mbarrier.arrive.shared.b64(st64, free.ptr_to([i]), txl.uint32(1))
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

    rowb = t // 2
    c16 = t & 1
    m0 = (cta // 16) * 128
    n0 = (cta % 16) * 256
    idesc = txl.alloc_local((1,), "uint32")
    a_descs = [txl.SmemDescriptor() for _ in range(S)]
    b_descs = [txl.SmemDescriptor() for _ in range(S)]
    with txl.if_(warp == 0), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
                txl.address_of(idesc[0]), d_dtype="float32", a_dtype="float4_e2m1fn",
                b_dtype="float4_e2m1fn", sfa_dtype="float8_e4m3fn", sfb_dtype="float8_e4m3fn",
                M=128, N=256, K=64, trans_a=False, trans_b=False)
    for i in range(S):
        a_descs[i].init(a_b.ptr_to([i, 0]), ldo=8, sdo=16, swizzle=0)
        b_descs[i].init(a_b.ptr_to([i, 4096]), ldo=8, sdo=16, swizzle=0)

    for kt in range(64):
        s = kt & 3
        ph = (kt >> 2) & 1
        _wait(free.ptr_to([s]), ph)
        col = txl.cast(kt * 32 + 16 * c16, "int32")
        offA = txl.cast((rowb // 8) * 256 + 128 * c16 + (rowb % 8) * 16, "int32")
        txl.ptx.ld.global_.v4.b32(a4[0], a4[1], a4[2], a4[3], A.ptr_to([m0 + rowb, col]))
        for h in (0, 1):
            rb = rowb + 128 * h
            offB = txl.cast(4096 + (rb // 8) * 256 + 128 * c16 + (rb % 8) * 16, "int32")
            txl.ptx.ld.global_.v4.b32(b4[0], b4[1], b4[2], b4[3], B.ptr_to([n0 + rb, col]))
            txl.ptx.st.shared.v4.b32(a_b.ptr_to([s, offB]), b4[0], b4[1], b4[2], b4[3])
        txl.ptx.st.shared.v4.b32(a_b.ptr_to([s, offA]), a4[0], a4[1], a4[2], a4[3])

        with txl.if_(warp < 4), txl.then_():
            for c in range(4):
                txl.ptx.ld.global_.u32(sw[c], SFA.ptr_to([m0 + 32 * c + lane, kt * 4]))
            txl.ptx[ST4](tmem + txl.cast(SFA_BASE + 4 * s + txl.shift_left(txl.cast(32 * warp, "uint32"), txl.uint32(16)), "uint32"),
                         sw[0], sw[1], sw[2], sw[3])
        with txl.if_(warp < 4), txl.then_():
            for c in range(4):
                txl.ptx.ld.global_.u32(sw[c], SFB.ptr_to([n0 + 32 * c + lane, kt * 4]))
            txl.ptx[ST4](tmem + txl.cast(SFB_BASE + 8 * s + txl.shift_left(txl.cast(32 * warp, "uint32"), txl.uint32(16)), "uint32"),
                         sw[0], sw[1], sw[2], sw[3])
        with txl.if_(warp >= 4), txl.then_():
            for c in range(4):
                txl.ptx.ld.global_.u32(sw[c], SFB.ptr_to([n0 + 128 + 32 * c + lane, kt * 4]))
            txl.ptx[ST4](tmem + txl.cast(SFB_BASE + 8 * s + 4 + txl.shift_left(txl.cast(32 * (warp - 4), "uint32"), txl.uint32(16)), "uint32"),
                         sw[0], sw[1], sw[2], sw[3])
        txl.ptx.tcgen05.wait__st.sync.aligned()

        txl.ptx["fence.proxy.async.shared::cta"]()
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.ptx.mbarrier.arrive.shared.b64(st64, full.ptr_to([s]), txl.uint32(1))
        txl.ptx.bar.sync(txl.uint32(0))
        txl.ptx.tcgen05.fence__after_thread_sync()

        with txl.if_(warp == 0), txl.then_():
            with txl.if_(lane == 0), txl.then_():
                _wait(full.ptr_to([s]), ph)
                txl.ptx[MMA](tmem, a_descs[s].desc, b_descs[s].desc, idesc[0],
                             tmem + txl.cast(SFA_BASE + 4 * s, "uint32"),
                             tmem + txl.cast(SFB_BASE + 8 * s, "uint32"), txl.bool(kt > 0))
                txl.ptx[COMMIT](free.ptr_to([s]))
                _wait(free.ptr_to([s]), ph ^ 1)
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx.bar.sync(txl.uint32(0))
        txl.ptx["fence.proxy.async.shared::cta"]()
        txl.ptx.tcgen05.fence__before_thread_sync()

    with txl.if_(warp == 0), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            txl.ptx[COMMIT](done.ptr_to([0]))
        _wait(done.ptr_to([0]), txl.uint32(0))
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    acc = txl.alloc_local((64,), "uint32")
    rowc = 32 * (warp % 4)
    colc = 128 * (warp // 4)
    dout = m0 + rowc + lane
    for rd in (0, 1):
        txl.ptx[LD64](*[acc[j] for j in range(64)],
                      tmem + txl.cast(txl.shift_left(txl.cast(rowc, "uint32"), txl.uint32(16)) + colc + 64 * rd, "uint32"))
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
            txl.ptx.st.global_.v4.b32(D.ptr_to([dout, n0 + colc + 64 * rd + 8 * i]), p0, p1, p2, p3)
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 0), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx[DEALLOC](tmem, txl.uint32(NCOLS))
