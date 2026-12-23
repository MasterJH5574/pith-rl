import tirx_kernels.tirx_lite as txl

M_, N_, K_ = 2048, 4096, 2048
TM, TN, KB = 128, 64, K_ // 32
STAGES = 3

_CP = "tcgen05.cp.cta_group::1.32x128b.warpx4"
_MMA = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X"
_ALLOC = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
_DEALLOC = "tcgen05.dealloc.cta_group::1.sync.aligned.b32"
_LDX64 = "tcgen05.ld.sync.aligned.32x32b.x64.b32"


@txl.kernel()
def mxfp8_gemm(A: txl.Tensor((M_, K_), "uint8"),
               SFA: txl.Tensor((M_, KB), "uint8"),
               B: txl.Tensor((N_, K_), "uint8"),
               SFB: txl.Tensor((N_, KB), "uint8"),
               D: txl.Tensor((M_, N_), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(M_ // TM, N_ // TN), block=128))
    t = txl.thread_id()
    w = txl.warp_id()
    lane = txl.lane_id()
    m0 = 128 * txl.cta_id()[0]
    n0 = 64 * txl.cta_id()[1]

    pool = txl.smem_pool()
    a_s = pool.alloc([STAGES * 4096], "uint8", align=128)
    b_s = pool.alloc([STAGES * 2048], "uint8", align=128)
    sfa_s = pool.alloc([STAGES * 512], "uint8", align=128)
    sfb_s = pool.alloc([STAGES * 512], "uint8", align=128)
    slot = pool.alloc([1], "uint32", align=4)
    pr = txl.Pipeline(pool, STAGES, full="mbar", empty="tcgen05", init_full=128, init_empty=1)
    done = txl.TCGen05Bar(pool, 1)
    done.init(1)

    with txl.if_(t == 0), txl.then_():
        txl.ptx.fence.mbarrier_init.release.cluster()
    with txl.if_(w == 0), txl.then_():
        txl.ptx[_ALLOC](txl.address_of(slot[0]), txl.uint32(128))
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0), txl.uint32(128))
    txl.ptx.tcgen05.fence__after_thread_sync()

    idesc = txl.alloc_local((1,), "uint32")
    txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
        txl.address_of(idesc[0]), d_dtype="float32", a_dtype="float8_e4m3fn",
        b_dtype="float8_e4m3fn", sfa_dtype="float8_e8m0fnu", sfb_dtype="float8_e8m0fnu",
        M=128, N=64, K=32, trans_a=False, trans_b=False, n_cta_groups=1)

    a_desc = txl.SmemDescriptor()
    b_desc = txl.SmemDescriptor()
    sfa_desc = txl.SmemDescriptor()
    sfb_desc = txl.SmemDescriptor()
    tm = txl.local_scalar("uint32")

    def load_block(bb):
        sb = bb % STAGES
        for h in range(2):
            txl.ptx["cp.async.cg.shared.global"](
                a_s.ptr_to([sb * 4096 + (t // 8) * 256 + (t % 8) * 16 + h * 128]),
                A.ptr_to([m0 + t, bb * 32 + h * 16]), 16, 16)
        r64 = t % 64
        hx = t // 64
        txl.ptx["cp.async.cg.shared.global"](
            b_s.ptr_to([sb * 2048 + (r64 // 8) * 256 + (r64 % 8) * 16 + hx * 128]),
            B.ptr_to([n0 + r64, bb * 32 + hx * 16]), 16, 16)
        sf = txl.local_scalar("uint8", init=txl.uint8(0))
        txl.ptx.ld.global_.u8(sf, SFA.ptr_to([m0 + t // 4 + 32 * (t % 4), bb]))
        txl.ptx.st.shared.u32(sfa_s.ptr_to([sb * 512 + 16 * (t // 4) + 4 * (t % 4)]),
                              txl.cast(sf, "uint32"))
        s2 = txl.local_scalar("uint8", init=txl.uint8(0))
        with txl.if_(t % 4 < 2), txl.then_():
            txl.ptx.ld.global_.u8(s2, SFB.ptr_to([n0 + t // 4 + 32 * (t % 4), bb]))
        txl.ptx.st.shared.u32(sfb_s.ptr_to([sb * 512 + 16 * (t // 4) + 4 * (t % 4)]),
                              txl.cast(s2, "uint32"))
        txl.ptx.cp.async_.commit_group()
        txl.ptx.cp.async_.wait_group(txl.int32(0))
        txl.ptx["fence.proxy.async.shared::cta"]()
        txl.ptx["cp.async.mbarrier.arrive.noinc.shared.b64"](pr.full.ptr_to([sb]))

    txl.ptx.ld.shared.u32(tm, slot.ptr_to([0]))
    load_block(0)
    load_block(1)

    with txl.serial(KB) as b:
        sb = b % STAGES
        with txl.if_(b >= 1), txl.then_():
            with txl.if_(b + 2 < KB), txl.then_():
                with txl.if_(t == 0), txl.then_():
                    pr.empty.wait((b + 2) % STAGES, (b - 1) // STAGES % 2)
        txl.ptx.bar.sync(txl.uint32(0), txl.uint32(128))
        txl.ptx["fence.proxy.async.shared::cta"]()
        with txl.if_(b + 2 < KB), txl.then_():
            load_block(b + 2)
        with txl.if_(t == 0), txl.then_():
            pr.full.wait(sb, b // STAGES % 2)
            a_desc.init(a_s.ptr_to([sb * 4096]), ldo=8, sdo=16, swizzle=0)
            b_desc.init(b_s.ptr_to([sb * 2048]), ldo=8, sdo=16, swizzle=0)
            sfa_desc.init(sfa_s.ptr_to([sb * 512]), ldo=8, sdo=8, swizzle=0)
            sfb_desc.init(sfb_s.ptr_to([sb * 512]), ldo=8, sdo=8, swizzle=0)
            flg = txl.cast(b, "bool")
            txl.ptx[_CP](tm + txl.cast(64 + 4 * (b % 2), "uint32"), sfa_desc.desc)
            txl.ptx[_CP](tm + txl.cast(72 + 4 * (b % 2), "uint32"), sfb_desc.desc)
            txl.ptx[_MMA](tm, a_desc.desc, b_desc.desc, idesc[0],
                          tm + txl.cast(64 + 4 * (b % 2), "uint32"),
                          tm + txl.cast(72 + 4 * (b % 2), "uint32"), flg)
            with txl.if_(b == KB - 1), txl.then_():
                done.arrive(0, cta_group=1)
            with txl.if_(b != KB - 1), txl.then_():
                pr.empty.arrive(sb)

    txl.cuda.mbarrier_wait(done.ptr_to([0]), 0)
    txl.ptx.tcgen05.fence__after_thread_sync()
    acc = txl.alloc_local((64,), "float32")
    txl.ptx[_LDX64](*[acc[j] for j in range(64)],
                    tm + txl.shift_left(txl.cast(w * 32, "uint32"), txl.uint32(16)))
    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
    row = m0 + 32 * w + lane
    for j in range(8):
        z = txl.alloc_local((4,), "uint32")
        for k in range(4):
            txl.ptx.cvt.rn.bf16x2.f32(z[k], acc[8 * j + 2 * k + 1], acc[8 * j + 2 * k])
        txl.ptx.st.global_.v4.b32(D.ptr_to([row, n0 + 8 * j]), z[0], z[1], z[2], z[3])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0), txl.uint32(128))
    with txl.if_(w == 0), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx[_DEALLOC](tm, txl.uint32(128))
