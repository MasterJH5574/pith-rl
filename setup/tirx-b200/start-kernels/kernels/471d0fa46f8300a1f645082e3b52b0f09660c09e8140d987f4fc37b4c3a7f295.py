import tirx_kernels.tirx_lite as txl

M, N, K = 512, 3584, 3584
BM, BN, BK = 128, 128, 64
PD = 5
KT = K // BK
TM, TN = M // BM, N // BN
GRID = TM * TN

TMA_LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::f16"
TMEM_LD = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
C_BF16X2_E4M3X2 = "cvt.rn.bf16x2.e4m3x2"
C_BF16X2_F32 = "cvt.rn.bf16x2.f32"


@txl.kernel()
def gemm_bf16_fp8(A: txl.Tensor((M, K), "bfloat16"),
                  B: txl.Tensor((N, K), "uint8"),
                  SB: txl.Tensor((1,), "float32"),
                  D: txl.Tensor((M, N), "bfloat16")):
    a_map = txl.stack_alloca("tensormap", 1)
    txl.cu_tensor_map_encode_tiled(a_map, "bfloat16", 2, A.data, K, M, K * 2,
                                   BK, BM, 1, 1, 0, 3, 2, 0)

    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=GRID, block=256))

    tid = txl.thread_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    bx = txl.cta_id()
    m0 = (bx // TN) * BM
    n0 = (bx % TN) * BN

    pool = txl.smem_pool()
    slot = pool.alloc([1], "uint32", align=4)
    full = txl.TMABar(pool, PD)
    empty = txl.TCGen05Bar(pool, PD)
    done = txl.TCGen05Bar(pool, 1)
    Asmem = pool.alloc((PD, BM, BK), "bfloat16",
                       swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
    Bsmem = pool.alloc((PD, BN, BK), "bfloat16",
                       swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
    pool.commit()

    full.init(1 + 128)
    empty.init(1)
    done.init(1)
    with txl.if_(tid == 0), txl.then_():
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.ptx.bar.sync(txl.uint32(0))

    with txl.if_(warp == 0), txl.then_():
        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
            txl.address_of(slot[0]), txl.uint32(128))
    txl.ptx.bar.sync(txl.uint32(0))
    tmem = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(tmem, slot.ptr_to([0]))

    sb32 = txl.local_scalar("float32")
    txl.ptx["ld.global.f32"](sb32, SB.ptr_to([0]))

    with txl.if_(tid == 0), txl.then_():
        idesc = txl.local_scalar("uint32")
        txl.cuda.tcgen05.encode_instr_descriptor(
            txl.address_of(idesc),
            d_dtype="float32", a_dtype="bfloat16", b_dtype="bfloat16",
            M=BM, N=BN, K=16, trans_a=False, trans_b=False)
        for i in range(KT):
            s = i % PD
            ph = (i // PD) & 1
            empty.wait(s, ph ^ 1)
            full.arrive(s, tx_count=BM * BK * 2)
            Asv = Asmem[s]
            txl.ptx[TMA_LOAD](Asv.ptr_to(0, 0), txl.address_of(a_map),
                              i * BK, m0, full.buf.ptr_to([s]))
            full.wait(s, ph)
            ad = Asv.mma_desc(major="k")
            bd = Bsmem[s].mma_desc(major="k")
            for kp in range(4):
                txl.ptx[MMA](tmem, ad + kp * 2, bd + kp * 2, idesc,
                             txl.uint32(0), txl.uint32(0), txl.uint32(0),
                             txl.uint32(0), (i != 0) or (kp != 0))
            if i == KT - 1:
                done.arrive(0)
            else:
                empty.arrive(s)
    with txl.if_(tid >= 128), txl.then_():
        row = n0 + tid - 128
        with txl.serial(KT) as i:
            s = i % PD
            ph = (i // PD) & 1
            empty.wait(s, ph ^ 1)
            txl.ptx["fence.proxy.async.shared::cta"]()
            bv = Bsmem[s]
            for j in range(4):
                x0 = txl.local_scalar("uint32")
                x1 = txl.local_scalar("uint32")
                x2 = txl.local_scalar("uint32")
                x3 = txl.local_scalar("uint32")
                txl.ptx["ld.global.v4.b32"](x0, x1, x2, x3,
                                            B.ptr_to([row, i * BK + 16 * j]))
                w = []
                for x in (x0, x1, x2, x3):
                    lo = txl.cast(x, "uint16")
                    hi = txl.cast(txl.shift_right(x, txl.uint32(16)), "uint16")
                    wob = txl.local_scalar("uint32")
                    wow = txl.local_scalar("uint32")
                    txl.ptx[C_BF16X2_E4M3X2](wow, hi)
                    txl.ptx[C_BF16X2_E4M3X2](wob, lo)
                    w.append(wob)
                    w.append(wow)
                txl.ptx.st.shared.v4.b32(bv.ptr_to(tid - 128, 16 * j),
                                         w[0], w[1], w[2], w[3])
                txl.ptx.st.shared.v4.b32(bv.ptr_to(tid - 128, 16 * j + 8),
                                         w[4], w[5], w[6], w[7])
            txl.ptx["fence.proxy.async.shared::cta"]()
            full.arrive(s)
    with txl.if_(tid < 128), txl.then_():
        txl.cuda.mbarrier_wait(done.buf.ptr_to([0]), 0)
        txl.ptx.tcgen05.fence__after_thread_sync()
        ta = tmem + txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16))
        mrow = m0 + warp * 32 + lane
        for c in range(4):
            regs = txl.alloc_local((32,), "uint32")
            txl.ptx[TMEM_LD](*[regs[j] for j in range(32)], ta + c * 32)
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            for g in range(4):
                wq = [txl.local_scalar("uint32") for _ in range(4)]
                basecol = n0 + c * 32 + g * 8
                for q in range(4):
                    a0 = txl.reinterpret(regs[g * 8 + 2 * q], ty="float32") * sb32
                    a1 = txl.reinterpret(regs[g * 8 + 2 * q + 1], ty="float32") * sb32
                    txl.ptx[C_BF16X2_F32](wq[q], a1, a0)
                txl.ptx["st.global.v4.b32"](
                    D.ptr_to([mrow, basecol]), wq[0], wq[1], wq[2], wq[3])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 0), txl.then_():
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
            tmem, txl.uint32(128))
        txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
