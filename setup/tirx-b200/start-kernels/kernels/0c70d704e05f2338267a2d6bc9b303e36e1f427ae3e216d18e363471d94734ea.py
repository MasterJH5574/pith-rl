import tirx_kernels.tirx_lite as txl

M_DIM = 4096
N_DIM = 2048
K_DIM = 2048
G_DIM = 4

BM = 128
BN = 128
BK = 64
PIPE = 3
IT_K = K_DIM // BK
NNT = N_DIM // BN
MTM = M_DIM // BM + G_DIM

TMA2D = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
TMA3D = "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
ALLOC = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
DEALLOC = "tcgen05.dealloc.cta_group::1.sync.aligned.b32"
TMLD = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
CVT = "cvt.rn.bf16x2.f32"


@txl.kernel()
def grouped_gemm(
    X: txl.Tensor((M_DIM, K_DIM), "bfloat16"),
    W: txl.Tensor((G_DIM, N_DIM, K_DIM), "bfloat16"),
    M_INDPTR: txl.Tensor((G_DIM + 1,), "int32"),
    Y: txl.Tensor((M_DIM, N_DIM), "bfloat16"),
):
    xmap = txl.stack_alloca("tensormap", 1)
    wmap = txl.stack_alloca("tensormap", 1)
    txl.cu_tensor_map_encode_tiled(
        xmap, "bfloat16", 2, X.data, K_DIM, M_DIM, K_DIM * 2, BK, BM, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(
        wmap, "bfloat16", 3, W.data, K_DIM, N_DIM, G_DIM, K_DIM * 2, N_DIM * K_DIM * 2,
        BK, BN, 1, 1, 1, 1, 0, 3, 2, 0)

    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(NNT, MTM), block=128))

    pool = txl.smem_pool()
    Asm = pool.alloc((PIPE, BM, BK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
    Bsm = pool.alloc((PIPE, BN, BK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
    slot = pool.alloc([1], "uint32", align=4)
    pipe = txl.Pipeline(pool, PIPE, full="tma", empty="tcgen05",
                        init_full=1, init_empty=1, empty_phase_offset=1)
    accbar = txl.TCGen05Bar(pool, 1)
    accbar.init(1)

    t = txl.thread_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    nj = txl.cast(txl.cta_id()[0], ty="int32")
    mi = txl.cast(txl.cta_id()[1], ty="int32")

    ix = txl.alloc_local((G_DIM + 1,), "int32")
    for g in range(G_DIM + 1):
        txl.ptx.ld.global_.u32(ix[g], M_INDPTR.ptr_to([g]))
    s0 = ix[1] - ix[0]
    s1 = ix[2] - ix[1]
    s2 = ix[3] - ix[2]
    s3 = ix[4] - ix[3]
    nt0 = (s0 + BM - 1) // BM
    nt1 = (s1 + BM - 1) // BM
    nt2 = (s2 + BM - 1) // BM
    nt3 = (s3 + BM - 1) // BM
    c1 = nt0
    c2 = nt0 + nt1
    c3 = nt0 + nt1 + nt2
    c4 = c3 + nt3
    b0 = txl.cast(mi < c1, ty="bool")
    b1 = txl.cast((mi >= c1) & (mi < c2), ty="bool")
    b2 = txl.cast((mi >= c2) & (mi < c3), ty="bool")
    b3 = txl.cast((mi >= c3) & (mi < c4), ty="bool")
    in0 = txl.Select(b0, 1, 0)
    in1 = txl.Select(b1, 1, 0)
    in2 = txl.Select(b2, 1, 0)
    in3 = txl.Select(b3, 1, 0)
    live = in0 + in1 + in2 + in3
    m0 = txl.Select(b0, ix[0] + mi * BM,
                    txl.Select(b1, ix[1] + (mi - c1) * BM,
                               txl.Select(b2, ix[2] + (mi - c2) * BM,
                                          ix[3] + (mi - c3) * BM)))
    hi = txl.Select(b0, ix[1], txl.Select(b1, ix[2],
                                          txl.Select(b2, ix[3], ix[4])))
    nn = nj * BN
    gg = in1 + in2 * 2 + in3 * 3
    adesc, aoff = Asm[0].encode(major="k")
    bdesc, boff = Bsm[0].encode(major="k")
    stage16 = (BM * BK * 2) // 16

    with txl.if_(warp == 0), txl.then_():
        with txl.if_(t == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx[ALLOC](txl.address_of(slot[0]), txl.uint32(128))
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    tm = txl.alloc_local((1,), "uint32")
    txl.ptx.ld.shared.u32(tm[0], slot.ptr_to([0]))
    idesc = txl.alloc_local((1,), "uint32")
    txl.cuda.tcgen05.encode_instr_descriptor(
        txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16",
        b_dtype="bfloat16", M=BM, N=BN, K=16, trans_a=False, trans_b=False)

    stage_tx = (BM + BN) * BK * 2
    with txl.if_(t == 0), txl.then_():
        with txl.if_(live == 1), txl.then_():
            for ti in range(IT_K):
                s = ti % PIPE
                ph = (ti // PIPE) % 2
                pipe.empty.wait(s, ph)
                pipe.full.arrive(s, stage_tx)
                txl.ptx[TMA2D](
                    Asm[s].ptr_to(0, 0), txl.address_of(xmap),
                    txl.cast(ti * BK, ty="int32"), txl.cast(m0, ty="int32"),
                    pipe.full.ptr_to([s]))
                txl.ptx[TMA3D](
                    Bsm[s].ptr_to(0, 0), txl.address_of(wmap),
                    txl.cast(ti * BK, ty="int32"), txl.cast(nn, ty="int32"),
                    txl.cast(gg, ty="int32"), pipe.full.ptr_to([s]))
    with txl.if_(t == 1), txl.then_():
        with txl.if_(live == 1), txl.then_():
            for ti in range(IT_K):
                s = ti % PIPE
                ph = (ti // PIPE) % 2
                pipe.full.wait(s, ph)
                for ki in range(BK // 16):
                    acc = txl.ptx.pred(1) if (ti != 0 or ki != 0) else txl.ptx.pred(0)
                    txl.ptx[MMA](
                        tm[0],
                        adesc + (aoff(ki) + s * stage16),
                        bdesc + (boff(ki) + s * stage16),
                        idesc[0], 0, 0, 0, 0, acc)
                txl.ptx[COMMIT](pipe.empty.ptr_to([s]))
            txl.ptx[COMMIT](accbar.ptr_to([0]))

    with txl.if_(live == 1), txl.then_():
        accbar.wait(0, 0)
        txl.ptx.tcgen05.fence__after_thread_sync()
        rv = m0 + warp * 32 + lane
        row_ok = rv < hi
        lane_off = txl.shift_left(txl.cast(warp * 32, ty="uint32"), txl.uint32(16))
        for c in range(BN // 32):
            Dreg = txl.alloc_local((32,), "float32")
            pack = txl.alloc_local((16,), "uint32")
            txl.ptx[TMLD](*[Dreg[j] for j in range(32)], tm[0] + lane_off + c * 32)
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            with txl.if_(row_ok), txl.then_():
                for j in range(16):
                    txl.ptx[CVT](pack[j], Dreg[2 * j + 1], Dreg[2 * j])
                for j in range(4):
                    col = nn + c * 32 + 8 * j
                    txl.ptx.st.global_.v4.b32(
                        Y.ptr_to([rv, col]), pack[4 * j], pack[4 * j + 1],
                        pack[4 * j + 2], pack[4 * j + 3])

    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 0), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx[DEALLOC](tm[0], txl.uint32(128))
