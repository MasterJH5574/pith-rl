from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl

M, N, K = 4096, 2048, 2048
TM, TN = 128, 128
KBLK = 128
KBLKS = K // KBLK
NMT, NNT = M // TM, N // TN
S = 6          # a/b smem stages
C = 4          # tmem accumulator buffers (128 cols each)
W_TMA = 8
W_MMA = 9
BLOCK_THREADS = (W_MMA + 1) * 32

TMA_G2S_2D = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
MMA = "tcgen05.mma.cta_group::1.kind::f8f6f4"
TC_LD = "tcgen05.ld.sync.aligned.32x32b.x64.b32"
TMA_CACHE_POLICY = 0x1000000000000000
STG_BYTES = (TM + TN) * KBLK
CCOLS = TN // 64   # x64 tcgen05.ld passes per k-block
NBUF = C           # buffers
BSTRIDE = TN       # tmem col stride per buffer (128); 64-col half fits in bit 6
TALLOC = 4 * TN    # tmem cols allocated (512)


def make_fp8gemm():

    @txl.kernel()
    def fp8_blockwise_gemm(
        A: txl.Tensor((M, K), "uint8"),
        SFA: txl.Tensor((M, KBLKS), "float32"),
        B: txl.Tensor((N, K), "uint8"),
        SFB: txl.Tensor((N // TM, KBLKS), "float32"),
        D: txl.Tensor((M, N), "bfloat16"),
    ):
        a_map = txl.stack_alloca("tensormap", 1)
        b_map = txl.stack_alloca("tensormap", 1)
        txl.call_packed(
            "runtime.cuTensorMapEncodeTiled", a_map, "uint8", 2, A.data, K, M,
            K, TM, KBLK, 1, 1, 0, 3, 0, 0)
        txl.call_packed(
            "runtime.cuTensorMapEncodeTiled", b_map, "uint8", 2, B.data, K, N,
            K, TN, KBLK, 1, 1, 0, 3, 0, 0)

        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(NNT, NMT), block=BLOCK_THREADS),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
        )
        bn = txl.cuda.block_idx("x")
        bm = txl.cuda.block_idx("y")
        warp = txl.warp_id()

        smem = txl.smem_pool()
        swz = txl.SwizzleMode.SWIZZLE_128B_ATOM
        a_s = smem.alloc((S, TM, KBLK), "uint8", swizzle=swz, align=1024)
        b_s = smem.alloc((S, TN, KBLK), "uint8", swizzle=swz, align=1024)
        sfa_s = smem.alloc((TM, KBLKS), "float32", align=16)
        sfb_s = smem.alloc((KBLKS,), "float32", align=16)
        tbase_s = smem.alloc((1,), "uint32", align=4)
        ab_pipe = txl.Pipeline(smem, S, full="tma", empty="mbar", init_full=1, init_empty=1)
        c_pipe = txl.Pipeline(smem, C, full="tcgen05", empty="mbar", init_full=1, init_empty=256)
        txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp == W_MMA), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                txl.address_of(tbase_s[0]), txl.uint32(TALLOC))
        txl.cuda.cta_sync()
        sp = txl.specialize()
        math = sp.role("math", warps=[0, 1, 2, 3, 4, 5, 6, 7])
        tma_r = sp.role("tma", warps=[W_TMA])
        mma_r = sp.role("mma", warps=[W_MMA])

        with math:
            mt = txl.cast(txl.tid_in_role(), "uint32")   # 0..255
            mrow = txl.bitwise_and(mt, txl.uint32(127))  # tmem/D row
            hcm = txl.bitwise_and(mt, txl.uint32(128))   # tmem col half (0/128)
            m_glob = txl.cast(bm * TM + mrow, "uint32")
            with txl.if_(hcm == txl.uint32(0)), txl.then_():
                for j4 in range(KBLKS // 4):
                    s0 = txl.local_scalar("float32")
                    s1 = txl.local_scalar("float32")
                    s2 = txl.local_scalar("float32")
                    s3 = txl.local_scalar("float32")
                    txl.ptx.ld.global_.v4.f32(
                        s0, s1, s2, s3, SFA.ptr_to([m_glob, j4 * 4]))
                    txl.ptx.st.shared.f32(sfa_s.ptr_to([mrow, j4 * 4]), s0)
                    txl.ptx.st.shared.f32(sfa_s.ptr_to([mrow, j4 * 4 + 1]), s1)
                    txl.ptx.st.shared.f32(sfa_s.ptr_to([mrow, j4 * 4 + 2]), s2)
                    txl.ptx.st.shared.f32(sfa_s.ptr_to([mrow, j4 * 4 + 3]), s3)
                with txl.if_(mrow < KBLKS), txl.then_():
                    v2 = txl.local_scalar("float32")
                    txl.ptx.ld.global_.f32(v2, SFB.ptr_to([bn, mrow]))
                    txl.ptx.st.shared.f32(sfb_s.ptr_to([mrow]), v2)
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))
            tbase = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tbase, tbase_s.ptr_to([0]))
            base = txl.alloc_local([64], "float32")
            cc = txl.alloc_local([64], "float32")
            for i in range(64):
                txl.assign(base[i], txl.float32(0.0))
            d32 = D.view("uint32")
            for k in range(KBLKS):
                c_pipe.full.wait(k % NBUF, txl.cast((k // NBUF) & 1, "uint32"))
                sa = txl.local_scalar("float32")
                sb = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(sa, sfa_s.ptr_to([mrow, k]))
                txl.ptx.ld.shared.f32(sb, sfb_s.ptr_to([k]))
                scale = sa * sb
                a_col = txl.bitwise_or(
                    tbase,
                    txl.bitwise_or(txl.cast((k % NBUF) * BSTRIDE, "uint32"),
                                   txl.cast(hcm * 32 / 64, "uint32")))
                txl.ptx[TC_LD](
                    *[cc[i] for i in range(64)],
                    txl.cuda.get_tmem_addr(txl.uint32(0), txl.uint32(0), a_col))
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                for i in range(64):
                    txl.ptx.fma.rn.f32(base[i], cc[i], scale, base[i])
                c_pipe.empty.arrive(k % NBUF)
                with txl.if_(mt == txl.uint32(0)), txl.then_():
                    with txl.if_(k < KBLKS - 1), txl.then_():
                        ab_pipe.empty.arrive(k % S)
                with txl.if_(k == KBLKS - 1), txl.then_():
                    packed = txl.alloc_local([32], "uint32")
                    for ii in range(32):
                        txl.ptx.cvt.rn.bf16x2.f32(
                            packed[ii], base[2 * ii + 1], base[2 * ii])
                    col0 = (bn * 64 + (hcm * 32) / 128)
                    for jj in range(8):
                        txl.ptx.st.global_.v4.b32(
                            d32.ptr_to([m_glob, col0 + jj * 4]),
                            packed[jj * 4], packed[jj * 4 + 1],
                            packed[jj * 4 + 2], packed[jj * 4 + 3])

        with tma_r:
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                s = txl.RingState(S)
                for k in range(KBLKS):
                    with txl.if_(k >= S), txl.then_():
                        ab_pipe.empty.wait(k % S, s.phase ^ txl.uint32(1))
                    s.advance()
                    txl.ptx[TMA_G2S_2D](
                        a_s[k % S].ptr_to(0, 0),
                        txl.address_of(a_map),
                        txl.int32(k * KBLK),
                        txl.cast(bm * TM, "int32"),
                        ab_pipe.full.ptr_to([k % S]),
                        TMA_CACHE_POLICY)
                    txl.ptx[TMA_G2S_2D](
                        b_s[k % S].ptr_to(0, 0),
                        txl.address_of(b_map),
                        txl.int32(k * KBLK),
                        txl.cast(bn * TN, "int32"),
                        ab_pipe.full.ptr_to([k % S]),
                        TMA_CACHE_POLICY)
                    ab_pipe.full.arrive(k % S, tx_count=STG_BYTES)
            txl.cuda.warp_sync()

        with mma_r:
            tbase2 = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tbase2, tbase_s.ptr_to([0]))
            txl.cuda.trap_when_assert_failed(tbase2 == txl.uint32(0))
            desc_i = txl.local_scalar("uint32")
            txl.cuda.tcgen05.encode_instr_descriptor(
                txl.address_of(desc_i),
                d_dtype="float32", a_dtype="float8_e4m3fn", b_dtype="float8_e4m3fn",
                M=TM, N=TN, K=32, trans_a=False, trans_b=False, n_cta_groups=1)
            ab_s = txl.RingState(S)
            for k in range(KBLKS):
                c_pipe.empty.wait(k % NBUF, (k // NBUF) ^ 1)
                ab_pipe.full.wait(k % S, ab_s.phase)
                ab_s.advance()
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    taddr_m = txl.bitwise_or(tbase2, txl.cast((k % NBUF) * BSTRIDE, "uint32"))
                    a_desc = txl.local_scalar("uint64")
                    b_desc = txl.local_scalar("uint64")
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(a_desc),
                        a_s[k % S].ptr_to(0, 0), ldo=1, sdo=64, swizzle=3)
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(b_desc),
                        b_s[k % S].ptr_to(0, 0), ldo=1, sdo=64, swizzle=3)
                    for ki in range(4):
                        txl.ptx[MMA](
                            taddr_m,
                            txl.smem_desc_add_16B_offset(a_desc, ki * 2),
                            txl.smem_desc_add_16B_offset(b_desc, ki * 2),
                            desc_i,
                            txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.uint32(0),
                            txl.ptx.pred(txl.uint32(ki)))
                    c_pipe.full.arrive(k % NBUF)

        txl.cuda.cta_sync()
        with txl.if_(warp == W_MMA), txl.then_():
            txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                txl.uint32(0), txl.uint32(TALLOC))
    return fp8_blockwise_gemm.func


fp8_blockwise_gemm = make_fp8gemm()
