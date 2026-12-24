from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl

M, N, K = 4096, 2048, 2048
TM, TN = 128, 128
KBLK = 256
KBLKS = K // KBLK
FQ128 = K // 128
NMT, NNT = M // TM, N // TN
S = 3
STG_BYTES = (TM + TN) * KBLK
W_TMA = 4
W_MMA = 5
BLOCK_THREADS = (W_MMA + 1) * 32

TMA_G2S_2D = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
MMA = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X"
TC_LD = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
TC_ST = "tcgen05.st.sync.aligned.32x32b.x16.b32"
TMA_CACHE_POLICY = 0x1000000000000000
SFA_COL = 128
SFB_COL = 192
TMEM_COLS = 256
REPC = 0x01010101


def make_fp8gemm():

    @txl.kernel()
    def fp8_blockwise_gemm(
        A: txl.Tensor((M, K), "uint8"),
        SFA: txl.Tensor((M, FQ128), "float32"),
        B: txl.Tensor((N, K), "uint8"),
        SFB: txl.Tensor((N // TM, FQ128), "float32"),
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
        tbase_s = smem.alloc((1,), "uint32", align=4)
        ab_pipe = txl.Pipeline(smem, S, full="tma", empty="mbar", init_full=1, init_empty=1)
        c_pipe = txl.Pipeline(smem, KBLKS, full="tcgen05", empty="mbar", init_full=1, init_empty=1)
        txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp == W_MMA), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                txl.address_of(tbase_s[0]), txl.uint32(TMEM_COLS))
        txl.cuda.cta_sync()

        sfa32 = SFA.view("uint32")
        sfb32 = SFB.view("uint32")
        sp = txl.specialize(chain_dispatch=False)
        math = sp.role("math", warps=[0, 1, 2, 3])
        tma_r = sp.role("tma", warps=[W_TMA])
        mma_r = sp.role("mma", warps=[W_MMA])

        with math:
            mt = txl.cast(txl.tid_in_role(), "uint32")
            m_glob = txl.cast(bm * TM + mt, "uint32")
            tbase = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tbase, tbase_s.ptr_to([0]))
            ra = txl.alloc_local([16], "uint32")
            rb = txl.alloc_local([16], "uint32")
            for j in range(FQ128):
                xa = txl.local_scalar("uint32")
                txl.ptx.ld.global_.u32(xa, sfa32.ptr_to([m_glob, j]))
                txl.assign(ra[j], txl.bitwise_and(txl.shift_right(xa, txl.uint32(23)), txl.uint32(0xFF)))
                txl.assign(ra[j], txl.Mul(ra[j], txl.uint32(REPC)))
                xb = txl.local_scalar("uint32")
                txl.ptx.ld.global_.u32(xb, sfb32.ptr_to([bn, j]))
                txl.assign(rb[j], txl.bitwise_and(txl.shift_right(xb, txl.uint32(23)), txl.uint32(0xFF)))
                txl.assign(rb[j], txl.Mul(rb[j], txl.uint32(REPC)))
            for g in range(4):
                sfa_taddr = txl.bitwise_or(tbase, txl.uint32(SFA_COL + 16 * g))
                sfb_taddr = txl.bitwise_or(tbase, txl.uint32(SFB_COL + 16 * g))
                txl.ptx[TC_ST](
                    txl.cuda.get_tmem_addr(txl.uint32(0), txl.uint32(0), sfa_taddr),
                    *[ra[4 * g + r // 4] for r in range(16)])
                txl.ptx[TC_ST](
                    txl.cuda.get_tmem_addr(txl.uint32(0), txl.uint32(0), sfb_taddr),
                    *[rb[4 * g + r // 4] for r in range(16)])
            txl.ptx.tcgen05.wait__st.sync.aligned()
            txl.ptx.tcgen05.fence__before_thread_sync()

        txl.cuda.cta_sync()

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
            txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
                txl.address_of(desc_i),
                d_dtype="float32", a_dtype="float8_e4m3fn", b_dtype="float8_e4m3fn",
                sfa_dtype="float8_e8m0fnu", sfb_dtype="float8_e8m0fnu",
                M=TM, N=TN, K=32, trans_a=False, trans_b=False, n_cta_groups=1)
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                txl.ptx.tcgen05.fence__after_thread_sync()
                ab_s = txl.RingState(S)
                for k in range(KBLKS):
                    ab_pipe.full.wait(k % S, ab_s.phase)
                    ab_s.advance()
                    a_desc = txl.local_scalar("uint64")
                    b_desc = txl.local_scalar("uint64")
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(a_desc),
                        a_s[k % S].ptr_to(0, 0), ldo=1, sdo=64, swizzle=3)
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(b_desc),
                        b_s[k % S].ptr_to(0, 0), ldo=1, sdo=64, swizzle=3)
                    for ki in range(8):
                        sfa_a = txl.bitwise_or(tbase2, txl.uint32(SFA_COL + 8 * k + 4 * (ki // 4)))
                        sfb_a = txl.bitwise_or(tbase2, txl.uint32(SFB_COL + 8 * k + 4 * (ki // 4)))
                        txl.ptx[MMA](
                            tbase2,
                            txl.smem_desc_add_16B_offset(a_desc, ki * 2),
                            txl.smem_desc_add_16B_offset(b_desc, ki * 2),
                            desc_i,
                            sfa_a,
                            sfb_a,
                            txl.ptx.pred(txl.uint32(1 if (k > 0 or ki > 0) else 0)))
                    c_pipe.full.arrive(k // 2)
                    with txl.if_(k % 2 == 1), txl.then_():
                        c_pipe.full.wait(k // 2, txl.uint32((k // 4) & 1))
                        for kp in range(max(0, k - 4), k + 1):
                            ab_pipe.empty.arrive(kp % S)
                c_pipe.empty.arrive(0)

        with math:
            c_pipe.empty.wait(0, txl.uint32(0))
            mt = txl.cast(txl.tid_in_role(), "uint32")
            m_glob = txl.cast(bm * TM + mt, "uint32")
            tbase = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tbase, tbase_s.ptr_to([0]))
            cc = txl.alloc_local([32], "float32")
            w_d = txl.alloc_local([4], "uint32")
            d32 = D.view("uint32")
            for p in range(4):
                taddr = txl.bitwise_or(tbase, txl.cast(p * 32, "uint32"))
                txl.ptx[TC_LD](
                    *[cc[i] for i in range(32)],
                    txl.cuda.get_tmem_addr(txl.uint32(0), txl.uint32(0), taddr))
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                packed = txl.alloc_local([16], "uint32")
                for ii in range(16):
                    txl.ptx.cvt.rn.bf16x2.f32(
                        packed[ii],
                        cc[2 * ii + 1],
                        cc[2 * ii])
                col4 = txl.cast(64 * bn + p * 16, "uint32")
                for jj in range(4):
                    for qq in range(4):
                        txl.ptx.mov.b32(w_d[qq], packed[jj * 4 + qq])
                    txl.ptx.st.global_.v4.b32(
                        d32.ptr_to([m_glob, col4 + jj * 4]),
                        w_d[0], w_d[1], w_d[2], w_d[3])
            txl.ptx.tcgen05.fence__before_thread_sync()

        txl.cuda.cta_sync()
        with txl.if_(warp == W_MMA), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                txl.uint32(0), txl.uint32(TMEM_COLS))
    return fp8_blockwise_gemm.func


fp8_blockwise_gemm = make_fp8gemm()
