from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl

M, N, K = 4096, 2048, 2048
TM, TN = 128, 128
KBLK = 128
KBLKS = K // KBLK
NMT, NNT = M // TM, N // TN
S = 5
STG_BYTES = (TM + TN) * KBLK
W_TMA = 4
W_MMA = 5
BLOCK_THREADS = (W_MMA + 1) * 32

TMA_G2S_2D = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
MMA = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32"
TC_LD = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
CP_SF = "tcgen05.cp.cta_group::1.32x128b.warpx4"
TMA_CACHE_POLICY = 0x1000000000000000
SF_DESC_BASE = 0x400800010000
SFA_TM_COL = 384
SFB_TM_COL = 400
TMEM_COLS = 512
IDESC_BASE = 0x08A00000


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
        sfa_st = smem.alloc((KBLKS * 512,), "uint8", align=16)
        sfb_st = smem.alloc((KBLKS * 512,), "uint8", align=16)
        tbase_s = smem.alloc((1,), "uint32", align=4)
        ab_pipe = txl.Pipeline(smem, S, full="tma", empty="mbar", init_full=1, init_empty=1)
        c_pipe = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_full=1, init_empty=1)
        txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp == W_MMA), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                txl.address_of(tbase_s[0]), txl.uint32(TMEM_COLS))
        txl.cuda.cta_sync()
        sp = txl.specialize()
        math = sp.role("math", warps=[0, 1, 2, 3])
        tma_r = sp.role("tma", warps=[W_TMA])
        mma_r = sp.role("mma", warps=[W_MMA])

        with math:
            mt = txl.cast(txl.tid_in_role(), "uint32")
            m_glob = txl.cast(bm * TM + mt, "uint32")
            sf_off = txl.bitwise_or(
                txl.shift_left(txl.bitwise_and(mt, txl.uint32(31)), txl.uint32(4)),
                txl.shift_left(txl.shift_right(mt, txl.uint32(5)), txl.uint32(2)))
            for j in range(KBLKS):
                va = txl.local_scalar("float32")
                eb = txl.local_scalar("uint32")
                txl.ptx.ld.global_.f32(va, SFA.ptr_to([m_glob, j]))
                txl.ptx.mov.b32(eb, va)
                code = txl.bitwise_and(
                    txl.shift_right(eb, txl.uint32(23)), txl.uint32(0xFF))
                word = txl.bitwise_or(
                    txl.bitwise_or(
                        txl.bitwise_or(code, txl.shift_left(code, txl.uint32(8))),
                        txl.shift_left(code, txl.uint32(16))),
                    txl.shift_left(code, txl.uint32(24)))
                txl.ptx.st.shared.b32(sfa_st.ptr_to([sf_off + 512 * j]), word)
                vb = txl.local_scalar("float32")
                cv = txl.local_scalar("uint32")
                txl.ptx.ld.global_.f32(vb, SFB.ptr_to([bn, j]))
                txl.ptx.mov.b32(cv, vb)
                fcode = txl.bitwise_and(
                    txl.shift_right(cv, txl.uint32(23)), txl.uint32(0xFF))
                fword = txl.bitwise_or(
                    txl.bitwise_or(
                        txl.bitwise_or(fcode, txl.shift_left(fcode, txl.uint32(8))),
                        txl.shift_left(fcode, txl.uint32(16))),
                    txl.shift_left(fcode, txl.uint32(24)))
                txl.ptx.st.shared.b32(sfb_st.ptr_to([sf_off + 512 * j]), fword)
            txl.ptx["fence.proxy.async.shared::cta"]()

        txl.cuda.cta_sync()
        with tma_r:
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                s = txl.RingState(S)
                for k in range(KBLKS):
                    if k >= S:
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
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                sfa_smem = txl.local_scalar("uint32")
                txl.ptx.mov.b32(sfa_smem, txl.cuda.cvta_generic_to_shared(
                    sfa_st.ptr_to([0])))
                sfb_smem = txl.local_scalar("uint32")
                txl.ptx.mov.b32(sfb_smem, txl.cuda.cvta_generic_to_shared(
                    sfb_st.ptr_to([0])))
                sfa_desc0 = txl.bitwise_or(
                    txl.uint64(SF_DESC_BASE),
                    txl.cast(
                        txl.bitwise_and(
                            txl.shift_right(sfa_smem, txl.uint32(4)),
                            txl.uint32(0x3FFF)),
                        "uint64"))
                sfb_desc0 = txl.bitwise_or(
                    txl.uint64(SF_DESC_BASE),
                    txl.cast(
                        txl.bitwise_and(
                            txl.shift_right(sfb_smem, txl.uint32(4)),
                            txl.uint32(0x3FFF)),
                        "uint64"))
                acc_en = txl.local_scalar("uint32", init=txl.uint32(0))
                ab_s = txl.RingState(S)
                for k in range(KBLKS):
                    ab_pipe.full.wait(k % S, ab_s.phase)
                    ab_s.advance()
                    txl.ptx[CP_SF](
                        txl.cast(tbase2 + SFA_TM_COL, "uint32"), sfa_desc0 + k * 32)
                    a_desc = txl.local_scalar("uint64")
                    b_desc = txl.local_scalar("uint64")
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(a_desc),
                        a_s[k % S].ptr_to(0, 0), ldo=1, sdo=64, swizzle=3)
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(b_desc),
                        b_s[k % S].ptr_to(0, 0), ldo=1, sdo=64, swizzle=3)
                    for kph in range(4):
                        sel = txl.shift_left(txl.uint32(kph), txl.uint32(30))
                        sfa_t = txl.bitwise_or(tbase2 + SFA_TM_COL, sel)
                        sfb_t = txl.bitwise_or(tbase2 + SFB_TM_COL, sel)
                        idesc = txl.bitwise_or(
                            txl.bitwise_or(
                                txl.uint32(IDESC_BASE),
                                txl.bitwise_and(
                                    txl.shift_right(sfa_t, txl.uint32(1)),
                                    txl.uint32(0x60000000))),
                            txl.bitwise_and(
                                txl.shift_right(sfb_t, txl.uint32(26)),
                                txl.uint32(0x30)))
                        txl.ptx[MMA](
                            tbase2,
                            txl.smem_desc_add_16B_offset(a_desc, kph * 2),
                            txl.smem_desc_add_16B_offset(b_desc, kph * 2),
                            idesc,
                            sfa_t, sfb_t,
                            txl.ptx.pred(txl.cast(acc_en, "bool")))
                        txl.assign(acc_en, txl.uint32(1))
                    c_pipe.full.arrive(0)

        with math:
            mt = txl.cast(txl.tid_in_role(), "uint32")
            m_glob = txl.cast(bm * TM + mt, "uint32")
            tbase = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tbase, tbase_s.ptr_to([0]))
            cc = txl.alloc_local([32], "float32")
            w_d = txl.alloc_local([4], "uint32")
            d32 = D.view("uint32")
            for k in range(KBLKS):
                c_pipe.full.wait(0, txl.uint32(k & 1))
                with txl.if_(mt == txl.uint32(0)), txl.then_():
                    ab_pipe.empty.arrive(k % S)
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
                for jj in range(16):
                    for qq in range(4):
                        txl.ptx.mov.b32(w_d[qq], packed[jj * 4 + qq])
                    txl.ptx.st.global_.v4.b32(
                        d32.ptr_to([m_glob, col4 + jj * 4]),
                        w_d[0], w_d[1], w_d[2], w_d[3])

        txl.cuda.cta_sync()
        with txl.if_(warp == W_MMA), txl.then_():
            txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                txl.uint32(0), txl.uint32(TMEM_COLS))
    return fp8_blockwise_gemm.func


fp8_blockwise_gemm = make_fp8gemm()
