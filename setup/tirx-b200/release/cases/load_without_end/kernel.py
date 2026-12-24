# FP8 (E4M3) blockwise-scaled GEMM for B200 (sm_100a), DeepGEMM-style semantics:
#   D[m,n] = bf16( sum_k e4m3(A[m,k]) * SFA[m,k/128] * e4m3(B[n,k]) * SFB[n/128,k/128] )
# Design: 512 CTAs of 128x128 output, K chunked in 128; tcgen05.mma kind::f8f6f4
# (mma.cgroup::1), double-buffered f32 tmem accumulators; per 128-K chunk the six
# epilogue warps read their 16x128 tmem slice, FFMA-scale it by SFA*SFB (fp32,
# power-of-two exact), zero the buffer back for the next chunk and, on the final
# chunk, write packed bf16. Inputs staged with cp.async into SWIZZLE_128B smem.
# Patterns adapted from tirx_kernels/gemm/nvfp4_gemm.py and qsa/rubin_qsa_prefill.py.

from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl
from tvm_tirx.backend.cuda.layout import mma_shared_layout
from tvm_tirx.backend.cuda.lang import SMEMPool

MM = 4096
NN = 2048
KK = 2048
PST = 4
NCH = KK // 128
TMEM0 = 0
TMEM1 = 128
DESC_ADDR_MASK = 0x000000000000FFFF
ADDR16_UNMASK = 0x00000000000FFFF0
DESC_LO_MASK = 0x00000000FFFF0000


def _desc_step(desc0, addr16):
    # patch the descriptor's start address field (bits 0..13, 16-byte units)
    return txl.bitwise_or(
        txl.bitwise_and(desc0, txl.bitwise_not(txl.uint64(0x3FFF))),
        txl.cast(txl.bitwise_and(addr16, txl.uint32(0x3FFF)), "uint64"),
    )


def make():
    A_S = txl.SwizzleMode.SWIZZLE_128B_ATOM

    @txl.kernel()
    def gk(
        A: txl.Tensor((MM, KK), "uint8"),
        SFA: txl.Tensor((MM, 16), "float32"),
        B: txl.Tensor((NN, KK), "uint8"),
        SFB: txl.Tensor((16, 16), "float32"),
        D: txl.Tensor((MM, NN), "bfloat16"),
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(block=256, grid=(MM // 128, NN // 128)))

        tid = txl.thread_id()
        lane = txl.lane_id()
        wid = txl.warp_id()
        m0 = txl.cuda.block_idx("x") * txl.uint32(128)
        n0b = txl.cuda.block_idx("y") * txl.uint32(128)
        is_mma = (wid == txl.uint32(0))
        is_epi = wid < txl.uint32(8)

        pool = txl.smem_pool()
        As = pool.alloc((PST, 128, 128), "uint8", swizzle=A_S)
        Bs = pool.alloc((PST, 128, 128), "uint8", swizzle=A_S)
        SFAs = pool.alloc((128, 16), "float32")
        SFBs = pool.alloc((16, 16), "float32")
        taddr_s = pool.alloc([1], "uint32", align=4)
        full_b = txl.MBarrier(pool, PST, leader=(tid == txl.uint32(0)))
        full_b.init(1)
        done_b = txl.TCGen05Bar(pool, PST, leader=(tid == txl.uint32(0)))
        done_b.init(1)
        epi_b = txl.MBarrier(pool, PST, leader=(tid == txl.uint32(0)))
        epi_b.init(8)
        pool.commit()
        with txl.if_((tid == txl.uint32(0))), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()

        SFAG = SFA.view(-1)
        SFBG = SFB.view(-1)
        SFAf = SFAs.view(-1)
        SFBf = SFBs.view(-1)
        v4 = txl.alloc_local([4], "float32")
        for j in range(2):
            txl.ptx.ld.global_.v4.f32(v4[0], v4[1], v4[2], v4[3], SFAG.ptr_to([tid * txl.uint32(8) + txl.uint32(4 * j)]))
            txl.ptx.st.shared.v4.f32(SFAf.ptr_to([tid * txl.uint32(8) + txl.uint32(4 * j)]), v4[0], v4[1], v4[2], v4[3])
        txl.ptx.ld.global_.f32(v4[0], SFBG.ptr_to([tid]))
        txl.ptx.st.shared.f32(SFBf.ptr_to([tid]), v4[0])

        with txl.if_((wid == txl.uint32(0))), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(taddr_s.ptr_to([0]), txl.uint32(TMEM1 * 2))
            txl.cuda.warp_sync()
        txl.cuda.cta_sync()
        with txl.if_((tid < txl.uint32(32))), txl.then_():
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
        taddr = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(taddr, taddr_s.ptr_to([0]))

        AF = A.view(-1)
        BF = B.view(-1)
        nbf = n0b >> txl.uint32(7)
        acc = txl.alloc_local([64], "float32")
        for i in range(64):
            txl.assign(acc[i], txl.float32(0.0))
        for _ in range(10 ** 12):
            pass
        part = txl.alloc_local([64], "float32")
        zero = txl.float32(0.0)
        tvc = txl.uint32(4)

        with txl.if_(is_mma), txl.then_():
            encA, _ = As[0].encode(major="k", mma_k=32)
            D0A = encA.value
            encB, _ = Bs[0].encode(major="k", mma_k=32)
            D0B = encB.value
            idesc = txl.local_scalar("uint32")
            txl.cuda.tcgen05_encode_instr_descriptor(
                txl.address_of(idesc),
                d_dtype="float32", a_dtype="float8_e4m3fn", b_dtype="float8_e4m3fn",
                M=128, N=128, K=32, trans_a=False, trans_b=False, n_cta_groups=1,
            )

        one = txl.uint32(1)
        with txl.unroll(2) as c0:
            for jj in range(4):
                u = tid * txl.uint32(4) + txl.uint32(jj)
                row = u >> txl.uint32(3)
                cu = (u & txl.uint32(7)) * txl.uint32(16)
                kcol = txl.uint32(128 * c0) + cu
                txl.ptx.cp_async_cg(
                    As[c0].ptr_to(row, cu), AF.ptr_to([(m0 + row) * KK + kcol]), txl.uint32(16))
                txl.ptx.cp_async_cg(
                    Bs[c0].ptr_to(row, cu), BF.ptr_to([(n0b + row) * KK + kcol]), txl.uint32(16))
            txl.ptx.cp_async_commit_group()
            txl.ptx.cp_async_wait_group(txl.uint32(PST - 1))
            txl.cuda.cta_sync()
            with txl.if_((tid == txl.uint32(0))), txl.then_():
                full_b.arrive(c0)

        c2 = txl.uint32(2)
        with txl.serial(NCH) as c:
            nld = c + c2
            with txl.if_(nld < txl.uint32(NCH)), txl.then_():
                done_b.wait(nld % PST, (one + nld // PST) & one)
                sld = nld % PST
                for jj in range(4):
                    u = tid * txl.uint32(4) + txl.uint32(jj)
                    row = u >> txl.uint32(3)
                    cu = (u & txl.uint32(7)) * txl.uint32(16)
                    kcol = nld * txl.uint32(128) + cu
                    txl.ptx.cp_async_cg(
                        As[sld].ptr_to(row, cu), AF.ptr_to([(m0 + row) * KK + kcol]), txl.uint32(16))
                    txl.ptx.cp_async_cg(
                        Bs[sld].ptr_to(row, cu), BF.ptr_to([(n0b + row) * KK + kcol]), txl.uint32(16))
                txl.ptx.cp_async_commit_group()
                txl.ptx.cp_async_wait_group(txl.uint32(PST - 1))
                txl.cuda.cta_sync()
                with txl.if_((tid == txl.uint32(0))), txl.then_():
                    full_b.arrive(sld)

            with txl.if_(is_mma), txl.then_():
                full_b.wait(c % PST, (c // PST) & one)
                with txl.if_(c >= c2), txl.then_():
                    epi_b.wait((c - c2) % PST, ((c - c2) // PST) & one)
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    dtp = txl.cuda.get_tmem_addr(taddr, txl.uint32(0), (c % txl.uint32(2)) * txl.uint32(128))
                    for ki in range(4):
                        ad16 = (c % PST) * txl.uint32(1024) + txl.uint32(2 * ki)
                        txl.ptx.tcgen05.mma.cta_group__1.kind__f8f6f4(
                            dtp, _desc_step(D0A, ad16), _desc_step(D0B, ad16), idesc,
                            txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.uint32(0),
                            txl.cast(c >= c2, "bool"))
                    done_b.arrive(c % PST)

            with txl.if_(c >= one), txl.then_():
                l = c - one
                done_b.wait(l % PST, (l // PST) & one)
                blk = (wid % txl.uint32(4)) * txl.uint32(32) + (wid >> txl.uint32(2)) * txl.uint32(16)
                tld = txl.cuda.get_tmem_addr(taddr, blk % txl.uint32(32), (l % txl.uint32(2)) * txl.uint32(128))
                txl.ptx["tcgen05.ld.sync.aligned.16x256b.x16.b32"](*part, tld)
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                rA = blk + (lane >> txl.uint32(2))
                rB = rA + txl.uint32(8)
                svA = txl.local_scalar("float32")
                svB = txl.local_scalar("float32")
                svF = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(svA, SFAs.ptr_to([rA, l]))
                txl.ptx.ld.shared.f32(svB, SFAs.ptr_to([rB, l]))
                txl.ptx.ld.shared.f32(svF, SFBs.ptr_to([nbf, l]))
                p0 = svA * svF
                p1 = svB * svF
                for kk in range(16):
                    txl.ptx.fma.rn.f32(acc[4 * kk], part[4 * kk], p0, acc[4 * kk])
                    txl.ptx.fma.rn.f32(acc[4 * kk + 1], part[4 * kk + 1], p0, acc[4 * kk + 1])
                    txl.ptx.fma.rn.f32(acc[4 * kk + 2], part[4 * kk + 2], p1, acc[4 * kk + 2])
                    txl.ptx.fma.rn.f32(acc[4 * kk + 3], part[4 * kk + 3], p1, acc[4 * kk + 3])
                for i in range(64):
                    txl.assign(part[i], zero)
                txl.ptx["tcgen05.st.sync.aligned.16x256b.x16.b32"](tld, *part)
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                epi_b.arrive(l % PST, (l // PST) & one)

        D32f = D.view(-1).view("uint32")
        u0 = txl.local_scalar("uint32")
        u1 = txl.local_scalar("uint32")
        with txl.if_(is_epi), txl.then_():
            l = txl.uint32(NCH - 1)
            done_b.wait(l % PST, (l // PST) & one)
            blk = (wid % txl.uint32(4)) * txl.uint32(32) + (wid >> txl.uint32(2)) * txl.uint32(16)
            tld = txl.cuda.get_tmem_addr(taddr, blk % txl.uint32(32), (l % txl.uint32(2)) * txl.uint32(128))
            txl.ptx["tcgen05.ld.sync.aligned.16x256b.x16.b32"](*part, tld)
            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            rA = blk + (lane >> txl.uint32(2))
            rB = rA + txl.uint32(8)
            svA = txl.local_scalar("float32")
            svB = txl.local_scalar("float32")
            svF = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(svA, SFAs.ptr_to([rA, l]))
            txl.ptx.ld.shared.f32(svB, SFAs.ptr_to([rB, l]))
            txl.ptx.ld.shared.f32(svF, SFBs.ptr_to([nbf, l]))
            p0 = svA * svF
            p1 = svB * svF
            for kk in range(16):
                txl.ptx.fma.rn.f32(acc[4 * kk], part[4 * kk], p0, acc[4 * kk])
                txl.ptx.fma.rn.f32(acc[4 * kk + 1], part[4 * kk + 1], p0, acc[4 * kk + 1])
                txl.ptx.fma.rn.f32(acc[4 * kk + 2], part[4 * kk + 2], p1, acc[4 * kk + 2])
                txl.ptx.fma.rn.f32(acc[4 * kk + 3], part[4 * kk + 3], p1, acc[4 * kk + 3])
            rAg = m0 + rA
            baseA = rAg * txl.uint32(1024) + (n0b >> txl.uint32(1)) + (lane & txl.uint32(3))
            rBg = m0 + rB
            baseB = rBg * txl.uint32(1024) + (n0b >> txl.uint32(1)) + (lane & txl.uint32(3))
            for kk in range(16):
                txl.ptx.cvt.rn.bf16x2.f32(u0, part[4 * kk], part[4 * kk + 1])
                txl.ptx.st.global_.b32(D32f.ptr_to([baseA + txl.uint32(4 * kk)]), u0)
                txl.ptx.cvt.rn.bf16x2.f32(u1, part[4 * kk + 2], part[4 * kk + 3])
                txl.ptx.st.global_.b32(D32f.ptr_to([baseB + txl.uint32(4 * kk) + txl.uint32(1)]), u1)
        return gk

    return gk


fp8_blockwise_gemm = make()
