# BF16 GEMM with fused SwiGLU epilogue on B200 (sm_100a).
# Y = silu(X @ W[:1024].T) * (X @ W[1024:].T); M=4096 N=1024 K=2048.
# 2-CTA pairs, 256m x 256n-out tile; g acc tmem[0:256), u acc tmem[256:512).
# TMA 2-SM loads (own A rows/CTA, gate+up B halves via 2 maps), 4-stage
# pipeline, BLK_K=64, tcgen05 2-SM MMA, epilogue: tcgen05.ld chunks +
# FP32 silu + bf16x2 + direct v4 global stores.
# Patterns from tirx_kernels/gemm/fp16_bf16_gemm.py (TMA cta_group::2, desc stepping).

from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl
from tvm_tirx.backend.cuda.layout import mma_shared_layout
from tvm_tirx.backend.cuda.lang import SMEMPool

_M = 4096
_N = 1024
_K = 2048
_D = 4
_BLK_K = 64
_KTILES = _K // _BLK_K
_TMA_G2S_2SM = (
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2"
)
_MMA_F16_2SM = "tcgen05.mma.cta_group::2.kind::f16"
_TMEM_LD_X32 = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
_ALL_ZERO = (0, 0, 0, 0, 0, 0, 0, 0)
_ELEMBYTES = 2


def _make_gemm():
    def gemm_swiglu(x, w, y):
        a_map = txl.stack_alloca("tensormap", 1)
        bg_map = txl.stack_alloca("tensormap", 1)
        bu_map = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            a_map, "bfloat16", 2, x.data, _K, _M, _K * _ELEMBYTES, _BLK_K, 128, 1, 1, 0, 3, 2, 0
        )
        txl.cu_tensor_map_encode_tiled(
            bg_map, "bfloat16", 2, w.data, _K, _N, _K * _ELEMBYTES, _BLK_K, 128, 1, 1, 0, 3, 2, 0
        )
        txl.cu_tensor_map_encode_tiled(
            bu_map, "bfloat16", 2, w.ptr_to([1024, 0]), _K, _N, _K * _ELEMBYTES, _BLK_K, 128, 1, 1, 0, 3, 2, 0
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                block=256,
                grid=128,
                cluster=[2, 1],
                preferred_cluster=[2, 1],
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
        )
        bx = txl.cta_id()
        cbx, _cby = (txl.cuda.cluster_cta_id("x"), txl.cuda.cluster_cta_id("y"))
        warp_in_cta = txl.warp_id()
        lane = txl.lane_id()
        pair = bx // 2
        m0 = (pair // 4) * 256
        n0 = (pair % 4) * 256

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        smem = txl.smem_pool()
        tmem_addr = smem.alloc((1,), "uint32")
        pipe = txl.Pipeline(smem, _D, full="tma", empty="tcgen05", init_full=1, init_empty=1)
        tmem_full = txl.TCGen05Bar(smem, 1)
        tmem_full.init(1)
        swz = txl.SwizzleMode.SWIZZLE_128B_ATOM
        Asmem = smem.alloc((_D, 128, _BLK_K), "bfloat16", swizzle=swz).buf
        Bgsmem = smem.alloc((_D, 128, _BLK_K), "bfloat16", swizzle=swz).buf
        Busmem = smem.alloc((_D, 128, _BLK_K), "bfloat16", swizzle=swz).buf
        full0 = pipe.full.remote_view(0)
        with txl.if_(warp_in_cta == 0), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__2.sync.aligned.shared__cta.b32(
                txl.address_of(tmem_addr[0]), txl.uint32(512)
            )
            txl.cuda.warp_sync()
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()

        # -------- consumer warps 0..3: epilogue --------
        with txl.if_(warp_in_cta < 4), txl.then_():
            tmem_full.wait(0, 0)
            row = m0 + cbx * 128 + warp_in_cta * 32 + lane
            for ic in range(8):
                Dg = txl.alloc_local((32,), "float32")
                Du = txl.alloc_local((32,), "float32")
                txl.ptx[_TMEM_LD_X32](
                    *[Dg[j] for j in range(32)], txl.cast(ic * 32, ty="uint32")
                )
                txl.ptx[_TMEM_LD_X32](
                    *[Du[j] for j in range(32)], txl.cast(256 + ic * 32, ty="uint32")
                )
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                pack = txl.alloc_local((16,), "uint32", align=16)
                for j in range(16):
                    ge = Dg[j * 2]
                    go = Dg[j * 2 + 1]
                    se = ge / (txl.float32(1.0) + txl.exp(-(ge)))
                    so = go / (txl.float32(1.0) + txl.exp(-(go)))
                    oe = se * Du[j * 2]
                    oo = so * Du[j * 2 + 1]
                    txl.ptx["cvt.rn.bf16x2.f32"](
                        pack[j], txl.cast(oo, ty="float32"), txl.cast(oe, ty="float32")
                    )
                for v in range(4):
                    txl.ptx["st.global.v4.u32"](
                        y.ptr_to([row, n0 + ic * 32 + v * 8]),
                        pack[v * 4],
                        pack[v * 4 + 1],
                        pack[v * 4 + 2],
                        pack[v * 4 + 3],
                    )

        # -------- mma warp 4 (leader CTA) --------
        with txl.if_(warp_in_cta == 4), txl.then_():
            with txl.if_(cbx == 0), txl.then_():
                with txl.if_(elected()), txl.then_():
                    desc_a = txl.SmemDescriptor()
                    desc_bg = txl.SmemDescriptor()
                    desc_bu = txl.SmemDescriptor()
                    di = txl.alloc_local((1,), "uint32")
                    accum = txl.alloc_local((1,), "int32")
                    txl.assign(accum[0], 0)
                    desc_a.init(Asmem.ptr_to([0, 0, 0]), ldo=0, sdo=64, swizzle=3)
                    desc_bg.init(Bgsmem.ptr_to([0, 0, 0]), ldo=0, sdo=64, swizzle=3)
                    desc_bu.init(Busmem.ptr_to([0, 0, 0]), ldo=0, sdo=64, swizzle=3)
                    txl.cuda.tcgen05.encode_instr_descriptor(
                        txl.address_of(di[0]),
                        d_dtype="float32",
                        a_dtype="bfloat16",
                        b_dtype="bfloat16",
                        M=256,
                        N=256,
                        K=16,
                        trans_a=False,
                        trans_b=False,
                        n_cta_groups=2,
                    )
                    zero_tn = txl.cast(0, ty="uint32")
                    tmem_u = txl.cast(256, ty="uint32")
                    sm = txl.PipelineState(_D, 0)
                    with txl.serial(_KTILES) as kt:
                        pipe.full.wait(sm.stage, sm.phase)
                        st = sm.stage
                        for ki in range(4):
                            shift = st * 1024 + (ki // 4) * 1024 + 2 * (ki % 4)
                            da = desc_a.desc + txl.cast(shift, ty="uint64")
                            bgk = desc_bg.desc + txl.cast(shift, ty="uint64")
                            buk = desc_bu.desc + txl.cast(shift, ty="uint64")
                            acc_pred = (
                                txl.ptx.pred(1) if ki else txl.ptx.pred(txl.cast(accum[0], ty="bool"))
                            )
                            txl.ptx[_MMA_F16_2SM](
                                zero_tn, da, bgk, di[0], *_ALL_ZERO, acc_pred
                            )
                            txl.ptx[_MMA_F16_2SM](
                                tmem_u, da, buk, di[0], *_ALL_ZERO, acc_pred
                            )
                        txl.assign(accum[0], 1)
                        pipe.empty.arrive(st, cta_group=2, cta_mask=3)
                        sm.advance()
                    tmem_full.arrive(0, cta_group=2, cta_mask=3)

        # -------- loader warp 7 (both CTAs) --------
        with txl.if_(warp_in_cta == 7), txl.then_():
            with txl.if_(elected()), txl.then_():
                cur = txl.PipelineState(_D, 1)
                a_m = m0 + cbx * 128
                b_n = n0 + cbx * 128
                with txl.serial(_KTILES) as kt:
                    pipe.empty.wait(cur.stage, cur.phase)
                    st = cur.stage
                    k = txl.cast(kt * _BLK_K, ty="int32")
                    mbar = txl.cuda.cvta_generic_to_shared(full0.ptr_to([st]))
                    txl.ptx[_TMA_G2S_2SM](
                        Asmem.ptr_to([st, 0, 0]), txl.address_of(a_map), k, txl.cast(a_m, ty="int32"), mbar
                    )
                    txl.ptx[_TMA_G2S_2SM](
                        Bgsmem.ptr_to([st, 0, 0]), txl.address_of(bg_map), k, txl.cast(b_n, ty="int32"), mbar
                    )
                    txl.ptx[_TMA_G2S_2SM](
                        Busmem.ptr_to([st, 0, 0]), txl.address_of(bu_map), k, txl.cast(b_n, ty="int32"), mbar
                    )
                    with txl.if_(cbx == 0), txl.then_():
                        full0.arrive(st, 3 * 16384 * 2)
                    cur.advance()

        # -------- teardown --------
        txl.cuda.cluster_sync()
        with txl.if_(warp_in_cta == 0), txl.then_():
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__2.sync.aligned()
            dealloc = txl.alloc_local((1,), "uint32")
            txl.ptx.ld.shared.u32(dealloc[0], tmem_addr.ptr_to([0]))
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](dealloc[0], txl.uint32(512))

    gemm_swiglu.__annotations__ = {
        "x": txl.Tensor((_M, _K), "bfloat16"),
        "w": txl.Tensor((2 * _N, _K), "bfloat16"),
        "y": txl.Tensor((_M, _N), "bfloat16"),
    }
    return txl.kernel()(gemm_swiglu)


gemm_swiglu = _make_gemm()
__all__ = ["gemm_swiglu"]
