# BF16 GEMM + fused SwiGLU on sm_100a (B200), M=4096, N=1024, K=2048.
#
# Layout/protocol derived from tirx-kernels tirx-lite examples
# (tcgen05_mma_tile.py) and the tirx-lite authoring guide.
#
# Each CTA computes a 128 (M) x 128 (Y cols) tile. One tcgen05.mma with N=256
# covers gate (W rows 128*gn..+127) in smem B rows 0..127 and up (W rows
# 1024+128*gn..+127) in smem B rows 128..255, so tmem cols 0..127 hold g and
# 128..255 hold u, and the epilogue fuses silu(g)*u.
# smem packing: no-swizzle 8x16B core matrices, elem (r, k) at byte
# (r//8)*1024 + (k//8)*128 + (r%8)*16 + (k%8)*2  (rows of 64 bf16 / 128 B).
from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl

MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
ALLOC_T = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
DEALLOC_T = "tcgen05.dealloc.cta_group::1.sync.aligned.b32"
TMEM_LD = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
K_ITER = 32  # K=2048, chunk 64
STAGES = 3


@txl.kernel()
def gemm_swiglu(
    X: txl.Tensor((4096, 2048), "bfloat16"),
    W: txl.Tensor((2048, 2048), "bfloat16"),
    Y: txl.Tensor((4096, 1024), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=256, block=128))
    t, warp, lane, cta = txl.thread_id(), txl.warp_id(), txl.lane_id(), txl.cta_id()
    gm = cta % 32
    gn = cta // 32
    pool = txl.smem_pool()
    aS = pool.alloc([STAGES, 16384], "uint8", align=128)
    bS = pool.alloc([STAGES, 32768], "uint8", align=128)
    bars = pool.alloc([STAGES], "uint64", align=8)
    slot = pool.alloc([1], "uint32", align=4)
    tmem = txl.local_scalar("uint32")
    v4 = txl.alloc_local((4,), "uint32")
    idesc_ls = txl.alloc_local((1,), "uint32")
    txl.cuda.tcgen05.encode_instr_descriptor(
        txl.address_of(idesc_ls[0]),
        d_dtype="float32", a_dtype="bfloat16", b_dtype="bfloat16",
        M=128, N=256, K=16, trans_a=False, trans_b=False, n_cta_groups=1,
    )
    dA = txl.alloc_local((24,), "uint64")
    dB = txl.alloc_local((24,), "uint64")
    for i in range(24):
        s = i % STAGES
        j = i // STAGES
        T.cuda.tcgen05.encode_matrix_descriptor(txl.address_of(dA[i]), aS.ptr_to([s, 256 * j]), 8, 64, 0)
        T.cuda.tcgen05.encode_matrix_descriptor(txl.address_of(dB[i]), bS.ptr_to([s, 256 * j]), 8, 64, 0)
    with txl.if_(t == 0), txl.then_():
        for s in range(STAGES):
            txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([s]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
    with txl.if_(warp == 0), txl.then_():
        txl.ptx[ALLOC_T](txl.address_of(slot[0]), txl.uint32(256))
    txl.ptx["fence.proxy.async.shared::cta"]()
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.ld.shared.u32(tmem, slot.ptr_to([0]))

    with txl.serial(K_ITER) as it:
        s = it % STAGES
        parity = (it // STAGES) % 2
        # ---- stage load: 3072 units of 16 B, 24 per thread ----
        for u in range(24):
            uni = t + 128 * u
            r = uni >> 3
            c8 = uni % 8
            sg = (r // 8) * 1024
            rg = (r % 8) * 16
            with txl.if_(uni < 1024), txl.then_():
                txl.ptx.ld.global_.v4.b32(
                    v4[0], v4[1], v4[2], v4[3],
                    X.ptr_to([128 * gm + r, 64 * it + 8 * c8]))
                txl.ptx.st.shared.v4.b32(
                    aS.ptr_to([s, sg + c8 * 128 + rg]), v4[0], v4[1], v4[2], v4[3])
            with txl.if_(uni >= 1024), txl.then_():
                u2 = uni - 1024
                rb = u2 >> 3
                cb = u2 % 8
                src_row = 1024 * (rb >> 7) + 128 * gn + (rb - (rb >> 7) * 128)
                txl.ptx.ld.global_.v4.b32(
                    v4[0], v4[1], v4[2], v4[3],
                    W.ptr_to([src_row, 64 * it + 8 * cb]))
                txl.ptx.st.shared.v4.b32(
                    bS.ptr_to([s, (rb // 8) * 1024 + cb * 128 + (rb % 8) * 16]),
                    v4[0], v4[1], v4[2], v4[3])
        txl.ptx["fence.proxy.async.shared::cta"]()
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.ptx.bar.sync(txl.uint32(0))
        txl.ptx.tcgen05.fence__after_thread_sync()
        with txl.if_(t == 0), txl.then_():
            for j in range(4):
                idx = STAGES * j + s
                txl.ptx[MMA](tmem, dA[idx], dB[idx], idesc_ls[0],
                             0, 0, 0, 0, T.ptx.pred(T.cast((it + j) != 0, "int32")))
            txl.ptx[COMMIT](bars.ptr_to([s]))
        txl.cuda.mbarrier_wait(bars.ptr_to([s]), parity)
        txl.ptx.tcgen05.fence__after_thread_sync()
        with txl.if_(it == K_ITER - 1), txl.then_():
            row_m = 128 * gm + warp * 32 + lane
            lane_bits = txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16))
            gacc = txl.alloc_local((32,), "float32")
            uacc = txl.alloc_local((32,), "float32")
            ol = txl.alloc_local((32,), "float32")
            pv = txl.alloc_local((16,), "uint32")
            for ch in range(4):
                txl.ptx[TMEM_LD](
                    *[gacc[j] for j in range(32)],
                    tmem + lane_bits + ch * 32)
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                txl.ptx[TMEM_LD](
                    *[uacc[j] for j in range(32)],
                    tmem + lane_bits + 128 + ch * 32)
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                for j in range(32):
                    txl.assign(ol[j], gacc[j] * uacc[j] / (1.0 + txl.exp(-gacc[j])))
                for m in range(16):
                    txl.ptx.cvt.rn.bf16x2.f32(pv[m], ol[2 * m + 1], ol[2 * m])
                for s4 in range(4):
                    txl.ptx.st.global_.v4.b32(
                        Y.ptr_to([row_m, 128 * gn + ch * 32 + 8 * s4]),
                        pv[4 * s4], pv[4 * s4 + 1], pv[4 * s4 + 2], pv[4 * s4 + 3])
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.ptx.bar.sync(txl.uint32(0))
        txl.ptx.tcgen05.fence__after_thread_sync()
    with txl.if_(warp == 0), txl.then_():
        txl.ptx[DEALLOC_T](tmem, txl.uint32(256))
