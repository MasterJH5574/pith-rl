"""Operator-only reference kernel for video_qkv_projection; never exposed to rollout workspaces.

rl/controls/gemm_2048.py (adapted from the public tirx_kernels 0.1.3 gemm/fp16_bf16_gemm.py) with this task's sizes and
another epilogue. One CTA computes a 128x256 tile of A W^T: 128 tokens of two heads of Q, K or V. A thread of the
epilogue reads one token's whole head from tensor memory, so the norm is a sum over its registers; it then multiplies by
the norm weight, rotates the 48 pairs by the cosines and sines of the token's position, and stores the head. V heads are
stored as they are.
"""
import tirx_kernels.tirx_lite as txl

M = 512
HEADS = 16
D = 128
N = 3 * HEADS * D
K = 5376
S = 4096
PAIRS = 48
EPS = 1e-5
BM = 128
BN = 256
BK = 64
KT = K // BK
NT = N // BN
STAGES = 4
THREADS = 192
STAGE_BYTES = 49152
TMEM_COLS = 256
TMA_LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"


def widen(word):
    """The two BF16 halves of a word as FP32."""
    halves = txl.alloc_local((2,), "uint16")
    values = txl.alloc_local((2,), "float32")
    txl.ptx.mov.b32(halves[0], halves[1], word)
    txl.ptx.cvt.f32.bf16(values[0], halves[0])
    txl.ptx.cvt.f32.bf16(values[1], halves[1])
    return values


@txl.kernel()
def video_qkv_projection(A: txl.Tensor((M, K), "bfloat16"), W: txl.Tensor((N, K), "bfloat16"),
                         Q_NORM_W: txl.Tensor((D,), "bfloat16"), K_NORM_W: txl.Tensor((D,), "bfloat16"),
                         COS_SIN: txl.Tensor((S, 2 * PAIRS), "bfloat16"), POSITIONS: txl.Tensor((M,), "int32"),
                         OUT: txl.Tensor((M, HEADS, 3, D), "bfloat16")):
    a_map = txl.stack_alloca("tensormap", 1)
    b_map = txl.stack_alloca("tensormap", 1)
    # 2-D maps: inner K (row stride 2K bytes), boxes of 64 K x 128 or 256 rows, 128B swizzle.
    txl.cu_tensor_map_encode_tiled(a_map, "bfloat16", 2, A.data, K, M, K * 2, BK, BM, 1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(b_map, "bfloat16", 2, W.data, K, N, K * 2, BK, BN, 1, 1, 0, 3, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(M // BM) * NT, block=THREADS))

    cta = txl.cta_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    m0 = (cta // NT) * BM
    n0 = (cta % NT) * BN

    smem = txl.smem_pool()
    a_tile = smem.alloc((STAGES, BM, BK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    b_tile = smem.alloc((STAGES, BN, BK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
    full = smem.alloc((STAGES,), "uint64", align=8)
    empty = smem.alloc((STAGES,), "uint64", align=8)
    done = smem.alloc((1,), "uint64", align=8)
    tmem_slot = smem.alloc((1,), "uint32", align=4)
    smem.commit()

    with txl.if_(warp == 1), txl.then_():
        with txl.if_(lane == 0), txl.then_():
            with txl.unroll(0, STAGES) as s:
                txl.ptx.mbarrier.init.shared.b64(full.ptr_to([s]), txl.uint32(1))
                txl.ptx.mbarrier.init.shared.b64(empty.ptr_to([s]), txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(done.ptr_to([0]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
            txl.address_of(tmem_slot[0]), txl.uint32(TMEM_COLS))
        txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    tmem = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(tmem, tmem_slot.ptr_to([0]))

    with txl.if_(warp == 0), txl.then_():
        # Producer: one lane issues both TMA loads of a stage once the MMA has freed it.
        with txl.serial(KT) as kb:
            stage = kb % STAGES
            txl.cuda.mbarrier_wait(empty.ptr_to([stage]), ((kb // STAGES) & 1) ^ 1)
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([stage]), txl.uint32(STAGE_BYTES))
                txl.ptx[TMA_LOAD](a_tile[stage].ptr_to(0, 0), txl.address_of(a_map),
                                  txl.cast(kb * BK, "int32"), txl.cast(m0, "int32"), full.ptr_to([stage]))
                txl.ptx[TMA_LOAD](b_tile[stage].ptr_to(0, 0), txl.address_of(b_map),
                                  txl.cast(kb * BK, "int32"), txl.cast(n0, "int32"), full.ptr_to([stage]))

    with txl.if_(warp == 1), txl.then_():
        # MMA issuer: one elected lane issues four K=16 MMAs per stage.
        elected = txl.local_scalar("uint32")
        elected_lane = txl.local_scalar("uint32")
        txl.ptx.elect_sync(elected_lane, elected, txl.uint32(0xFFFFFFFF))
        idesc = txl.alloc_local((1,), "uint32")
        txl.cuda.tcgen05.encode_instr_descriptor(txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16",
                                                 b_dtype="bfloat16", M=BM, N=BN, K=16, trans_a=False,
                                                 trans_b=False, n_cta_groups=1)
        a_desc = txl.SmemDescriptor()
        b_desc = txl.SmemDescriptor()
        with txl.serial(KT) as kb:
            stage = kb % STAGES
            txl.cuda.mbarrier_wait(full.ptr_to([stage]), (kb // STAGES) & 1)
            txl.ptx.tcgen05.fence__after_thread_sync()
            # K-major 128B-swizzled tiles: 8-row core groups 1024 B apart (SBO 64 x 16 B).
            a_desc.init(a_tile[stage].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            b_desc.init(b_tile[stage].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            with txl.unroll(0, BK // 16) as ki:
                # One K=16 step is 32 bytes inside the swizzle atom: +2 in 16-byte units.
                txl.ptx[MMA](tmem, a_desc.desc + txl.cast(2 * ki, "uint64"), b_desc.desc + txl.cast(2 * ki, "uint64"),
                             idesc[0], 0, 0, 0, 0, txl.Or(ki > 0, kb > 0), pred=elected)
            txl.ptx[COMMIT](empty.ptr_to([stage]), pred=elected)
        txl.ptx[COMMIT](done.ptr_to([0]), pred=elected)

    with txl.if_(warp >= 2), txl.then_():
        # Epilogue: each thread holds one token's whole head, 128 columns of its row in tensor memory, and then the next.
        quadrant = warp % 4
        token = m0 + quadrant * 32 + lane
        x = txl.alloc_local((D,), "float32")
        word = txl.local_scalar("uint32")
        txl.cuda.mbarrier_wait(done.ptr_to([0]), 0)
        txl.ptx.tcgen05.fence__after_thread_sync()
        with txl.serial(BN // D) as part:
            kind = (n0 // D + part) // HEADS
            head = (n0 // D + part) % HEADS
            for c in range(0, D, 32):
                acc = txl.alloc_local((32,), "uint32")
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *[acc[j] for j in range(32)],
                    tmem + txl.shift_left(txl.cast(quadrant * 32, "uint32"), txl.uint32(16))
                    + txl.cast(part * D + c, "uint32"))
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                for j in range(32):
                    txl.assign(x[c + j], txl.reinterpret(acc[j], ty="float32"))
            with txl.if_(kind < 2), txl.then_():
                total = txl.local_scalar("float32", init=txl.float32(0.0))
                for d in range(D):
                    txl.assign(total, total + x[d] * x[d])
                scale = txl.local_scalar("float32")
                txl.ptx.rsqrt.approx.f32(scale, total * txl.float32(1.0 / D) + txl.float32(EPS))
                for d in range(0, D, 2):
                    with txl.if_(kind == 0):
                        with txl.then_():
                            txl.ptx.ld.global_.b32(word, Q_NORM_W.ptr_to([d]))
                        with txl.else_():
                            txl.ptx.ld.global_.b32(word, K_NORM_W.ptr_to([d]))
                    weight = widen(word)
                    txl.assign(x[d], x[d] * scale * weight[0])
                    txl.assign(x[d + 1], x[d + 1] * scale * weight[1])
                position = txl.local_scalar("int32")
                txl.ptx.ld.global_.s32(position, POSITIONS.ptr_to([token]))
                for i in range(0, PAIRS, 2):
                    txl.ptx.ld.global_.b32(word, COS_SIN.ptr_to([position, i]))
                    cos = widen(word)
                    txl.ptx.ld.global_.b32(word, COS_SIN.ptr_to([position, PAIRS + i]))
                    sin = widen(word)
                    for j in range(2):
                        first = txl.local_scalar("float32", init=x[i + j])
                        second = txl.local_scalar("float32", init=x[PAIRS + i + j])
                        txl.assign(x[i + j], first * cos[j] + second * sin[j])
                        txl.assign(x[PAIRS + i + j], second * cos[j] + first * sin[j])
            packed = txl.alloc_local((D // 2,), "uint32")
            for j in range(D // 2):
                txl.ptx.cvt.rn.bf16x2.f32(packed[j], x[2 * j + 1], x[2 * j])
            for j in range(0, D // 2, 4):
                txl.ptx.st.global_.v4.b32(OUT.ptr_to([token, head, kind, 2 * j]), packed[j], packed[j + 1],
                                          packed[j + 2], packed[j + 3])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 1), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TMEM_COLS))
