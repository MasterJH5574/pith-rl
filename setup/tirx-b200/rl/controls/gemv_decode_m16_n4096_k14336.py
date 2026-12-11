"""Operator-only reference kernel for shape m16_n4096_k14336 of gemv_decode (Llama 3.1 8B: the MLP down
projection, intermediate 14336 to hidden 4096, at decode batch 16); never exposed to rollout
workspaces. rl/controls/gemv_decode.py with this shape's constants; its docstring follows.

Operator-only reference kernel for gemv_decode; never exposed to rollout workspaces.

Written for this task (the row has no tirx_kernels port; FlashInfer's CUDA skinny GEMMs were a
reference for the math only), with the vector-load and warp-reduction idioms of
rl/controls/add_rmsnorm.py (from the public FlashInfer norm port): one warp per row of B at a
time, each lane streaming 16-byte vectors of the row (8 BF16 values, K split across the 32 lanes)
and the matching 8 values of all 16 rows of A, 16 FP32 FMA accumulators per lane, then a
butterfly shfl.sync sum per output and one lane storing the 16 BF16 results of the row.
No shared memory and no barriers; every lane of a warp follows the same path.
"""
import tirx_kernels.tirx_lite as txl

M = 16
N = 4096
K = 14336
THREADS = 256
WARPS = 8
ROWS_PER_WARP = 8
ROWS_PER_CTA = 64
VEC = 8
ITERS = 56


def widen(word, index):
    if index % 2 == 0:
        return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def load_vector(words, offset, pointer):
    txl.ptx.ld.global_.v4.b32(words[offset], words[offset + 1], words[offset + 2], words[offset + 3], pointer)


def warp_sum(value):
    for lane_xor in (1, 2, 4, 8, 16):
        peer = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(peer, txl.reinterpret(value, ty="uint32"), txl.uint32(lane_xor),
                                   txl.uint32(31), txl.uint32(0xFFFFFFFF))
        total = txl.local_scalar("float32")
        txl.ptx.add.f32(total, value, txl.reinterpret(peer, ty="float32"))
        value = total
    return value


@txl.kernel()
def gemv_decode(A: txl.Tensor((M, K), "bfloat16"), B: txl.Tensor((N, K), "bfloat16"),
                C: txl.Tensor((M, N), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=N // ROWS_PER_CTA, block=THREADS))
    tid = txl.thread_id()
    warp = tid // 32
    lane = tid % 32
    first = txl.cta_id() * ROWS_PER_CTA + warp * ROWS_PER_WARP
    w_words = txl.alloc_local([4], "uint32")
    a_words = txl.alloc_local([4], "uint32")
    acc = txl.alloc_local([M], "float32")
    half = txl.alloc_local([1], "uint16")
    with txl.serial(ROWS_PER_WARP) as r:
        n = first + r
        for m in range(M):
            txl.assign(acc[m], txl.float32(0.0))
        with txl.serial(ITERS) as it:
            k0 = (it * 32 + lane) * VEC
            load_vector(w_words, 0, B.ptr_to([n, k0]))
            for m in range(M):
                load_vector(a_words, 0, A.ptr_to([m, k0]))
                for i in range(VEC):
                    txl.ptx.fma.rn.f32(acc[m], widen(a_words[i // 2], i), widen(w_words[i // 2], i), acc[m])
        for m in range(M):
            total = warp_sum(acc[m])
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.cvt.rn.bf16.f32(half[0], total)
                txl.ptx.st.global_.b16(C.ptr_to([m, n]), half[0])
