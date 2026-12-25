"""Operator-only reference kernel for shape m2048_k2_h7168 of attention_residual (2048 tokens and 2 earlier blocks, as
in the first layers of a model); never exposed to rollout workspaces.

rl/controls/attention_residual.py with this shape's constants; its docstring follows.

Written for the task in TIRx-lite (tirx_kernels 0.1.3 has no such kernel; the reduction follows the add_rmsnorm
control). One thread block per token, and a thread owns 16 channels of all three candidates, which stay in registers as
BF16 pairs. The loads come ahead of their use. Each warp sums its part of the three squares and dot products with a
butterfly, one thread for each of these sums adds up the 14 warps in shared memory, and every thread computes the
scores and the softmax. The square of the mix takes a second such exchange.
"""
import tirx_kernels.tirx_lite as txl

M = 2048
K = 2
H = 7168
THREADS = 448
WARPS = THREADS // 32
VEC = 8
CHUNKS = H // (THREADS * VEC)
OWN = CHUNKS * VEC
EPS = 1e-5
LOG2E = 1.4426950408889634


def widen(word, index):
    if index % 2 == 0:
        return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def warp_sum(value):
    for lane_xor in (1, 2, 4, 8, 16):
        peer = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(peer, txl.reinterpret(value, ty="uint32"), txl.uint32(lane_xor), txl.uint32(31),
                                   txl.uint32(0xFFFFFFFF))
        txl.ptx.add.f32(value, value, txl.reinterpret(peer, ty="float32"))


def inverse_rms(square_sum):
    r = txl.local_scalar("float32")
    txl.ptx.fma.rn.f32(r, square_sum, txl.float32(1.0 / H), txl.float32(EPS))
    txl.ptx.rsqrt.approx.ftz.f32(r, r)
    return r


@txl.kernel()
def attention_residual(PREFIX: txl.Tensor((M, H), "bfloat16"), DELTA: txl.Tensor((M, H), "bfloat16"),
                       BLOCKS: txl.Tensor((M, K, H), "bfloat16"), NORM_W: txl.Tensor((H,), "bfloat16"),
                       QK_W: txl.Tensor((H,), "bfloat16"), OUT_W: txl.Tensor((H,), "bfloat16"),
                       OUT: txl.Tensor((2, M, H), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=M, block=THREADS))
    token = txl.cta_id()
    tid = txl.thread_id()
    warp = tid // 32
    lane = tid % 32
    columns = [(tid + chunk * THREADS) * VEC for chunk in range(CHUNKS)]
    smem = txl.smem_pool()
    partial = smem.alloc((2 * K + 3, WARPS), "float32")
    sums = smem.alloc((2 * K + 2,), "float32")

    def load(pointer):
        """This thread's channels of one row: OWN / 2 words of two BF16 values."""
        words = txl.alloc_local([OWN // 2], "uint32")
        for chunk, col in enumerate(columns):
            txl.ptx.ld.global_.v4.b32(*[words[4 * chunk + p] for p in range(4)], pointer(col))
        return words

    def store(half, words):
        for chunk, col in enumerate(columns):
            txl.ptx.st.global_.v4.b32(OUT.ptr_to([half, token, col]), *[words[4 * chunk + p] for p in range(4)])

    def share(first, values):
        """Sum each value over the warp into its row of `partial`."""
        for i, value in enumerate(values):
            warp_sum(value)
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.st.shared.f32(partial.ptr_to([first + i, warp]), value)

    def total(row):
        out = txl.local_scalar("float32", init=txl.float32(0.0))
        for w in range(WARPS):
            part = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(part, partial.ptr_to([row, w]))
            txl.ptx.add.f32(out, out, part)
        return out

    prefix, delta = load(lambda col: PREFIX.ptr_to([token, col])), load(lambda col: DELTA.ptr_to([token, col]))
    candidates = [load(lambda col, k=k: BLOCKS.ptr_to([token, k, col])) for k in range(K)]
    norm_w, qk_w = load(lambda col: NORM_W.ptr_to([col])), load(lambda col: QK_W.ptr_to([col]))
    residual = txl.alloc_local([OWN // 2], "uint32")
    for p in range(OWN // 2):
        a, b = (widen(prefix[p], i) + widen(delta[p], i) for i in range(2))
        txl.ptx.cvt.rn.bf16x2.f32(residual[p], b, a)
    store(0, residual)
    candidates = candidates + [residual]

    weight = txl.alloc_local([OWN], "float32")
    for i in range(OWN):
        txl.ptx.mul.f32(weight[i], widen(norm_w[i // 2], i), widen(qk_w[i // 2], i))
    squares = [txl.local_scalar("float32", init=txl.float32(0.0)) for _ in candidates]
    dots = [txl.local_scalar("float32", init=txl.float32(0.0)) for _ in candidates]
    for k, words in enumerate(candidates):
        for i in range(OWN):
            c = txl.local_scalar("float32", init=widen(words[i // 2], i))
            txl.ptx.fma.rn.f32(squares[k], c, c, squares[k])
            txl.ptx.fma.rn.f32(dots[k], c, weight[i], dots[k])
    out_w = load(lambda col: OUT_W.ptr_to([col]))
    share(0, squares + dots)
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(tid < 2 * K + 2), txl.then_():
        txl.ptx.st.shared.f32(sums.ptr_to([tid]), total(tid))
    txl.ptx.bar.sync(txl.uint32(0))
    summed = txl.alloc_local([2 * K + 2], "float32")
    for i in range(2 * K + 2):
        txl.ptx.ld.shared.f32(summed[i], sums.ptr_to([i]))

    scores = txl.alloc_local([K + 1], "float32")
    top = txl.local_scalar("float32", init=txl.float32(-3.0e38))
    for k in range(K + 1):
        txl.ptx.mul.f32(scores[k], summed[K + 1 + k], inverse_rms(summed[k]))
        txl.assign(top, txl.max(top, scores[k]))
    share_sum = txl.local_scalar("float32", init=txl.float32(0.0))
    for k in range(K + 1):
        txl.ptx.mul.f32(scores[k], scores[k] - top, txl.float32(LOG2E))
        txl.ptx.ex2.approx.ftz.f32(scores[k], scores[k])
        txl.ptx.add.f32(share_sum, share_sum, scores[k])
    txl.ptx.rcp.approx.ftz.f32(share_sum, share_sum)
    for k in range(K + 1):
        txl.ptx.mul.f32(scores[k], scores[k], share_sum)

    mix = txl.alloc_local([OWN], "float32")
    square = txl.local_scalar("float32", init=txl.float32(0.0))
    for i in range(OWN):
        txl.assign(mix[i], txl.float32(0.0))
        for k, words in enumerate(candidates):
            txl.ptx.fma.rn.f32(mix[i], scores[k], widen(words[i // 2], i), mix[i])
        txl.ptx.fma.rn.f32(square, mix[i], mix[i], square)
    share(2 * K + 2, [square])
    txl.ptx.bar.sync(txl.uint32(0))
    scale = inverse_rms(total(2 * K + 2))
    out = txl.alloc_local([OWN // 2], "uint32")
    for p in range(OWN // 2):
        a, b = (mix[2 * p + i] * scale * widen(out_w[p], i) for i in range(2))
        txl.ptx.cvt.rn.bf16x2.f32(out[p], b, a)
    store(1, out)
