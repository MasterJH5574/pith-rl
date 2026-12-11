"""Operator-only reference kernel for shape t768_d7168 of add_rmsnorm (DeepSeek-V3: hidden size 7168,
on 768 tokens); never exposed to rollout workspaces. rl/controls/add_rmsnorm.py with this shape's
constants and one thread per 16 columns; its docstring follows.

Operator-only reference kernel for add_rmsnorm; never exposed to rollout workspaces.

Adapted from the public FlashInfer port in tirx_kernels 0.1.3,
  tirx_kernels/ported/flashinfer/norm/fused_add_rmsnorm.py (variant 'gemma_fused_add_rmsnorm',
  bfloat16, H=4096, the non-async, non-cluster path):
one CTA per row, 16-byte vector loads of x, residual and weight, z = x + r in FP32, residual
written as bf16(z), a butterfly warp sum of z*z, per-warp partials through shared memory and
bar.sync, rstd = rsqrt.approx.ftz(sum * (1/H) + eps), output bf16(z * rstd * (w + 1)).
Changes for the task contract (W [4096], XR [2,1536,4160] in place, entry add_rmsnorm(W, XR)):
- x and residual are the two halves of XR, addressed as XR[0, t, c] and XR[1, t, c]; the 64
  padding columns of each row are never touched;
- one row per CTA with 256 threads, two 8-element vectors per thread (columns 8*tid and
  2048 + 8*tid) instead of the source's runtime row/threads-per-row configuration;
- every thread sums all eight warp partials in the same order instead of a second butterfly;
- scalar f32 PTX arithmetic instead of the packed f32x2 forms; runtime M and eps are literals.
"""
import tirx_kernels.tirx_lite as txl

ROWS = 768
D = 7168
THREADS = 448
WARPS = 14
VEC = 8
CHUNKS = 2
EPS = 1e-6


def widen(word, index):
    if index % 2 == 0:
        return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def load_vector(words, offset, pointer):
    txl.ptx.ld.global_.v4.b32(words[offset], words[offset + 1], words[offset + 2], words[offset + 3], pointer)


def store_vector(pointer, words, offset):
    txl.ptx.st.global_.v4.b32(pointer, words[offset], words[offset + 1], words[offset + 2], words[offset + 3])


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
def add_rmsnorm(W: txl.Tensor((D,), "bfloat16"), XR: txl.Tensor((2, ROWS, D + 64), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=ROWS, block=THREADS))
    row = txl.cta_id()
    tid = txl.thread_id()
    warp = tid // 32
    lane = tid % 32
    partials = txl.smem_pool().alloc((WARPS * 4,), "uint8")

    x_words = txl.alloc_local([CHUNKS * 4], "uint32")
    r_words = txl.alloc_local([CHUNKS * 4], "uint32")
    w_words = txl.alloc_local([CHUNKS * 4], "uint32")
    for chunk in range(CHUNKS):
        col = (tid + chunk * THREADS) * VEC
        load_vector(x_words, chunk * 4, XR.ptr_to([0, row, col]))
        load_vector(r_words, chunk * 4, XR.ptr_to([1, row, col]))
        load_vector(w_words, chunk * 4, W.ptr_to([col]))

    z = txl.alloc_local([CHUNKS * VEC], "float32")
    square_sum = txl.local_scalar("float32", init=txl.float32(0.0))
    for i in range(CHUNKS * VEC):
        txl.ptx.add.f32(z[i], widen(x_words[i // 2], i), widen(r_words[i // 2], i))
        txl.ptx.fma.rn.f32(square_sum, z[i], z[i], square_sum)

    residual_words = txl.alloc_local([CHUNKS * 4], "uint32")
    for p in range(CHUNKS * 4):
        txl.ptx.cvt.rn.bf16x2.f32(residual_words[p], z[2 * p + 1], z[2 * p])

    row_partial = warp_sum(square_sum)
    with txl.if_(lane == 0), txl.then_():
        txl.ptx.st.shared.b32(partials.ptr_to([warp * 4]), txl.reinterpret(row_partial, ty="uint32"))
    txl.ptx.bar.sync(txl.uint32(0))
    total = txl.local_scalar("float32", init=txl.float32(0.0))
    partial_word = txl.alloc_local([1], "uint32")
    for w in range(WARPS):
        txl.ptx.ld.shared.b32(partial_word[0], partials.ptr_to([w * 4]))
        txl.ptx.add.f32(total, total, txl.reinterpret(partial_word[0], ty="float32"))
    shifted = txl.local_scalar("float32")
    txl.ptx.fma.rn.f32(shifted, total, txl.float32(1.0 / D), txl.float32(EPS))
    rstd = txl.local_scalar("float32")
    txl.ptx.rsqrt.approx.ftz.f32(rstd, shifted)

    out_words = txl.alloc_local([CHUNKS * 4], "uint32")
    normalized = txl.alloc_local([CHUNKS * VEC], "float32")
    for i in range(CHUNKS * VEC):
        scale = txl.local_scalar("float32")
        txl.ptx.add.f32(scale, widen(w_words[i // 2], i), txl.float32(1.0))
        scaled = txl.local_scalar("float32")
        txl.ptx.mul.f32(scaled, z[i], rstd)
        txl.ptx.mul.f32(normalized[i], scaled, scale)
    for p in range(CHUNKS * 4):
        txl.ptx.cvt.rn.bf16x2.f32(out_words[p], normalized[2 * p + 1], normalized[2 * p])

    for chunk in range(CHUNKS):
        col = (tid + chunk * THREADS) * VEC
        store_vector(XR.ptr_to([1, row, col]), residual_words, chunk * 4)
        store_vector(XR.ptr_to([0, row, col]), out_words, chunk * 4)
