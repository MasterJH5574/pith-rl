"""Operator-only reference kernel for shape t512_d14336 of silu_and_mul (Llama 3.1 8B: the SwiGLU
activation of the MLP, intermediate 14336, on 512 tokens); never exposed to rollout workspaces.
rl/controls/silu_and_mul.py with this shape's constants and two 8-element vectors per thread (one
thread may not cover the row); its docstring follows.

Operator-only reference kernel for silu_and_mul; never exposed to rollout workspaces.

Adapted from the public FlashInfer port in tirx_kernels 0.1.3,
  tirx_kernels/ported/flashinfer/activation/act_and_mul.py (act='silu', dtype='bfloat16',
  num_tokens=768, d=8192):
one CTA per token, d/8 = 1024 threads, one 16-byte vector of the gate and one of the up half per
thread, bf16x2 packing of the result.
Changes for the task contract (X [768,16384] -> Y [768,8192], entry silu_and_mul(X, Y)):
- the shape is fixed, so the grid-stride while loop runs exactly once and is removed, as are the
  dead scalar remainder loop and the PDL griddepcontrol pair;
- BF16 is widened by shifting its bits into the high half of an FP32 word (exact);
- silu(a) = a / (1 + 2^(-a*log2(e))) uses ex2.approx.ftz as the source does, but an explicit
  IEEE div.rn.f32 and mul.f32 instead of the compiler's fast-math division.
"""
import tirx_kernels.tirx_lite as txl

ROWS = 512
D = 14336
CHUNKS = 2
VEC = 8
NEG_LOG2E = -1.4426950408889634


def low_half(word):
    return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")


def high_half(word):
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def silu_times(a, b):
    scaled = txl.local_scalar("float32")
    txl.ptx.mul.f32(scaled, a, txl.float32(NEG_LOG2E))
    e = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(e, scaled)
    denominator = txl.local_scalar("float32")
    txl.ptx.add.f32(denominator, e, txl.float32(1.0))
    silu = txl.local_scalar("float32")
    txl.ptx.div.rn.f32(silu, a, denominator)
    out = txl.local_scalar("float32")
    txl.ptx.mul.f32(out, silu, b)
    return out


@txl.kernel()
def silu_and_mul(X: txl.Tensor((ROWS, 2 * D), "bfloat16"), Y: txl.Tensor((ROWS, D), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=ROWS, block=D // (VEC * CHUNKS)))
    token = txl.cta_id()
    gate = txl.alloc_local([4], "uint32")
    up = txl.alloc_local([4], "uint32")
    out = txl.alloc_local([4], "uint32")
    for chunk in range(CHUNKS):
        col = (txl.thread_id() + chunk * (D // (VEC * CHUNKS))) * VEC
        txl.ptx.ld.global_.nc.v4.b32(gate[0], gate[1], gate[2], gate[3], X.ptr_to([token, col]))
        txl.ptx.ld.global_.nc.v4.b32(up[0], up[1], up[2], up[3], X.ptr_to([token, col + D]))
        for p in range(4):
            lo = silu_times(low_half(gate[p]), low_half(up[p]))
            hi = silu_times(high_half(gate[p]), high_half(up[p]))
            txl.ptx.cvt.rn.bf16x2.f32(out[p], hi, lo)
        txl.ptx.st.global_.v4.b32(Y.ptr_to([token, col]), out[0], out[1], out[2], out[3])
