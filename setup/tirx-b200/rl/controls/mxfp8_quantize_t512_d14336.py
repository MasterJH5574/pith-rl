"""Operator-only reference kernel for shape t512_d14336 of mxfp8_quantize (Llama 3.1 8B: the down-
projection input (intermediate 14336) of 512 tokens); never exposed to rollout workspaces.
rl/controls/mxfp8_quantize.py with this shape's constants; its docstring follows.

Operator-only reference kernel for mxfp8_quantize; never exposed to rollout workspaces.

Adapted from the public FlashInfer port in tirx_kernels 0.1.3,
  tirx_kernels/ported/flashinfer/quantization/mxfp8_quantize.py (MXFP8QuantizeLinearKernel,
  bfloat16, the 2-threads-per-scale-block configuration), with its instruction helpers from
  tirx_kernels/ported/flashinfer/utils/fp_quant_tirx_lite.py copied in (absmax_8, hmax2,
  pair_max_to_f32, reduce_max_2threads, float_to_ue8m0, ue8m0_to_inv_scale, fp8x8_scaled):
two threads per 32-element block, 16 elements each (two 16-byte loads), bf16x2 abs-max tree, one
butterfly shuffle, scale = UE8M0 ceil of amax * (1/448), codes cvt.rn.satfinite.e4m3x2 of x * 2^(127 - scale),
8-byte code stores and one scale byte per block from the even thread.
Changes for the task contract (X [2048,4096] -> Q [8650752] uint8, entry mxfp8_quantize(X, Q)):
- codes and the linear scales share one buffer: codes at Q[t*4096 + c], scales at
  Q[2048*4096 + t*128 + j];
- one CTA per row with 256 threads instead of the grid-stride loop over flat scale blocks;
- PDL is off, as in the source's test configuration.
"""
import tirx_kernels.tirx_lite as txl

ROWS = 512
D = 14336
SCALES = 448
ELEMENTS = 16


def widen_low(word):
    return txl.reinterpret(txl.shift_left(txl.bitwise_and(word, txl.uint32(0xFFFF)), txl.uint32(16)), ty="float32")


def widen_high(word):
    return txl.reinterpret(txl.shift_left(txl.shift_right(word, txl.uint32(16)), txl.uint32(16)), ty="float32")


def max_bf16x2(a, b):
    out = txl.local_scalar("uint32")
    txl.ptx.max.bf16x2(out, a, b)
    return out


def max_f32(a, b):
    out = txl.local_scalar("float32")
    txl.ptx.max.f32(out, a, b)
    return out


def mul_f32(a, b):
    out = txl.local_scalar("float32")
    txl.ptx.mul.f32(out, a, b)
    return out


def abs_max(words):
    a = [txl.bitwise_and(words[i], txl.uint32(0x7FFF7FFF)) for i in range(8)]
    m = max_bf16x2(max_bf16x2(max_bf16x2(a[0], a[1]), max_bf16x2(a[2], a[3])),
                   max_bf16x2(max_bf16x2(a[4], a[5]), max_bf16x2(a[6], a[7])))
    return max_f32(widen_low(m), widen_high(m))


def pair_max(value):
    peer = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(peer, txl.reinterpret(value, ty="uint32"), txl.uint32(1), txl.uint32(31),
                               txl.uint32(0xFFFFFFFF))
    return max_f32(value, txl.reinterpret(peer, ty="float32"))


def ue8m0_ceil(value):
    # float_to_ue8m0_fast: biased exponent, +1 if any mantissa bit is set, except subnormals at or
    # below 2^-127; clamped to 254, and 0 for value <= 0.
    bits = txl.reinterpret(value, ty="uint32")
    exponent = txl.bitwise_and(txl.shift_right(bits, txl.uint32(23)), txl.uint32(255))
    mantissa = txl.bitwise_and(bits, txl.uint32(0x7FFFFF))
    is_zero = txl.local_scalar("uint32")
    txl.ptx.setp.le.f32(is_zero, value, txl.float32(0.0))
    has_mantissa = txl.local_scalar("uint32")
    txl.ptx.setp.ne.u32(has_mantissa, mantissa, txl.uint32(0))
    bump = txl.local_scalar("uint32")
    txl.ptx.selp.u32(bump, txl.uint32(1), txl.uint32(0), txl.ptx.pred(has_mantissa))
    exponent_zero = txl.local_scalar("uint32")
    txl.ptx.setp.eq.u32(exponent_zero, exponent, txl.uint32(0))
    tiny = txl.local_scalar("uint32")
    txl.ptx.setp.le.u32(tiny, mantissa, txl.uint32(0x400000))
    txl.ptx.and_.pred(tiny, txl.ptx.pred(exponent_zero), txl.ptx.pred(tiny))
    txl.ptx.selp.u32(bump, txl.uint32(0), bump, txl.ptx.pred(tiny))
    result = exponent + bump
    overflow = txl.local_scalar("uint32")
    txl.ptx.setp.gt.u32(overflow, result, txl.uint32(254))
    out = txl.local_scalar("uint32")
    txl.ptx.selp.u32(out, txl.uint32(254), result, txl.ptx.pred(overflow))
    txl.ptx.selp.u32(out, txl.uint32(0), out, txl.ptx.pred(is_zero))
    return out


def inverse_scale(scale):
    # ue8m0_to_inv_scale_fast: 2^(127 - scale) built from its exponent bits, 0 for scale 0.
    is_zero = txl.local_scalar("uint32")
    txl.ptx.setp.eq.u32(is_zero, scale, txl.uint32(0))
    exponent = txl.max(txl.int32(254) - txl.cast(scale, "int32"), txl.int32(0))
    inverse = txl.reinterpret(txl.shift_left(txl.cast(exponent, "uint32"), txl.uint32(23)), ty="float32")
    out = txl.local_scalar("float32")
    txl.ptx.selp.f32(out, txl.float32(0.0), inverse, txl.ptx.pred(is_zero))
    return out


def e4m3_pair(word, inverse):
    pair = txl.local_scalar("uint16")
    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(pair, mul_f32(widen_high(word), inverse), mul_f32(widen_low(word), inverse))
    return txl.bitwise_and(txl.cast(pair, "uint32"), txl.uint32(0xFFFF))


def e4m3_x8(words, offset, inverse):
    low = txl.bitwise_or(e4m3_pair(words[offset], inverse),
                         txl.shift_left(e4m3_pair(words[offset + 1], inverse), txl.uint32(16)))
    high = txl.bitwise_or(e4m3_pair(words[offset + 2], inverse),
                          txl.shift_left(e4m3_pair(words[offset + 3], inverse), txl.uint32(16)))
    out = txl.local_scalar("uint64")
    txl.ptx.mov.b64(out, low, high)
    return out


@txl.kernel()
def mxfp8_quantize(X: txl.Tensor((ROWS, D), "bfloat16"), Q: txl.Tensor((ROWS * D + ROWS * SCALES,), "uint8")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=ROWS, block=D // ELEMENTS))
    row = txl.cta_id()
    tid = txl.thread_id()
    col = tid * ELEMENTS
    words = txl.alloc_local([8], "uint32")
    txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], X.ptr_to([row, col]))
    txl.ptx.ld.global_.v4.b32(words[4], words[5], words[6], words[7], X.ptr_to([row, col + 8]))
    amax = pair_max(abs_max(words))
    scale = txl.local_scalar("uint32", init=ue8m0_ceil(mul_f32(amax, txl.float32(1.0 / 448.0))))
    inverse = inverse_scale(scale)
    txl.ptx.st.global_.b64(Q.ptr_to([row * D + col]), e4m3_x8(words, 0, inverse))
    txl.ptx.st.global_.b64(Q.ptr_to([row * D + col + 8]), e4m3_x8(words, 4, inverse))
    with txl.if_(tid % 2 == 0), txl.then_():
        txl.ptx.st.global_.b8(Q.ptr_to([ROWS * D + row * SCALES + tid // 2]), txl.cast(scale, "uint8"))
