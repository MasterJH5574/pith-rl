"""Operator-only reference kernel for shape t512_d14336 of nvfp4_quantize (Llama 3.1 8B: the down-
projection input (intermediate 14336) of 512 tokens); never exposed to rollout workspaces.
rl/controls/nvfp4_quantize.py with this shape's constants; its docstring follows, with its sizes.

Operator-only reference kernel for nvfp4_quantize; never exposed to rollout workspaces.

Adapted from the public FlashInfer port in tirx_kernels 0.1.3,
  tirx_kernels/ported/flashinfer/quantization/nvfp4_quantize.py (linear scale layout, bfloat16,
  sf_vec_size 16), with instruction helpers from
  tirx_kernels/ported/flashinfer/utils/fp_quant_tirx_lite.py copied in (bf16x2 abs-max tree,
  cvt_f32_to_e4m3, the E4M3 decode through cvt.rn.f16x2.e4m3x2, cvt_e2m1x8):
one 16-element block per thread (two 16-byte loads), vmax from the bf16x2 abs-max tree, an E4M3
block scale from g * vmax / 6, codes cvt.rn.satfinite.e2m1x2 of x scaled by g / S (the even
element in the low nibble), 8 packed code bytes and one scale byte per block.
Changes for the task contract (X [512,14336], G [1] -> Q [4128768] uint8, entry
nvfp4_quantize(X, G, Q)):
- codes and the linear scales share one buffer: codes at Q[t*7168 + c/2], scales at
  Q[512*7168 + t*896 + j];
- the task's numerics use IEEE division: vmax / 6 and g / S are div.rn.f32 instead of the
  source's rcp.approx products (the oracle's exact recipe; the source's approximate
  reciprocals are only accepted near rounding midpoints);
- one CTA per row with 896 threads, one block per thread, instead of the source's
  grid-stride loop; PDL is off.
"""
import tirx_kernels.tirx_lite as txl

ROWS = 512
D = 14336
SCALES = 896
DATA = 3670016
ELEMENTS = 16


def widen_low(word):
    return txl.reinterpret(txl.shift_left(txl.bitwise_and(word, txl.uint32(0xFFFF)), txl.uint32(16)), ty="float32")


def widen_high(word):
    return txl.reinterpret(txl.shift_left(txl.shift_right(word, txl.uint32(16)), txl.uint32(16)), ty="float32")


def max_bf16x2(a, b):
    out = txl.local_scalar("uint32")
    txl.ptx.max.bf16x2(out, a, b)
    return out


def abs_max(words):
    a = [txl.bitwise_and(words[i], txl.uint32(0x7FFF7FFF)) for i in range(8)]
    m = max_bf16x2(max_bf16x2(max_bf16x2(a[0], a[1]), max_bf16x2(a[2], a[3])),
                   max_bf16x2(max_bf16x2(a[4], a[5]), max_bf16x2(a[6], a[7])))
    out = txl.local_scalar("float32")
    txl.ptx.max.f32(out, widen_low(m), widen_high(m))
    return out


def e2m1_pair(word, ratio):
    lo = txl.local_scalar("float32")
    txl.ptx.mul.f32(lo, widen_low(word), ratio)
    hi = txl.local_scalar("float32")
    txl.ptx.mul.f32(hi, widen_high(word), ratio)
    out = txl.local_scalar("uint8")
    txl.ptx.cvt.rn.satfinite.e2m1x2.f32(out, hi, lo)
    return txl.cast(out, "uint32")


def e2m1_x8(words, offset, ratio):
    # Element 2j goes to the low nibble of byte j; bytes in element order.
    return txl.bitwise_or(
        txl.bitwise_or(e2m1_pair(words[offset], ratio), txl.shift_left(e2m1_pair(words[offset + 1], ratio), txl.uint32(8))),
        txl.bitwise_or(txl.shift_left(e2m1_pair(words[offset + 2], ratio), txl.uint32(16)),
                       txl.shift_left(e2m1_pair(words[offset + 3], ratio), txl.uint32(24))))


@txl.kernel()
def nvfp4_quantize(X: txl.Tensor((ROWS, D), "bfloat16"), G: txl.Tensor((1,), "float32"),
                   Q: txl.Tensor((DATA + ROWS * SCALES,), "uint8")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=ROWS, block=SCALES))
    row = txl.cta_id()
    block = txl.thread_id()
    col = block * ELEMENTS
    g = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(g, G.ptr_to([0]))
    words = txl.alloc_local([8], "uint32")
    txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], X.ptr_to([row, col]))
    txl.ptx.ld.global_.v4.b32(words[4], words[5], words[6], words[7], X.ptr_to([row, col + 8]))
    vmax = abs_max(words)

    # sf = e4m3_rn_satfinite(g * (vmax / 6)), S = float(sf).
    sixth = txl.local_scalar("float32")
    txl.ptx.div.rn.f32(sixth, vmax, txl.float32(6.0))
    s = txl.local_scalar("float32")
    txl.ptx.mul.f32(s, g, sixth)
    sf_pair = txl.local_scalar("uint16")
    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(sf_pair, txl.float32(0.0), s)
    halves = txl.local_scalar("uint32")
    txl.ptx.cvt.rn.f16x2.e4m3x2(halves, sf_pair)
    scale = txl.local_scalar("float32", init=txl.cast(
        txl.reinterpret(txl.cast(txl.bitwise_and(halves, txl.uint32(0xFFFF)), "uint16"), ty="float16"), "float32"))

    # ratio = g / S, or 0 when S == 0 (the block quantizes to zero codes).
    quotient = txl.local_scalar("float32")
    txl.ptx.div.rn.f32(quotient, g, scale)
    is_zero = txl.local_scalar("uint32")
    txl.ptx.setp.eq.f32(is_zero, scale, txl.float32(0.0))
    ratio = txl.local_scalar("float32")
    txl.ptx.selp.f32(ratio, txl.float32(0.0), quotient, txl.ptx.pred(is_zero))

    packed = txl.local_scalar("uint64")
    txl.ptx.mov.b64(packed, e2m1_x8(words, 0, ratio), e2m1_x8(words, 4, ratio))
    txl.ptx.st.global_.b64(Q.ptr_to([row * (D // 2) + block * 8]), packed)
    txl.ptx.st.global_.b8(Q.ptr_to([DATA + row * SCALES + block]),
                          txl.cast(txl.bitwise_and(txl.cast(sf_pair, "uint32"), txl.uint32(0xFF)), "uint8"))
