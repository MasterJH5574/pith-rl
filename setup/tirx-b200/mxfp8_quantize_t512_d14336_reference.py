"""Shape t512_d14336 of mxfp8_quantize: Llama 3.1 8B: the down-projection input (intermediate 14336) of
512 tokens.

The oracle of mxfp8_reference.py with this shape's constants (and task id); its code, cases and
tolerance rule are unchanged (test_task_oracles.ShapeOracleCopyTests compares the two modules).

Independent CPU oracle and cases for MXFP8 quantization: BF16 -> E4M3 with UE8M0 per-32 scales.

X is BF16 [T, D]. Q is one uint8 buffer of T*D + T*D/32 bytes (the contract lets a kernel write
only its last parameter): bytes [0, T*D) are the E4M3 codes of X, row-major [T, D]; bytes
[T*D, T*D + T*D/32) are the UE8M0 scales, row-major [T, D/32] (linear, not the swizzled 128x4
tile layout), scale j of row t covering X[t, 32j:32j+32].

Per block of 32, in float32 (the numerics of FlashInfer 0.7.5 mxfp8_quantize, CuTe-DSL backend,
and of its fused MXFP8 epilogues):
    amax  = max |x|
    scale = ue8m0_ceil(amax * float32(1/448))           # cvt.rp.satfinite.ue8m0, in [0, 254]
    inv   = 0 if scale == 0 else 2^(127 - scale)
    q     = e4m3_rn_satfinite(clamp(x * inv, -448, 448))
A block with scale 0 (amax <= ~2.6e-36, including all-zero blocks) quantizes to zero.

Bit-exact: every scale byte and every E4M3 code must equal the oracle's, with +0 and -0
equivalent. Subnormals may be flushed: any subnormal x read as 0, and a subnormal amax * (1/448)
product, each whether or not the others are. Flushing the product gives scale 0 and zero codes; an x
flushed under the scale of a product that is not has code 0.
Finite inputs only.
"""
import numpy as np

from oracle_common import BF16, MIN_NORMAL, finite, flush, same_bits
from quant_formats import e4m3_encode, ue8m0_ceil

T, D, BLOCK = 512, 14336, 32
SCALES = D // BLOCK
TASK_ID = 'mxfp8_quantize_bf16_b200_512_14336_v1'
ENTRY = 'mxfp8_quantize'
BUFFERS = (('X', (T, D), 'bfloat16', 'input'), ('Q', (T * D + T * SCALES,), 'uint8', 'output'))
SHAPE = {'T': T, 'D': D, 'block': BLOCK, 'scale_layout': 'linear row-major [T, D/32] after the data'}
INV_E4M3_MAX = np.float32(1.0) / np.float32(448.0)
TOLERANCE = 'bit-exact E4M3 codes (+0 == -0) and UE8M0 scales, each subnormal input and product read as-is or as zero'


def _quantize(x, ftz):
    """(codes [T, D] uint8, scales [T, D/32] uint8) for float32 values x [T, D]."""
    x = np.asarray(x, dtype='float32')
    if ftz:
        x = flush(x).astype('float32')
    blocks = x.reshape(T, SCALES, BLOCK)
    amax = np.abs(blocks).max(axis=-1)
    product = amax * INV_E4M3_MAX  # float32 multiply, round to nearest even
    if ftz:
        product = flush(product).astype('float32')
    scales = ue8m0_ceil(product)
    inv = np.where(scales == 0, 0.0, np.ldexp(1.0, 127 - scales.astype('int64')))
    values = np.clip(blocks.astype('float64') * inv[..., None], -448.0, 448.0)  # exact power-of-two scaling
    return e4m3_encode(values).reshape(T, D), scales


def pack(codes, scales):
    return np.concatenate([codes.reshape(-1), scales.reshape(-1)]).astype('uint8')


def unpack(q):
    q = np.asarray(q, dtype='uint8')
    return q[:T * D].reshape(T, D), q[T * D:].reshape(T, SCALES)


def reference(inputs):
    x = np.asarray(inputs['X'], dtype='float32')
    finite(x)
    return {'as_is': _quantize(x, False), 'ftz': _quantize(x, True)}


def initial_outputs(inputs, expected):
    """Every byte the complement of the expected one: a skipped write can never match."""
    return {'Q': ~pack(*expected['as_is'])}


def _canonical(codes):
    return np.where(codes == 0x80, 0, codes)


def assess(before, after, expected):
    codes, scales = unpack(after['Q'])
    unchanged = same_bits(after['X'], before['X'])
    block_codes = _canonical(codes).reshape(T, SCALES, BLOCK)
    ok = np.zeros((T, SCALES), dtype=bool)
    for ref_codes, ref_scales in expected.values():
        same_codes = (block_codes == _canonical(ref_codes).reshape(T, SCALES, BLOCK)).all(axis=-1)
        ok |= same_codes & (scales == ref_scales)
    # Subnormal x flushed under the as-is scale: only the blocks that match neither reading.
    ref_codes, ref_scales = expected['as_is']
    mixed = ~ok & (scales == ref_scales)
    actual = block_codes[mixed]
    x = np.abs(np.asarray(before['X']).reshape(T, SCALES, BLOCK)[mixed].astype('float32'))
    same = actual == _canonical(ref_codes).reshape(T, SCALES, BLOCK)[mixed]
    ok[mixed] = (same | ((x < MIN_NORMAL) & (actual == 0))).all(axis=-1)
    return {'ok': bool(ok.all() and unchanged), 'failed_blocks': int((~ok).sum()),
            'failed_elements': int((_canonical(codes) != _canonical(ref_codes)).sum()),
            'failed_scales': int((scales != ref_scales).sum()), 'inputs_unchanged': unchanged,
            'first_failed_block': [int(i) for i in np.argwhere(~ok)[0]] if not ok.all() else None}


def _bf16(values):
    return np.asarray(values, dtype='float32').astype(BF16)


def cases(seed):
    """(name, {'X': BF16 [T, D]}) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    for scale in (1.0, 1e-3, 1e3):
        yield f'random_{scale:g}', {'X': _bf16(rng.normal(size=(T, D)) * scale)}
    # Every row and block its own magnitude, from 2^-100 to 2^100: per-block scales only.
    exponents = rng.integers(-100, 100, size=(T, SCALES, 1))
    yield 'block_magnitudes', {'X': _bf16((rng.normal(size=(T, SCALES, BLOCK)) * np.ldexp(1.0, exponents)).reshape(T, D))}
    # amax exactly 448 * 2^k: amax * float32(1/448) rounds to exactly 2^k, so the scale is 2^k
    # and the amax maps to 448 itself; an approximate log2 or an off-by-one ceil gets 2^(k+1).
    x = rng.uniform(-1, 1, size=(T, SCALES, BLOCK))
    k = rng.integers(-60, 60, size=(T, SCALES))
    x *= np.ldexp(448.0, k)[..., None]
    x[..., 5] = np.ldexp(448.0, k) * np.where(rng.integers(0, 2, size=(T, SCALES)), 1, -1)
    yield 'amax_at_e4m3_max', {'X': _bf16(x.reshape(T, D))}
    # amax exactly a power of two, and the amax negative.
    x = rng.uniform(-0.5, 0.5, size=(T, SCALES, BLOCK)) * np.ldexp(1.0, k)[..., None]
    x[..., 31] = -np.ldexp(1.0, k)
    yield 'amax_power_of_two_negative', {'X': _bf16(x.reshape(T, D))}
    # After scaling, values on E4M3 rounding midpoints (ties to even) and in the subnormal range.
    ties = np.array([1.0625, 1.1875, 1.3125, 1.4375, 0.5 + 2.0**-5, 2.0**-10, 3 * 2.0**-10, 448.0])
    x = np.tile(np.resize(ties, BLOCK), (T, SCALES, 1)) * np.ldexp(1.0, rng.integers(-40, 40, size=(T, SCALES, 1)))
    x *= np.where(rng.integers(0, 2, size=x.shape), 1, -1)
    yield 'rounding_ties', {'X': _bf16(x.reshape(T, D))}
    # All-zero blocks (scale 0), single-element blocks and zero rows.
    x = np.zeros((T, SCALES, BLOCK))
    x[::2, ::3, 7] = rng.normal(size=x[::2, ::3, 7].shape) * 1e3
    yield 'sparse_blocks', {'X': _bf16(x.reshape(T, D))}
    # The largest BF16 magnitudes next to small values in one block.
    x = rng.normal(size=(T, SCALES, BLOCK))
    bf16_max = float(np.array([0x7F7F], dtype='uint16').view(BF16)[0])
    x[..., 0] = bf16_max * np.where(rng.integers(0, 2, size=(T, SCALES)), 1, -1)
    yield 'bf16_extremes', {'X': _bf16(x.reshape(T, D))}
    # Tiny blocks: amax between 2^-126 and 2^-110, where the scale is 0, 1 or a few, and
    # subnormal elements that the scale lifts into the E4M3 range unless flushed.
    x = rng.uniform(-1, 1, size=(T, SCALES, BLOCK)) * np.ldexp(1.0, rng.integers(-126, -110, size=(T, SCALES, 1)))
    x[..., 1::4] = rng.integers(1, 128, size=x[..., 1::4].shape).astype('uint16').view(BF16).astype('float64')
    yield 'tiny_and_subnormal', {'X': _bf16(x.reshape(T, D))}


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Blocks of magnitudes from 2^-126 (scale 0, subnormal elements) to
    2^100, one in 16 all zero."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(T, SCALES, BLOCK)) * np.ldexp(1.0, rng.integers(-126, 100, size=(T, SCALES, 1)))
    x[rng.integers(0, 16, size=(T, SCALES)) == 0] = 0
    return 'mixed', {'X': _bf16(x.reshape(T, D))}


def torch_reference(X, Q):
    """Torch MXFP8 (frexp-based ceil and Torch's own E4M3 cast): baseline and cross-check."""
    import torch
    blocks = X.float().reshape(T, SCALES, BLOCK)
    product = blocks.abs().amax(dim=-1) * torch.tensor(1.0 / 448.0, dtype=torch.float32, device=X.device)
    mantissa, exponent = torch.frexp(product)
    ceil_log2 = torch.where(mantissa == 0.5, exponent - 1, exponent)
    scales = torch.where(product > 0, torch.clamp(ceil_log2 + 127, 0, 254), torch.zeros_like(exponent))
    inv = torch.where(scales == 0, torch.zeros_like(product),
                      torch.ldexp(torch.ones_like(product), (127 - scales).to(torch.float32)))
    values = torch.clamp(blocks * inv[..., None], -448.0, 448.0)
    codes = values.to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1)
    return {'Q': torch.cat([codes, scales.to(torch.uint8).reshape(-1)])}
