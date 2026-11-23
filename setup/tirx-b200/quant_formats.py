"""Exact CPU codecs for the low-precision formats the quantization oracles use.

Every function works on finite values only and is exact: inputs are float32 (or narrower) values
held in float64, so scaling by powers of two and the rounding decisions below are computed
without error. Rounding is round-to-nearest, ties to the even code, with saturation to the
largest finite magnitude (the behaviour of PTX ``cvt.rn.satfinite``).

- E4M3 (OCP float8 e4m3fn): bias 7, 3 mantissa bits, max 448, subnormal step 2^-9; code 0x7F/0xFF
  is NaN and never produced.
- E2M1 (OCP float4): values 0, 0.5, 1, 1.5, 2, 3, 4, 6; code = sign<<3 | magnitude index.
- UE8M0: an unsigned power-of-two scale 2^(code - 127); 0xFF (NaN) is never produced.
"""
import numpy as np

E4M3_MAX = 448.0
E2M1_MAX = 6.0
E2M1_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
# Every non-negative finite E4M3 magnitude, indexed by its 7-bit code (0x00..0x7E).
E4M3_VALUES = np.array([(m / 8) * 2.0**-6 if e == 0 else (1 + m / 8) * 2.0**(e - 7)
                        for e in range(16) for m in range(8)][:127])


def _finite(x):
    x = np.asarray(x, dtype='float64')
    if not np.isfinite(x).all():
        raise ValueError('Non-finite values are outside the quantization contract')
    return x


def _rne_index(magnitude, grid):
    """Index of the nearest grid value (grid ascending, non-negative), ties to the even index;
    magnitudes above the grid saturate to its last entry."""
    magnitude = np.minimum(magnitude, grid[-1])
    upper = np.clip(np.searchsorted(grid, magnitude, side='left'), 1, len(grid) - 1)
    lower = upper - 1
    below, above = magnitude - grid[lower], grid[upper] - magnitude
    choose_upper = (above < below) | ((above == below) & (upper % 2 == 0))
    return np.where(choose_upper, upper, lower)


def e4m3_encode(x):
    """uint8 E4M3 codes of finite values: RNE, satfinite. Negative values keep the sign bit,
    including those that round to zero (-0 is 0x80)."""
    x = _finite(x)
    index = _rne_index(np.abs(x), E4M3_VALUES).astype('uint8')
    return np.where(np.signbit(x), index | np.uint8(0x80), index).astype('uint8')


def e4m3_decode(codes):
    codes = np.asarray(codes, dtype='uint8')
    if ((codes & 0x7F) == 0x7F).any():
        raise ValueError('E4M3 NaN code')
    magnitude = E4M3_VALUES[codes & 0x7F]
    return np.where(codes & 0x80, -magnitude, magnitude)


def e2m1_encode(x):
    """uint8 E2M1 codes (0..15, one per value) of finite values: RNE, satfinite; -0 is 0x8."""
    x = _finite(x)
    index = _rne_index(np.abs(x), E2M1_VALUES).astype('uint8')
    return np.where(np.signbit(x), index | np.uint8(0x8), index).astype('uint8')


def e2m1_decode(codes):
    codes = np.asarray(codes, dtype='uint8')
    if (codes > 0xF).any():
        raise ValueError('E2M1 codes are 4 bits')
    magnitude = E2M1_VALUES[codes & 0x7]
    return np.where(codes & 0x8, -magnitude, magnitude)


def pack_e2m1(codes):
    """Pack E2M1 codes along the last axis, two per byte: element 2j in the low nibble, 2j+1 in
    the high nibble (the order of PTX cvt.rn.satfinite.e2m1x2.f32 d, hi, lo with lo = 2j)."""
    codes = np.asarray(codes, dtype='uint8')
    if codes.shape[-1] % 2:
        raise ValueError('E2M1 packing needs an even element count')
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype('uint8')


def unpack_e2m1(packed):
    packed = np.asarray(packed, dtype='uint8')
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype='uint8')
    out[..., 0::2] = packed & 0xF
    out[..., 1::2] = packed >> 4
    return out


def ue8m0_ceil(value):
    """UE8M0 code of ceil_pow2(value) for float32 values, saturated to [0, 254]; 0 for value <= 0.

    Bit-for-bit the rule of cvt.rp.satfinite.ue8m0x2.f32 (and FlashInfer's float_to_ue8m0_ceil):
    the biased exponent, plus one if any mantissa bit is set, except that subnormals at or below
    2^-127 map to code 0 (2^-127).
    """
    value = np.asarray(value, dtype='float32')
    if not np.isfinite(value).all():
        raise ValueError('Non-finite values are outside the quantization contract')
    bits = value.view('uint32').astype('int64')
    exponent, mantissa = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    bump = (mantissa != 0) & ~((exponent == 0) & (mantissa <= 0x400000))
    code = np.minimum(exponent + bump, 254)
    return np.where(value <= 0, 0, code).astype('uint8')


def ue8m0_decode(codes):
    codes = np.asarray(codes, dtype='uint8')
    if (codes == 0xFF).any():
        raise ValueError('UE8M0 NaN code')
    return np.ldexp(1.0, codes.astype('int64') - 127)


def near_e2m1_tie(value, relative):
    """Whether each finite magnitude lies within `relative` of an E2M1 rounding midpoint."""
    midpoints = (E2M1_VALUES[1:] + E2M1_VALUES[:-1]) / 2
    value = np.abs(_finite(value))[..., None]
    return (np.abs(value - midpoints) <= relative * midpoints).any(axis=-1)
