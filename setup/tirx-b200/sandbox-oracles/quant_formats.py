import numpy as np
E4M3_MAX = 448.0
E2M1_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E4M3_VALUES = np.array([m / 8 * 2.0 ** (-6) if e == 0 else (1 + m / 8) * 2.0 ** (e - 7) for e in range(16) for m in range(8)][:127])

def _finite(x):
    x = np.asarray(x, dtype='float64')
    if not np.isfinite(x).all():
        raise ValueError('Non-finite values are outside the quantization contract')
    return x

def _rne_index(magnitude, grid):
    magnitude = np.minimum(magnitude, grid[-1])
    upper = np.clip(np.searchsorted(grid, magnitude, side='left'), 1, len(grid) - 1)
    lower = upper - 1
    below, above = (magnitude - grid[lower], grid[upper] - magnitude)
    choose_upper = (above < below) | (above == below) & (upper % 2 == 0)
    return np.where(choose_upper, upper, lower)

def e4m3_encode(x):
    x = _finite(x)
    index = _rne_index(np.abs(x), E4M3_VALUES).astype('uint8')
    return np.where(np.signbit(x), index | np.uint8(128), index).astype('uint8')

def e4m3_decode(codes):
    codes = np.asarray(codes, dtype='uint8')
    if (codes & 127 == 127).any():
        raise ValueError('E4M3 NaN code')
    magnitude = E4M3_VALUES[codes & 127]
    return np.where(codes & 128, -magnitude, magnitude)

def e2m1_encode(x):
    x = _finite(x)
    index = _rne_index(np.abs(x), E2M1_VALUES).astype('uint8')
    return np.where(np.signbit(x), index | np.uint8(8), index).astype('uint8')

def e2m1_decode(codes):
    codes = np.asarray(codes, dtype='uint8')
    if (codes > 15).any():
        raise ValueError('E2M1 codes are 4 bits')
    magnitude = E2M1_VALUES[codes & 7]
    return np.where(codes & 8, -magnitude, magnitude)

def pack_e2m1(codes):
    codes = np.asarray(codes, dtype='uint8')
    if codes.shape[-1] % 2:
        raise ValueError('E2M1 packing needs an even element count')
    return (codes[..., 0::2] | codes[..., 1::2] << 4).astype('uint8')

def unpack_e2m1(packed):
    packed = np.asarray(packed, dtype='uint8')
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype='uint8')
    out[..., 0::2] = packed & 15
    out[..., 1::2] = packed >> 4
    return out

def ue8m0_ceil(value):
    value = np.asarray(value, dtype='float32')
    if not np.isfinite(value).all():
        raise ValueError('Non-finite values are outside the quantization contract')
    bits = value.view('uint32').astype('int64')
    exponent, mantissa = (bits >> 23 & 255, bits & 8388607)
    bump = (mantissa != 0) & ~((exponent == 0) & (mantissa <= 4194304))
    code = np.minimum(exponent + bump, 254)
    return np.where(value <= 0, 0, code).astype('uint8')

def near_e2m1_tie(value, relative):
    midpoints = (E2M1_VALUES[1:] + E2M1_VALUES[:-1]) / 2
    value = np.abs(_finite(value))[..., None]
    return (np.abs(value - midpoints) <= relative * midpoints).any(axis=-1)
