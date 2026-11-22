"""Helpers shared by the registry task oracles (CPU numpy only).

Input policy for every registry task oracle:
- Correctness cases contain finite values only. NaN and infinity are outside the task contract:
  the oracles raise on them instead of defining a result.
- Subnormal inputs may be read as their value or flushed to zero (an FTZ kernel); an output is
  accepted if it is correct under either reading.
"""
import ml_dtypes
import numpy as np

BF16 = ml_dtypes.bfloat16
# The smallest normal float32 (and bfloat16) magnitude.
MIN_NORMAL = 2.0**-126


def finite(*arrays):
    for array in arrays:
        if not np.isfinite(np.asarray(array, dtype='float64')).all():
            raise ValueError('Non-finite inputs are outside the task contract')


def flush(array):
    """float64 copy with subnormal float32/bfloat16 magnitudes replaced by zero."""
    array = np.asarray(array, dtype='float64')
    return np.where(np.abs(array) < MIN_NORMAL, 0.0, array)


def to_bf16(values):
    """Round to float32, then to bfloat16 (nearest-even each time): what a kernel that computes in
    float32 and casts stores."""
    return np.asarray(values, dtype='float64').astype('float32').astype(BF16)


def bf16_ulp(values):
    """The bfloat16 spacing at each magnitude: 2^(floor(log2|v|) - 7), at least 2^-133."""
    magnitude = np.maximum(np.abs(np.asarray(values, dtype='float64')), MIN_NORMAL)
    _, exponent = np.frexp(magnitude)
    return np.ldexp(1.0, exponent - 1 - 7)


def bf16_rne(values):
    """Round float64 values to bfloat16 once, nearest-even (no intermediate float32 rounding)."""
    values = np.asarray(values, dtype='float64')
    step = bf16_ulp(values)
    return (np.rint(values / step) * step).astype(BF16)


def same_bits(a, b):
    """Bitwise equality of two arrays of the same dtype (NaN payloads included)."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(
        a.view(np.uint8), b.view(np.uint8))


def bf16_nan(shape):
    """A bfloat16 output prefill that no correct finite result can leave in place."""
    return np.full(shape, np.nan, dtype=BF16)
