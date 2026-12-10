import ml_dtypes
import numpy as np
BF16 = ml_dtypes.bfloat16
MIN_NORMAL = 2.0 ** (-126)

def finite(*arrays):
    for array in arrays:
        if not np.isfinite(np.asarray(array, dtype='float64')).all():
            raise ValueError('Non-finite inputs are outside the task contract')

def flush(array):
    array = np.asarray(array, dtype='float64')
    return np.where(np.abs(array) < MIN_NORMAL, 0.0, array)

def to_bf16(values):
    return np.asarray(values, dtype='float64').astype('float32').astype(BF16)

def bf16_ulp(values):
    magnitude = np.maximum(np.abs(np.asarray(values, dtype='float64')), MIN_NORMAL)
    _, exponent = np.frexp(magnitude)
    return np.ldexp(1.0, exponent - 1 - 7)

def bf16_rne(values):
    values = np.asarray(values, dtype='float64')
    step = bf16_ulp(values)
    return (np.rint(values / step) * step).astype(BF16)

def same_bits(a, b):
    a, b = (np.ascontiguousarray(a), np.ascontiguousarray(b))
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8))

def bf16_nan(shape):
    return np.full(shape, np.nan, dtype=BF16)
