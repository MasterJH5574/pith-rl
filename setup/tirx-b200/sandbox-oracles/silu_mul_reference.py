import numpy as np
from oracle_common import BF16, MIN_NORMAL, bf16_nan, bf16_ulp, finite, flush, same_bits
T, D = (768, 8192)
BUFFERS = (('X', (T, 2 * D), 'bfloat16', 'input'), ('Y', (T, D), 'bfloat16', 'output'))
ULPS = 2

def _silu_mul(x):
    a, b = (x[:, :D], x[:, D:])
    return a / (1.0 + np.exp(-a)) * b

def reference(inputs):
    x = np.asarray(inputs['X'], dtype='float64')
    finite(x)
    return {'Y': _silu_mul(x), 'Y_flushed': _silu_mul(flush(x))}

def initial_outputs(inputs, expected):
    return {'Y': bf16_nan((T, D))}

def _bf16(values):
    return np.asarray(values, dtype='float32').astype(BF16)

def numsim_case():
    gate = np.linspace(-20.0, 20.0, 6291456).reshape(768, 8192)
    up = (np.arange(6291456).reshape(768, 8192) % 37 - 18) / 4
    return ('distinct_halves', {'X': _bf16(np.concatenate([gate, up], axis=1))})

def assess(before, after, expected):
    actual = np.asarray(after['Y'], dtype='float64')
    unchanged = same_bits(after['X'], before['X'])
    errors = [np.abs(actual - expected[key]) for key in ('Y', 'Y_flushed')]
    allowed = [ULPS * bf16_ulp(expected[key]) + MIN_NORMAL for key in ('Y', 'Y_flushed')]
    valid = np.isfinite(actual) & ((errors[0] <= allowed[0]) | (errors[1] <= allowed[1]))
    delta = errors[0]
    return {'ok': bool(valid.all() and unchanged), 'failed_elements': int((~valid).sum()), 'inputs_unchanged': unchanged, 'finite_complete': bool(np.isfinite(actual).all()), 'max_abs_error': float(np.max(delta)) if np.isfinite(delta).all() else None, 'max_ulp_error': float(np.max(delta / bf16_ulp(expected['Y']))) if np.isfinite(delta).all() else None}
