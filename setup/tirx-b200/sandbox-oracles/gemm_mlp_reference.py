import numpy as np
from oracle_common import BF16, bf16_nan, bf16_ulp, finite, same_bits, to_bf16
M, N, K = (256, 8192, 4096)
BUFFERS = (('A', (M, K), 'bfloat16', 'input'), ('B', (N, K), 'bfloat16', 'input'), ('C', (M, N), 'bfloat16', 'output'))
FACTOR = 2
UNIT = 2.0 ** (-24)
GAMMA_K = K * UNIT / (1 - K * UNIT)

def _lowest_bit(x):
    f, exponent = np.frexp(np.abs(x))
    mantissa = (f * 256).astype('int64')
    low = np.log2(np.maximum(mantissa & -mantissa, 1))
    return np.where(x != 0, exponent - 8.0 + low, np.inf).min(axis=1)

def reference(inputs):
    finite(inputs['A'], inputs['B'])
    a = np.asarray(inputs['A']).astype('float64')
    b = np.asarray(inputs['B']).astype('float64')
    sumabs = np.abs(a) @ np.abs(b).T
    lowest = _lowest_bit(a)[:, None] + _lowest_bit(b)[None, :]
    with np.errstate(over='ignore', invalid='ignore'):
        exact = (sumabs == 0) | (sumabs < np.exp2(np.minimum(24 + lowest, 1000)))
    return {'C': a @ b.T, 'sumabs': sumabs, 'exact': exact}

def initial_outputs(inputs, expected):
    return {'C': bf16_nan((M, N))}

def allowed_error(expected):
    bound = FACTOR * GAMMA_K * expected['sumabs']
    return 0.5 * bf16_ulp(np.abs(expected['C']) + bound) + bound

def assess(before, after, expected):
    out = np.asarray(after['C']).astype('float64')
    ref = expected['C']
    allowed = allowed_error(expected)
    delta = np.abs(out - ref)
    ok = np.isfinite(out) & (delta <= allowed)
    exact = expected['exact']
    ok &= ~exact | (np.asarray(after['C']).view('uint16') == to_bf16(ref).view('uint16'))
    unchanged = all((same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input'))
    failed = np.argwhere(~ok)
    first = None
    if len(failed):
        i, j = failed[0]
        first = {'row': int(i), 'col': int(j), 'actual': float(out[i, j]), 'expected': float(ref[i, j]), 'allowed': float(allowed[i, j])}
    finite_delta = np.where(np.isfinite(delta), delta, np.inf)
    return {'ok': bool(ok.all() and unchanged), 'failed_elements': int((~ok).sum()), 'exact_elements': int(exact.sum()), 'inputs_unchanged': unchanged, 'finite_complete': bool(np.isfinite(out).all()), 'max_abs_error': float(np.max(finite_delta)), 'max_error_ratio': float(np.max(finite_delta / allowed)), 'first_failure': first}

def _case(a, b):
    return {'A': np.asarray(a, dtype='float32').astype(BF16), 'B': np.asarray(b, dtype='float32').astype(BF16)}

def numsim_case():
    seed = 0
    rng = np.random.default_rng(seed)
    rng.bit_generator.state = {'bit_generator': 'PCG64', 'state': {'state': 339228099371470258803001922350432695350, 'inc': 87136372517582989555478159403783844777}, 'has_uint32': 0, 'uinteger': 0}
    i = 1
    scale = 1.0
    return ('random_1', _case(rng.normal(size=(256, 4096)) * scale, rng.normal(size=(8192, 4096)) * scale))
