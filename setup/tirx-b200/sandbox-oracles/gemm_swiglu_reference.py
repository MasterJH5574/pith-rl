import numpy as np
from oracle_common import BF16, bf16_nan, bf16_ulp, finite, same_bits
M, N, K = (4096, 1024, 2048)
BUFFERS = (('X', (M, K), 'bfloat16', 'input'), ('W', (2 * N, K), 'bfloat16', 'input'), ('Y', (M, N), 'bfloat16', 'output'))
FACTOR = 2
UNIT = 2.0 ** (-24)
GAMMA_K = K * UNIT / (1 - K * UNIT)
SILU_SLOPE = 1.1
EPILOGUE = 2.0 ** (-20)

def silu(g):
    g = np.asarray(g, dtype='float64')
    e = np.exp(-np.abs(g))
    return np.where(g >= 0, g / (1 + e), g * e / (1 + e))

def reference(inputs):
    finite(inputs['X'], inputs['W'])
    x = np.asarray(inputs['X']).astype('float64')
    w = np.asarray(inputs['W']).astype('float64')
    gu = x @ w.T
    sumabs = np.abs(x) @ np.abs(w).T
    g, u = (gu[:, :N], gu[:, N:])
    eg, eu = (FACTOR * GAMMA_K * sumabs[:, :N], FACTOR * GAMMA_K * sumabs[:, N:])
    s = silu(g)
    y = s * u
    extra = SILU_SLOPE * eg * (np.abs(u) + eu) + (np.abs(s) + SILU_SLOPE * eg) * eu + EPILOGUE * (1 + np.abs(g)) * np.abs(y) + 2.0 ** (-126) * (1 + np.abs(g * u))
    return {'Y': y, 'extra': extra}

def initial_outputs(inputs, expected):
    return {'Y': bf16_nan((M, N))}

def allowed_error(expected):
    return 0.5 * bf16_ulp(np.abs(expected['Y']) + expected['extra']) + expected['extra']

def assess(before, after, expected):
    out = np.asarray(after['Y']).astype('float64')
    ref = expected['Y']
    allowed = allowed_error(expected)
    delta = np.abs(out - ref)
    ok = np.isfinite(out) & (delta <= allowed)
    unchanged = all((same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input'))
    failed = np.argwhere(~ok)
    first = None
    if len(failed):
        i, j = failed[0]
        first = {'row': int(i), 'col': int(j), 'actual': float(out[i, j]), 'expected': float(ref[i, j]), 'allowed': float(allowed[i, j])}
    finite_delta = np.where(np.isfinite(delta), delta, np.inf)
    return {'ok': bool(ok.all() and unchanged), 'failed_elements': int((~ok).sum()), 'inputs_unchanged': unchanged, 'finite_complete': bool(np.isfinite(out).all()), 'max_abs_error': float(np.max(finite_delta)), 'max_error_ratio': float(np.max(finite_delta / allowed)), 'first_failure': first}

def _case(x, w):
    return {'X': np.asarray(x, dtype='float32').astype(BF16), 'W': np.asarray(w, dtype='float32').astype(BF16)}

def numsim_case():
    seed = 0
    rng = np.random.default_rng(seed)
    i = 0
    scale = 0.08838834764831845
    return ('random_0', _case(rng.normal(size=(4096, 2048)) * 0.5, rng.normal(size=(2048, 2048)) * scale))
