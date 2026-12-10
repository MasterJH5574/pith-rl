import numpy as np
from oracle_common import BF16, bf16_nan, bf16_ulp, finite, same_bits
G, M, N, K = (4, 4096, 2048, 2048)
BUFFERS = (('X', (M, K), 'bfloat16', 'input'), ('W', (G, N, K), 'bfloat16', 'input'), ('M_INDPTR', (G + 1,), 'int32', 'input'), ('Y', (M, N), 'bfloat16', 'output'))
FACTOR = 2
UNIT = 2.0 ** (-24)
GAMMA_K = K * UNIT / (1 - K * UNIT)

def check_indptr(indptr):
    indptr = np.asarray(indptr, dtype='int64')
    if indptr.shape != (G + 1,) or indptr[0] != 0 or indptr[-1] != M or (np.diff(indptr) < 0).any():
        raise ValueError(f'M_INDPTR must be nondecreasing from 0 to {M}')
    return indptr

def reference(inputs):
    indptr = check_indptr(inputs['M_INDPTR'])
    finite(inputs['X'], inputs['W'])
    x = np.asarray(inputs['X']).astype('float64')
    w = np.asarray(inputs['W']).astype('float64')
    out, sumabs = (np.zeros((M, N)), np.zeros((M, N)))
    for g in range(G):
        rows = slice(indptr[g], indptr[g + 1])
        out[rows] = x[rows] @ w[g].T
        sumabs[rows] = np.abs(x[rows]) @ np.abs(w[g]).T
    return {'Y': out, 'sumabs': sumabs}

def initial_outputs(inputs, expected):
    return {'Y': bf16_nan((M, N))}

def allowed_error(expected):
    bound = FACTOR * GAMMA_K * expected['sumabs']
    return 0.5 * bf16_ulp(np.abs(expected['Y']) + bound) + bound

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

def _case(x, w, sizes):
    sizes = np.asarray(sizes, dtype='int64')
    assert sizes.sum() == M and len(sizes) == G
    return {'X': np.asarray(x, dtype='float32').astype(BF16), 'W': np.asarray(w, dtype='float32').astype(BF16), 'M_INDPTR': np.concatenate([[0], np.cumsum(sizes)]).astype('int32')}

def numsim_case():
    seed = 0
    rng = np.random.default_rng(seed)
    sizes = rng.multinomial(4092, [0.4, 0.1, 0.3, 0.2]) + 1
    group_scale = np.ldexp(1.0, np.array([-3, 0, 3, -6]))[:, None, None]
    return ('random_groups', _case(rng.normal(size=(4096, 2048)), rng.normal(size=(4, 2048, 2048)) * group_scale, sizes))
