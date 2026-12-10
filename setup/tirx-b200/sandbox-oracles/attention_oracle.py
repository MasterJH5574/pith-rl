import numpy as np
from oracle_common import BF16, MIN_NORMAL, bf16_ulp, finite, same_bits
UNIT = 2.0 ** (-24)
WEIGHT_ROUNDING = 2.0 ** (-8)
EXP_ERROR = 2.0 ** (-11)
FACTOR = 2.0
ROW_BLOCK = 128

def gamma(n):
    return n * UNIT / (1 - n * UNIT)

def attend(q, k, v, lo, hi, scale):
    q, k, v = (np.asarray(x, dtype='float64') for x in (q, k, v))
    lo, hi = (np.asarray(lo, dtype='int64'), np.asarray(hi, dtype='int64'))
    rows, dim = q.shape
    if not ((0 <= lo) & (lo < hi) & (hi <= k.shape[0])).all():
        raise ValueError('Every query row must attend a nonempty key range')
    out = np.empty((rows, v.shape[1]), dtype='float64')
    bound = np.empty_like(out)
    gamma_d = gamma(dim)
    for start in range(0, rows, ROW_BLOCK):
        block = slice(start, min(start + ROW_BLOCK, rows))
        first, last = (int(lo[block].min()), int(hi[block].max()))
        keys = np.arange(first, last)
        allowed = (keys[None, :] >= lo[block, None]) & (keys[None, :] < hi[block, None])
        kb, vb = (k[first:last], v[first:last])
        s = q[block] @ kb.T * scale
        s = np.where(allowed, s, -np.inf)
        m = s.max(axis=1, keepdims=True)
        p = np.exp(s - m)
        total = p.sum(axis=1, keepdims=True)
        o = p @ vb / total
        magnitude = np.abs(q[block]) @ np.abs(kb).T * scale
        exponent = 2 * gamma_d * magnitude + 4 * UNIT * (np.abs(np.where(allowed, s, 0)) + np.abs(m)) + EXP_ERROR
        eta = np.where(allowed, (1 + WEIGHT_ROUNDING) * np.expm1(exponent) + WEIGHT_ROUNDING, 0.0)
        abs_v = np.abs(vb)
        count = allowed.sum(axis=1, keepdims=True)
        weighted = p * eta
        error = (weighted @ abs_v + weighted.sum(axis=1, keepdims=True) * np.abs(o) + 2 * gamma(count) * (p @ abs_v)) / total
        flushed = MIN_NORMAL * count * abs_v.max(axis=0, initial=0.0)[None, :]
        out[block] = o
        bound[block] = FACTOR * error + flushed
    return (out, bound)

def output_check(actual, expected, bound):
    actual = np.asarray(actual, dtype='float64')
    error = np.abs(actual - expected)
    allowed = 0.5 * bf16_ulp(np.abs(expected) + bound) + bound
    ok = np.isfinite(actual) & (error <= allowed)
    finite_error = np.isfinite(error).all()
    return (ok, {'max_abs_error': float(error.max()) if finite_error else None, 'max_error_to_allowed': float((error / allowed).max()) if finite_error else None, 'max_error_to_bound': float((error / np.maximum(bound, MIN_NORMAL)).max()) if finite_error else None})

def bf16_inputs(*arrays):
    return tuple((np.ascontiguousarray(np.asarray(a, dtype='float64').astype('float32').astype(BF16)) for a in arrays))

def check_inputs(inputs, names):
    arrays = [np.asarray(inputs[name], dtype='float64') for name in names]
    finite(*arrays)
    return arrays

def unchanged(before, after, names):
    return all((same_bits(after[name], before[name]) for name in names))

def prefill_reference(inputs, shape):
    S, HQ, HKV, D, W = shape
    q, k, v = check_inputs(inputs, ('Q', 'K', 'V'))
    rows = np.arange(S)
    lo, hi = (np.maximum(0, rows - W + 1), rows + 1)
    out = np.empty((S, HQ, D))
    bound = np.empty((S, HQ, D))
    for h in range(HQ):
        g = h // (HQ // HKV)
        out[:, h], bound[:, h] = attend(q[:, h], k[:, g], v[:, g], lo, hi, D ** (-0.5))
    return {'O': out, 'bound': bound}

def prefill_assess(before, after, expected):
    ok, report = output_check(after['O'], expected['O'], expected['bound'])
    inputs_unchanged = unchanged(before, after, ('Q', 'K', 'V'))
    return {'ok': bool(ok.all() and inputs_unchanged), 'failed_elements': int((~ok).sum()), 'finite_complete': bool(np.isfinite(np.asarray(after['O'], dtype='float64')).all()), 'inputs_unchanged': inputs_unchanged, **report}
