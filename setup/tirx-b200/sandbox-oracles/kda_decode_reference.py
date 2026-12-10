import numpy as np
from oracle_common import BF16, MIN_NORMAL, finite, same_bits
N, H, D = (32, 16, 128)
ROW = D + 4
OUT = D
EPS = 1e-06
SCALE = D ** (-0.5)
BUFFERS = (('Q', (N, H, D), 'bfloat16', 'input'), ('K', (N, H, D), 'bfloat16', 'input'), ('V', (N, H, D), 'bfloat16', 'input'), ('A', (N, H, D), 'bfloat16', 'input'), ('B', (N, H), 'bfloat16', 'input'), ('A_LOG', (H,), 'float32', 'input'), ('DT_BIAS', (H, D), 'float32', 'input'), ('S', (N, H, D, ROW), 'float32', 'inout'))
INPUTS = tuple((name for name, *_ in BUFFERS[:-1]))
RELATIVE = 2.0 ** (-14)

def _softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))

def _terms(inputs):
    s = np.asarray(inputs['S'])[..., :D].astype('float64')
    q, k, v, a, b = (np.asarray(inputs[n], dtype='float64') for n in ('Q', 'K', 'V', 'A', 'B'))
    a_log, dt_bias = (np.asarray(inputs[n], dtype='float64') for n in ('A_LOG', 'DT_BIAS'))
    finite(q, k, v, a, b, a_log, dt_bias, s)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + EPS) * SCALE
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + EPS)
    exponent = -np.exp(a_log)[:, None] * _softplus(a + dt_bias)
    beta = 1.0 / (1.0 + np.exp(-b))
    return (s, q, k, v, exponent, beta)

def reference(inputs):
    s, q, k, v, exponent, beta = _terms(inputs)
    g = np.exp(exponent)[..., None, :]
    decayed = g * s
    u = np.einsum('nhvk,nhk->nhv', decayed, k)
    delta = beta[..., None] * (v - u)
    state = decayed + delta[..., None] * k[..., None, :]
    output = np.einsum('nhvk,nhk->nhv', state, q)
    w = (1.0 + np.abs(exponent))[..., None, :]
    magnitude_g = np.abs(decayed)
    abs_k = np.abs(k)[..., None, :]
    magnitude_u = np.einsum('nhvk,nhk->nhv', magnitude_g, np.abs(k))
    error_u = np.einsum('nhvk,nhk->nhv', (w + 1.0) * magnitude_g, np.abs(k))
    magnitude_d = beta[..., None] * (np.abs(v) + magnitude_u)
    error_d = beta[..., None] * error_u + magnitude_d
    magnitude_h = magnitude_g + abs_k * magnitude_d[..., None]
    error_h = w * magnitude_g + abs_k * error_d[..., None] + magnitude_h
    error_o = np.einsum('nhvk,nhk->nhv', error_h + magnitude_h, np.abs(q))
    flushable = (g < MIN_NORMAL) * magnitude_g
    flushed_o = np.einsum('nhvk,nhk->nhv', flushable, np.abs(q))
    return {'state': state, 'output': output, 'state_bound': error_h, 'output_bound': error_o, 'state_flush': flushable, 'output_flush': flushed_o}

def initial_outputs(inputs, expected):
    return {}

def _bf16(values):
    return np.ascontiguousarray(np.asarray(values, dtype='float32').astype(BF16))

def _state(rng, values, scale):
    s = rng.integers(0, 2 ** 32, size=(N, H, D, ROW), dtype='uint32').view('float32')
    s[..., :D] = np.asarray(values, dtype='float64') * scale
    s[..., OUT] = np.nan
    s[..., OUT + 1] = np.inf
    s[..., OUT + 2] = np.nan
    return s

def _case(rng, *, q=None, k=None, v=None, a=None, b=None, a_log=None, dt_bias=None, state=None, state_scale=0.5):
    normal = lambda *shape: rng.normal(size=shape)
    if dt_bias is None:
        dt = np.exp(rng.uniform(np.log(0.001), np.log(0.1), size=(H, D)))
        dt_bias = dt + np.log(-np.expm1(-dt))
    return {'Q': _bf16(normal(N, H, D) if q is None else q), 'K': _bf16(normal(N, H, D) if k is None else k), 'V': _bf16(normal(N, H, D) if v is None else v), 'A': _bf16(normal(N, H, D) if a is None else a), 'B': _bf16(normal(N, H) if b is None else b), 'A_LOG': np.asarray(rng.uniform(0.0, np.log(16.0), size=H) if a_log is None else a_log, dtype='float32'), 'DT_BIAS': np.ascontiguousarray(dt_bias, dtype='float32'), 'S': _state(rng, normal(N, H, D, D) if state is None else state, state_scale)}

def numsim_case():
    seed = 0
    rng = np.random.default_rng(seed)
    return ('random', _case(rng))

def assess(before, after, expected):
    s = np.asarray(after['S'])
    state = s[..., :D].astype('float64')
    output = s[..., OUT].astype('float64')
    inputs_unchanged = all((same_bits(after[name], before[name]) for name in INPUTS))
    padding_unchanged = same_bits(s[..., OUT + 1:], np.asarray(before['S'])[..., OUT + 1:])
    finite_complete = bool(np.isfinite(state).all() and np.isfinite(output).all())
    state_error = np.abs(state - expected['state'])
    output_error = np.abs(output - expected['output'])
    state_allowed = RELATIVE * expected['state_bound'] + expected['state_flush'] + MIN_NORMAL
    output_allowed = RELATIVE * expected['output_bound'] + expected['output_flush'] + 2 * MIN_NORMAL
    state_ok = np.isfinite(state) & (state_error <= state_allowed)
    output_ok = np.isfinite(output) & (output_error <= output_allowed)
    ratio = lambda error, bound: float(np.max(error / (RELATIVE * bound + MIN_NORMAL))) if np.isfinite(error).all() else None
    return {'ok': bool(state_ok.all() and output_ok.all() and inputs_unchanged and padding_unchanged), 'failed_elements': int((~state_ok).sum() + (~output_ok).sum()), 'failed_state_elements': int((~state_ok).sum()), 'failed_output_elements': int((~output_ok).sum()), 'inputs_unchanged': inputs_unchanged, 'padding_unchanged': padding_unchanged, 'finite_complete': finite_complete, 'max_state_abs_error': float(np.max(state_error)) if np.isfinite(state_error).all() else None, 'max_output_abs_error': float(np.max(output_error)) if np.isfinite(output_error).all() else None, 'max_state_error_to_bound': ratio(state_error, expected['state_bound']), 'max_output_error_to_bound': ratio(output_error, expected['output_bound'])}
