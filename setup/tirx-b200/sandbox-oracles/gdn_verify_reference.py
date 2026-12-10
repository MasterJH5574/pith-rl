import numpy as np
from oracle_common import BF16, MIN_NORMAL, finite, same_bits
N, T, H, D = (16, 4, 16, 128)
ROW = D + 4
OUT = D
EPS = 1e-06
SCALE = D ** (-0.5)
BUFFERS = (('Q', (N, T, H, D), 'bfloat16', 'input'), ('K', (N, T, H, D), 'bfloat16', 'input'), ('V', (N, T, H, D), 'bfloat16', 'input'), ('A', (N, T, H), 'bfloat16', 'input'), ('B', (N, T, H), 'bfloat16', 'input'), ('A_LOG', (H,), 'float32', 'input'), ('DT_BIAS', (H,), 'float32', 'input'), ('S0', (N, H, D, D), 'float32', 'input'), ('S', (N, T, H, D, ROW), 'float32', 'inout'))
INPUTS = tuple((name for name, *_ in BUFFERS[:-1]))
RELATIVE = 2.0 ** (-14)

def _softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))

def _terms(inputs):
    s = np.asarray(inputs['S0'], dtype='float64')
    q, k, v, a, b = (np.asarray(inputs[n], dtype='float64') for n in ('Q', 'K', 'V', 'A', 'B'))
    a_log, dt_bias = (np.asarray(inputs[n], dtype='float64') for n in ('A_LOG', 'DT_BIAS'))
    finite(q, k, v, a, b, a_log, dt_bias, s)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + EPS) * SCALE
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + EPS)
    exponent = -np.exp(a_log) * _softplus(a + dt_bias)
    beta = 1.0 / (1.0 + np.exp(-b))
    head_major = lambda x: np.ascontiguousarray(np.moveaxis(x, 1, 2))
    return (s, head_major(q), head_major(k), head_major(v), head_major(exponent), head_major(beta))

def reference(inputs):
    s, q, k, v, exponent, beta = _terms(inputs)
    shape = (N, T, H, D)
    state, state_bound, state_flush = (np.empty(shape + (D,), dtype=d) for d in ('float64', 'float32', 'float32'))
    output, output_bound, output_flush = (np.empty(shape, dtype=d) for d in ('float64', 'float32', 'float32'))
    h = s
    magnitude = np.abs(s).astype('float32')
    error = np.zeros_like(magnitude)
    flush = np.zeros_like(magnitude)
    for t in range(T):
        qt, kt, vt, bt = (q[:, :, t], k[:, :, t], v[:, :, t], beta[:, :, t])
        g = np.exp(exponent[:, :, t])[..., None, None]
        decayed = g * h
        u = np.einsum('nhvk,nhk->nhv', decayed, kt)
        delta = bt[..., None] * (vt - u)
        h = decayed + delta[..., None] * kt[..., None, :]
        state[:, t] = h
        output[:, t] = np.einsum('nhvk,nhk->nhv', h, qt)
        g32 = g.astype('float32')
        w = (1.0 + np.abs(exponent[:, :, t])).astype('float32')[..., None, None]
        abs_k = np.abs(kt).astype('float32')
        abs_q = np.abs(qt).astype('float32')
        b32 = bt.astype('float32')[..., None]
        magnitude_g = g32 * magnitude
        error_g = g32 * error + w * magnitude_g
        magnitude_u = np.einsum('nhvk,nhk->nhv', magnitude_g, abs_k)
        error_u = np.einsum('nhvk,nhk->nhv', error_g, abs_k) + magnitude_u
        magnitude_d = b32 * (np.abs(vt).astype('float32') + magnitude_u)
        error_d = b32 * error_u + magnitude_d
        magnitude = magnitude_g + abs_k[..., None, :] * magnitude_d[..., None]
        error = error_g + abs_k[..., None, :] * error_d[..., None] + magnitude
        flush_g = g32 * flush + (g < MIN_NORMAL).astype('float32') * magnitude_g
        flush_d = b32 * np.einsum('nhvk,nhk->nhv', flush_g, abs_k)
        flush = flush_g + abs_k[..., None, :] * flush_d[..., None]
        state_bound[:, t], state_flush[:, t] = (error, flush)
        output_bound[:, t] = np.einsum('nhvk,nhk->nhv', error + magnitude, abs_q)
        output_flush[:, t] = np.einsum('nhvk,nhk->nhv', flush, abs_q)
    return {'state': state, 'output': output, 'state_bound': state_bound, 'output_bound': output_bound, 'state_flush': state_flush, 'output_flush': output_flush}

def initial_outputs(inputs, expected):
    return {}

def _bf16(values):
    return np.ascontiguousarray(np.asarray(values, dtype='float32').astype(BF16))

def _outputs(rng):
    s = rng.integers(0, 2 ** 32, size=(N, T, H, D, ROW), dtype='uint32').view('float32')
    s[..., :OUT + 1] = np.nan
    s[..., OUT + 1] = np.inf
    s[..., OUT + 2] = np.nan
    return s

def _case(rng, *, q=None, k=None, v=None, a=None, b=None, a_log=None, dt_bias=None, state=None, state_scale=0.5):
    normal = lambda *shape: rng.normal(size=shape)
    if dt_bias is None:
        dt = np.exp(rng.uniform(np.log(0.001), np.log(0.1), size=H))
        dt_bias = dt + np.log(-np.expm1(-dt))
    return {'Q': _bf16(normal(N, T, H, D) if q is None else q), 'K': _bf16(normal(N, T, H, D) if k is None else k), 'V': _bf16(normal(N, T, H, D) if v is None else v), 'A': _bf16(normal(N, T, H) if a is None else a), 'B': _bf16(normal(N, T, H) if b is None else b), 'A_LOG': np.asarray(rng.uniform(0.0, np.log(16.0), size=H) if a_log is None else a_log, dtype='float32'), 'DT_BIAS': np.asarray(dt_bias, dtype='float32'), 'S0': np.ascontiguousarray(np.asarray(normal(N, H, D, D) if state is None else state, dtype='float64') * state_scale, dtype='float32'), 'S': _outputs(rng)}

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
    ratio = lambda error, allowed: float(np.max(error / allowed)) if np.isfinite(error).all() else None
    failed_tokens = [int((~state_ok[:, t]).sum() + (~output_ok[:, t]).sum()) for t in range(T)]
    return {'ok': bool(state_ok.all() and output_ok.all() and inputs_unchanged and padding_unchanged), 'failed_elements': int((~state_ok).sum() + (~output_ok).sum()), 'failed_state_elements': int((~state_ok).sum()), 'failed_output_elements': int((~output_ok).sum()), 'failed_elements_per_token': failed_tokens, 'inputs_unchanged': inputs_unchanged, 'padding_unchanged': padding_unchanged, 'finite_complete': finite_complete, 'max_state_abs_error': float(np.max(state_error)) if np.isfinite(state_error).all() else None, 'max_output_abs_error': float(np.max(output_error)) if np.isfinite(output_error).all() else None, 'max_state_error_to_bound': ratio(state_error, state_allowed), 'max_output_error_to_bound': ratio(output_error, output_allowed)}
