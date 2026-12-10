import numpy as np
from oracle_common import BF16, MIN_NORMAL, bf16_ulp, finite, same_bits
NS, H, D = (3, 16, 128)
LENGTHS = (1000, 2048, 1048)
TT = sum(LENGTHS)
CU = (0, 1000, 3048, 4096)
OUTPUT_BYTES = TT * H * D * 2
OUT_BYTES = OUTPUT_BYTES + NS * H * D * D * 4
EPS = 1e-06
SCALE = D ** (-0.5)
CHUNK = 16
BUFFERS = (('Q', (TT, H, D), 'bfloat16', 'input'), ('K', (TT, H, D), 'bfloat16', 'input'), ('V', (TT, H, D), 'bfloat16', 'input'), ('A', (TT, H, D), 'bfloat16', 'input'), ('B', (TT, H), 'bfloat16', 'input'), ('A_LOG', (H,), 'float32', 'input'), ('DT_BIAS', (H, D), 'float32', 'input'), ('CU_SEQLENS', (NS + 1,), 'int32', 'input'), ('S0', (NS, H, D, D), 'float32', 'input'), ('OUT', (OUT_BYTES,), 'uint8', 'output'))
INPUTS = tuple((name for name, *_ in BUFFERS[:-1]))
RELATIVE = 2.0 ** (-8)

def _softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))

def _terms(inputs):
    cu = np.asarray(inputs['CU_SEQLENS'])
    if cu.dtype != np.int32 or tuple((int(c) for c in cu)) != CU:
        raise ValueError(f'CU_SEQLENS must be {list(CU)}')
    q, k, v, a, b = (np.asarray(inputs[n], dtype='float64') for n in ('Q', 'K', 'V', 'A', 'B'))
    a_log, dt_bias = (np.asarray(inputs[n], dtype='float64') for n in ('A_LOG', 'DT_BIAS'))
    s0 = np.asarray(inputs['S0'], dtype='float64')
    finite(q, k, v, a, b, a_log, dt_bias, s0)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + EPS) * SCALE
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + EPS)
    log_g = -np.exp(a_log)[:, None] * _softplus(a + dt_bias)
    beta = 1.0 / (1.0 + np.exp(-b))
    return (q, k, v, log_g, beta, s0)

def _chunk(state, q, k, v, log_g, beta):
    c = q.shape[0]
    qh, kh, vh = (np.moveaxis(x, 0, 1) for x in (q, k, v))
    gamma = np.cumsum(np.moveaxis(log_g, 0, 1), axis=1)
    lower = np.tril(np.ones((c, c), dtype=bool))
    diff = gamma[:, :, None, :] - gamma[:, None, :, :]
    decay = np.where(lower[None, :, :, None], np.exp(np.minimum(diff, 0.0)), 0.0)
    strict = lower & ~np.eye(c, dtype=bool)
    bt = beta.T[:, :, None]
    kk = np.einsum('hik,hijk,hjk->hij', kh, decay, kh)
    system = np.eye(c) + np.where(strict, bt * kk, 0.0)
    rhs = np.concatenate([bt * np.exp(gamma) * kh, bt * vh], axis=2)
    solved = np.linalg.solve(system, rhs)
    w, u = (solved[..., :D], solved[..., D:])
    s_kv = np.swapaxes(state, 1, 2)
    v_new = u - w @ s_kv
    qk = np.einsum('hik,hijk,hjk->hij', qh, decay, kh)
    out = np.exp(gamma) * qh @ s_kv + qk @ v_new
    tail = np.exp(gamma[:, -1:, :] - gamma) * kh
    s_kv = np.exp(gamma[:, -1, :])[:, :, None] * s_kv + np.swapaxes(tail, 1, 2) @ v_new
    return (np.moveaxis(out, 0, 1), np.swapaxes(s_kv, 1, 2))

def _chunk_bounds(state, error, k, v, log_g, beta, q):
    norm_k = np.sqrt(np.sum(k * k, axis=-1))
    norm_q = np.sqrt(np.sum(q * q, axis=-1))
    g = np.exp(np.max(log_g, axis=-1))
    bk2 = beta * norm_k ** 2
    rho = np.maximum(1.0, np.abs(1.0 - bk2))
    n = np.sqrt(np.sum(state * state, axis=-1))
    out = np.empty(v.shape)
    for t in range(v.shape[0]):
        write = (beta[t] * norm_k[t])[:, None] * np.abs(v[t])
        decayed = g[t][:, None] * n
        local = decayed * (1.0 + bk2[t])[:, None] + write
        n = rho[t][:, None] * decayed + write
        error = np.sqrt(((g[t] * rho[t])[:, None] * error) ** 2 + local ** 2)
        out[t] = norm_q[t][:, None] * (error + n)
    return (out, error)

def reference(inputs):
    q, k, v, log_g, beta, s0 = _terms(inputs)
    output = np.empty((TT, H, D))
    output_bound = np.empty((TT, H, D))
    state = np.empty((NS, H, D, D))
    state_bound = np.empty((NS, H, D, 1))
    for n in range(NS):
        h = s0[n]
        error = np.zeros((H, D))
        for start in range(CU[n], CU[n + 1], CHUNK):
            sl = slice(start, min(start + CHUNK, CU[n + 1]))
            output_bound[sl], error = _chunk_bounds(h, error, k[sl], v[sl], log_g[sl], beta[sl], q[sl])
            output[sl], h = _chunk(h, q[sl], k[sl], v[sl], log_g[sl], beta[sl])
        state[n] = h
        state_bound[n] = error[..., None]
    return {'output': output, 'state': state, 'output_bound': output_bound, 'state_bound': state_bound}

def initial_outputs(inputs, expected):
    return {'OUT': join(np.full((TT, H, D), np.nan, dtype=BF16), np.full((NS, H, D, D), np.nan, dtype='float32'))}

def join(output, state):
    return np.concatenate([np.ascontiguousarray(output, dtype=BF16).reshape(-1).view(np.uint8), np.ascontiguousarray(state, dtype='float32').reshape(-1).view(np.uint8)])

def split(out):
    out = np.ascontiguousarray(out)
    return (out[:OUTPUT_BYTES].view(BF16).reshape(TT, H, D), out[OUTPUT_BYTES:].view('float32').reshape(NS, H, D, D))

def _bf16(values):
    return np.ascontiguousarray(np.asarray(values, dtype='float32').astype(BF16))

def _case(rng, *, q=None, k=None, v=None, a=None, b=None, a_log=None, dt_bias=None, state=None):
    normal = lambda scale, *shape: rng.normal(size=shape) * scale
    if dt_bias is None:
        dt = np.exp(rng.uniform(np.log(0.001), np.log(0.1), size=(H, D)))
        dt_bias = dt + np.log(-np.expm1(-dt))
    return {'Q': _bf16(normal(1.0, TT, H, D) if q is None else q), 'K': _bf16(normal(1.0, TT, H, D) if k is None else k), 'V': _bf16(normal(1.0, TT, H, D) if v is None else v), 'A': _bf16(normal(1.0, TT, H, D) if a is None else a), 'B': _bf16(normal(1.0, TT, H) if b is None else b), 'A_LOG': np.asarray(rng.uniform(0.0, np.log(16.0), size=H) if a_log is None else a_log, dtype='float32'), 'DT_BIAS': np.ascontiguousarray(dt_bias, dtype='float32'), 'CU_SEQLENS': np.asarray(CU, dtype='int32'), 'S0': np.ascontiguousarray(normal(0.1, NS, H, D, D) if state is None else state, dtype='float32')}

def numsim_case():
    seed = 0
    rng = np.random.default_rng(seed)
    return ('random', _case(rng))

def assess(before, after, expected):
    output, state = (x.astype('float64') for x in split(after['OUT']))
    inputs_unchanged = all((same_bits(after[name], before[name]) for name in INPUTS))
    finite_complete = bool(np.isfinite(output).all() and np.isfinite(state).all())
    output_error = np.abs(output - expected['output'])
    state_error = np.abs(state - expected['state'])
    output_allowed = RELATIVE * expected['output_bound'] + 0.5 * bf16_ulp(expected['output']) + MIN_NORMAL
    state_allowed = RELATIVE * expected['state_bound'] + MIN_NORMAL
    output_ok = np.isfinite(output) & (output_error <= output_allowed)
    state_ok = np.isfinite(state) & (state_error <= state_allowed)
    ratio = lambda error, allowed: float(np.max(error / allowed)) if np.isfinite(error).all() else None
    per_sequence = [int((~output_ok[CU[n]:CU[n + 1]]).sum() + (~state_ok[n]).sum()) for n in range(NS)]
    return {'ok': bool(output_ok.all() and state_ok.all() and inputs_unchanged), 'failed_elements': int((~output_ok).sum() + (~state_ok).sum()), 'failed_output_elements': int((~output_ok).sum()), 'failed_state_elements': int((~state_ok).sum()), 'failed_elements_per_sequence': per_sequence, 'inputs_unchanged': inputs_unchanged, 'finite_complete': finite_complete, 'max_output_abs_error': float(np.max(output_error)) if np.isfinite(output_error).all() else None, 'max_state_abs_error': float(np.max(state_error)) if np.isfinite(state_error).all() else None, 'max_output_error_to_bound': ratio(output_error, output_allowed), 'max_state_error_to_bound': ratio(state_error, state_allowed)}
