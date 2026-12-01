"""Independent CPU oracle and cases for single-token gated delta net (GDN) decode, FP32 state.

N = 32 sequences, H = 16 heads, head dimension D = 128 for q, k and v. Inputs: Q, K, V are BF16
[N, H, D]; A and B (the gate inputs a and b) are BF16 [N, H]; A_LOG and DT_BIAS are float32 [H].
The contract lets a kernel write only its last parameter, so the state and the output share one
float32 buffer S [N, H, D, ROW] with ROW = D + 4: for head (n, h), S[n, h, v, 0:D] is row v of the
state (k contiguous, FlashInfer's V-major "pretransposed" layout), S[n, h, v, D] receives the
output o[v] (it holds NaN before the kernel runs), and S[n, h, v, D+1:ROW] is padding holding
arbitrary bits (NaN and infinity included) that must be left untouched.

Per head, in float32, as FlashInfer's gated_delta_rule_decode (T = 1, use_qk_l2norm):
    q  = Q * rsqrt(sum(Q*Q) + 1e-6) / sqrt(D)      k = K * rsqrt(sum(K*K) + 1e-6)
    x  = A + DT_BIAS                                g = exp(-exp(A_LOG) * softplus(x))
    beta = sigmoid(B)
    h  = g * h                                      (h is the state, h[v, k])
    u[v] = sum_k h[v, k] k[k]
    h[v, k] += beta * (V[v] - u[v]) * k[k]
    o[v] = sum_k h[v, k] q[k]
softplus(x) = log(1 + exp(x)); a kernel may use x itself above x = 20 (FlashInfer's threshold).

The oracle is float64. Accepted: every state and output element within a forward error bound of
the float64 value, expressed in units of RELATIVE: the bound follows the magnitudes of the terms
through the update (|g h|, then |u|, |beta (V - u)|, |h'| and |o|), so a cancellation is judged
against the size of what cancelled, not its result. The decay term g h carries an extra factor
(1 + |ln g|) for the float32 rounding of the exponent, and may be flushed to zero where g is
below 2^-126; 2^-126 is added to every bound. RELATIVE = 2^-14 is at least 50 times the largest
measured error of float32 implementations against this bound (Torch float32, butterfly and
sequential reductions, every exp/log/rsqrt/reciprocal perturbed by 2^-21; rl/REGISTRY_TASKS.md);
rounding q, k, the state or the output to BF16 (2^-9) is rejected. Padding and every input are
bit-identical.
Cases contain finite inputs without subnormals; state values are finite.
"""
import numpy as np

from oracle_common import BF16, MIN_NORMAL, diagnosis, finite, same_bits, unchanged

N, H, D = 32, 16, 128
ROW = D + 4
OUT = D
EPS = 1e-6
SCALE = D ** -0.5
TASK_ID = 'gdn_decode_fp32_b200_32_16_128_v1'
ENTRY = 'gdn_decode'
BUFFERS = (('Q', (N, H, D), 'bfloat16', 'input'), ('K', (N, H, D), 'bfloat16', 'input'),
           ('V', (N, H, D), 'bfloat16', 'input'), ('A', (N, H), 'bfloat16', 'input'),
           ('B', (N, H), 'bfloat16', 'input'), ('A_LOG', (H,), 'float32', 'input'),
           ('DT_BIAS', (H,), 'float32', 'input'), ('S', (N, H, D, ROW), 'float32', 'inout'))
INPUTS = tuple(name for name, *_ in BUFFERS[:-1])
SHAPE = {'N': N, 'H': H, 'D': D, 'row_stride': ROW, 'output_column': OUT, 'eps': EPS, 'scale': SCALE}
RELATIVE = 2.0**-14
TOLERANCE = ('state and output abs error <= 2^-14 x the forward error bound of the update (term '
             'magnitudes; decay term x (1 + |ln g|), flushable below 2^-126) + 2^-126 against float64; '
             'padding and inputs bit-identical')


def _softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _terms(inputs):
    """float64 normalized q, k, the gates and the inputs, checked finite."""
    s = np.asarray(inputs['S'])[..., :D].astype('float64')
    q, k, v, a, b = (np.asarray(inputs[n], dtype='float64') for n in ('Q', 'K', 'V', 'A', 'B'))
    a_log, dt_bias = (np.asarray(inputs[n], dtype='float64') for n in ('A_LOG', 'DT_BIAS'))
    finite(q, k, v, a, b, a_log, dt_bias, s)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + EPS) * SCALE
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + EPS)
    exponent = -np.exp(a_log) * _softplus(a + dt_bias)  # [N, H]
    beta = 1.0 / (1.0 + np.exp(-b))
    return s, q, k, v, exponent, beta


def reference(inputs):
    """float64 new state and output, and their error bounds in units of RELATIVE (plus the
    absolute part that does not scale with it)."""
    s, q, k, v, exponent, beta = _terms(inputs)
    g = np.exp(exponent)[..., None, None]
    decayed = g * s
    u = np.einsum('nhvk,nhk->nhv', decayed, k)
    delta = beta[..., None] * (v - u)
    state = decayed + delta[..., None] * k[..., None, :]
    output = np.einsum('nhvk,nhk->nhv', state, q)
    # Forward error bound. Magnitudes: M_g = |g h|, M_u = sum |g h| |k|, M_d = beta (|v| + M_u),
    # M_h = M_g + |k| M_d. Errors in units of RELATIVE: the decay term w = 1 + |ln g|, then one
    # unit per operation level: E_u = (w + 1) M_u, E_d = beta E_u + M_d, E_h = w M_g + |k| E_d + M_h.
    w = (1.0 + np.abs(exponent))[..., None, None]
    magnitude_g = np.abs(decayed)
    abs_k = np.abs(k)[..., None, :]
    magnitude_u = np.einsum('nhvk,nhk->nhv', magnitude_g, np.abs(k))
    magnitude_d = beta[..., None] * (np.abs(v) + magnitude_u)
    error_d = beta[..., None] * (w[..., 0] + 1.0) * magnitude_u + magnitude_d
    magnitude_h = magnitude_g + abs_k * magnitude_d[..., None]
    error_h = w * magnitude_g + abs_k * error_d[..., None] + magnitude_h
    error_o = np.einsum('nhvk,nhk->nhv', error_h + magnitude_h, np.abs(q))
    # A decay factor below the float32 normal range may be flushed to zero (ex2.approx.ftz).
    flushable = (g < MIN_NORMAL) * magnitude_g
    flushed_o = np.einsum('nhvk,nhk->nhv', flushable, np.abs(q))
    return {'state': state, 'output': output, 'state_bound': error_h, 'output_bound': error_o,
            'state_flush': flushable, 'output_flush': flushed_o}


def initial_outputs(inputs, expected):
    return {}


def _bf16(values):
    return np.ascontiguousarray(np.asarray(values, dtype='float32').astype(BF16))


def _state(rng, values, scale):
    """S with `values * scale` in the state columns, NaN in the output column and random padding
    bits (with NaN and infinity patterns)."""
    s = rng.integers(0, 2**32, size=(N, H, D, ROW), dtype='uint32').view('float32')
    s[..., :D] = np.asarray(values, dtype='float64') * scale
    s[..., OUT] = np.nan
    s[..., OUT + 1] = np.inf
    s[..., OUT + 2] = np.nan
    return s


def _case(rng, *, q=None, k=None, v=None, a=None, b=None, a_log=None, dt_bias=None, state=None,
          state_scale=0.5):
    """A case with realistic defaults: A = -exp(A_LOG) in [-16, -1], dt in [1e-3, 0.1]."""
    normal = lambda *shape: rng.normal(size=shape)
    if dt_bias is None:
        dt = np.exp(rng.uniform(np.log(1e-3), np.log(0.1), size=H))
        dt_bias = dt + np.log(-np.expm1(-dt))  # inverse softplus
    return {'Q': _bf16(normal(N, H, D) if q is None else q),
            'K': _bf16(normal(N, H, D) if k is None else k),
            'V': _bf16(normal(N, H, D) if v is None else v),
            'A': _bf16(normal(N, H) if a is None else a),
            'B': _bf16(normal(N, H) if b is None else b),
            'A_LOG': np.asarray(rng.uniform(0.0, np.log(16.0), size=H) if a_log is None else a_log, dtype='float32'),
            'DT_BIAS': np.asarray(dt_bias, dtype='float32'),
            'S': _state(rng, normal(N, H, D, D) if state is None else state, state_scale)}


def cases(seed):
    """(name, inputs) in a fixed order; random values and padding bits come from `seed`."""
    rng = np.random.default_rng(seed)
    yield 'random', _case(rng)
    # Larger q, k, v and state: nothing may assume unit-scale data.
    yield 'random_scaled', _case(rng, q=rng.normal(size=(N, H, D)) * 8, k=rng.normal(size=(N, H, D)) * 8,
                                 v=rng.normal(size=(N, H, D)) * 8, state_scale=4.0)
    # x = A + DT_BIAS from -30 to 30 and A_LOG from -8 to 3 across the heads: g from 1 to 0,
    # softplus on both sides of its x = 20 threshold.
    x = np.ascontiguousarray(np.linspace(-30.0, 30.0, N * H).reshape(H, N).T)
    yield 'decay_extremes', _case(rng, a=x, dt_bias=np.zeros(H), a_log=np.linspace(-8.0, 3.0, H))
    # beta from 0 to 1: B = -40 keeps only the decayed state, B = 40 the full delta-rule update.
    b = np.tile(np.array([-40.0, -8.0, -2.0, 0.0, 2.0, 8.0, 40.0, 1.0]), N * H // 8).reshape(N, H)
    yield 'beta_extremes', _case(rng, b=b)
    # g = 1 and beta = 1: the update writes v exactly into the k direction (h' k = v).
    yield 'no_decay_full_write', _case(rng, a=np.full((N, H), -30.0), b=np.full((N, H), 40.0),
                                       a_log=np.full(H, -20.0))
    # Tiny q and k: sum(x*x) near the 1e-6 epsilon, which must be inside the root; some rows zero.
    q, k = rng.normal(size=(N, H, D)) * 1e-4, rng.normal(size=(N, H, D)) * 1e-4
    q[:, ::5], k[:, 1::5] = 0.0, 0.0
    yield 'small_qk', _case(rng, q=q, k=k)
    # Each head of each sequence its own q/k scale: the L2 normalization is per head and per row.
    scales = np.logspace(-3, 3, N * H).reshape(N, H, 1)
    rng_scales = rng.permutation(scales.reshape(-1)).reshape(N, H, 1)
    yield 'qk_scales', _case(rng, q=rng.normal(size=(N, H, D)) * scales, k=rng.normal(size=(N, H, D)) * rng_scales)
    # State rows of very different magnitude: v - u cancels against a large u in some rows.
    rows = np.logspace(-6, 4, D)[None, None, :, None]
    yield 'state_row_scales', _case(rng, state=rng.normal(size=(N, H, D, D)) * rows, state_scale=1.0)


def numsim_case():
    """The CPU NumSim probe: the first (realistic random) case of seed 0."""
    return next((name, inputs) for name, inputs in cases(0) if name == 'random')


def assess(before, after, expected):
    """Check the kernel's buffers `after` against `before` and reference()."""
    s = np.asarray(after['S'])
    state = s[..., :D].astype('float64')
    output = s[..., OUT].astype('float64')
    inputs_unchanged = all(same_bits(after[name], before[name]) for name in INPUTS)
    padding_unchanged = same_bits(s[..., OUT + 1:], np.asarray(before['S'])[..., OUT + 1:])
    finite_complete = bool(np.isfinite(state).all() and np.isfinite(output).all())
    state_error = np.abs(state - expected['state'])
    output_error = np.abs(output - expected['output'])
    state_allowed = RELATIVE * expected['state_bound'] + expected['state_flush'] + MIN_NORMAL
    output_allowed = RELATIVE * expected['output_bound'] + expected['output_flush'] + 2 * MIN_NORMAL
    state_ok = np.isfinite(state) & (state_error <= state_allowed)
    output_ok = np.isfinite(output) & (output_error <= output_allowed)
    ratio = lambda error, bound: (float(np.max(error / (RELATIVE * bound + MIN_NORMAL)))
                                  if np.isfinite(error).all() else None)
    report = {'ok': bool(state_ok.all() and output_ok.all() and inputs_unchanged and padding_unchanged),
            'failed_elements': int((~state_ok).sum() + (~output_ok).sum()),
            'failed_state_elements': int((~state_ok).sum()), 'failed_output_elements': int((~output_ok).sum()),
            'inputs_unchanged': inputs_unchanged, 'padding_unchanged': padding_unchanged,
            'finite_complete': finite_complete,
            'max_state_abs_error': float(np.max(state_error)) if np.isfinite(state_error).all() else None,
            'max_output_abs_error': float(np.max(output_error)) if np.isfinite(output_error).all() else None,
            'max_state_error_to_bound': ratio(state_error, expected['state_bound']),
            'max_output_error_to_bound': ratio(output_error, expected['output_bound'])}
    if not report['ok']:
        prior = np.asarray(before['S'])
        report['diagnosis'] = diagnosis(
            ('output', ('n', 'h', 'v'), output, expected['output'], output_allowed, output_ok,
             unchanged(s[..., OUT], prior[..., OUT])),
            ('state', ('n', 'h', 'v', 'k'), state, expected['state'], state_allowed, state_ok,
             unchanged(s[..., :D], prior[..., :D])),
            changed_inputs=[name for name in INPUTS if not same_bits(after[name], before[name])])
    return report


def torch_reference(Q, K, V, A, B, A_LOG, DT_BIAS, S):
    """Torch float32 update, returned as the new S (timing baseline and cross-check)."""
    import torch
    q, k, v = Q.float(), K.float(), V.float()
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + EPS) * SCALE
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + EPS)
    x = A.float() + DT_BIAS
    softplus = torch.where(x > 20.0, x, torch.log1p(torch.exp(torch.clamp(x, max=20.0))))
    g = torch.exp(-torch.exp(A_LOG) * softplus)
    beta = torch.sigmoid(B.float())
    h = S[..., :D] * g[..., None, None]
    u = (h * k[..., None, :]).sum(-1)
    h = h + (beta[..., None] * (v - u))[..., None] * k[..., None, :]
    out = S.clone()
    out[..., :D] = h
    out[..., OUT] = (h * q[..., None, :]).sum(-1)
    return {'S': out}
