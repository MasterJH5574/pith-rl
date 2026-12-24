"""Independent CPU oracle and cases for multi-token gated delta net (GDN) verify, FP32 state.

N = 16 sequences, T = 4 tokens per sequence, H = 16 heads, head dimension D = 128 for q, k and v.
Inputs: Q, K, V are BF16 [N, T, H, D]; A and B (the gate inputs a and b) are BF16 [N, T, H];
A_LOG and DT_BIAS are float32 [H]; S0 is the float32 initial state [N, H, D, D] (row v, k
contiguous: FlashInfer's V-major "pretransposed" layout), which the kernel must leave unchanged
(a verify step does not commit the state). The contract lets a kernel write only its last
parameter, so the intermediate states and the outputs share one float32 buffer S [N, T, H, D, ROW]
with ROW = D + 4: S[n, t, h, v, 0:D] receives row v of the state after token t, S[n, t, h, v, D]
receives the output o_t[v] (both hold NaN before the kernel runs), and S[n, t, h, v, D+1:ROW] is
padding holding arbitrary bits (NaN and infinity included) that must be left untouched.

Per (n, h), in float32, as FlashInfer's gated_delta_rule_mtp (use_qk_l2norm, intermediate states
cached, state update disabled), starting from h = S0[n, h] and for t = 0 .. T-1 in order:
    q  = Q[n,t,h] * rsqrt(sum(Q*Q) + 1e-6) / sqrt(D)      k = K[n,t,h] * rsqrt(sum(K*K) + 1e-6)
    x  = A[n,t,h] + DT_BIAS[h]                           g = exp(-exp(A_LOG[h]) * softplus(x))
    beta = sigmoid(B[n,t,h])
    h  = g * h                                           (h[v, k])
    u[v] = sum_k h[v, k] k[k]
    h[v, k] += beta * (V[n,t,h,v] - u[v]) * k[k]
    o_t[v] = sum_k h[v, k] q[k];   S[n, t, h, :, 0:D] = h;   S[n, t, h, :, D] = o_t
softplus(x) = log(1 + exp(x)); a kernel may use x itself above x = 20 (FlashInfer's threshold).

The oracle is float64. Accepted: every state and output element within a forward error bound of
the float64 value, expressed in units of RELATIVE. The bound is gdn_decode's, carried through the
tokens: it follows the magnitudes of the terms (|g h|, |u|, |beta (V - u)|, |h'|, |o|, each built
from the previous token's magnitudes, not its values), so a cancellation is judged against the size
of what cancelled; the previous token's error bound is decayed by g and propagated through u and
the update like a term. The decay term carries the extra factor (1 + |ln g|) for the float32
rounding of the exponent. A decay factor below 2^-126 may be flushed to zero; the absolute error
that allows is carried through the later tokens separately (it does not scale with RELATIVE), and
2^-126 is added to every bound. RELATIVE = 2^-14 is at least 49 times the largest measured error of
float32 implementations against this bound (Torch float32, butterfly and sequential reductions,
every exp/log/rsqrt/reciprocal perturbed by 2^-21; rl/REGISTRY_TASKS.md); rounding q, k, the
state or the output to BF16 (2^-9) is rejected. Padding and every input are bit-identical.
Cases contain finite inputs without subnormals; state values are finite.
"""
import numpy as np

from oracle_common import BF16, MIN_NORMAL, finite, mixed_gated_delta, same_bits, token_spikes

N, T, H, D = 16, 4, 16, 128
ROW = D + 4
OUT = D
EPS = 1e-6
SCALE = D ** -0.5
TASK_ID = 'gdn_verify_fp32_b200_16_4_16_128_v2'
ENTRY = 'gdn_verify'
BUFFERS = (('Q', (N, T, H, D), 'bfloat16', 'input'), ('K', (N, T, H, D), 'bfloat16', 'input'),
           ('V', (N, T, H, D), 'bfloat16', 'input'), ('A', (N, T, H), 'bfloat16', 'input'),
           ('B', (N, T, H), 'bfloat16', 'input'), ('A_LOG', (H,), 'float32', 'input'),
           ('DT_BIAS', (H,), 'float32', 'input'), ('S0', (N, H, D, D), 'float32', 'input'),
           ('S', (N, T, H, D, ROW), 'float32', 'inout'))
INPUTS = tuple(name for name, *_ in BUFFERS[:-1])
SHAPE = {'N': N, 'T': T, 'H': H, 'D': D, 'row_stride': ROW, 'output_column': OUT, 'eps': EPS, 'scale': SCALE}
RELATIVE = 2.0**-14
TOLERANCE = ('every intermediate state and output abs error <= 2^-14 x the forward error bound of the '
             'T-token update (term magnitudes carried through the tokens; decay term x (1 + |ln g|), '
             'flushable below 2^-126) + 2^-126 against float64; padding and inputs bit-identical')


def _softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _terms(inputs):
    """float64 initial state, normalized q, k [N, H, T, D], v, the gate exponent and beta [N, H, T]."""
    s = np.asarray(inputs['S0'], dtype='float64')
    q, k, v, a, b = (np.asarray(inputs[n], dtype='float64') for n in ('Q', 'K', 'V', 'A', 'B'))
    a_log, dt_bias = (np.asarray(inputs[n], dtype='float64') for n in ('A_LOG', 'DT_BIAS'))
    finite(q, k, v, a, b, a_log, dt_bias, s)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + EPS) * SCALE
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + EPS)
    exponent = -np.exp(a_log) * _softplus(a + dt_bias)  # [N, T, H]
    beta = 1.0 / (1.0 + np.exp(-b))
    head_major = lambda x: np.ascontiguousarray(np.moveaxis(x, 1, 2))  # [N, T, H, ...] -> [N, H, T, ...]
    return s, head_major(q), head_major(k), head_major(v), head_major(exponent), head_major(beta)


def reference(inputs):
    """float64 states and outputs after each token, [N, T, H, D, D] and [N, T, H, D], and their
    error bounds in units of RELATIVE (plus the absolute flush allowance that does not scale)."""
    s, q, k, v, exponent, beta = _terms(inputs)
    shape = (N, T, H, D)
    state, state_bound, state_flush = (np.empty(shape + (D,), dtype=d) for d in ('float64', 'float32', 'float32'))
    output, output_bound, output_flush = (np.empty(shape, dtype=d) for d in ('float64', 'float32', 'float32'))
    h = s
    # Bounds are kept in float32: they need no precision, only magnitude (2^-126 is added anyway).
    magnitude = np.abs(s).astype('float32')   # M_h of the previous token (exact input: no error)
    error = np.zeros_like(magnitude)           # E_h of the previous token, units of RELATIVE
    flush = np.zeros_like(magnitude)           # F_h of the previous token, absolute
    for t in range(T):
        qt, kt, vt, bt = q[:, :, t], k[:, :, t], v[:, :, t], beta[:, :, t]
        g = np.exp(exponent[:, :, t])[..., None, None]
        # The update in float64.
        decayed = g * h
        u = np.einsum('nhvk,nhk->nhv', decayed, kt)
        delta = bt[..., None] * (vt - u)
        h = decayed + delta[..., None] * kt[..., None, :]
        state[:, t] = h
        output[:, t] = np.einsum('nhvk,nhk->nhv', h, qt)
        # Forward error bound. Magnitudes: M_g = g M_h, M_u = sum M_g |k|, M_d = beta (|v| + M_u),
        # M_h' = M_g + |k| M_d. Errors in units of RELATIVE: the decay term E_g = g E_h + w M_g with
        # w = 1 + |ln g|, then one unit per operation level: E_u = sum E_g |k| + M_u,
        # E_d = beta E_u + M_d, E_h' = E_g + |k| E_d + M_h', E_o = sum (E_h' + M_h') |q|.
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
        # A decay factor below the float32 normal range may be flushed to zero (ex2.approx.ftz):
        # the decayed term may then be missing, and that absolute error propagates like E.
        flush_g = g32 * flush + (g < MIN_NORMAL).astype('float32') * magnitude_g
        flush_d = b32 * np.einsum('nhvk,nhk->nhv', flush_g, abs_k)
        flush = flush_g + abs_k[..., None, :] * flush_d[..., None]
        state_bound[:, t], state_flush[:, t] = error, flush
        output_bound[:, t] = np.einsum('nhvk,nhk->nhv', error + magnitude, abs_q)
        output_flush[:, t] = np.einsum('nhvk,nhk->nhv', flush, abs_q)
    return {'state': state, 'output': output, 'state_bound': state_bound, 'output_bound': output_bound,
            'state_flush': state_flush, 'output_flush': output_flush}


def initial_outputs(inputs, expected):
    return {}


def _bf16(values):
    return np.ascontiguousarray(np.asarray(values, dtype='float32').astype(BF16))


def _outputs(rng):
    """S with NaN in the state and output columns and random padding bits (with NaN and infinity
    patterns)."""
    s = rng.integers(0, 2**32, size=(N, T, H, D, ROW), dtype='uint32').view('float32')
    s[..., :OUT + 1] = np.nan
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
    return {'Q': _bf16(normal(N, T, H, D) if q is None else q),
            'K': _bf16(normal(N, T, H, D) if k is None else k),
            'V': _bf16(normal(N, T, H, D) if v is None else v),
            'A': _bf16(normal(N, T, H) if a is None else a),
            'B': _bf16(normal(N, T, H) if b is None else b),
            'A_LOG': np.asarray(rng.uniform(0.0, np.log(16.0), size=H) if a_log is None else a_log, dtype='float32'),
            'DT_BIAS': np.asarray(dt_bias, dtype='float32'),
            'S0': np.ascontiguousarray(np.asarray(normal(N, H, D, D) if state is None else state, dtype='float64')
                                       * state_scale, dtype='float32'),
            'S': _outputs(rng)}


def cases(seed):
    """(name, inputs) in a fixed order; random values and padding bits come from `seed`."""
    rng = np.random.default_rng(seed)
    yield 'random', _case(rng)
    # Larger q, k, v and state: nothing may assume unit-scale data.
    yield 'random_scaled', _case(rng, q=rng.normal(size=(N, T, H, D)) * 8, k=rng.normal(size=(N, T, H, D)) * 8,
                                 v=rng.normal(size=(N, T, H, D)) * 8, state_scale=4.0)
    # x = A + DT_BIAS from -30 to 30 across sequences, tokens and heads, A_LOG from -8 to 3 across
    # the heads: g from 1 to 0 (flushed in some tokens), softplus on both sides of its threshold.
    x = np.linspace(-30.0, 30.0, N * T * H)
    x = np.ascontiguousarray(rng.permutation(x).reshape(N, T, H))
    yield 'decay_extremes', _case(rng, a=x, dt_bias=np.zeros(H), a_log=np.linspace(-8.0, 3.0, H))
    # beta from 0 to 1 and changing from token to token: B = -40 keeps only the decayed state,
    # B = 40 the full delta-rule update.
    b = np.tile(np.array([-40.0, -8.0, -2.0, 0.0, 2.0, 8.0, 40.0, 1.0, 3.0]), N * T * H // 9 + 1)[:N * T * H]
    yield 'beta_extremes', _case(rng, b=b.reshape(N, T, H))
    # g = 1 and beta = 1 with one key repeated over the tokens: each token overwrites the value
    # stored along k (h' k = v_t), so every intermediate state depends on the token before it.
    k = np.repeat(rng.normal(size=(N, 1, H, D)), T, axis=1)
    yield 'repeated_key_full_write', _case(rng, k=k, a=np.full((N, T, H), -30.0), b=np.full((N, T, H), 40.0),
                                           a_log=np.full(H, -20.0))
    # Tiny q and k: sum(x*x) near the 1e-6 epsilon, which must be inside the root; some rows zero.
    q, k = rng.normal(size=(N, T, H, D)) * 1e-4, rng.normal(size=(N, T, H, D)) * 1e-4
    q[:, :, ::5], k[:, :, 1::5] = 0.0, 0.0
    yield 'small_qk', _case(rng, q=q, k=k)
    # Each (sequence, token, head) its own q/k scale: the L2 normalization is per row.
    scales = np.logspace(-3, 3, N * T * H).reshape(N, T, H, 1)
    rng_scales = rng.permutation(scales.reshape(-1)).reshape(N, T, H, 1)
    yield 'qk_scales', _case(rng, q=rng.normal(size=(N, T, H, D)) * scales,
                             k=rng.normal(size=(N, T, H, D)) * rng_scales)
    # State rows of very different magnitude: v - u cancels against a large u in some rows.
    rows = np.logspace(-6, 4, D)[None, None, :, None]
    # The workers time the candidate on the last case, so this one (drawn here to keep the random
    # stream) is yielded last: the calibrated reference_ms were measured on it.
    state_row_scales = _case(rng, state=rng.normal(size=(N, H, D, D)) * rows, state_scale=1.0)
    # Tokens 1-3 of every sequence each carry a dominant value (one dimension, +-1024) and, in odd
    # heads, decay (A = 30): any part of them in an earlier token's state or output fails.
    v, a = rng.normal(size=(N * T, H, D)), rng.normal(size=(N * T, H))
    for t, h, c in token_spikes(range(0, N * T, T), [T] * N, H, D, offsets=(1, 2, 3), chunk=T, per_chunk=3):
        v[t, h, c] = 1024.0 * rng.choice((-1.0, 1.0))
        a[t, h] = 30.0 if h % 2 else a[t, h]
    yield 'future_token_spikes', _case(rng, v=v.reshape(N, T, H, D), a=a.reshape(N, T, H))
    yield 'state_row_scales', state_row_scales


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). The random case with rows of extreme q, k, a and b
    (oracle_common.mixed_gated_delta)."""
    return 'mixed', mixed_gated_delta(_case(np.random.default_rng(0)))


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
    ratio = lambda error, allowed: float(np.max(error / allowed)) if np.isfinite(error).all() else None
    failed_tokens = [int((~state_ok[:, t]).sum() + (~output_ok[:, t]).sum()) for t in range(T)]
    return {'ok': bool(state_ok.all() and output_ok.all() and inputs_unchanged and padding_unchanged),
            'failed_elements': int((~state_ok).sum() + (~output_ok).sum()),
            'failed_state_elements': int((~state_ok).sum()), 'failed_output_elements': int((~output_ok).sum()),
            'failed_elements_per_token': failed_tokens,
            'inputs_unchanged': inputs_unchanged, 'padding_unchanged': padding_unchanged,
            'finite_complete': finite_complete,
            'max_state_abs_error': float(np.max(state_error)) if np.isfinite(state_error).all() else None,
            'max_output_abs_error': float(np.max(output_error)) if np.isfinite(output_error).all() else None,
            'max_state_error_to_bound': ratio(state_error, state_allowed),
            'max_output_error_to_bound': ratio(output_error, output_allowed)}


def torch_reference(Q, K, V, A, B, A_LOG, DT_BIAS, S0, S):
    """Torch float32 update over the tokens, returned as the new S (timing baseline and cross-check)."""
    import torch
    q, k, v = Q.float(), K.float(), V.float()
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + EPS) * SCALE
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + EPS)
    x = A.float() + DT_BIAS
    softplus = torch.where(x > 20.0, x, torch.log1p(torch.exp(torch.clamp(x, max=20.0))))
    g = torch.exp(-torch.exp(A_LOG) * softplus)
    beta = torch.sigmoid(B.float())
    out = S.clone()
    h = S0
    for t in range(T):
        h = h * g[:, t, :, None, None]
        u = (h * k[:, t, :, None, :]).sum(-1)
        h = h + (beta[:, t, :, None] * (v[:, t] - u))[..., None] * k[:, t, :, None, :]
        out[:, t, :, :, :D] = h
        out[:, t, :, :, OUT] = (h * q[:, t, :, None, :]).sum(-1)
    return {'S': out}
