"""Independent CPU oracle and cases for chunked Kimi Delta Attention (KDA) prefill, variable length.

KDA is the gated delta rule with a fine-grained gate: each key channel k of a head has its own
decay g[k] instead of GDN's one scalar per head. Provenance of the math (not of any code here):
the Kimi Linear technical report (arXiv 2510.26692) and flash-linear-attention fla/ops/kda:
naive.py naive_recurrent_kda / naive_chunk_kda (the recurrence and its chunked form) and gate.py
naive_kda_gate (g = -exp(A_log[h]) * softplus(g + dt_bias[h, k]), Kimi Linear's softplus gate),
called as Kimi Linear's KDA layer calls chunk_kda: q/k L2 normalization in the kernel, beta =
sigmoid(b), an initial state per sequence and the final states returned.

NS = 3 sequences of fixed lengths 1000, 2048 and 1048 tokens (TT = 4096 in all, CU_SEQLENS =
[0, 1000, 3048, 4096]), H = 16 heads, head dimension D = 128 for q, k and v (gdn_prefill's
lengths). Inputs: Q, K, V are BF16 [TT, H, D]; A (the per-channel gate input) is BF16 [TT, H, D];
B (the beta input) is BF16 [TT, H]; A_LOG is float32 [H]; DT_BIAS is float32 [H, D]; CU_SEQLENS
is int32 [NS + 1]; S0 is the float32 initial state [NS, H, D, D] (row v, k contiguous). The
contract lets a kernel write only its last parameter, so the outputs share one byte buffer
OUT [TT * H * D * 2 + NS * H * D * D * 4] (uint8): its first TT * H * D * 2 bytes are the BF16
output O [TT, H, D], the rest the float32 final states [NS, H, D, D] (row v, k contiguous). Every
element is NaN before the kernel.

Per sequence n and head h, in float32, starting from the state h = S0[n, h] and for each token t of
the sequence in order:
    q = Q[t,h] * rsqrt(sum(Q[t,h]^2) + 1e-6) / sqrt(D)      k = K[t,h] * rsqrt(sum(K[t,h]^2) + 1e-6)
    g[k] = exp(-exp(A_LOG[h]) * softplus(A[t,h,k] + DT_BIAS[h,k]))      beta = sigmoid(B[t,h])
    h[v, k] = g[k] h[v, k];   u[v] = sum_k h[v, k] k[k];   h[v, k] += beta * (V[t,h,v] - u[v]) * k[k]
    O[t, h, v] = bf16(sum_k h[v, k] q[k])
and the final h is sequence n's final state. softplus(x) = log(1 + exp(x)); a kernel may use x
itself above x = 20.

The oracle is float64 (the chunked form of the same recurrence, 16 tokens per chunk, with the
per-channel decays exp(G_i - G_j) between two tokens of a chunk taken element by element, never as
a product exp(G_i) exp(-G_j) that can overflow). Accepted: every element within gdn_prefill's
forward error bound with two changes. (1) The decay is the largest channel decay gmax = max_k g[k]:
L2 normalization gives beta |k|^2 < 1, so each token's map h -> h diag(g) (I - beta k k^T) has norm
at most gmax <= 1 and an error made at one token is not amplified by the later ones. (2) KDA's
slowest channels decay little (gmax near 1 even when most channels forget within a few tokens), so
the worst-case linear sum of the per-token errors over thousands of tokens exceeds the state
itself; the errors of different tokens are added in quadrature (the standard probabilistic model
of rounding errors), and the row-norm bound N restarts from the exact float64 state at every chunk.
Per sequence, head and state row v, in units of RELATIVE:
    L_t = gmax N_{t-1} (1 + beta |k|^2) + beta |V[t,h,v]| |k|      (the size of token t's terms)
    N_t = gmax N_{t-1} + beta |V[t,h,v]| |k|,   E_t = sqrt((gmax E_{t-1})^2 + L_t^2)
with N = |h[v]| of the exact state at the start of each 16-token chunk and E_0 = 0. A final-state
element may differ by RELATIVE * E (at the last token) + 2^-126, an output element by
RELATIVE * |q| * (E_t + N_t) + half a BF16 ULP of the float64 value + 2^-126. RELATIVE = 2^-8:
implementations that round the operands of their matrix products (the state, the chunk's
intermediate products) to BF16 with float32 accumulation, in 16- or 64-token chunks, use at most
1/7 of it, float32 sequential or chunked ones (every exp/log/rsqrt/reciprocal perturbed by 2^-21)
under 1/5000; a state carried across sequences, a missing initial state, an output taken before
the update, a misplaced decay, a decay per row v or a scalar gate, unnormalized q/k, a transposed
final state or a skipped token need more than it (rl/REGISTRY_TASKS.md). Inputs are bit-identical.
Cases contain finite inputs without subnormals.
"""
import numpy as np

from oracle_common import BF16, MIN_NORMAL, bf16_ulp, finite, mixed_gated_prefill, same_bits, token_spikes

NS, H, D = 3, 16, 128
LENGTHS = (1000, 2048, 1048)
TT = sum(LENGTHS)
CU = (0, 1000, 3048, 4096)
# The control input synccheck and racecheck run a kernel on first (public_case.control_inputs), 384 tokens in place of
# 4096. Racecheck names a shared-memory access by an 18-bit index of its CTA's operations; past those 262,143 (a v4
# load is four) it keeps a 48-byte record of every lane's access to the end of the launch. A correct kernel with its
# state in shared memory got there after 78 tokens and grew by 4.8 MB a token and CTA from then on.
# The first sequence is one partial chunk of 128 tokens, the second is empty, and the third has three chunks of 128
# (two of 256), the last one partial: enough to come back to the first of two buffers. Every start and length equals
# CU's modulo 128. No case has these lengths and a kernel need not accept them, so an error found on them counts only
# if CU gives one too.
# Not seen: what a kernel does only between chunks of 280 tokens or more, since each of these sequences is one such
# chunk. A race there shows only on CU's lengths, and a kernel clean here is not run on those.
CHECK_INPUTS = {'CU_SEQLENS': (0, 104, 104, 384)}
OUTPUT_BYTES = TT * H * D * 2
OUT_BYTES = OUTPUT_BYTES + NS * H * D * D * 4
EPS = 1e-6
SCALE = D ** -0.5
CHUNK = 16
TASK_ID = 'kda_prefill_fp32_b200_3_4096_16_128_v2'
ENTRY = 'kda_prefill'
BUFFERS = (('Q', (TT, H, D), 'bfloat16', 'input'), ('K', (TT, H, D), 'bfloat16', 'input'),
           ('V', (TT, H, D), 'bfloat16', 'input'), ('A', (TT, H, D), 'bfloat16', 'input'),
           ('B', (TT, H), 'bfloat16', 'input'), ('A_LOG', (H,), 'float32', 'input'),
           ('DT_BIAS', (H, D), 'float32', 'input'), ('CU_SEQLENS', (NS + 1,), 'int32', 'input'),
           ('S0', (NS, H, D, D), 'float32', 'input'), ('OUT', (OUT_BYTES,), 'uint8', 'output'))
INPUTS = tuple(name for name, *_ in BUFFERS[:-1])
SHAPE = {'NS': NS, 'lengths': list(LENGTHS), 'TT': TT, 'H': H, 'D': D, 'out_bytes': OUT_BYTES,
         'final_state_byte_offset': OUTPUT_BYTES, 'eps': EPS, 'scale': SCALE}
RELATIVE = 2.0**-8
TOLERANCE = ('output and final-state abs error <= 2^-8 x a forward error bound of the recurrence '
             '(row 2-norms of the terms, restarted from the exact state every 16 tokens; contraction by the '
             'largest channel decay, beta |k|^2 < 1 after L2 normalization; errors of different tokens '
             'added in quadrature) + half a BF16 ULP (outputs) + 2^-126 against float64; inputs bit-identical')


def _softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _terms(inputs):
    """float64 normalized q (times SCALE), k, v [TT, H, D], log g [TT, H, D], beta [TT, H] and the
    initial state, checked."""
    cu = np.asarray(inputs['CU_SEQLENS'])
    if cu.dtype != np.int32 or tuple(int(c) for c in cu) != CU:
        raise ValueError(f'CU_SEQLENS must be {list(CU)}')
    q, k, v, a, b = (np.asarray(inputs[n], dtype='float64') for n in ('Q', 'K', 'V', 'A', 'B'))
    a_log, dt_bias = (np.asarray(inputs[n], dtype='float64') for n in ('A_LOG', 'DT_BIAS'))
    s0 = np.asarray(inputs['S0'], dtype='float64')
    finite(q, k, v, a, b, a_log, dt_bias, s0)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + EPS) * SCALE
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + EPS)
    log_g = -np.exp(a_log)[:, None] * _softplus(a + dt_bias)
    beta = 1.0 / (1.0 + np.exp(-b))
    return q, k, v, log_g, beta, s0


def _chunk(state, q, k, v, log_g, beta):
    """One chunk of c tokens for all heads in float64: (outputs [c, H, D], state after).
    state is [H, v, k]; q, k, v, log_g [c, H, D]; beta [c, H]."""
    c = q.shape[0]
    qh, kh, vh = (np.moveaxis(x, 0, 1) for x in (q, k, v))       # [H, c, D]
    gamma = np.cumsum(np.moveaxis(log_g, 0, 1), axis=1)           # [H, c, D], log cumulative decay
    lower = np.tril(np.ones((c, c), dtype=bool))
    # exp(gamma_i - gamma_j) per channel for i >= j (<= 1), element by element.
    diff = gamma[:, :, None, :] - gamma[:, None, :, :]           # [H, i, j, D]
    decay = np.where(lower[None, :, :, None], np.exp(np.minimum(diff, 0.0)), 0.0)
    strict = lower & ~np.eye(c, dtype=bool)
    bt = beta.T[:, :, None]                                       # [H, c, 1]
    # (I + A) X = diag(beta) [...] with A_ij = beta_i sum_k k_ik k_jk exp(gamma_ik - gamma_jk), i > j.
    kk = np.einsum('hik,hijk,hjk->hij', kh, decay, kh)
    system = np.eye(c) + np.where(strict, bt * kk, 0.0)
    rhs = np.concatenate([bt * np.exp(gamma) * kh, bt * vh], axis=2)
    solved = np.linalg.solve(system, rhs)
    w, u = solved[..., :D], solved[..., D:]
    s_kv = np.swapaxes(state, 1, 2)                               # [H, k, v]
    v_new = u - w @ s_kv                                          # [H, c, v]
    qk = np.einsum('hik,hijk,hjk->hij', qh, decay, kh)
    out = (np.exp(gamma) * qh) @ s_kv + qk @ v_new
    tail = np.exp(gamma[:, -1:, :] - gamma) * kh                  # exp(gamma_c - gamma_i) k_i
    s_kv = np.exp(gamma[:, -1, :])[:, :, None] * s_kv + np.swapaxes(tail, 1, 2) @ v_new
    return np.moveaxis(out, 0, 1), np.swapaxes(s_kv, 1, 2)


def _chunk_bounds(state, error, k, v, log_g, beta, q):
    """The bound over one chunk: (output bounds [c, H, D] in units of RELATIVE, the error bound E
    [H, D] after it). N starts from the exact row 2-norms of the chunk's initial state."""
    norm_k = np.sqrt(np.sum(k * k, axis=-1))                      # [c, H]
    norm_q = np.sqrt(np.sum(q * q, axis=-1))
    g = np.exp(np.max(log_g, axis=-1))                            # [c, H], the largest channel decay
    bk2 = beta * norm_k**2
    rho = np.maximum(1.0, np.abs(1.0 - bk2))
    n = np.sqrt(np.sum(state * state, axis=-1))                   # [H, D]
    out = np.empty(v.shape)
    for t in range(v.shape[0]):
        write = (beta[t] * norm_k[t])[:, None] * np.abs(v[t])
        decayed = g[t][:, None] * n
        local = decayed * (1.0 + bk2[t])[:, None] + write
        n = rho[t][:, None] * decayed + write
        error = np.sqrt(((g[t] * rho[t])[:, None] * error)**2 + local**2)
        out[t] = norm_q[t][:, None] * (error + n)
    return out, error


def reference(inputs):
    """float64 outputs [TT, H, D] and final states [NS, H, D, D], and their error bounds in units of
    RELATIVE (final-state bounds per row, [NS, H, D, 1])."""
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
    """The OUT bytes of BF16 outputs [TT, H, D] and float32 final states [NS, H, D, D]."""
    return np.concatenate([np.ascontiguousarray(output, dtype=BF16).reshape(-1).view(np.uint8),
                           np.ascontiguousarray(state, dtype='float32').reshape(-1).view(np.uint8)])


def split(out):
    """The OUT bytes as (BF16 outputs [TT, H, D], float32 final states [NS, H, D, D])."""
    out = np.ascontiguousarray(out)
    return (out[:OUTPUT_BYTES].view(BF16).reshape(TT, H, D),
            out[OUTPUT_BYTES:].view('float32').reshape(NS, H, D, D))


def _bf16(values):
    return np.ascontiguousarray(np.asarray(values, dtype='float32').astype(BF16))


def _case(rng, *, q=None, k=None, v=None, a=None, b=None, a_log=None, dt_bias=None, state=None):
    """A case with realistic defaults: q, k, v, a, b ~ N(0, 1), state ~ N(0, 0.1^2), exp(A_LOG) in
    [1, 16] per head and dt in [1e-3, 0.1] per channel (DT_BIAS = inverse softplus of dt), so the
    channel decays range from about 0.85 to 1 per token."""
    normal = lambda scale, *shape: rng.normal(size=shape) * scale
    if dt_bias is None:
        dt = np.exp(rng.uniform(np.log(1e-3), np.log(0.1), size=(H, D)))
        dt_bias = dt + np.log(-np.expm1(-dt))  # inverse softplus
    return {'Q': _bf16(normal(1.0, TT, H, D) if q is None else q),
            'K': _bf16(normal(1.0, TT, H, D) if k is None else k),
            'V': _bf16(normal(1.0, TT, H, D) if v is None else v),
            'A': _bf16(normal(1.0, TT, H, D) if a is None else a),
            'B': _bf16(normal(1.0, TT, H) if b is None else b),
            'A_LOG': np.asarray(rng.uniform(0.0, np.log(16.0), size=H) if a_log is None else a_log, dtype='float32'),
            'DT_BIAS': np.ascontiguousarray(dt_bias, dtype='float32'),
            'CU_SEQLENS': np.asarray(CU, dtype='int32'),
            'S0': np.ascontiguousarray(normal(0.1, NS, H, D, D) if state is None else state, dtype='float32')}


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    yield 'random', _case(rng)
    # q and k of very different norms (normalized away), larger v and state.
    yield 'random_scaled', _case(rng, q=rng.normal(size=(TT, H, D)) * np.exp(rng.uniform(-5, 5, size=(TT, H, 1))),
                                 k=rng.normal(size=(TT, H, D)) * np.exp(rng.uniform(-5, 5, size=(TT, H, 1))),
                                 v=rng.normal(size=(TT, H, D)) * 8, state=rng.normal(size=(NS, H, D, D)) * 4)
    # g = 1 on every channel and beta = 1: every token overwrites the value stored along its key and
    # nothing fades, so errors made early persist to the end (the hardest case for accumulation).
    yield 'no_decay_full_write', _case(rng, a=np.full((TT, H, D), -30.0), b=np.full((TT, H), 40.0),
                                       a_log=np.full(H, -20.0), dt_bias=np.zeros((H, D)),
                                       state=rng.normal(size=(NS, H, D, D)))
    # x = A + DT_BIAS from -30 to 30 shuffled over tokens and channels, A_LOG from -8 to 3: within a
    # head and a chunk some channels keep the state and others erase it; softplus on both sides of
    # its threshold.
    x = rng.permutation(np.linspace(-30.0, 30.0, TT * H * D)).reshape(TT, H, D)
    yield 'decay_extremes', _case(rng, a=x, dt_bias=np.zeros((H, D)), a_log=np.linspace(-8.0, 3.0, H))
    # Slow channels next to fast ones: each head has half its channels with g near 1 (memory over
    # thousands of tokens) and half with g near 0.5, in a different order per head.
    slow = np.zeros((H, D), dtype=bool)
    for h in range(H):
        slow[h, rng.permutation(D)[:D // 2]] = True
    yield 'split_channel_decay', _case(rng, a=np.where(slow, -12.0, 0.0)[None] + rng.normal(size=(TT, H, D)) * 0.1,
                                       dt_bias=np.zeros((H, D)), a_log=np.zeros(H),
                                       b=np.full((TT, H), 3.0), state=rng.normal(size=(NS, H, D, D)))
    # beta from 0 to 1 token by token.
    b = np.tile(np.array([-40.0, -8.0, -2.0, 0.0, 2.0, 8.0, 40.0, 1.0, 3.0]), TT * H // 9 + 1)[:TT * H]
    yield 'beta_extremes', _case(rng, b=b.reshape(TT, H))
    # A few keys repeated through each sequence (near-parallel keys within a chunk), some zero
    # q and k rows.
    pool = rng.normal(size=(4, H, D))
    k = pool[rng.integers(0, 4, size=(TT, H)), np.arange(H)[None, :]] + rng.normal(size=(TT, H, D)) * 1e-3
    q = rng.normal(size=(TT, H, D))
    q[::7], k[3::11] = 0.0, 0.0
    yield 'repeated_keys', _case(rng, q=q, k=k, b=np.full((TT, H), 4.0))
    # State rows of very different magnitude: v - u cancels against a large u in some rows.
    rows = np.logspace(-4, 3, D)[None, None, :, None]
    # The workers time the candidate on the last case, so this one (drawn here to keep the random
    # stream) is yielded last: the calibrated reference_ms were measured on it.
    state_row_scales = _case(rng, state=rng.normal(size=(NS, H, D, D)) * rows)
    # At chunk edges and inside chunks, single tokens whose value (one dimension, +-1024) and, in odd
    # heads, decay (A = 8 on every channel) dominate: any part of them that reaches an earlier
    # token's output fails.
    v, a = rng.normal(size=(TT, H, D)), rng.normal(size=(TT, H, D))
    for t, h, c in token_spikes(CU[:-1], LENGTHS, H, D):
        v[t, h, c] = 1024.0 * rng.choice((-1.0, 1.0))
        a[t, h] = 8.0 if h % 2 else a[t, h]
    yield 'future_token_spikes', _case(rng, v=v, a=a)
    yield 'state_row_scales', state_row_scales


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). The random case with tokens of extreme q, k, a and b, and a
    repeated key, in every 16 (oracle_common.mixed_gated_prefill)."""
    return 'mixed', mixed_gated_prefill(next(cases(0))[1])


def assess(before, after, expected):
    """Check the kernel's buffers `after` against `before` and reference()."""
    output, state = (x.astype('float64') for x in split(after['OUT']))
    inputs_unchanged = all(same_bits(after[name], before[name]) for name in INPUTS)
    finite_complete = bool(np.isfinite(output).all() and np.isfinite(state).all())
    output_error = np.abs(output - expected['output'])
    state_error = np.abs(state - expected['state'])
    output_allowed = RELATIVE * expected['output_bound'] + 0.5 * bf16_ulp(expected['output']) + MIN_NORMAL
    state_allowed = RELATIVE * expected['state_bound'] + MIN_NORMAL
    output_ok = np.isfinite(output) & (output_error <= output_allowed)
    state_ok = np.isfinite(state) & (state_error <= state_allowed)
    ratio = lambda error, allowed: float(np.max(error / allowed)) if np.isfinite(error).all() else None
    per_sequence = [int((~output_ok[CU[n]:CU[n + 1]]).sum() + (~state_ok[n]).sum()) for n in range(NS)]
    return {'ok': bool(output_ok.all() and state_ok.all() and inputs_unchanged),
            'failed_elements': int((~output_ok).sum() + (~state_ok).sum()),
            'failed_output_elements': int((~output_ok).sum()), 'failed_state_elements': int((~state_ok).sum()),
            'failed_elements_per_sequence': per_sequence,
            'inputs_unchanged': inputs_unchanged, 'finite_complete': finite_complete,
            'max_output_abs_error': float(np.max(output_error)) if np.isfinite(output_error).all() else None,
            'max_state_abs_error': float(np.max(state_error)) if np.isfinite(state_error).all() else None,
            'max_output_error_to_bound': ratio(output_error, output_allowed),
            'max_state_error_to_bound': ratio(state_error, state_allowed)}


def torch_reference(Q, K, V, A, B, A_LOG, DT_BIAS, CU_SEQLENS, S0, OUT):
    """Torch float32, chunked by 32 tokens with a triangular solve and element-wise per-channel
    decays (a second implementation; the timing baseline and cross-check), returned as the new OUT
    bytes."""
    import torch
    q, k, v = Q.float(), K.float(), V.float()
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + EPS) * SCALE
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + EPS)
    x = A.float() + DT_BIAS
    log_g = -torch.exp(A_LOG)[:, None] * torch.where(x > 20.0, x, torch.log1p(torch.exp(torch.clamp(x, max=20.0))))
    beta = torch.sigmoid(B.float())
    outputs = torch.empty(TT, H, D, dtype=torch.float32, device=q.device)
    states = torch.empty(NS, H, D, D, dtype=torch.float32, device=q.device)
    chunk = 32
    for n in range(NS):
        s = S0[n].transpose(1, 2).clone()                          # [H, k, v]
        for start in range(CU[n], CU[n + 1], chunk):
            end = min(start + chunk, CU[n + 1])
            c = end - start
            qh, kh, vh = (t[start:end].transpose(0, 1) for t in (q, k, v))
            gamma = torch.cumsum(log_g[start:end].transpose(0, 1), dim=1)          # [H, c, D]
            lower = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device))
            diff = gamma[:, :, None, :] - gamma[:, None, :, :]
            decay = torch.where(lower[None, :, :, None], torch.exp(torch.clamp(diff, max=0.0)), torch.zeros_like(diff))
            bt = beta[start:end].T[:, :, None]
            strict = lower & ~torch.eye(c, dtype=torch.bool, device=q.device)
            kk = torch.einsum('hik,hijk,hjk->hij', kh, decay, kh)
            system = torch.eye(c, device=q.device) + torch.where(strict, bt * kk, torch.zeros_like(kk))
            rhs = torch.cat([bt * torch.exp(gamma) * kh, bt * vh], dim=2)
            solved = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
            v_new = solved[..., D:] - solved[..., :D] @ s
            qk = torch.einsum('hik,hijk,hjk->hij', qh, decay, kh)
            outputs[start:end] = ((torch.exp(gamma) * qh) @ s + qk @ v_new).transpose(0, 1)
            tail = torch.exp(gamma[:, -1:, :] - gamma) * kh
            s = torch.exp(gamma[:, -1, :])[:, :, None] * s + tail.transpose(1, 2) @ v_new
        states[n] = s.transpose(1, 2)
    out = torch.cat([outputs.to(torch.bfloat16).reshape(-1).view(torch.uint8), states.reshape(-1).view(torch.uint8)])
    return {'OUT': out}
