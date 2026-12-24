"""Float64 softmax attention and its accepted error, shared by the attention registry task oracles.

For one query row q and the keys k_j it may attend (a contiguous range [lo, hi)), with scale c:

    s_j = c q.k_j     m = max_j s_j     p_j = exp(s_j - m)     l = sum_j p_j     o = sum_j p_j v_j / l

computed in float64 (exact for every practical purpose: no catastrophic step).

Accepted error, per output element (rule ``TOLERANCE``):

    |O - o| <= 0.5 BF16 ULP(|o| + E) + E,
    E = 2 [ sum_j p_j eta_j (|v_j| + |o|) + 2 gamma_n sum_j p_j |v_j| ] / l + 2^-126 n max|v|

with n the number of attended keys, gamma_n = n u / (1 - n u), u = 2^-24, and eta_j the relative
error a float32 kernel may make in each weight p_j:

    eta_j = (1 + 2^-8) expm1(e_j) + 2^-8,   e_j = 2 gamma_D c sum_d |q_d k_jd| + 4 u (|s_j| + |m|) + 2^-11.

- 2^-8 is BF16 rounding of the weights before the P.V product (the usual tensor-core path); the
  normalizer may use the rounded or the unrounded weights (the |o| term).
- e_j bounds the error in the exponent s_j - m: a float32 dot product of BF16 q and k (exact
  products, any summation order, GEMM's 2 gamma_D), the float32 rounding of the scaled score and
  of the subtraction, and 2^-11 for an approximate exp/exp2 (MUFU or a polynomial) and the
  rescaling of running maxima and sums in an online softmax.
- 2 gamma_n is the float32 accumulation of the P.V products and of l over the n keys, and
  2^-126 per key the weights a kernel may flush to zero below the float32 normal range.
- The leading factor 2 is GEMM's margin over a first-order worst case; the final BF16 rounding of
  O adds 0.5 ULP.

A kernel that rounds the scores, q, k or the scale to BF16 before the softmax exceeds this on the
peaked cases (the exponent error grows with |s|); FP32 weights pass. FP16 weights are not covered:
their subnormal range (below 2^-14) loses the relative accuracy the bound assumes.
"""
import numpy as np

from oracle_common import BF16, MIN_NORMAL, bf16_ulp, finite, same_bits

UNIT = 2.0**-24
WEIGHT_ROUNDING = 2.0**-8
EXP_ERROR = 2.0**-11
FACTOR = 2.0
ROW_BLOCK = 128
TOLERANCE_RULE = ('abs(O - float64 ref) <= 0.5 BF16 ULP(|ref| + E) + E, E = 2 [sum p_j eta_j (|v_j| + |o|) + '
                  '2 gamma_n sum p_j |v_j|] / l + 2^-126 n max|v|, eta_j = (1 + 2^-8) expm1(e_j) + 2^-8, '
                  'e_j = 2 gamma_D c sum|q k_j| + 4u (|s_j| + |m|) + 2^-11 (u = 2^-24)')


def gamma(n):
    return n * UNIT / (1 - n * UNIT)


def attend(q, k, v, lo, hi, scale):
    """Softmax attention of query rows q [R, D] over k, v [T, D], row r attending keys [lo[r], hi[r]).

    Returns float64 (o [R, D], bound [R, D]): the reference output and E above. Every row must
    attend at least one key. Rows are processed in blocks to keep the score matrix small.
    """
    q, k, v = (np.asarray(x, dtype='float64') for x in (q, k, v))
    lo, hi = np.asarray(lo, dtype='int64'), np.asarray(hi, dtype='int64')
    rows, dim = q.shape
    if not ((0 <= lo) & (lo < hi) & (hi <= k.shape[0])).all():
        raise ValueError('Every query row must attend a nonempty key range')
    out = np.empty((rows, v.shape[1]), dtype='float64')
    bound = np.empty_like(out)
    gamma_d = gamma(dim)
    for start in range(0, rows, ROW_BLOCK):
        block = slice(start, min(start + ROW_BLOCK, rows))
        first, last = int(lo[block].min()), int(hi[block].max())
        keys = np.arange(first, last)
        allowed = (keys[None, :] >= lo[block, None]) & (keys[None, :] < hi[block, None])
        kb, vb = k[first:last], v[first:last]
        s = (q[block] @ kb.T) * scale
        s = np.where(allowed, s, -np.inf)
        m = s.max(axis=1, keepdims=True)
        p = np.exp(s - m)
        total = p.sum(axis=1, keepdims=True)
        o = (p @ vb) / total
        magnitude = (np.abs(q[block]) @ np.abs(kb).T) * scale
        exponent = 2 * gamma_d * magnitude + 4 * UNIT * (np.abs(np.where(allowed, s, 0)) + np.abs(m)) + EXP_ERROR
        eta = np.where(allowed, (1 + WEIGHT_ROUNDING) * np.expm1(exponent) + WEIGHT_ROUNDING, 0.0)
        abs_v = np.abs(vb)
        count = allowed.sum(axis=1, keepdims=True)
        weighted = p * eta
        error = (weighted @ abs_v + weighted.sum(axis=1, keepdims=True) * np.abs(o)
                 + 2 * gamma(count) * (p @ abs_v)) / total
        flushed = MIN_NORMAL * count * abs_v.max(axis=0, initial=0.0)[None, :]
        out[block] = o
        bound[block] = FACTOR * error + flushed
    return out, bound


def output_check(actual, expected, bound):
    """{ok mask, max abs error, max error / E} of BF16 outputs against attend()'s o and E."""
    actual = np.asarray(actual, dtype='float64')
    error = np.abs(actual - expected)
    allowed = 0.5 * bf16_ulp(np.abs(expected) + bound) + bound
    ok = np.isfinite(actual) & (error <= allowed)
    finite_error = np.isfinite(error).all()
    return ok, {
        'max_abs_error': float(error.max()) if finite_error else None,
        'max_error_to_allowed': float((error / allowed).max()) if finite_error else None,
        'max_error_to_bound': float((error / np.maximum(bound, MIN_NORMAL)).max()) if finite_error else None,
    }


def bf16_inputs(*arrays):
    """BF16 copies (float32 then nearest-even BF16) of finite float arrays."""
    return tuple(np.ascontiguousarray(np.asarray(a, dtype='float64').astype('float32').astype(BF16)) for a in arrays)


def check_inputs(inputs, names):
    arrays = [np.asarray(inputs[name], dtype='float64') for name in names]
    finite(*arrays)
    return arrays


def unchanged(before, after, names):
    return all(same_bits(after[name], before[name]) for name in names)


def mixed_queries(q):
    """Q [.., heads, D] from a standard normal one, for a case that must fail the usual mistakes alone. With keys
    offset by rising_keys, the query heads take turns in four kinds of scores: rising with the key's position,
    falling, peaked (deviation 16), and plain."""
    q, kind = np.array(q, dtype='float32'), np.arange(q.shape[-2]) % 4
    q[..., kind == 0, :] = 4 + q[..., kind == 0, :] / 2
    q[..., kind == 1, :] = -4 - q[..., kind == 1, :] / 2
    q[..., kind == 2, :] *= 16
    return q


def rising_keys(k, position):
    """K [T, .., D] plus an offset from -8 to 8 that grows with the logarithm of the key's position in its sequence:
    fast enough that the first keys' scores differ by more than exp's FP32 range (88) within 6 positions."""
    offset = 16 * np.log2(1.0 + position) / np.log2(1.0 + position.max()) - 8
    return k + offset.reshape(-1, *[1] * (k.ndim - 1))


# ---- prefill tasks: Q, O [S, HQ, D] and K, V [S, HKV, D] (NHD), query head h reads KV head
# h // (HQ / HKV), row i attends max(0, i - W + 1) <= j <= i (W = S: plain causal attention).

def prefill_reference(inputs, shape):
    """{'O': float64 [S, HQ, D], 'bound': E} of a prefill shape (S, HQ, HKV, D, W)."""
    S, HQ, HKV, D, W = shape
    q, k, v = check_inputs(inputs, ('Q', 'K', 'V'))
    rows = np.arange(S)
    lo, hi = np.maximum(0, rows - W + 1), rows + 1
    out = np.empty((S, HQ, D))
    bound = np.empty((S, HQ, D))
    for h in range(HQ):
        g = h // (HQ // HKV)
        out[:, h], bound[:, h] = attend(q[:, h], k[:, g], v[:, g], lo, hi, D ** -0.5)
    return {'O': out, 'bound': bound}


def ramp_scores(shape, period, oldest):
    """Q and K with exact BF16 scores s(i, j) = -/+ slope (j mod period), slope = 64 sqrt(D) / 128
    (5.66 at D = 128, 8 at D = 256): inside one period the oldest (oldest=True) or the newest
    attended key holds over 99.6% of the weight. j mod period = 32 hi + lo is split over two
    dimensions so every value is an exact BF16 integer (period <= 8192); other dimensions are 0."""
    S, HQ, HKV, D, W = shape
    j = np.arange(S) % period
    sign = 1.0 if oldest else -1.0
    q = np.zeros((S, HQ, D))
    k = np.zeros((S, HKV, D))
    beta = 64.0 * D / 128
    q[:, :, 0], q[:, :, 1] = -sign * 32 * beta, -sign * beta
    k[:, :, 0], k[:, :, 1] = (j // 32)[:, None], (j % 32)[:, None]
    return q, k


LOG2E = 1.4426950408889634
# The least score lead, in log2 units (score * log2 e), of a probed key over every attended key of its
# row: past 126 every attended weight exp2(s - m) is below the float32 normal range.
SPIKE_LEAD = 216.0
SPIKE_KEY = 64.0


def key_spikes(rng, shape, kind):
    """Q, K, V in which probe rows score one key they do not attend far above every key they do.

    Q and K are standard normal on their first D / 4 dimensions (V on all); the other dimensions
    are zero except for probes. A probe is a row i of one query head h (group g) and a key f outside
    the row's range: kind 'future' f = i + 1 .. i + 6, kind 'outside_window' f = i - W .. i - W - 5
    (just left of the window). Rows i with i mod 64 in 0..5 or 58..63, and with i mod 16 in 0..5 in
    the first half of each 128 rows, are probed, each in one head per group, at offsets that vary
    with i and g. A probe owns one spare dimension c of its row: Q[i, h, c] = step / 64 and
    K[f, g, c] = 64 m, m one more than the largest m of any key the row attends on c (only probe
    rows read those dimensions; spare dimensions are reused least recently first, so m stays at
    most 4 for S = 1024 and 1 with W = 256). The probed key thus leads every attended key by
    step * D^-1/2 * log2 e (>= SPIKE_LEAD, step a power of two) less the spread of the background
    scores; every row's softmax stays a well-defined mix of its attended keys. Values are exact
    in BF16."""
    S, HQ, HKV, D, W = shape
    group = HQ // HKV
    base = D // 4
    spare = D - base
    step = 2.0 ** np.ceil(np.log2(SPIKE_LEAD / (D ** -0.5 * LOG2E)))
    q = np.zeros((S, HQ, D))
    k = np.zeros((S, HKV, D))
    q[:, :, :base] = rng.normal(size=(S, HQ, base))
    k[:, :, :base] = rng.normal(size=(S, HKV, base))
    v = rng.normal(size=(S, HKV, D))
    rows = np.arange(S)
    rows = rows[(rows % 64 < 6) | (rows % 64 >= 58) | ((rows % 16 < 6) & (rows % 128 < 64))]
    future = kind == 'future'
    for g in range(HKV):
        probes = []
        for i in (rows if future else rows[::-1]):
            # Two groups alternate which rows get an odd offset; a single group alternates every 64 rows.
            shift = (i % 16 + i // 16 + (g if HKV > 1 else i // 64)) % 6
            f = i + 1 + shift if future else i - W - shift
            if 0 <= f < S:
                probes.append((int(i), g * group + (i // 16 + i // 64) % group, int(f)))
        # Spikes placed on each spare dimension, in order: (key, m). Rows are visited so that a later
        # probe never puts a spike where an earlier probe row attends (future: ascending rows; left
        # of the window: descending), so each probe needs only the spikes placed before it.
        placed = [[] for _ in range(spare)]
        used = np.zeros(spare, dtype='int64')
        for n, (i, h, f) in enumerate(probes):
            lo = max(0, i - W + 1)
            best = None
            for c in range(spare):
                need, clash = 1, False
                for key, m in reversed(placed[c]):
                    if (key < lo - 6) if future else (key > i + 6):
                        break
                    clash |= key == f
                    if lo <= key <= i:
                        need = max(need, m + 1)
                if not clash and (best is None or (need, used[c]) < best[:2]):
                    best = (need, used[c], c)
            need, _, c = best
            placed[c].append((f, need))
            used[c] = n + 1
            q[i, h, base + c] = step / SPIKE_KEY
            k[f, g, base + c] = SPIKE_KEY * need
    return q, k, v


def prefill_mixed_case(shape):
    """The NumSim case of a prefill task: mixed_queries over rising_keys."""
    S, HQ, HKV, D, W = shape
    rng = np.random.default_rng(0)
    q, k = mixed_queries(rng.normal(size=(S, HQ, D))), rising_keys(rng.normal(size=(S, HKV, D)), np.arange(S))
    return dict(zip(('Q', 'K', 'V'), bf16_inputs(q, k, rng.normal(size=(S, HKV, D)))))


def prefill_cases(seed, shape, period):
    """(name, {Q, K, V}) of a prefill task in a fixed order; random values come from `seed`."""
    S, HQ, HKV, D, W = shape
    rng = np.random.default_rng(seed)
    normal = lambda *dims: rng.normal(size=dims)
    case = lambda q, k, v: dict(zip(('Q', 'K', 'V'), bf16_inputs(q, k, v)))
    yield 'random', case(normal(S, HQ, D), normal(S, HKV, D), normal(S, HKV, D))
    # Peaked softmax and large score magnitudes (score deviations 16 and 64 at D = 128).
    yield 'random_peaked', case(normal(S, HQ, D) * 4, normal(S, HKV, D) * 4, normal(S, HKV, D))
    yield 'random_large', case(normal(S, HQ, D) * 8, normal(S, HKV, D) * 8, normal(S, HKV, D) * 8)
    # The oldest attended key dominates and an earlier key would dominate even more: a window that
    # starts one position off fails.
    yield 'oldest_key_dominates', case(*ramp_scores(shape, period, True), normal(S, HKV, D))
    # The current key dominates (the causal diagonal): a kernel that lets row i see i + 1 fails.
    yield 'newest_key_dominates', case(*ramp_scores(shape, period, False), normal(S, HKV, D))
    # Equal scores: O is the mean of V over the attended keys; V holds its position and KV head.
    position = np.broadcast_to((np.arange(S, dtype='float64') % 1024)[:, None, None] / 64, (S, HKV, D))
    head = np.arange(HKV)[None, :, None] * (64.0 / HKV) + np.arange(D)[None, None, :] * (8.0 / D)
    yield 'uniform_window_mean', case(np.zeros((S, HQ, D)), np.zeros((S, HKV, D)), position + head)
    # Each KV head and each query head its own scale: the head mapping and the per-head softmax.
    q_scales = np.logspace(-2, 1, HQ)[rng.permutation(HQ)][None, :, None]
    kv_scales = np.logspace(np.log10(0.25), np.log10(3.0), HKV)[None, :, None]
    yield 'head_scales', case(normal(S, HQ, D) * q_scales, normal(S, HKV, D) * kv_scales,
                              normal(S, HKV, D) * kv_scales * 4)
    # Every score near -16 sqrt(D): a running maximum that starts at 0 instead of -inf underflows.
    # The workers time the candidate on the last case, so this one (drawn here to keep the random
    # stream) is yielded last: the calibrated reference_ms were measured on it.
    negative_scores = case(4 + normal(S, HQ, D) / 2, -4 - normal(S, HKV, D) / 2, normal(S, HKV, D))
    # Probe rows score a key 1-6 positions ahead (and, with a window, 1-6 positions left of it) far
    # above every key they attend (key_spikes).
    yield 'future_key_spikes', case(*key_spikes(rng, shape, 'future'))
    if W < S:
        yield 'outside_window_key_spikes', case(*key_spikes(rng, shape, 'outside_window'))
    yield 'negative_scores', negative_scores


def prefill_assess(before, after, expected):
    ok, report = output_check(after['O'], expected['O'], expected['bound'])
    inputs_unchanged = unchanged(before, after, ('Q', 'K', 'V'))
    return {'ok': bool(ok.all() and inputs_unchanged), 'failed_elements': int((~ok).sum()),
            'finite_complete': bool(np.isfinite(np.asarray(after['O'], dtype='float64')).all()),
            'inputs_unchanged': inputs_unchanged, **report}


def prefill_torch(Q, K, V, shape, rows_per_block=1024):
    """Torch float32 masked attention over blocks of query rows, BF16 output (the timing baseline
    and the cross-check)."""
    import torch
    S, HQ, HKV, D, W = shape
    q = Q.float().permute(1, 0, 2)  # [HQ, S, D]
    k = K.float().permute(1, 0, 2).repeat_interleave(HQ // HKV, dim=0)
    v = V.float().permute(1, 0, 2).repeat_interleave(HQ // HKV, dim=0)
    out = torch.empty((HQ, S, D), dtype=torch.float32, device=Q.device)
    for start in range(0, S, rows_per_block):
        stop = min(S, start + rows_per_block)
        first = max(0, start - W + 1)
        rows = torch.arange(start, stop, device=Q.device)[:, None]
        cols = torch.arange(first, stop, device=Q.device)[None, :]
        allowed = (cols <= rows) & (cols > rows - W)
        scores = (q[:, start:stop] @ k[:, first:stop].transpose(1, 2)) * D ** -0.5
        weights = torch.softmax(scores.masked_fill(~allowed, float('-inf')), dim=-1)
        out[:, start:stop] = weights @ v[:, first:stop]
    return {'O': out.permute(1, 0, 2).contiguous().to(torch.bfloat16)}
