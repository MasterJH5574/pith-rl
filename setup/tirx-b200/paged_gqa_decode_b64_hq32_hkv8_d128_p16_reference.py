"""Shape b64_hq32_hkv8_d128_p16 of paged_gqa_decode: 64 sequences, 32 query and 8 key/value heads of
dimension 128, pages of 16 positions.

The oracle of paged_gqa_decode_reference.py with this shape's constants (and task id) and its own
lengths (_lengths, TIMED_LENGTHS); the rest of its code, its cases and its tolerance rule are unchanged
(test_task_oracles.ShapeOracleCopyTests compares the two modules).

Independent CPU oracle and cases for paged GQA decode attention, head dimension 128.

B = 64 sequences decode one token each against a paged KV cache. HQ = 32 query heads, HKV = 8
key/value heads (query head h reads KV head h // 4), D = 128, pages of PAGE = 16 positions.
FlashInfer's NHD paged layout:

    Q          bfloat16 [B, HQ, D]               the new token's queries
    K_CACHE    bfloat16 [P, PAGE, HKV, D]        P = 2176 pages
    V_CACHE    bfloat16 [P, PAGE, HKV, D]
    PAGE_TABLE int32 [B, MAXP]                   MAXP = 128: page of positions 16 i .. 16 i + 15
    KV_LEN     int32 [B]                         64 <= KV_LEN[b] <= 2048, sum <= 32768
    O          bfloat16 [B, HQ, D]

Position j of sequence b is row j % 16 of page PAGE_TABLE[b, j // 16]. Sequence b attends its
positions 0 <= j < KV_LEN[b]:

    O[b, h] = sum_j softmax_j(Q[b, h] . K[j, g] / sqrt(D)) V[j, g],   g = h // 4.

PAGE_TABLE entries from ceil(KV_LEN / 16) on are -1; pages are distinct, in any order. The rows of
a last partial page past KV_LEN, and the pages no sequence uses, hold large finite garbage. The
float64 reference and the accepted error are attention_oracle.attend (TOLERANCE_RULE); every
input is bit-identical afterwards and O starts as NaN. Inputs are finite.

The model dimensions are Llama 3.1 8B's (32 / 8 heads of 128). The caches hold as many key/value bytes
as the default shape's, in 512 (sequence, KV head) pairs instead of 64, of 64 to 2048 positions each, the
lengths log-uniform.
"""
import numpy as np

import attention_oracle as ao
from oracle_common import bf16_nan

B, HQ, HKV, D, PAGE = 64, 32, 8, 128, 16
GROUP = HQ // HKV
MAXP = 128
P = 2176
MIN_LEN, MAX_LEN, TOKENS = 64, 2048, 32768
# KV_LEN of the timed case (cases() yields it last), the same for every seed, so every timing is of the
# same work: the 64 mid-quantiles of the draw of _lengths('random'), scaled as it scales them, in a fixed
# mixed order.
TIMED_LENGTHS = (110, 761, 183, 1301, 309, 79, 524, 128, 894, 214, 1529, 361, 91, 614, 149, 1050, 250, 65,
                 423, 105, 721, 174, 1233, 293, 75, 497, 122, 847, 203, 1449, 343, 86, 583, 142, 995, 238,
                 1703, 402, 100, 684, 165, 1169, 278, 71, 471, 116, 803, 193, 1373, 325, 82, 552, 135, 943,
                 225, 1614, 381, 95, 648, 157, 1107, 264, 68, 447)
SCALE = D ** -0.5
TASK_ID = 'paged_gqa_decode_bf16_b200_64_32_8_128_p16_v1'
ENTRY = 'paged_gqa_decode'
BUFFERS = (('Q', (B, HQ, D), 'bfloat16', 'input'), ('K_CACHE', (P, PAGE, HKV, D), 'bfloat16', 'input'),
           ('V_CACHE', (P, PAGE, HKV, D), 'bfloat16', 'input'), ('PAGE_TABLE', (B, MAXP), 'int32', 'input'),
           ('KV_LEN', (B,), 'int32', 'input'), ('O', (B, HQ, D), 'bfloat16', 'output'))
INPUTS = tuple(name for name, *_ in BUFFERS[:-1])
SHAPE = {'B': B, 'HQ': HQ, 'HKV': HKV, 'D': D, 'page': PAGE, 'pages': P, 'max_pages_per_sequence': MAXP,
         'kv_len': [MIN_LEN, MAX_LEN], 'max_tokens': TOKENS, 'scale': SCALE, 'layout': 'NHD paged',
         'kv_head': 'h // (HQ / HKV)'}
TOLERANCE = ao.TOLERANCE_RULE + '; inputs bit-identical'
GARBAGE = 1024.0


def check_layout(table, lengths):
    """Raise unless KV_LEN and PAGE_TABLE follow the contract."""
    table, lengths = np.asarray(table, dtype='int64'), np.asarray(lengths, dtype='int64')
    if ((lengths < MIN_LEN) | (lengths > MAX_LEN)).any() or lengths.sum() > TOKENS:
        raise ValueError(f'KV_LEN must lie in [{MIN_LEN}, {MAX_LEN}] and sum to at most {TOKENS}')
    used = (np.arange(MAXP)[None, :] < -(-lengths // PAGE)[:, None])
    if (table[~used] != -1).any() or ((table[used] < 0) | (table[used] >= P)).any():
        raise ValueError('PAGE_TABLE holds a page in [0, P) for each used slot and -1 elsewhere')
    if len(np.unique(table[used])) != used.sum():
        raise ValueError('PAGE_TABLE pages must be distinct')
    return used


def gather(cache, table, length):
    """The [length, HKV, D] positions of one sequence."""
    pages = table[:-(-length // PAGE)]
    return cache[pages].reshape(-1, HKV, D)[:length]


def reference(inputs):
    q = ao.check_inputs(inputs, ('Q',))[0]
    table, lengths = inputs['PAGE_TABLE'], inputs['KV_LEN']
    check_layout(table, lengths)
    out = np.empty((B, HQ, D))
    bound = np.empty((B, HQ, D))
    for b in range(B):
        n = int(lengths[b])
        k, v = (ao.check_inputs({'x': gather(inputs[c], table[b], n)}, ('x',))[0] for c in ('K_CACHE', 'V_CACHE'))
        for g in range(HKV):
            heads = slice(g * GROUP, (g + 1) * GROUP)
            lo, hi = np.zeros(GROUP, dtype='int64'), np.full(GROUP, n)
            out[b, heads], bound[b, heads] = ao.attend(q[b, heads], k[:, g], v[:, g], lo, hi, SCALE)
    return {'O': out, 'bound': bound}


def initial_outputs(inputs, expected):
    return {'O': bf16_nan((B, HQ, D))}


def _lengths(rng, kind):
    if kind == 'extremes':
        # The bounds, page boundaries, and 48 short lengths with every remainder of a page.
        # A longest one is last: past its row of PAGE_TABLE the buffer ends, so a kernel that reads past a row is stopped.
        return np.array([64, 111, 65, 2047, 80, 79, 81, 2033, 1000, 96, 1024, 1025, 511, 512, 513, 72, *range(64, 111), 2048])
    # Log-uniform lengths in [64, 2048] (many short sequences, a few long ones) whose sum is at most
    # 32768 - a little slack.
    lengths = MIN_LEN * (MAX_LEN / MIN_LEN) ** rng.random(size=B)
    excess = TOKENS - PAGE * B - MIN_LEN * B
    lengths = MIN_LEN + (lengths - MIN_LEN) * min(1.0, excess / max(1.0, (lengths - MIN_LEN).sum()))
    return np.clip(np.floor(lengths), MIN_LEN, MAX_LEN).astype('int64')


def _case(rng, lengths, q, kv_values):
    """Q, a paged cache filled from kv_values(n) -> (k, v) [n, HKV, D] per sequence, random page
    order, -1 past each sequence's pages and garbage elsewhere."""
    lengths = np.asarray(lengths, dtype='int64')
    table = np.full((B, MAXP), -1, dtype='int32')
    order = rng.permutation(P)
    caches = {}
    for name, sign in (('K_CACHE', 1.0), ('V_CACHE', -1.0)):
        garbage = rng.choice([-1.0, 1.0], size=(P, PAGE, HKV, D)).astype('float32') * GARBAGE * sign
        caches[name] = garbage
    start = 0
    for b, n in enumerate(lengths):
        count = -(-n // PAGE)
        pages = order[start:start + count]
        start += count
        table[b, :count] = pages
        k, v = kv_values(int(n))
        for cache, values in ((caches['K_CACHE'], k), (caches['V_CACHE'], v)):
            flat = cache[pages].reshape(-1, HKV, D)
            flat[:n] = values
            cache[pages] = flat.reshape(count, PAGE, HKV, D)
    q, kc, vc = ao.bf16_inputs(q, caches['K_CACHE'], caches['V_CACHE'])
    return {'Q': q, 'K_CACHE': kc, 'V_CACHE': vc, 'PAGE_TABLE': table, 'KV_LEN': lengths.astype('int32')}


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    normal = lambda *dims, scale=1.0: rng.standard_normal(size=dims, dtype='float32') * np.float32(scale)
    unit = lambda n: (normal(n, HKV, D), normal(n, HKV, D))
    yield 'random', _case(rng, _lengths(rng, 'random'), normal(B, HQ, D), unit)
    yield 'random_peaked', _case(rng, _lengths(rng, 'random'), normal(B, HQ, D, scale=4),
                                 lambda n: (normal(n, HKV, D, scale=4), normal(n, HKV, D)))
    yield 'random_large', _case(rng, _lengths(rng, 'random'), normal(B, HQ, D, scale=8),
                                lambda n: (normal(n, HKV, D, scale=8), normal(n, HKV, D, scale=8)))
    # Lengths at and next to the bounds and to page boundaries.
    yield 'length_extremes', _case(rng, _lengths(rng, 'extremes'), normal(B, HQ, D), unit)

    # Scores rise by 4 per position over the last 1024 positions (earlier ones share the lowest
    # score): the newest key dominates at every length, so a kernel that drops the last position or
    # reads one past it fails.
    def ramp(n):
        j = np.maximum(np.arange(n) - max(0, n - 1024), 0)
        k = np.zeros((n, HKV, D), dtype='float32')
        k[:, :, 0], k[:, :, 1] = (j // 32)[:, None], (j % 32)[:, None]
        return k, normal(n, HKV, D)
    q = np.zeros((B, HQ, D), dtype='float32')
    q[:, :, 0], q[:, :, 1] = 32 * 64.0, 64.0
    yield 'newest_key_dominates', _case(rng, _lengths(rng, 'random'), q, ramp)
    # Equal scores: O is the mean of V; V holds its position and its KV head.
    yield 'uniform_mean', _case(rng, _lengths(rng, 'extremes'), np.zeros((B, HQ, D), 'float32'),
                                lambda n: (np.zeros((n, HKV, D), 'float32'),
                                           (np.arange(n)[:, None, None] % 1024) / 64.0
                                           + np.arange(HKV)[None, :, None] * 16.0 + np.arange(D)[None, None, :] / 64.0))
    # Each query head and KV head its own scale.
    q_scales = np.logspace(-2, 1, HQ)[rng.permutation(HQ)][None, :, None]
    kv_scales = np.logspace(np.log10(0.25), np.log10(3.0), HKV)[None, :, None]
    yield 'head_scales', _case(rng, _lengths(rng, 'random'), normal(B, HQ, D) * q_scales,
                               lambda n: (normal(n, HKV, D) * kv_scales, normal(n, HKV, D) * kv_scales * 4))
    # Every score near -16 sqrt(D): a running maximum that starts at 0 instead of -inf underflows.
    # The workers time the candidate on the last case, so this one is yielded last, and its lengths
    # are TIMED_LENGTHS: only its values and page order are seeded.
    negative_scores = _case(rng, TIMED_LENGTHS, 4 + normal(B, HQ, D, scale=0.5),
                            lambda n: (-4 - normal(n, HKV, D, scale=0.5), normal(n, HKV, D)))

    # One key per sequence scores 12 above the rest (weight >= 0.97): position 0, the first or last row
    # of a page, or the newest position, cycling over the sequences; dropping or misplacing it fails.
    order = iter(range(B))

    def peak(n):
        b = next(order)
        pages = -(-n // PAGE)
        p = (0, PAGE * (pages // 2), PAGE * (pages // 2) - 1, n - 1, PAGE * (pages - 1), PAGE - 1)[b % 6]
        k = normal(n, HKV, D, scale=0.25)
        k[:, :, 0] = 0.0
        k[p, :, 0] = 1.0
        return k, normal(n, HKV, D)
    q = normal(B, HQ, D, scale=0.25)
    q[:, :, 0] = 192.0
    yield 'page_edge_peaks', _case(rng, _lengths(rng, 'extremes'), q, peak)
    yield 'negative_scores', negative_scores


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Lengths at the bounds and page edges; positive, negative, peaked
    and plain scores by query head (attention_oracle.mixed_queries)."""
    rng = np.random.default_rng(0)
    normal = lambda *dims: rng.standard_normal(size=dims, dtype='float32')
    return 'mixed', _case(rng, _lengths(rng, 'extremes'), ao.mixed_queries(normal(B, HQ, D)),
                          lambda n: (4 + normal(n, HKV, D), normal(n, HKV, D)))


def assess(before, after, expected):
    ok, report = ao.output_check(after['O'], expected['O'], expected['bound'])
    inputs_unchanged = ao.unchanged(before, after, INPUTS)
    return {'ok': bool(ok.all() and inputs_unchanged), 'failed_elements': int((~ok).sum()),
            'finite_complete': bool(np.isfinite(np.asarray(after['O'], dtype='float64')).all()),
            'inputs_unchanged': inputs_unchanged, **report}


def torch_reference(Q, K_CACHE, V_CACHE, PAGE_TABLE, KV_LEN, O):
    """Torch float32 attention per sequence over its gathered pages, BF16 output (timing baseline
    and cross-check)."""
    import torch
    out = torch.empty((B, HQ, D), dtype=torch.float32, device=Q.device)
    lengths = KV_LEN.tolist()
    for b in range(B):
        n = lengths[b]
        pages = PAGE_TABLE[b, :(n + PAGE - 1) // PAGE].long()
        k = K_CACHE[pages].reshape(-1, HKV, D)[:n].float().repeat_interleave(GROUP, dim=1)  # [n, HQ, D]
        v = V_CACHE[pages].reshape(-1, HKV, D)[:n].float().repeat_interleave(GROUP, dim=1)
        scores = torch.einsum('hd,nhd->hn', Q[b].float(), k) * SCALE
        out[b] = torch.einsum('hn,nhd->hd', torch.softmax(scores, dim=-1), v)
    return {'O': out.to(torch.bfloat16)}
