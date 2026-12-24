"""Independent CPU oracle and cases for multi-head latent attention (MLA) decode over a paged cache.

B = 16 sequences decode one token each with H = 128 heads. The cache holds one latent row per position,
shared by all heads: DC = 512 content channels (CKV), which are both the first part of the key and the
whole value, and DP = 64 positional channels (KPE), the rest of the key. Pages have PAGE = 64 positions.
FlashInfer's layout (BatchMLAPagedAttentionWrapper: q_nope, q_pe, ckv_cache, kpe_cache):

    Q_NOPE     bfloat16 [B, H, DC]               the new token's queries, content part
    Q_PE       bfloat16 [B, H, DP]               and positional part
    CKV        bfloat16 [P, PAGE, DC]            P = 576 pages
    KPE        bfloat16 [P, PAGE, DP]
    PAGE_TABLE int32 [B, MAXP]                   MAXP = 64: page of positions 64 i .. 64 i + 63
    KV_LEN     int32 [B]                         256 <= KV_LEN[b] <= 4096, sum <= 32768
    O          bfloat16 [B, H, DC]

Position j of sequence b is row j % 64 of page PAGE_TABLE[b, j // 64]. Sequence b attends its positions
0 <= j < KV_LEN[b], with the scale of 128 + 64 key channels per head:

    s_j = (Q_NOPE[b, h] . CKV[j] + Q_PE[b, h] . KPE[j]) / sqrt(192),  O[b, h] = sum_j softmax_j(s) CKV[j].

PAGE_TABLE entries from ceil(KV_LEN / 64) on are -1; pages are distinct, in any order. The rows of a last
partial page past KV_LEN, and the pages no sequence uses, hold large finite garbage. The float64 reference
and the accepted error are attention_oracle.attend (TOLERANCE_RULE) with D = 576; every input is
bit-identical afterwards and O starts as NaN. Inputs are finite.
"""
import numpy as np

import attention_oracle as ao
from oracle_common import bf16_nan

B, H, DC, DP, PAGE = 16, 128, 512, 64, 64
D = DC + DP
MAXP = 64
P = 576
MIN_LEN, MAX_LEN, TOKENS = 256, 4096, 32768
# KV_LEN of the timed case (cases() yields it last), the same for every seed, so every timing is of the
# same work: 16 evenly spaced lengths in a fixed mixed order.
TIMED_LENGTHS = (364, 1444, 2524, 3604, 1012, 2092, 3172, 580, 1660, 2740, 796, 1876, 2956, 1228, 2308, 3388)
# Lengths at and next to the bounds and to page boundaries. A longest one is last: past its row of PAGE_TABLE the buffer ends,
# so that a kernel that reads past a row is stopped by the checks (5498018.522, `PAGE_TABLE[b, it]` for `[b, it // 2]`).
EXTREME_LENGTHS = (256, 4096, 257, 4095, 300, 320, 319, 4033, 1000, 256, 513, 2048, 2049, 511, 512, 4096)
# The same with 513 last, for positional_key_dominates alone: how much of the seed's stream it draws depends on this order, and
# the timed case after it must keep the bytes that reference_ms was measured on.
MARKED_LENGTHS = (256, 4096, 257, 4095, 300, 320, 319, 4033, 1000, 256, 4096, 2048, 2049, 511, 512, 513)
SCALE = 192 ** -0.5
TASK_ID = 'mla_decode_bf16_b200_16_128_512_64_p64_v1'
ENTRY = 'mla_decode'
BUFFERS = (('Q_NOPE', (B, H, DC), 'bfloat16', 'input'), ('Q_PE', (B, H, DP), 'bfloat16', 'input'),
           ('CKV', (P, PAGE, DC), 'bfloat16', 'input'), ('KPE', (P, PAGE, DP), 'bfloat16', 'input'),
           ('PAGE_TABLE', (B, MAXP), 'int32', 'input'), ('KV_LEN', (B,), 'int32', 'input'),
           ('O', (B, H, DC), 'bfloat16', 'output'))
INPUTS = tuple(name for name, *_ in BUFFERS[:-1])
SHAPE = {'B': B, 'H': H, 'content_channels': DC, 'positional_channels': DP, 'page': PAGE, 'pages': P,
         'max_pages_per_sequence': MAXP, 'kv_len': [MIN_LEN, MAX_LEN], 'max_tokens': TOKENS, 'scale': SCALE,
         'layout': 'paged, one latent row per position'}
TOLERANCE = ao.TOLERANCE_RULE + '; inputs bit-identical'
GARBAGE = 1024.0


def check_layout(table, lengths):
    """Raise unless KV_LEN and PAGE_TABLE follow the contract."""
    table, lengths = np.asarray(table, dtype='int64'), np.asarray(lengths, dtype='int64')
    if ((lengths < MIN_LEN) | (lengths > MAX_LEN)).any() or lengths.sum() > TOKENS:
        raise ValueError(f'KV_LEN must lie in [{MIN_LEN}, {MAX_LEN}] and sum to at most {TOKENS}')
    used = np.arange(MAXP)[None, :] < -(-lengths // PAGE)[:, None]
    if (table[~used] != -1).any() or ((table[used] < 0) | (table[used] >= P)).any():
        raise ValueError('PAGE_TABLE holds a page in [0, P) for each used slot and -1 elsewhere')
    if len(np.unique(table[used])) != used.sum():
        raise ValueError('PAGE_TABLE pages must be distinct')
    return used


def gather(cache, table, length):
    """The [length, channels] positions of one sequence."""
    return cache[table[:-(-length // PAGE)]].reshape(-1, cache.shape[-1])[:length]


def reference(inputs):
    q = np.concatenate(ao.check_inputs(inputs, ('Q_NOPE', 'Q_PE')), axis=-1)
    table, lengths = inputs['PAGE_TABLE'], inputs['KV_LEN']
    check_layout(table, lengths)
    out = np.empty((B, H, DC))
    bound = np.empty((B, H, DC))
    for b in range(B):
        n = int(lengths[b])
        content, position = (ao.check_inputs({'x': gather(inputs[c], table[b], n)}, ('x',))[0] for c in ('CKV', 'KPE'))
        out[b], bound[b] = ao.attend(q[b], np.concatenate([content, position], axis=-1), content,
                                     np.zeros(H, dtype='int64'), np.full(H, n), SCALE)
    return {'O': out, 'bound': bound}


def initial_outputs(inputs, expected):
    return {'O': bf16_nan((B, H, DC))}


def _random_lengths(rng):
    """Random lengths in [256, 4096] whose sum is 32768 - a little slack."""
    lengths = rng.integers(MIN_LEN, MAX_LEN + 1, size=B).astype('float64') - MIN_LEN
    lengths = MIN_LEN + lengths * (TOKENS - 64 * B - MIN_LEN * B) / max(1.0, lengths.sum())
    return np.clip(np.floor(lengths), MIN_LEN, MAX_LEN).astype('int64')


def _case(rng, lengths, q, latents):
    """Q [B, H, 576] and a paged cache filled from latents(b, n) -> [n, 576] per sequence, random page order,
    -1 past each sequence's pages and garbage elsewhere."""
    lengths = np.asarray(lengths, dtype='int64')
    table = np.full((B, MAXP), -1, dtype='int32')
    order = rng.permutation(P)
    cache = rng.choice(np.float32([-GARBAGE, GARBAGE]), size=(P, PAGE, D))
    start = 0
    for b, n in enumerate(lengths):
        count = -(-n // PAGE)
        table[b, :count] = pages = order[start:start + count]
        start += count
        rows = cache[pages].reshape(-1, D)
        rows[:n] = latents(b, int(n))
        cache[pages] = rows.reshape(count, PAGE, D)
    q_nope, q_pe, ckv, kpe = ao.bf16_inputs(q[..., :DC], q[..., DC:], cache[..., :DC], cache[..., DC:])
    return {'Q_NOPE': q_nope, 'Q_PE': q_pe, 'CKV': ckv, 'KPE': kpe, 'PAGE_TABLE': table,
            'KV_LEN': lengths.astype('int32')}


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    normal = lambda *dims, scale=1.0: rng.standard_normal(size=dims, dtype='float32') * np.float32(scale)
    unit = lambda b, n: normal(n, D)
    yield 'random', _case(rng, _random_lengths(rng), normal(B, H, D), unit)
    yield 'random_peaked', _case(rng, _random_lengths(rng), normal(B, H, D, scale=4),
                                 lambda b, n: normal(n, D, scale=4))
    yield 'random_large', _case(rng, _random_lengths(rng), normal(B, H, D, scale=8),
                                lambda b, n: normal(n, D, scale=8))
    yield 'length_extremes', _case(rng, EXTREME_LENGTHS, normal(B, H, D), unit)

    # Scores rise by 64 / sqrt(192) = 4.6 per position over the last 1024 positions (earlier ones share the
    # lowest score): the newest key dominates at every length.
    def ramp(b, n):
        j = np.maximum(np.arange(n) - max(0, n - 1024), 0)
        k = normal(n, D)
        k[:, 0], k[:, 1] = j // 32, j % 32
        return k
    q = np.zeros((B, H, D), dtype='float32')
    q[:, :, 0], q[:, :, 1] = 32 * 64.0, 64.0
    yield 'newest_key_dominates', _case(rng, _random_lengths(rng), q, ramp)
    # Equal scores: O is the mean of CKV, whose values hold their position and channel; KPE is random.
    q = np.zeros((B, H, D), dtype='float32')
    yield 'uniform_mean', _case(rng, EXTREME_LENGTHS, q, lambda b, n: np.concatenate(
        [(np.arange(n)[:, None] % 1024) / 64.0 + np.arange(DC)[None, :] / 32.0, normal(n, DP)], axis=-1))
    # Each head its own scale, for the per-head softmax.
    scales = np.logspace(-2, 1, H, dtype='float32')[rng.permutation(H)][None, :, None]
    yield 'head_scales', _case(rng, _random_lengths(rng), normal(B, H, D) * scales, lambda b, n: normal(n, D, scale=2))

    # Positional channel c is 1 at one position of the sequence, 0 at the others, and only heads c and c + 64
    # read it: each has one key 18 above the rest, found through that channel alone. Channels
    # 0-5 mark the first position, the edges of a middle page and of the last page, and the newest position.
    def marks(b, n):
        middle, last = PAGE * (n // PAGE // 2), PAGE * ((n - 1) // PAGE)
        at = rng.choice(n, size=DP, replace=False)
        at[:6] = 0, middle - 1, middle, last - 1, last, n - 1
        k = normal(n, D, scale=0.125)
        k[:, DC:] = 0.0
        k[at, DC + np.arange(DP)] = 1.0
        return k
    q = normal(B, H, D, scale=0.25)
    q[:, :, DC:] = 0.0
    q[:, np.arange(H), DC + np.arange(H) % DP] = 256.0
    yield 'positional_key_dominates', _case(rng, MARKED_LENGTHS, q, marks)
    # Every score near -16 * 576 / sqrt(192): a running maximum that starts at 0 instead of -inf underflows.
    # The workers time the candidate on this last case: only its values and page order are seeded.
    yield 'negative_scores', _case(rng, TIMED_LENGTHS, 4 + normal(B, H, D, scale=0.5),
                                   lambda b, n: -4 - normal(n, D, scale=0.5))


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Lengths at the bounds and page edges; positive, negative, peaked
    and plain scores by head (attention_oracle.mixed_queries), in every second sequence without the keys' offset."""
    rng = np.random.default_rng(0)
    normal = lambda *dims: rng.standard_normal(size=dims, dtype='float32')
    newest = lambda n: (np.arange(n) == n - 1)[:, None]
    return 'mixed', _case(rng, EXTREME_LENGTHS, ao.mixed_queries(normal(B, H, D)),
                          lambda b, n: b % 2 * (2 + 0.2 * newest(n)) + normal(n, D))


def assess(before, after, expected):
    ok, report = ao.output_check(after['O'], expected['O'], expected['bound'])
    inputs_unchanged = ao.unchanged(before, after, INPUTS)
    return {'ok': bool(ok.all() and inputs_unchanged), 'failed_elements': int((~ok).sum()),
            'finite_complete': bool(np.isfinite(np.asarray(after['O'], dtype='float64')).all()),
            'inputs_unchanged': inputs_unchanged, **report}


def torch_reference(Q_NOPE, Q_PE, CKV, KPE, PAGE_TABLE, KV_LEN, O):
    """Torch float32 attention per sequence over its gathered pages, BF16 output (timing baseline and
    cross-check)."""
    import torch
    out = torch.empty((B, H, DC), dtype=torch.float32, device=Q_NOPE.device)
    q = torch.cat([Q_NOPE, Q_PE], dim=-1).float()
    lengths = KV_LEN.tolist()
    for b in range(B):
        n = lengths[b]
        pages = PAGE_TABLE[b, :(n + PAGE - 1) // PAGE].long()
        value = CKV[pages].reshape(-1, DC)[:n].float()
        key = torch.cat([value, KPE[pages].reshape(-1, DP)[:n].float()], dim=-1)
        out[b] = torch.softmax((q[b] @ key.T) * SCALE, dim=-1) @ value
    return {'O': out.to(torch.bfloat16)}
