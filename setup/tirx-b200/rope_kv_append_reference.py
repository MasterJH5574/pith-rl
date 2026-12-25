"""Independent CPU oracle and cases for rotary embedding of new keys and their append to a paged KV cache.

B = 32 sequences append their new tokens (one decode token up to a long prefill chunk) to a KV cache of 64-token
pages, FlashInfer's NHD paged layout, for HKV = 8 key/value heads of D = 128 (Llama-3-8B's):

    K_NEW, V_NEW  bfloat16 [T, HKV, D]          T = 8192 packed new tokens
    ROPE          float32 [MAXL, D/2, 2]        MAXL = 4096: (cos, sin) of position p and frequency i
    OFFSETS       int32 [B + 1]                 tokens OFFSETS[b] .. OFFSETS[b+1] - 1 belong to sequence b
    POS           int32 [B]                     the position of the first new token: the cached length so far
    PAGE_TABLE    int32 [B, MAXP]               MAXP = 64: page of positions 64 i .. 64 i + 63, or -1
    KV_CACHE      bfloat16 [2, P, PAGE, HKV, D] P = 512 pages; [0] keys, [1] values, updated in place

New token t of sequence b has position p = POS[b] + t - OFFSETS[b]. In row p % 64 of page PAGE_TABLE[b, p // 64]
the value is V_NEW[t] bit for bit, and the key is K_NEW[t] rotated (Llama's rotate_half pairs, i < 64):

    key[i]      = k[i] cos[p, i] - k[i + 64] sin[p, i]
    key[i + 64] = k[i + 64] cos[p, i] + k[i] sin[p, i]

Nothing else in the cache changes: the older positions, the rest of the last page, other pages. Sequences may
append nothing. Tokens from OFFSETS[B] on are padding, and belong nowhere.

A key may be off by one rounding to bfloat16 (half its spacing at the exact value) plus RELATIVE = 2^-20 of
|k[i] cos| + |k[i + 64] sin| for FP32 arithmetic in any order, fused or not (2^-22 at most).
"""
import numpy as np

from oracle_common import BF16, MIN_NORMAL, bf16_rne, bf16_ulp, finite, same_bits

B, T, HKV, D, PAGE, P, MAXP = 32, 8192, 8, 128, 64, 512, 64
MAXL = MAXP * PAGE
HALF = D // 2
RELATIVE = 2.0**-20
THETA = 500000.0
TASK_ID = f'rope_kv_append_bf16_b200_{B}_{T}_{HKV}_{D}_p{PAGE}_v1'
ENTRY = 'rope_kv_append'
BUFFERS = (('K_NEW', (T, HKV, D), 'bfloat16', 'input'), ('V_NEW', (T, HKV, D), 'bfloat16', 'input'),
           ('ROPE', (MAXL, HALF, 2), 'float32', 'input'), ('OFFSETS', (B + 1,), 'int32', 'input'),
           ('POS', (B,), 'int32', 'input'), ('PAGE_TABLE', (B, MAXP), 'int32', 'input'),
           ('KV_CACHE', (2, P, PAGE, HKV, D), 'bfloat16', 'inout'))
SHAPE = {'B': B, 'new_tokens': T, 'HKV': HKV, 'D': D, 'page': PAGE, 'pages': P, 'max_pages_per_sequence': MAXP,
         'layout': 'NHD paged, keys then values', 'rotation': 'pairs (i, i + D/2)'}
TOLERANCE = ('new keys: half the bfloat16 spacing + 2^-20 x (|k cos| + |k sin|); new values and every other cache '
             'element bit-identical; inputs bit-identical')
# The timed case (the last): new tokens and cached length of each sequence, the same for every seed.
TIMED_NEW = (512, 1, 300, 1, 129, 1023, 64, 1, 700, 2, 1, 333, 1, 600, 48, 1,
             1000, 1, 1, 450, 17, 1, 820, 1, 256, 1, 511, 1, 900, 1, 513, 1)
TIMED_POS = (0, 1531, 64, 2047, 511, 100, 0, 777, 1300, 63, 3000, 0, 130, 896, 1, 420,
             0, 1999, 64, 250, 1024, 5, 640, 300, 0, 2500, 65, 88, 0, 1200, 31, 2)


def targets(inputs):
    """(sequence, page, row, position) of every new token; raise unless the integers follow the contract."""
    offsets, pos, table = (np.asarray(inputs[n], dtype='int64') for n in ('OFFSETS', 'POS', 'PAGE_TABLE'))
    new = np.diff(offsets)
    if offsets[0] != 0 or (new < 0).any() or offsets[-1] > T:
        raise ValueError(f'OFFSETS must start at 0, not decrease and end at {T} at most')
    if (pos < 0).any() or (pos + new > MAXL).any():
        raise ValueError(f'Every sequence must stay within {MAXL} positions')
    used = np.arange(MAXP)[None, :] < -(-(pos + new) // PAGE)[:, None]
    pages = table[used]
    if (table[~used] != -1).any() or ((pages < 0) | (pages >= P)).any() or len(np.unique(pages)) != len(pages):
        raise ValueError('PAGE_TABLE must hold a distinct page for each used slot and -1 elsewhere')
    sequence = np.repeat(np.arange(B), new)
    position = pos[sequence] + np.arange(offsets[-1]) - offsets[sequence]
    return sequence, table[sequence, position // PAGE], position % PAGE, position


def reference(inputs):
    """{'KV_CACHE': the cache afterwards, the new keys rounded from float64; 'keys', 'bound': float64
    [new tokens, HKV, D]; 'page', 'row': where the new tokens go}."""
    finite(inputs['ROPE'])
    if not all(np.isfinite(inputs[n]).all() for n in ('K_NEW', 'V_NEW', 'KV_CACHE')):
        raise ValueError('Non-finite inputs are outside the task contract')
    _, page, row, position = targets(inputs)
    k = inputs['K_NEW'][:len(page)].astype('float64')
    cos, sin = (inputs['ROPE'][position, None, :, i].astype('float64') for i in (0, 1))
    low, high = k[..., :HALF], k[..., HALF:]
    keys = np.concatenate([low * cos - high * sin, high * cos + low * sin], axis=-1)
    size = np.concatenate([abs(low * cos) + abs(high * sin), abs(high * cos) + abs(low * sin)], axis=-1)
    cache = inputs['KV_CACHE'].copy()
    cache[0, page, row], cache[1, page, row] = bf16_rne(keys), inputs['V_NEW'][:len(page)]
    return {'KV_CACHE': cache, 'keys': keys, 'bound': bf16_ulp(keys) / 2 + RELATIVE * size + MIN_NORMAL,
            'page': page, 'row': row}


def initial_outputs(inputs, expected):
    return {}


def rope(theta=THETA):
    """FP32 (cos, sin) of position x theta^(-2 i / D), rounded from float64."""
    angle = np.arange(MAXL)[:, None] * theta ** (-2.0 * np.arange(HALF) / D)
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1).astype('float32')


def _normal(rng, shape, scale=1.0):
    return (rng.standard_normal(size=shape, dtype='float32') * np.float32(scale)).astype(BF16)


def _case(rng, new, pos, k=None, v=None):
    """A case with these new and cached lengths: pages in random order, normal values everywhere else."""
    new, pos = (np.asarray(x, dtype='int64') for x in (new, pos))
    offsets = np.append(0, np.cumsum(new))
    table = np.full((B, MAXP), -1, dtype='int32')
    pages, start = rng.permutation(P), 0
    for b, count in enumerate(-(-(pos + new) // PAGE)):
        table[b, :count] = pages[start:start + count]
        start += count
    # The cache's old contents repeat a block whose length no axis divides.
    cache = np.resize(_normal(rng, 1000003, 2.0), (2, P, PAGE, HKV, D))
    return {'K_NEW': _normal(rng, (T, HKV, D)) if k is None else k,
            'V_NEW': _normal(rng, (T, HKV, D)) if v is None else v, 'ROPE': rope(),
            'OFFSETS': offsets.astype('int32'), 'POS': pos.astype('int32'), 'PAGE_TABLE': table, 'KV_CACHE': cache}


def _split(rng, total, parts, most):
    """`parts` random lengths in 0 .. most that sum to `total`."""
    lengths = np.floor(rng.dirichlet(np.ones(parts)) * total).astype('int64').clip(0, most)
    while lengths.sum() < total:
        i = rng.integers(parts)
        lengths[i] += min(most - lengths[i], total - lengths.sum())
    return lengths


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    yield 'random_lengths', _case(rng, _split(rng, T, B, 2048), rng.integers(0, 380, size=B))
    # First and last new tokens on, just before and just after a page's end.
    edges = np.array([(n, p) for n in (1, 63, 64, 65) for p in (0, 1, 63, 64, 65, 127, 128, 447)])
    yield 'page_edges', _case(rng, *rng.permutation(edges).T)
    # One token per sequence: most of K_NEW and V_NEW is padding. Some caches are one token short of full.
    pos = rng.integers(0, 640, size=B)
    pos[[3, 17]] = MAXL - 1
    yield 'decode_step', _case(rng, np.ones(B, dtype='int64'), pos)
    # Sequences without new tokens, the first and the last ones among them, and padding at the end.
    new = np.where(np.isin(np.arange(B), (0, 1, 5, 6, 7, 20, 30, 31)), 0, rng.integers(1, 300, size=B))
    yield 'empty_sequences', _case(rng, new, rng.integers(0, 640, size=B))
    # One new token in all, for a sequence in the middle.
    yield 'one_new_token', _case(rng, (np.arange(B) == 13).astype('int64'), rng.integers(0, 640, size=B))
    # Two sequences fill their caches from the first position to the last. One is the last sequence, which gets only its
    # first pages in the other cases: past its row of PAGE_TABLE the buffer ends.
    yield 'full_sequences', _case(rng, np.where(np.isin(np.arange(B), (4, B - 1)), MAXL, 0),
                                  np.where(np.isin(np.arange(B), (4, B - 1)), 0, rng.integers(0, 640, size=B)))
    # Magnitudes from 2^-20 to 2^20 and pairs whose rotation nearly cancels.
    exponents = rng.integers(-20, 21, size=(T, HKV, D)).astype('float32')
    k = _normal(rng, (T, HKV, D)).astype('float32') * np.exp2(exponents)
    k[::2, :, HALF:] = k[::2, :, :HALF] * rng.choice(np.array([1, 1.0078125, -1], dtype='float32'), size=(T // 2, HKV, HALF))
    yield 'magnitudes', _case(rng, _split(rng, T, B, 1024), rng.integers(0, 380, size=B), k=k.astype(BF16))
    # The workers time the candidate on the last case: its lengths are the same for every seed.
    yield 'random', _case(rng, TIMED_NEW, TIMED_POS)


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). The timed lengths, but sequences 3 and B - 2 get no new token,
    and the last one gets the tokens of B - 2 and uses its whole row of PAGE_TABLE: a read past it leaves the buffer.
    K_NEW and V_NEW end in one row of padding (a read of two rows past the last token leaves the buffer), and the last sequence ends as many positions before MAXL: padding appended to it
    changes the cache. Sequence 10 fills its cache to the last position; 25 is shorter, for the pages. Sequence 5 appends
    more than 2048 tokens (a kernel of 5498018.801 episode 14 took no more), and 8 and 22 fewer, for the total.
    empty_sequences has empty sequences at the end."""
    new, pos = np.array(TIMED_NEW), np.array(TIMED_POS)
    new[-1], new[[3, B - 2]] = new[B - 2], 0
    new[[5, 8, 22]] = 2100, 442, 2
    pos[-1] = MAXL - (T - new.sum()) - new[-1]
    pos[10], pos[25] = MAXL - new[10], 1476
    return 'mixed', _case(np.random.default_rng(0), new, pos)


def assess(before, after, expected):
    """New keys within their bound; every other element of the cache bit-identical to the expected one."""
    out, ref, page, row = after['KV_CACHE'], expected['KV_CACHE'], expected['page'], expected['row']
    ok = out.view('uint16') == ref.view('uint16')
    keys = out[0, page, row].astype('float64')
    with np.errstate(invalid='ignore'):
        error = np.abs(keys - expected['keys']) / expected['bound']
    failed_values = int((~ok[1, page, row]).sum())
    ok[0, page, row] = error <= 1
    failed_keys = int((~ok[0, page, row]).sum())
    failed = int((~ok).sum())
    unchanged = all(same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input')
    return {'ok': bool(failed == 0 and unchanged), 'failed_elements': failed, 'failed_new_keys': failed_keys,
            'failed_new_values': failed_values, 'failed_other_elements': failed - failed_keys - failed_values,
            'inputs_unchanged': unchanged, 'finite_complete': bool(np.isfinite(keys).all()),
            'max_error_to_bound': float(error.max(initial=0)) if np.isfinite(error).all() else None}


def torch_reference(K_NEW, V_NEW, ROPE, OFFSETS, POS, PAGE_TABLE, KV_CACHE):
    """Torch FP32: the timing baseline and a cross-check."""
    import torch
    offsets = OFFSETS.long()
    count = int(offsets[-1])
    token = torch.arange(count, device=K_NEW.device)
    sequence = torch.searchsorted(offsets, token, right=True) - 1
    position = POS.long()[sequence] + token - offsets[sequence]
    page, row = PAGE_TABLE.long()[sequence, position // PAGE], position % PAGE
    cos, sin = ROPE[position, None].unbind(-1)
    low, high = K_NEW[:count].float().split(HALF, dim=-1)
    cache = KV_CACHE.clone()
    cache[0, page, row] = torch.cat([low * cos - high * sin, high * cos + low * sin], dim=-1).to(cache.dtype)
    cache[1, page, row] = V_NEW[:count]
    return {'KV_CACHE': cache}
