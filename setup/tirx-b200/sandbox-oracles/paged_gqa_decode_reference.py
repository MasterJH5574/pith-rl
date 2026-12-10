import numpy as np
import attention_oracle as ao
from oracle_common import bf16_nan
B, HQ, HKV, D, PAGE = (16, 16, 4, 256, 64)
GROUP = HQ // HKV
MAXP = 64
P = 576
MIN_LEN, MAX_LEN, TOKENS = (256, 4096, 32768)
SCALE = D ** (-0.5)
BUFFERS = (('Q', (B, HQ, D), 'bfloat16', 'input'), ('K_CACHE', (P, PAGE, HKV, D), 'bfloat16', 'input'), ('V_CACHE', (P, PAGE, HKV, D), 'bfloat16', 'input'), ('PAGE_TABLE', (B, MAXP), 'int32', 'input'), ('KV_LEN', (B,), 'int32', 'input'), ('O', (B, HQ, D), 'bfloat16', 'output'))
INPUTS = tuple((name for name, *_ in BUFFERS[:-1]))
GARBAGE = 1024.0

def check_layout(table, lengths):
    table, lengths = (np.asarray(table, dtype='int64'), np.asarray(lengths, dtype='int64'))
    if ((lengths < MIN_LEN) | (lengths > MAX_LEN)).any() or lengths.sum() > TOKENS:
        raise ValueError(f'KV_LEN must lie in [{MIN_LEN}, {MAX_LEN}] and sum to at most {TOKENS}')
    used = np.arange(MAXP)[None, :] < -(-lengths // PAGE)[:, None]
    if (table[~used] != -1).any() or ((table[used] < 0) | (table[used] >= P)).any():
        raise ValueError('PAGE_TABLE holds a page in [0, P) for each used slot and -1 elsewhere')
    if len(np.unique(table[used])) != used.sum():
        raise ValueError('PAGE_TABLE pages must be distinct')
    return used

def gather(cache, table, length):
    pages = table[:-(-length // PAGE)]
    return cache[pages].reshape(-1, HKV, D)[:length]

def reference(inputs):
    q = ao.check_inputs(inputs, ('Q',))[0]
    table, lengths = (inputs['PAGE_TABLE'], inputs['KV_LEN'])
    check_layout(table, lengths)
    out = np.empty((B, HQ, D))
    bound = np.empty((B, HQ, D))
    for b in range(B):
        n = int(lengths[b])
        k, v = (ao.check_inputs({'x': gather(inputs[c], table[b], n)}, ('x',))[0] for c in ('K_CACHE', 'V_CACHE'))
        for g in range(HKV):
            heads = slice(g * GROUP, (g + 1) * GROUP)
            lo, hi = (np.zeros(GROUP, dtype='int64'), np.full(GROUP, n))
            out[b, heads], bound[b, heads] = ao.attend(q[b, heads], k[:, g], v[:, g], lo, hi, SCALE)
    return {'O': out, 'bound': bound}

def initial_outputs(inputs, expected):
    return {'O': bf16_nan((B, HQ, D))}

def _lengths(rng, kind):
    if kind == 'extremes':
        return np.array([256, 4096, 257, 4095, 300, 320, 319, 4033, 1000, 256, 4096, 2048, 2049, 511, 512, 513])
    lengths = rng.integers(MIN_LEN, MAX_LEN + 1, size=B).astype('float64')
    lengths = MIN_LEN + (lengths - MIN_LEN) * (TOKENS - 64 * B - MIN_LEN * B) / max(1.0, (lengths - MIN_LEN).sum())
    return np.clip(np.floor(lengths), MIN_LEN, MAX_LEN).astype('int64')

def _case(rng, lengths, q, kv_values):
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

def numsim_case():
    seed = 0
    rng = np.random.default_rng(seed)
    normal = lambda *dims, scale=1.0: rng.standard_normal(size=dims, dtype='float32') * np.float32(scale)
    unit = lambda n: (normal(n, 4, 256), normal(n, 4, 256))
    return ('random', _case(rng, _lengths(rng, 'random'), normal(16, 16, 256), unit))

def assess(before, after, expected):
    ok, report = ao.output_check(after['O'], expected['O'], expected['bound'])
    inputs_unchanged = ao.unchanged(before, after, INPUTS)
    return {'ok': bool(ok.all() and inputs_unchanged), 'failed_elements': int((~ok).sum()), 'finite_complete': bool(np.isfinite(np.asarray(after['O'], dtype='float64')).all()), 'inputs_unchanged': inputs_unchanged, **report}
