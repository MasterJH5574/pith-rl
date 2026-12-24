"""Independent CPU oracle and cases for top-k / top-p sampling from probabilities.

B rows of V token probabilities. Per row b, with p = PROBS[b], k = TOP_K[b], q = TOP_P[b], u = U[b]:

    A       the tokens with p >= the k-th largest value of p, so every token tied with it is in A
    kept    A when q = 1; otherwise the tokens with p >= v, where v is the largest value for which the tokens
            with p >= v hold at least q x the mass of A (again with all ties)
    token   the first token, in the order of the vocabulary, at which the running sum of the kept
            probabilities exceeds u x the mass of the kept tokens

This is top-k, then top-p over the renormalized rest, as in vLLM and in FlashInfer's top_k_first, except that
ties are kept, which makes the answer independent of how a kernel orders them. PROBS is FP32 [B, V], TOP_K int32
[B] in 1 .. V, TOP_P FP32 [B] in (0, 1], U FP32 [B] in [0, 1). OUT is int32 [B, 2]: the token and the number of
kept tokens. Probabilities are 0 (many may be) or normal positive numbers, and a row sums to 1 within 2^-10.

Both integers must be exact. So that rounding never decides them, reference() refuses inputs in which a mass
that is compared with q or u, as a share of its total, comes within MARGIN = 2^-12 of it. Sums by threads,
blocks or a tree, in FP32 or in 32-bit fixed point, are off by far less. Values are compared as they are: a
kernel that ranks rounded probabilities (BF16, FP16) merges tokens that differ in their last bit.
"""
import numpy as np

from oracle_common import MIN_NORMAL, finite, same_bits

B, V = 64, 32000
MARGIN = 2.0**-12
SUM_ERROR = 2.0**-10
TASK_ID = f'top_k_top_p_fp32_b200_{B}_{V}_v1'
ENTRY = 'top_k_top_p'
BUFFERS = (('PROBS', (B, V), 'float32', 'input'), ('TOP_K', (B,), 'int32', 'input'),
           ('TOP_P', (B,), 'float32', 'input'), ('U', (B,), 'float32', 'input'), ('OUT', (B, 2), 'int32', 'output'))
SHAPE = {'rows': B, 'vocabulary': V, 'order': 'top-k, then top-p of the rest, ties kept',
         'out': 'OUT[b,0] token, OUT[b,1] number of kept tokens'}
TOLERANCE = ('token and kept count exact (every mass that decides one is at least 2^-12 of its total away from '
             'the bound); inputs bit-identical')


class _Row:
    """One row of probabilities, in float64 and sorted once."""

    def __init__(self, p):
        self.p = np.asarray(p, dtype='float64')
        self.ranked = np.sort(self.p)[::-1]

    def top_k(self, k):
        """The size of A, and for each of its distinct values v: the count of p >= v and its share of A's mass."""
        size = int(np.searchsorted(-self.ranked, -self.ranked[k - 1], side='right'))
        top = self.ranked[:size]
        ends = np.append(np.flatnonzero(top[1:] != top[:-1]), size - 1)
        running = np.cumsum(top)
        return size, ends + 1, running[ends] / running[-1]

    def draws(self, kept):
        """The running share of the kept mass over the vocabulary, for the `kept` largest tokens (ties included)."""
        running = np.cumsum(np.where(self.p >= self.ranked[kept - 1], self.p, 0.0))
        return running / running[-1]


def _first(shares, bound, strict):
    """(index of the first share >= bound, or > bound if strict; the distance of the nearest share to the bound).
    An empty sum, 0 in any arithmetic, is no share."""
    at = np.searchsorted(shares, bound, side='right' if strict else 'left')
    before = np.where(at > 0, shares[np.maximum(at, 1) - 1], 0.0)
    after = shares[np.minimum(at, len(shares) - 1)]
    return at, np.minimum(np.abs(after - bound), np.where(before > 0, np.abs(bound - before), np.inf))


def reference(inputs):
    """{'OUT': int32 [B, 2]}; raise when the inputs break the contract."""
    probs, ks, qs, us = (np.asarray(inputs[n]) for n in ('PROBS', 'TOP_K', 'TOP_P', 'U'))
    finite(probs, qs, us)
    if ((probs > 0) & (probs < MIN_NORMAL)).any():
        raise ValueError('PROBS must not be subnormal')
    if np.signbit(probs).any() or (np.abs(probs.sum(axis=1, dtype='float64') - 1) > SUM_ERROR).any():
        raise ValueError('PROBS must not be negative and every row must sum to 1')
    if ((ks < 1) | (ks > V)).any() or ((qs <= 0) | (qs > 1)).any() or ((us < 0) | (us >= 1)).any():
        raise ValueError('TOP_K must lie in [1, V], TOP_P in (0, 1] and U in [0, 1)')
    out = np.empty((B, 2), dtype='int32')
    for b in range(B):
        row = _Row(probs[b])
        kept, counts, shares = row.top_k(int(ks[b]))
        distance = np.inf
        if qs[b] < 1:
            at, distance = _first(shares, float(qs[b]), strict=False)
            kept = int(counts[at])
        token, drawn = _first(row.draws(kept), float(us[b]), strict=True)
        if min(distance, drawn) < MARGIN:
            raise ValueError(f'Row {b}: rounding could decide the kept tokens or the draw')
        out[b] = token, kept
    return {'OUT': out}


def initial_outputs(inputs, expected):
    return {'OUT': np.full((B, 2), -1, dtype='int32')}


def _case(rng, probs, ks, qs, us=None):
    """A case with these filters. A TOP_P or U whose choice would depend on rounding is replaced: TOP_P by the
    nearest of some values around it, U (random unless given) by another random value."""
    probs = np.ascontiguousarray(probs, dtype='float32')
    ks, qs = (np.array(np.broadcast_to(x, B), dtype=t) for x, t in ((ks, 'int32'), (qs, 'float32')))
    us = rng.random(B).astype('float32') if us is None else np.array(np.broadcast_to(us, B), dtype='float32')
    for b in range(B):
        row = _Row(probs[b])
        kept, counts, shares = row.top_k(int(ks[b]))
        if qs[b] < 1:
            tries = np.clip(qs[b] + np.linspace(0, 0.2, 400) * np.tile([1, -1], 200), 0.005, 0.995).astype('float32')
            at, distance = _first(shares, tries.astype('float64'), strict=False)
            good = int(np.argmax(distance >= 1.01 * MARGIN))
            qs[b], kept = tries[good], int(counts[at[good]])
        tries = np.append(us[b], rng.random(4000)).astype('float32')
        tries = tries[tries < 1]
        us[b] = tries[np.argmax(_first(row.draws(kept), tries.astype('float64'), strict=True)[1] >= 1.01 * MARGIN)]
    return {'PROBS': probs, 'TOP_K': ks, 'TOP_P': qs, 'U': us}


def _shuffled(rng, weights):
    """Rows of weights normalized to sum 1 (FP32), each in a random order of the vocabulary."""
    weights = np.asarray(weights, dtype='float64')
    rows = (weights / weights.sum(axis=1, keepdims=True)).astype('float32')
    return np.stack([rng.permutation(row) for row in rows])


def _language_model(rng):
    """Rows whose probabilities fall as rank^-s, with s from 1.5 to 2.2 and some noise."""
    s = rng.uniform(1.5, 2.2, size=(B, 1))
    return _shuffled(rng, np.arange(1, V + 1) ** -s * np.exp(rng.normal(size=(B, V)) * 0.2))


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    yield 'random_filters', _case(rng, _language_model(rng), rng.choice([1, 2, 5, 20, 50, 200, 1000, V], size=B),
                                  rng.choice([0.1, 0.5, 0.8, 0.9, 0.95, 1.0], size=B))
    # Whole blocks of equal probabilities: the k-th largest and the top-p bound fall inside them.
    levels = np.repeat([32, 8, 4, 1], [8, 24, 48, 64])
    weights = np.concatenate([levels, np.full(V - len(levels), 8 / V)])
    yield 'ties', _case(rng, _shuffled(rng, np.tile(weights, (B, 1))), rng.integers(1, 200, size=B),
                        rng.choice([0.3, 0.6, 0.9, 1.0], size=B))
    # The first 64 differ only in their last bits.
    near = np.concatenate([(2.0**-6 * (1 - 2.0**-4)) * (1 + np.arange(64) * 2.0**-23), np.zeros(V - 64)])
    near[64:1064] = (1 - near[:64].sum()) / 1000
    yield 'last_bit_differences', _case(rng, np.stack([rng.permutation(near) for _ in range(B)]),
                                        rng.integers(1, 64, size=B), rng.choice([0.5, 1.0], size=B))
    # Nearly equal large tokens and a small k: top-p counts the mass that top-k left, not the whole row.
    # u is 0 in half of the rows: the draw is the first kept token, not token 0.
    flat = np.concatenate([1 + np.linspace(0, 0.2, 40), np.full(V - 40, 4 / V)])
    yield 'top_p_of_the_rest', _case(rng, _shuffled(rng, np.tile(flat, (B, 1))), rng.integers(8, 24, size=B),
                                     rng.uniform(0.3, 0.7, size=B), np.where(np.arange(B) % 2, 0, rng.random(B)))
    # No filter: all tokens are kept, those of probability 0 included.
    probs = _language_model(rng)
    probs[:, rng.permutation(V)[:V // 2]] = 0
    probs = (probs / probs.sum(axis=1, keepdims=True, dtype='float64')).astype('float32')
    yield 'no_filter', _case(rng, probs, V, 1.0)
    # Fewer than k tokens have a probability above 0: with top-p those of probability 0 go, without it they stay.
    weights = np.zeros((B, V))
    weights[:, :100] = rng.uniform(1, 2, size=(B, 100))
    yield 'k_above_the_support', _case(rng, _shuffled(rng, weights), rng.integers(101, 2000, size=B),
                                       np.where(np.arange(B) % 2, 1.0, 0.7))
    # One token is kept: k = 1 in half of the rows, a tiny top-p in the others.
    yield 'one_token', _case(rng, _language_model(rng), np.where(np.arange(B) % 2, 1, V),
                             np.where(np.arange(B) % 2, 1.0, 0.01))
    # The draw falls on the first, the last or a middle token of the vocabulary; u is 0 or close to 1 in some rows.
    probs = _language_model(rng) * 0.25
    probs[:, [0, 1, V // 2 - 1, V // 2, V - 1]] = np.array([0.2, 0.05, 0.1, 0.2, 0.2], dtype='float32')
    probs = (probs / probs.sum(axis=1, keepdims=True, dtype='float64')).astype('float32')
    yield 'ends_of_the_vocabulary', _case(rng, probs, rng.choice([5, 50, V], size=B), 1.0,
                                          np.resize([0.0, 0.1, 0.5, 0.9995, 0.9], B))
    # The workers time the candidate on the last case: the filters of every seed are these.
    yield 'random', _case(rng, _language_model(rng), np.resize([50, V, 20, 1000, 40, V, 100, 1], B),
                          np.resize([0.9, 0.95, 1.0, 0.8, 0.95, 0.9, 0.5, 1.0, 0.7], B))


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Rows with few distinct probabilities (ties at both bounds), with
    half of the tokens at 0, without a filter, with U = 0, rows that draw the last token of the vocabulary, and rows with
    64 consecutive FP32 values around the bounds."""
    rng = np.random.default_rng(0)
    probs = _language_model(rng).astype('float64')
    probs[::2] = np.exp2(np.floor(2 * np.log2(probs[::2])) / 2)
    for row in probs[::4]:
        row[rng.permutation(V)[:V // 2]] = 0
    probs[3::8, -1] = 4 * probs[3::8].max(axis=1)
    ks = np.resize([50, 1000, 20, V, 40, V, 100, 1], B)
    qs = np.resize([0.9, 0.95, 1.0, 0.8, 0.95, 0.9, 0.5, 1.0, 0.7], B)
    ks[4::16], qs[4::16], qs[1::8], qs[3::8] = V, 1, 1, 1
    us = rng.random(B)
    us[2::8], us[3::8] = 0, 0.9995
    probs = (probs / probs.sum(axis=1, keepdims=True)).astype('float32')
    near = np.float32(0.9 / 64).view('int32') + np.arange(64, dtype='int32')
    for b in range(7, B, 8):
        probs[b] *= np.float32(0.1)
        tokens = rng.permutation(V)
        probs[b, tokens[:64]] = (near + b // 16 % 2).view('float32')
        ks[b], qs[b] = rng.integers(20, 60), 1 if b % 32 == 7 else rng.uniform(0.3, 0.7)
        if b % 16 == 15:
            probs[b, tokens[V // 2:]], ks[b] = 0, V
            probs[b, tokens[64]] += 1 - probs[b].sum(dtype='float64')
    return 'mixed', _case(rng, probs, ks, qs, us)


def assess(before, after, expected):
    out, ref = np.asarray(after['OUT']), expected['OUT']
    ok = out == ref
    unchanged = all(same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input')
    return {'ok': bool(ok.all() and unchanged), 'failed_elements': int((~ok).sum()),
            'failed_tokens': int((~ok[:, 0]).sum()), 'failed_counts': int((~ok[:, 1]).sum()),
            'inputs_unchanged': unchanged}


def torch_reference(PROBS, TOP_K, TOP_P, U, OUT):
    """Torch FP32 sort and running sums: the timing baseline and a cross-check."""
    import torch
    ranked = PROBS.sort(dim=1, descending=True).values
    value = ranked.gather(1, TOP_K[:, None].long() - 1)
    running = torch.where(ranked >= value, ranked, 0).cumsum(dim=1)
    at = torch.searchsorted(running, TOP_P[:, None] * running[:, -1:]).clamp(max=V - 1)
    value = torch.where(TOP_P[:, None] < 1, ranked.gather(1, at), value)
    kept = PROBS >= value
    running = torch.where(kept, PROBS, 0).cumsum(dim=1)
    token = torch.searchsorted(running, U[:, None] * running[:, -1:], right=True)
    return {'OUT': torch.cat([token, kept.sum(dim=1, keepdim=True)], dim=1).to(torch.int32)}
