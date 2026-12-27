"""Independent CPU oracle and cases for a large top-k over rows of different lengths.

B rows of up to S scores. Row b holds SEQ_LEN[b] scores, SCORES[b, :SEQ_LEN[b]]; what follows them is left over from
other uses of the buffer and is no score. OUT[b] is the set of the min(K, SEQ_LEN[b]) largest scores of the row, given
by their positions in increasing order and then -1 up to K entries. Of equal scores the one at the lower position is
the larger, so the set is unique. This is the key selection of a sparse attention, which gathers the chosen keys in
the order of their positions; FlashInfer's top_k_varlen returns the same set in any order.

SCORES is FP32 [B, S], SEQ_LEN int32 [B] in 0 .. S and OUT int32 [B, K]. Every element of SCORES, left over or not, is
finite and 0 or normal, and none is -0.0, so comparing values and comparing bits agree. The answer is exact.
"""
import os

import numpy as np

from oracle_common import MIN_NORMAL, finite, same_bits

B, S, K = 64, 65536, 2048
TASK_ID = f'top_k_varlen_fp32_b200_{B}_{S}_k{K}_v1'
ENTRY = 'top_k_varlen'
BUFFERS = (('SCORES', (B, S), 'float32', 'input'), ('SEQ_LEN', (B,), 'int32', 'input'),
           ('OUT', (B, K), 'int32', 'output'))
SHAPE = {'rows': B, 'row_capacity': S, 'k': K, 'ties': 'the lower position first',
         'out': 'chosen positions in increasing order, then -1'}
TOLERANCE = 'positions exact; inputs bit-identical'
UNWRITTEN = -2  # neither a position nor the -1 that fills a short row

# The lengths of the timed case: 2048 .. 65536 at equal ratios, 1.2 million scores, in a fixed random order.
TIMED_LENGTHS = tuple(int(x) for x in np.random.default_rng(7).permutation(
    np.round(np.exp(np.linspace(np.log(2048), np.log(S), B))).astype(int)))
EDGES = (0, 1, 2, 63, 1023, 2047, 2048, 2049, 2050, 4095, 4097, 32768, 65472, 65533, 65535, 65536)


def reference(inputs):
    """{'OUT': int32 [B, K]}; raise when the inputs break the contract."""
    scores, lengths = np.asarray(inputs['SCORES']), np.asarray(inputs['SEQ_LEN'])
    finite(scores)
    if ((np.abs(scores) < MIN_NORMAL) & (scores.view('int32') != 0)).any():
        raise ValueError('SCORES must be +0 or normal numbers')
    if ((lengths < 0) | (lengths > S)).any():
        raise ValueError(f'SEQ_LEN must lie in [0, {S}]')
    out = np.full((B, K), -1, dtype='int32')
    for b, length in enumerate(lengths):
        x = scores[b, :length]
        if length <= K:
            chosen = np.arange(length)
        else:
            bound = np.partition(x, length - K)[length - K]  # the K-th largest score
            keep = x > bound
            keep[np.flatnonzero(x == bound)[:K - keep.sum()]] = True
            chosen = np.flatnonzero(keep)
        out[b, :len(chosen)] = chosen
    return {'OUT': out}


def initial_outputs(inputs, expected):
    return {'OUT': np.full((B, K), UNWRITTEN, dtype='int32')}


# ---- rows of scores ---------------------------------------------------------------------------

def _normal(rng, n):
    return rng.normal(size=n)


def _ties(rng, n):
    """About 100 distinct values: the K-th largest is shared by many positions."""
    return np.round(rng.normal(size=n) * 16) / 16


def _last_bits(rng, n):
    """n different values that differ only in their 16 last bits."""
    return 1 + rng.permutation(n) * 2.0**-23


def _all_equal(rng, n):
    return np.full(n, rng.choice([-1.5, 0.0, 3.0]))


def _late(rng, n):
    """The largest scores are the last ones, the very largest at the end."""
    x = rng.uniform(-1, 0, size=n)
    x[-min(K, n):] = np.sort(rng.uniform(1, 2, size=min(K, n)))
    return x


def _negative(rng, n):
    return -np.exp(rng.normal(size=n))


def _wide(rng, n):
    """Magnitudes from 2^-126 to 2^126 with both signs, and zeros."""
    x = np.exp2(rng.integers(-126, 127, size=n)) * rng.choice([-1, 0, 1], size=n, p=[0.6, 0.38, 0.02])
    return np.where(x == 0, 0.0, x)


def _early(rng, n):
    """The scores fall along the row, by steps of 7 equal ones: the chosen ones are the first K."""
    return -1.0 * (np.arange(n) // 7)


def _tied_end(rng, n):
    """The last 2 to 5 scores are equal. In a row longer than K the cut falls among them: at least one is chosen and
    at least one is not. In a shorter row all are chosen."""
    ties = min(int(rng.integers(2, 6)), n)
    chosen = rng.integers(max(1, ties - (n - K)), ties) if n > K else ties
    x = rng.uniform(-1, 0, size=n)
    x[rng.permutation(n - ties)[:K - chosen]] += 2
    x[n - ties:] = 0.5
    return x


KINDS = {'normal': _normal, 'ties': _ties, 'last_bits': _last_bits, 'all_equal': _all_equal, 'late': _late,
         'negative': _negative, 'wide': _wide, 'early': _early, 'tied_end': _tied_end}


def _row(rng, length, kind):
    """S scores: a row of this kind and, past its length, the largest finite value, values above and values among its
    scores."""
    rest = np.resize([3.0e38, 1.0e30, 2.0, 0.0], S - length)
    if length:
        rest[4:] = rng.permutation(rest[4:])
    return np.concatenate([KINDS[kind](rng, length) + 0.0, rest])


def _case(rng, lengths, kinds):
    """Rows of these lengths and kinds (repeated as needed)."""
    lengths = np.array(np.resize(lengths, B), dtype='int32')
    scores = np.empty((B, S), dtype='float32')
    for b, length in enumerate(lengths):
        scores[b] = _row(rng, length, kinds[b % len(kinds)])
    return {'SCORES': scores, 'SEQ_LEN': lengths}


def _lengths(rng):
    """Lengths at random, three in four above K."""
    return np.where(np.arange(B) % 4 == 3, rng.integers(0, K + 1, size=B), rng.integers(K + 1, S + 1, size=B))


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    yield 'random_lengths', _case(rng, _lengths(rng), ['normal'])
    yield 'ties_at_the_cut', _case(rng, _lengths(rng), ['ties'])
    yield 'last_bit_differences', _case(rng, _lengths(rng), ['last_bits'])
    yield 'all_equal', _case(rng, _lengths(rng), ['all_equal'])
    yield 'boundary_lengths', _case(rng, rng.permutation(np.resize(EDGES, B)), ['normal', 'ties', 'late'])
    yield 'last_positions', _case(rng, _lengths(rng), ['late'])
    yield 'first_positions', _case(rng, _lengths(rng), ['early'])
    yield 'all_negative', _case(rng, _lengths(rng), ['negative'])
    yield 'wide_magnitudes', _case(rng, _lengths(rng), ['wide'])
    # Random values of its own, so that the other cases of a seed stay as they were. Half of the rows have K+1 .. K+8
    # scores; every second one of these stands before a row of at most K scores.
    own = np.random.default_rng([seed, 1])
    lengths = _lengths(own)
    lengths[::2] = K + 1 + np.arange(B // 2) // 2 % 8
    yield 'ties_at_the_row_end', _case(own, lengths, ['tied_end'])
    # The workers time the candidate on the last case: every seed has these lengths.
    yield 'timed_lengths', _case(rng, TIMED_LENGTHS, ['normal'])


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Every kind of row at random lengths and at the lengths around 0,
    K and S. The last row is full: a read past it leaves the buffer. In four rows the cut falls among equal scores at the
    very end; each stands before a row of at most K scores, whose first entry shows a position too many."""
    rng = np.random.default_rng(0)
    lengths = np.array(_lengths(rng))
    lengths[::4] = rng.permutation(EDGES)
    lengths[-1] = S
    inputs = _case(rng, lengths, [kind for kind in KINDS if kind != 'tied_end'])
    own = np.random.default_rng([0, 1])
    for b, length in zip((18, 22, 34, 38), (K + 2, K + 3, K + 7, S - 1)):  # two of 8 'last_bits' and of 8 'wide' rows
        inputs['SCORES'][b], inputs['SEQ_LEN'][b] = _row(own, length, 'tied_end'), length
    return 'mixed', inputs


def assess(before, after, expected):
    out, ref = np.asarray(after['OUT']), expected['OUT']
    ok = out == ref
    unchanged = all(same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input')
    return {'ok': bool(ok.all() and unchanged), 'failed_elements': int((~ok).sum()),
            'failed_rows': int((~ok).any(axis=1).sum()), 'inputs_unchanged': unchanged}


def _by_threshold(scores, lengths):
    """Torch topk for the K-th largest value, then running counts for the tie rule and the order of the positions."""
    import torch
    inside = torch.arange(S, device=scores.device) < lengths[:, None]
    x = scores.masked_fill(~inside, -torch.inf)
    bound = x.topk(K, dim=1, sorted=False).values.amin(dim=1, keepdim=True)
    above, equal = x > bound, (x == bound) & inside
    keep = above | (equal & (equal.cumsum(dim=1) <= K - above.sum(dim=1, keepdim=True)))
    # Each chosen position goes to its rank; the others go to a column that is cut off.
    place = torch.where(keep, keep.cumsum(dim=1) - 1, K)
    positions = torch.arange(S, device=x.device, dtype=torch.int32).expand(B, S)
    out = torch.full((B, K + 1), -1, dtype=torch.int32, device=x.device).scatter_(1, place, positions)
    return out[:, :K]


_compiled = []  # _by_threshold under torch.compile, from the second call on a GPU on


def torch_reference(SCORES, SEQ_LEN, OUT):
    """The timing baseline and a cross-check. The first call on a GPU runs without the compiler, so the cross-check of a
    wrong kernel does not wait for it; the timer's untimed launches make the second, which compiles."""
    import torch
    select = _by_threshold
    if SCORES.is_cuda:
        if _compiled:
            select = _compiled[0]
        else:
            os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', '/tmp/torchinductor')
            _compiled.append(torch.compile(_by_threshold))
    return {'OUT': select(SCORES, SEQ_LEN)}
