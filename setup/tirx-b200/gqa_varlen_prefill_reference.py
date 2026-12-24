"""Independent CPU oracle and cases for causal GQA prefill over packed variable-length sequences,
head dimension 128.

NS = 7 sequences share TT = 2048 rows: sequence n holds rows CU_SEQLENS[n] .. CU_SEQLENS[n + 1] - 1,
with 0 = CU_SEQLENS[0] <= ... <= CU_SEQLENS[7] = 2048; a sequence may be empty. HQ = 32 query heads,
HKV = 8 key/value heads, D = 128. Q and O are BF16 [TT, HQ, D], K and V are BF16 [TT, HKV, D]
(FlashInfer's ragged NHD layout, with the same offsets for queries and keys). Query head h reads
key/value head g = h // 4. Row i of sequence n attends CU_SEQLENS[n] <= j <= i:

    O[i, h] = sum_j softmax_j(Q[i, h] . K[j, g] / sqrt(D)) V[j, g],

accumulated in float32 and stored as BF16. The float64 reference and the accepted error are
attention_oracle.attend (TOLERANCE_RULE). Every input is bit-identical afterwards; O starts as NaN.
Inputs are finite.
"""
import numpy as np

import attention_oracle as ao
from oracle_common import bf16_nan

NS, TT, HQ, HKV, D = 7, 2048, 32, 8, 128
GROUP = HQ // HKV
SCALE = D ** -0.5
PACKED = (TT, HQ, HKV, D, TT)  # attention_oracle's prefill shape, as if the rows were one sequence
# Sequence lengths of the timed case (cases() yields it last), the same for every seed, so every timing is
# of the same work.
TIMED_LENGTHS = (300, 1, 1024, 129, 17, 449, 128)
# Boundaries on, one before and one after multiples of 64 and 128.
EDGE_LENGTHS = (127, 129, 1, 255, 257, 64, 1215)
EMPTY_LENGTHS = (0, 1, 0, 0, 2046, 1, 0)
MIXED_LENGTHS = (300, 1, 1024, 0, 146, 449, 128)  # of the NumSim case
TASK_ID = 'gqa_varlen_prefill_bf16_b200_7_2048_32_8_128_v1'
ENTRY = 'gqa_varlen_prefill'
BUFFERS = (('Q', (TT, HQ, D), 'bfloat16', 'input'), ('K', (TT, HKV, D), 'bfloat16', 'input'),
           ('V', (TT, HKV, D), 'bfloat16', 'input'), ('CU_SEQLENS', (NS + 1,), 'int32', 'input'),
           ('O', (TT, HQ, D), 'bfloat16', 'output'))
INPUTS = tuple(name for name, *_ in BUFFERS[:-1])
SHAPE = {'sequences': NS, 'tokens': TT, 'HQ': HQ, 'HKV': HKV, 'D': D, 'causal': True, 'scale': SCALE,
         'layout': 'NHD packed', 'kv_head': 'h // (HQ / HKV)'}
TOLERANCE = ao.TOLERANCE_RULE + '; inputs bit-identical'


def sequence_starts(offsets):
    """The first row of each row's sequence, [TT]. Raise unless CU_SEQLENS follows the contract."""
    cu = np.asarray(offsets, dtype='int64')
    if cu.shape != (NS + 1,) or cu[0] != 0 or cu[-1] != TT or (np.diff(cu) < 0).any():
        raise ValueError(f'CU_SEQLENS must rise from 0 to {TT} without a decrease')
    return np.repeat(cu[:-1], np.diff(cu))


def reference(inputs):
    q, k, v = ao.check_inputs(inputs, ('Q', 'K', 'V'))
    sequence_starts(inputs['CU_SEQLENS'])
    cu = np.asarray(inputs['CU_SEQLENS'], dtype='int64')
    out = np.empty((TT, HQ, D))
    bound = np.empty((TT, HQ, D))
    for first, last in zip(cu[:-1], cu[1:]):
        if first == last:
            continue
        rows = slice(first, last)
        hi = np.arange(1, last - first + 1)
        for h in range(HQ):
            out[rows, h], bound[rows, h] = ao.attend(q[rows, h], k[rows, h // GROUP], v[rows, h // GROUP],
                                                     np.zeros_like(hi), hi, SCALE)
    return {'O': out, 'bound': bound}


def initial_outputs(inputs, expected):
    return {'O': bf16_nan((TT, HQ, D))}


def _random_lengths(rng):
    """NS lengths that sum to TT, from uniform boundaries."""
    return np.diff(np.concatenate([[0], np.sort(rng.integers(0, TT + 1, size=NS - 1)), [TT]]))


def previous_sequence_spikes(rng, lengths):
    """Q, K, V in which every row scores the six keys just before its sequence far above every key it
    attends (attention_oracle.key_spikes does it for later keys).

    Q and K are standard normal on their first D / 4 dimensions and V on all. Each (sequence, distance)
    pair owns one of the other dimensions c: Q[i, h, c] = step / 64 on the sequence's rows and
    K[start - 1 - distance, g, c] = 64, both 0 elsewhere, so no attended score depends on them."""
    base, distances = D // 4, 6
    step = 2.0 ** np.ceil(np.log2(ao.SPIKE_LEAD / (SCALE * ao.LOG2E)))
    q, k = np.zeros((TT, HQ, D)), np.zeros((TT, HKV, D))
    q[:, :, :base] = rng.normal(size=(TT, HQ, base))
    k[:, :, :base] = rng.normal(size=(TT, HKV, base))
    cu = np.concatenate([[0], np.cumsum(lengths)])
    for n in range(NS):
        for distance in range(distances):
            key, c = cu[n] - 1 - distance, base + n * distances + distance
            if key >= 0:
                q[cu[n]:cu[n + 1], :, c] = step / ao.SPIKE_KEY
                k[key, :, c] = ao.SPIKE_KEY
    return q, k, rng.normal(size=(TT, HKV, D))


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    normal = lambda *dims: rng.normal(size=dims)

    def case(lengths, q, k, v):
        q, k, v = ao.bf16_inputs(q, k, v)
        return {'Q': q, 'K': k, 'V': v,
                'CU_SEQLENS': np.concatenate([[0], np.cumsum(lengths)]).astype('int32')}
    unit = lambda: (normal(TT, HQ, D), normal(TT, HKV, D), normal(TT, HKV, D))
    yield 'random', case(rng.permutation(TIMED_LENGTHS), *unit())
    # Peaked softmax and large score magnitudes (score deviations 16 and 64).
    q, k, v = unit()
    yield 'random_peaked', case(EDGE_LENGTHS, q * 4, k * 4, v)
    q, k, v = unit()
    yield 'random_large', case(_random_lengths(rng), q * 8, k * 8, v * 8)
    yield 'empty_sequences', case(EMPTY_LENGTHS, *unit())
    # Scores fall with the row number: the sequence's first key dominates, and the previous sequence's keys
    # would dominate even more.
    yield 'oldest_key_dominates', case(_random_lengths(rng), *ao.ramp_scores(PACKED, TT, True), normal(TT, HKV, D))
    # Scores rise: the row's own key dominates, and the next key, of this sequence or the next, even more.
    yield 'newest_key_dominates', case(_random_lengths(rng), *ao.ramp_scores(PACKED, TT, False), normal(TT, HKV, D))
    # Equal scores: O is the mean of V over the attended keys; V holds its row and its KV head.
    row = np.broadcast_to((np.arange(TT, dtype='float64') % 1024)[:, None, None] / 64, (TT, HKV, D))
    head = np.arange(HKV)[None, :, None] * (64.0 / HKV) + np.arange(D)[None, None, :] * (8.0 / D)
    yield 'uniform_mean', case(EDGE_LENGTHS, np.zeros((TT, HQ, D)), np.zeros((TT, HKV, D)), row + head)
    # Each KV head and each query head its own scale: the head mapping and the per-head softmax.
    q_scales = np.logspace(-2, 1, HQ)[rng.permutation(HQ)][None, :, None]
    kv_scales = np.logspace(np.log10(0.25), np.log10(3.0), HKV)[None, :, None]
    q, k, v = unit()
    yield 'head_scales', case(_random_lengths(rng), q * q_scales, k * kv_scales, v * kv_scales * 4)
    # Rows score keys they do not attend far above every key they do: 1-6 rows later, then the last six
    # rows before their sequence.
    yield 'future_key_spikes', case(_random_lengths(rng), *ao.key_spikes(rng, PACKED, 'future'))
    yield 'previous_sequence_spikes', case(EDGE_LENGTHS, *previous_sequence_spikes(rng, EDGE_LENGTHS))
    # Every score near -16 sqrt(D): a running maximum that starts at 0 instead of -inf underflows. The
    # workers time the candidate on this last case: only its values are seeded.
    q, k, v = unit()
    yield 'negative_scores', case(TIMED_LENGTHS, 4 + q / 2, -4 - k / 2, v)


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Rising, falling, peaked and plain scores by query head
    (attention_oracle.mixed_queries), and an empty sequence."""
    rng = np.random.default_rng(0)
    offsets = np.concatenate([[0], np.cumsum(MIXED_LENGTHS)]).astype('int32')
    q = ao.mixed_queries(rng.normal(size=(TT, HQ, D)))
    k = ao.rising_keys(rng.normal(size=(TT, HKV, D)), np.arange(TT) - sequence_starts(offsets))
    q, k, v = ao.bf16_inputs(q, k, rng.normal(size=(TT, HKV, D)))
    return 'mixed', {'Q': q, 'K': k, 'V': v, 'CU_SEQLENS': offsets}


def assess(before, after, expected):
    ok, report = ao.output_check(after['O'], expected['O'], expected['bound'])
    inputs_unchanged = ao.unchanged(before, after, INPUTS)
    return {'ok': bool(ok.all() and inputs_unchanged), 'failed_elements': int((~ok).sum()),
            'finite_complete': bool(np.isfinite(np.asarray(after['O'], dtype='float64')).all()),
            'inputs_unchanged': inputs_unchanged, **report}


def torch_reference(Q, K, V, CU_SEQLENS, O):
    """Torch float32 causal attention per sequence, BF16 output (timing baseline and cross-check)."""
    import torch
    out = torch.empty_like(O)
    cu = CU_SEQLENS.tolist()
    for first, last in zip(cu[:-1], cu[1:]):
        if first < last:
            out[first:last] = ao.prefill_torch(Q[first:last], K[first:last], V[first:last],
                                               (last - first, HQ, HKV, D, last - first))['O']
    return {'O': out}
