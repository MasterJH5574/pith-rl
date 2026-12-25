"""Shape t16380_h4_d128 of block_sparse_attention: 16380 tokens, 4 heads, lists of very different lengths.

The oracle of block_sparse_attention_reference.py with this shape's constants (and task id) and its own timed lists
(_timed_lists); the rest of its code, its cases and its tolerance rule are unchanged
(test_task_oracles.ShapeOracleCopyTests compares the two modules).

Independent CPU oracle and cases for block-sparse attention, 16380 tokens and 4 heads of dimension 128.

T = 16380 tokens (a video of 15 frames of 26 x 42) attend each other without a causal mask. Queries come in blocks
of QB = 128 rows (QN = 128 blocks, the last one 124 rows), keys and values in blocks of KB = 64 (KN = 256 blocks, the
last one 60 tokens). Each query block attends only the key blocks on its list, the same for every head H = 4:

    Q, K, V, O     bfloat16 [T, H, D]
    BLOCK_OFFSETS  int32 [QN + 1]    list m is BLOCK_INDICES[BLOCK_OFFSETS[m] : BLOCK_OFFSETS[m + 1]]
    BLOCK_INDICES  int32 [CAP]       key blocks, ascending and distinct within a list; -1 from the last offset on

    O[i, h] = sum_j softmax_j(Q[i, h] . K[j, h] / sqrt(D)) V[j, h],   j over the tokens of the blocks listed for
                                                                      query block i // QB.

A list may be empty, and O is then 0 for its rows, or hold every block. The format is that of FlashInfer's
bench_video_block_sparse.py. The float64 reference and the accepted error are attention_oracle.attend
(TOLERANCE_RULE) over the listed tokens. Every input is bit-identical afterwards; O starts as NaN. Inputs are finite.
"""
import os

import numpy as np

import attention_oracle as ao
from oracle_common import bf16_nan

T, H, D = 16380, 4, 128
CAP = 2048
QB, KB = 128, 64
QN, KN = -(-T // QB), -(-T // KB)
SCALE = D ** -0.5
TASK_ID = 'block_sparse_attention_bf16_b200_16380_4_128_q128_k64_v1'
ENTRY = 'block_sparse_attention'
BUFFERS = (('Q', (T, H, D), 'bfloat16', 'input'), ('K', (T, H, D), 'bfloat16', 'input'),
           ('V', (T, H, D), 'bfloat16', 'input'), ('BLOCK_OFFSETS', (QN + 1,), 'int32', 'input'),
           ('BLOCK_INDICES', (CAP,), 'int32', 'input'), ('O', (T, H, D), 'bfloat16', 'output'))
INPUTS = tuple(name for name, *_ in BUFFERS[:-1])
SHAPE = {'tokens': T, 'H': H, 'D': D, 'query_block': QB, 'key_block': KB, 'max_listed_blocks': CAP, 'causal': False,
         'scale': SCALE, 'layout': 'NHD', 'lists': 'BLOCK_INDICES[BLOCK_OFFSETS[m]:BLOCK_OFFSETS[m+1]], every head'}
TOLERANCE = ao.TOLERANCE_RULE + '; inputs bit-identical'


def block_lists(offsets, indices):
    """The QN lists of key blocks. Raise unless BLOCK_OFFSETS and BLOCK_INDICES follow the contract."""
    offsets, indices = (np.asarray(x, dtype='int64') for x in (offsets, indices))
    if offsets.shape != (QN + 1,) or offsets[0] != 0 or (np.diff(offsets) < 0).any() or offsets[-1] > CAP:
        raise ValueError(f'BLOCK_OFFSETS must rise from 0 to at most {CAP} without a decrease')
    if indices.shape != (CAP,) or (indices[offsets[-1]:] != -1).any():
        raise ValueError('BLOCK_INDICES must be -1 from the last offset on')
    lists = [indices[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    for blocks in lists:
        if len(blocks) and (blocks[0] < 0 or blocks[-1] >= KN or (np.diff(blocks) <= 0).any()):
            raise ValueError(f'A list must hold ascending, distinct key blocks in [0, {KN})')
    return lists


def tokens(blocks):
    """The key tokens of a list of blocks."""
    keys = (np.asarray(blocks, dtype='int64')[:, None] * KB + np.arange(KB)).reshape(-1)
    return keys[keys < T]


def reference(inputs):
    q, k, v = ao.check_inputs(inputs, ('Q', 'K', 'V'))
    out, bound = np.zeros((T, H, D)), np.zeros((T, H, D))
    for m, blocks in enumerate(block_lists(inputs['BLOCK_OFFSETS'], inputs['BLOCK_INDICES'])):
        if not len(blocks):
            continue
        rows, keys = slice(m * QB, min((m + 1) * QB, T)), tokens(blocks)
        lo = np.zeros(rows.stop - rows.start, dtype='int64')
        for h in range(H):
            out[rows, h], bound[rows, h] = ao.attend(q[rows, h], k[keys, h], v[keys, h], lo, lo + len(keys), SCALE)
    return {'O': out, 'bound': bound}


def initial_outputs(inputs, expected):
    return {'O': bf16_nan((T, H, D))}


def _timed_lists():
    """The lists of the timed case (cases() yields it last), the same for every seed, so every timing is of the same
    work: 8 of 64 blocks, 24 of 16 to 32 and 96 of 1 to 4, in a fixed mixed order, of random blocks."""
    rng = np.random.default_rng(16380)
    lengths = [64] * 8 + [16 + 16 * i // 23 for i in range(24)] + [1 + i % 4 for i in range(96)]
    return [np.sort(rng.choice(KN, size=n, replace=False)) for n in rng.permutation(lengths)]


def _random_lists(rng, total):
    """QN lists of random blocks, 1 to KN in each and `total` in all, of very different lengths."""
    share = rng.exponential(size=QN)
    lengths = np.clip(np.floor(share / share.sum() * total), 1, KN).astype('int64')
    while (short := total - lengths.sum()) != 0:
        m = rng.integers(QN)
        lengths[m] = np.clip(lengths[m] + np.sign(short), 1, KN)
    return [np.sort(rng.choice(KN, size=n, replace=False)) for n in lengths]


def _extreme_lists(rng):
    """No block (the first query block, two in a row), one, the first and the last ones, every block (the last query
    block too), and one to seven random ones."""
    lists = [np.sort(rng.choice(KN, size=1 + m % 7, replace=False)) for m in range(QN)]
    lists[:9] = [[], [0], [KN - 1], range(KN), [], [], [0, KN - 1], [KN - 2, KN - 1], range(KN - 9, KN)]
    lists[-1] = range(KN)
    return lists


def _filled(lists):
    """The lists with random blocks added in the second half, until one entry of BLOCK_INDICES is padding: a read of two
    entries past the last list leaves the buffer. The first half keeps its short lists."""
    rng, lists = np.random.default_rng(1), [set(map(int, blocks)) for blocks in lists]
    while (short := CAP - 1 - sum(map(len, lists))) > 0:
        for m in rng.permutation(np.arange(QN // 2, QN - 1))[:short]:
            lists[m].add(int(rng.choice(sorted(set(range(KN)) - lists[m]))))
    return [sorted(blocks) for blocks in lists]


def _case(lists, q, k, v):
    q, k, v = ao.bf16_inputs(q, k, v)
    indices = np.full(CAP, -1, dtype='int32')
    offsets = np.concatenate([[0], np.cumsum([len(blocks) for blocks in lists])]).astype('int32')
    indices[:offsets[-1]] = np.concatenate([np.asarray(blocks, dtype='int32') for blocks in lists])
    return {'Q': q, 'K': k, 'V': v, 'BLOCK_OFFSETS': offsets, 'BLOCK_INDICES': indices}


def _spikes(normal, spikes, lead):
    """Q, K, V in which the rows of query block m score each key of spikes[m] about `lead` above every other key.
    Query blocks m and m + 64 share dimension m % 64 with opposite signs; those 64 dimensions hold nothing else."""
    q, k = normal(T, H, D, scale=0.25), normal(T, H, D, scale=0.25)
    q[:, :, :64] = k[:, :, :64] = 0
    for m, keys in enumerate(spikes):
        sign = -1 if m // 64 % 2 else 1
        q[m * QB:(m + 1) * QB, :, m % 64] = sign * lead / SCALE / 64
        k[list(keys), :, m % 64] = sign * 64
    return q, k, normal(T, H, D)


def _edges(m, blocks):
    """The first or the last token of the first, the last or the middle block of query block m's list."""
    if not len(blocks):
        return []
    block = blocks[(0, -1, len(blocks) // 2)[m // 2 % 3]]
    return [tokens([block])[(0, -1)[m % 2]]]


def _neighbours(blocks, following):
    """Tokens that a list does not hold: those just outside its blocks, and one of each block of the next list."""
    keys = tokens(blocks)
    near = np.concatenate([keys - 1, keys + 1, tokens(following)[::KB]])
    return np.setdiff1d(near[(near >= 0) & (near < T)], keys)


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    normal = lambda *dims, scale=1.0: rng.standard_normal(size=dims, dtype='float32') * np.float32(scale)
    unit = lambda scale=1.0: (normal(T, H, D, scale=scale), normal(T, H, D, scale=scale))
    work = 5 * CAP // 8
    yield 'random', _case(_random_lists(rng, work), *unit(), normal(T, H, D))
    # Peaked softmax and large score magnitudes (score deviations 16 and 64); the first fills BLOCK_INDICES.
    yield 'random_peaked', _case(_random_lists(rng, CAP), *unit(4), normal(T, H, D))
    yield 'random_large', _case(_random_lists(rng, work), *unit(8), normal(T, H, D, scale=8))
    # The last query block, which lacks rows, has no block here and every block in the NumSim case.
    yield 'list_extremes', _case(_extreme_lists(rng)[:-1] + [[]], *unit(), normal(T, H, D))
    # One token at an edge of each list holds nearly all the weight; dropping or misplacing it fails.
    lists = _random_lists(rng, work)
    yield 'list_edge_peaks', _case(lists, *_spikes(normal, [_edges(m, b) for m, b in enumerate(lists)], 16.0))
    # Tokens beside a list's blocks, and in the next query block's list, score far above every one it holds.
    lists = _random_lists(rng, work)
    spikes = [_neighbours(blocks, following) for blocks, following in zip(lists, lists[1:] + lists[:1])]
    yield 'unlisted_spikes', _case(lists, *_spikes(normal, spikes, 160.0))
    # Equal scores: O is the mean of V over the listed tokens; V holds its token and its head.
    v = ((np.arange(T)[:, None, None] % 1024) / 64 + np.arange(H)[None, :, None] * (64 / H)
         + np.arange(D)[None, None, :] * (8 / D))
    yield 'uniform_mean', _case(_random_lists(rng, work), np.zeros((T, H, D)), np.zeros((T, H, D)), v)
    # Each head its own scale of queries, and of keys and values: the head mapping and the per-head softmax.
    q, k = unit()
    q_scales = np.logspace(-2, 1, H)[rng.permutation(H)][None, :, None]
    kv_scales = np.logspace(np.log10(0.25), np.log10(3.0), H)[None, :, None]
    yield 'head_scales', _case(_random_lists(rng, work), q * q_scales, k * kv_scales, normal(T, H, D) * kv_scales * 4)
    # Every score near -16 sqrt(D): a running maximum that starts at 0 instead of -inf, or a missing token read as
    # zero, takes all the weight. The workers time the candidate on this last case: only its values are seeded.
    q, k = unit(0.5)
    yield 'negative_scores', _case(_timed_lists(), 4 + q, -4 - k, normal(T, H, D))


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Lists at the bounds and random ones, which fill BLOCK_INDICES up to
    one entry; rising, falling, peaked and plain scores by head (attention_oracle.mixed_queries). In the last head, the
    first and the last token of every fourth key block score about 160 above all others, for the query blocks that list
    them and for those that do not."""
    rng = np.random.default_rng(0)
    normal = lambda *dims: rng.standard_normal(size=dims, dtype='float32')
    k = ao.rising_keys(normal(T, H, D), np.arange(T))
    lists, q, v = _filled(_extreme_lists(rng)), ao.mixed_queries(normal(T, H, D)), normal(T, H, D)
    token = np.arange(T)
    q[:, -1, 0] = 160 / SCALE / 64
    k[:, -1, 0] = np.where((token // KB % 4 == 1) & np.isin(token % KB, (0, KB - 1)), 64, 0)
    return 'mixed', _case(lists, q, k, v)


def assess(before, after, expected):
    ok, report = ao.output_check(after['O'], expected['O'], expected['bound'])
    inputs_unchanged = ao.unchanged(before, after, INPUTS)
    return {'ok': bool(ok.all() and inputs_unchanged), 'failed_elements': int((~ok).sum()),
            'finite_complete': bool(np.isfinite(np.asarray(after['O'], dtype='float64')).all()),
            'inputs_unchanged': inputs_unchanged, **report}


def _by_query_block(Q, K, V, BLOCK_OFFSETS, BLOCK_INDICES):
    """Torch float32 attention per query block over its gathered key blocks, BF16 output."""
    import torch
    out = torch.zeros_like(Q)
    offsets = BLOCK_OFFSETS.tolist()
    for m in range(QN):
        blocks = BLOCK_INDICES[offsets[m]:offsets[m + 1]].long()
        if not len(blocks):
            continue
        keys = (blocks[:, None] * KB + torch.arange(KB, device=Q.device)).reshape(-1)
        keys = keys[:len(keys) - KB + T - (KN - 1) * KB] if blocks[-1] == KN - 1 else keys
        q, k, v = (x.transpose(0, 1).float() for x in (Q[m * QB:(m + 1) * QB], K[keys], V[keys]))  # [H, tokens, D]
        p = torch.softmax(q @ k.transpose(1, 2) * SCALE, dim=-1)
        out[m * QB:(m + 1) * QB] = (p @ v).transpose(0, 1).to(torch.bfloat16)
    return out


def _flex_attention(q, k, v, offsets, indices):
    """FlexAttention over the lists as its block mask, to be compiled as a whole. q, k and v are [1, H, T, D]. It reads no
    value back from the GPU: the timer counts such waits, and they vary with the load of the host."""
    import torch
    from torch.nn.attention.flex_attention import BlockMask, flex_attention
    place = torch.arange(KN, device=q.device)
    table = indices[(offsets[:-1, None] + place).clamp(max=CAP - 1)].clamp(min=0)  # read up to the list's length
    mask = BlockMask.from_kv_blocks((offsets[1:] - offsets[:-1])[None, None], table[None, None], BLOCK_SIZE=(QB, KB),
                                    seq_lengths=(T, T), compute_q_blocks=False)
    return flex_attention(q, k, v, block_mask=mask, scale=SCALE)[0].transpose(0, 1).contiguous()


_calls, _compiled = [], []  # torch_reference's calls on a GPU, and _flex_attention under torch.compile


def _by_flex_attention(Q, K, V, BLOCK_OFFSETS, BLOCK_INDICES):
    """_flex_attention on this task's buffers, compiled at the first call."""
    import torch
    if not _compiled:
        os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', '/tmp/torchinductor')
        _compiled.append(torch.compile(_flex_attention, fullgraph=True))
    return _compiled[0](*(x.transpose(0, 1)[None] for x in (Q, K, V)), BLOCK_OFFSETS, BLOCK_INDICES)


def torch_reference(Q, K, V, BLOCK_OFFSETS, BLOCK_INDICES, O):
    """The timing baseline and a cross-check. Compiling holds the GPU for 14 to 24 s, so only a request that times this
    function (task_worker.TIME_BASELINE_ENV) does it, and not at the first call, which may be the cross-check of a
    wrong kernel: the timer's untimed calls come first and make the second."""
    form = _by_query_block
    if Q.is_cuda and os.environ.get('TIRX_TIME_BASELINE') == '1':
        if _calls:
            form = _by_flex_attention
        _calls.append(1)
    return {'O': form(Q, K, V, BLOCK_OFFSETS, BLOCK_INDICES)}
