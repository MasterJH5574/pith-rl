"""Independent CPU oracle and cases for the query, key and value projection of a video diffusion transformer, fused with the
per-head RMSNorm of Q and K and their 3D rotary embedding (the second half of FlashInfer's minimax_h3_bf16_pre_attention).

M = 512 tokens, K = 5376 input channels, HEADS = 16 heads of D = 128 channels:

    A                     bfloat16 [M, K]             the normalized and modulated activation
    W                     bfloat16 [3 HEADS D, K]     rows of all Q heads, then all K heads, then all V heads
    Q_NORM_W, K_NORM_W    bfloat16 [D]
    COS_SIN               bfloat16 [S, 2 PAIRS]       S = 4096 positions: PAIRS = 48 cosines, then their sines
    POSITIONS             int32 [M]                   the row of COS_SIN of each token
    OUT                   bfloat16 [M, HEADS, 3, D]   Q, K and V of each head

With x = sum_k A[t, k] W[(kind HEADS + h) D + d, k], in FP32 with one rounding to bfloat16 at the end:

    V   x
    Q   y = x Q_NORM_W / sqrt(mean_d(x^2) + EPS), then for i < 48, with c, s = COS_SIN[POSITIONS[t], [i, 48 + i]]
            y_i c - y_(48+i) s,   y_(48+i) c + y_i s,   and channels 96 to 127 of y as they are
    K   the same with K_NORM_W

A position is (frame, row, column) of a 16 x 16 x 16 grid; 16 pairs turn with each axis.

A value may be off by one rounding to bfloat16 (half its spacing at the exact value) plus RELATIVE = 2^-17 times a forward
error bound for FP32 arithmetic: with S = 16 sum_k |A W| for x, r = 1 / sqrt(mean(x^2) + EPS) and
    e = |NORM_W| r (S + |x| r rms(S)) + |y|
it is S for V, e in channels 96 to 127 of Q and K, and |c| (e_i + |y_i|) + |s| (e_j + |y_j|) for a rotated pair.
The 16 is for sums on tensor cores, which add 16 channels at a time: the products are cut to 2 bits below the last place of
the partial sum and the sum is cut towards zero, so one of these K / 16 = 336 additions can lose several units in the last
place (B200: 1.5 on average on the case `cancellation`). The worst input built for this model is off by 2^-13.4 of sum_k |A W|;
the bound allows 2^-13.
"""
import numpy as np

from oracle_common import BF16, MIN_NORMAL, bf16_nan, bf16_rne, bf16_ulp, finite, same_bits, to_bf16

M, HEADS, D, K = 512, 16, 128, 5376
GRID = 16
S = GRID**3
PAIRS = 48
EPS = 1e-5
RELATIVE = 2.0**-17
TENSOR_CORE = 16
FEW = 8
TASK_ID = 'video_qkv_projection_bf16_b200_512_16_128_5376_v1'
ENTRY = 'video_qkv_projection'
BUFFERS = (('A', (M, K), 'bfloat16', 'input'), ('W', (3 * HEADS * D, K), 'bfloat16', 'input'),
           ('Q_NORM_W', (D,), 'bfloat16', 'input'), ('K_NORM_W', (D,), 'bfloat16', 'input'),
           ('COS_SIN', (S, 2 * PAIRS), 'bfloat16', 'input'), ('POSITIONS', (M,), 'int32', 'input'),
           ('OUT', (M, HEADS, 3, D), 'bfloat16', 'output'))
SHAPE = {'tokens': M, 'heads': HEADS, 'head_dim': D, 'channels': K, 'positions': S, 'rotated_channels': 2 * PAIRS,
         'eps': EPS}
TOLERANCE = ('half the bfloat16 spacing + 2^-17 x a forward error bound of the projection, norm and rotation + 2^-126; '
             'inputs bit-identical')


def _rotation():
    """COS_SIN: 16 pairs for each axis, with frequencies 10000^(-j / 16)."""
    grid = np.stack(np.unravel_index(np.arange(S), (GRID,) * 3), axis=1)
    angle = (grid[:, :, None] * 10000.0**(-np.arange(PAIRS // 3) / (PAIRS // 3))).reshape(S, PAIRS)
    return to_bf16(np.concatenate([np.cos(angle), np.sin(angle)], axis=1))


def reference(inputs):
    """{'out': [M, HEADS, 3, D] rounded from float64; 'exact' float64 and 'bound' float32}."""
    finite(*(inputs[name] for name in ('A', 'W', 'Q_NORM_W', 'K_NORM_W', 'COS_SIN')))
    positions = inputs['POSITIONS']
    if not ((positions >= 0) & (positions < S)).all():
        raise ValueError('POSITIONS outside COS_SIN')
    a, w = (inputs[name].astype('float64') for name in ('A', 'W'))
    heads = lambda x: x.reshape(M, 3, HEADS, D).transpose(0, 2, 1, 3)
    exact, error = heads(a @ w.T), heads(TENSOR_CORE * (abs(a) @ abs(w).T))
    x, size = exact[:, :, :2].copy(), error[:, :, :2].copy()
    weight = np.stack([inputs[name].astype('float64') for name in ('Q_NORM_W', 'K_NORM_W')])
    r = 1 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + EPS)
    y = x * r * weight
    e = abs(weight) * r * (size + abs(x) * r * np.sqrt((size * size).mean(axis=-1, keepdims=True))) + abs(y)
    c, s = np.split(inputs['COS_SIN'].astype('float64')[positions][:, None, None], 2, axis=-1)
    i, j = slice(0, PAIRS), slice(PAIRS, 2 * PAIRS)
    exact[:, :, :2], error[:, :, :2] = y, e
    exact[:, :, :2, i], exact[:, :, :2, j] = y[..., i] * c - y[..., j] * s, y[..., j] * c + y[..., i] * s
    e = e + abs(y)
    error[:, :, :2, i], error[:, :, :2, j] = abs(c) * e[..., i] + abs(s) * e[..., j], abs(c) * e[..., j] + abs(s) * e[..., i]
    bound = (bf16_ulp(exact) / 2 + RELATIVE * error + MIN_NORMAL).astype('float32')
    return {'out': bf16_rne(exact), 'exact': exact, 'bound': bound}


def initial_outputs(inputs, expected):
    return {'OUT': bf16_nan((M, HEADS, 3, D))}


KINDS = ('near_epsilon', 'plain', 'cancellation', 'large_values', 'few_channels')


def _case(rng, kinds, positions):
    """A case whose token t is of the kind kinds[t % len(kinds)]:

    plain         projections around 1
    near_epsilon  projections whose mean square is around EPS; every eighth such token is zero
    cancellation  a partial sum around 1000 that the last channel takes away again
    large_values  projections around 1000
    few_channels  projections of FEW channels: the bound is hardly more than the last rounding, so a second one shows"""
    normal = lambda *shape: rng.standard_normal(size=shape, dtype='float32')
    a, w = normal(M, K), normal(3 * HEADS * D, K) / np.float32(K**0.5)
    w[:, 0] = w[:, -1] = np.exp2(rng.integers(-2, 1, size=len(w)))
    a[:, -1] = -a[:, 0]
    kind = np.arange(M) % len(kinds)
    for i, name in enumerate(kinds):
        t = np.flatnonzero(kind == i)
        if name == 'near_epsilon':
            a[t] *= np.exp2(rng.uniform(-10, -7, size=(len(t), 1))).astype('float32')
            a[t[::8]] = 0
        elif name == 'cancellation':
            a[t, 0], a[t, -1] = 1024, -1024
        elif name == 'large_values':
            a[t] *= 1024
        elif name == 'few_channels':
            a[t] *= (np.arange(K) % (K // FEW) == 5) * np.float32(16)
    norm = [to_bf16(1 + normal(D) / 8) for _ in range(2)]
    return {'A': a.astype(BF16), 'W': w.astype(BF16), 'Q_NORM_W': norm[0], 'K_NORM_W': norm[1], 'COS_SIN': _rotation(),
            'POSITIONS': np.asarray(positions, dtype='int32')}


def _one_axis(rng):
    """Positions in three runs; within a run only the frame, only the row or only the column changes."""
    axis = np.arange(M) * 3 // M
    at = np.array([5, 9, 12])[None].repeat(M, axis=0)
    at[np.arange(M), axis] = rng.integers(0, GRID, size=M)
    return np.ravel_multi_index(at.T, (GRID,) * 3)


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    yield 'near_epsilon', _case(rng, ('near_epsilon',), rng.integers(0, S, size=M))
    yield 'cancellation', _case(rng, ('cancellation', 'large_values'), S - 1 - np.arange(M))
    yield 'one_axis', _case(rng, ('plain', 'few_channels'), _one_axis(rng))
    yield 'zero_positions', _case(rng, ('plain',), np.zeros(M))
    # The workers time the candidate on the last case: tokens of the whole grid in no order.
    yield 'random', _case(rng, ('plain',), rng.permutation(S)[:M])


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). The tokens take turns in the kinds of cases()."""
    rng = np.random.default_rng(0)
    positions = rng.permutation(S)[:M]
    positions[:2] = 0, S - 1
    return 'mixed', _case(rng, KINDS, positions)


def assess(before, after, expected):
    """Every value within its bound."""
    out = after['OUT']
    with np.errstate(invalid='ignore'):
        error = np.abs(out.astype('float64') - expected['exact']) / expected['bound']
    out_ok = error <= 1
    unchanged = all(same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input')
    failed = (~out_ok).sum(axis=(0, 1, 3))
    return {'ok': bool(out_ok.all() and unchanged), 'failed_elements': int(failed.sum()),
            'failed_q_elements': int(failed[0]), 'failed_k_elements': int(failed[1]), 'failed_v_elements': int(failed[2]),
            'inputs_unchanged': unchanged, 'finite_complete': bool(np.isfinite(out).all()),
            'max_error_to_bound': float(error.max()) if np.isfinite(error).all() else None}


def torch_reference(A, W, Q_NORM_W, K_NORM_W, COS_SIN, POSITIONS, OUT):
    """Torch FP32: the timing baseline and a cross-check, as FlashInfer's reference computes it."""
    import torch
    x = (A.float() @ W.float().T).view(M, 3, HEADS, D).transpose(1, 2)
    qk, v = x[:, :, :2], x[:, :, 2:]
    weight = torch.stack([Q_NORM_W, K_NORM_W]).float()
    qk = qk * torch.rsqrt(qk.square().mean(dim=-1, keepdim=True) + EPS) * weight
    c, s = COS_SIN[POSITIONS.long()].float()[:, None, None].split(PAIRS, dim=-1)
    a, b, rest = qk.split([PAIRS, PAIRS, D - 2 * PAIRS], dim=-1)
    qk = torch.cat([a * c - b * s, b * c + a * s, rest], dim=-1)
    return {'OUT': torch.cat([qk, v], dim=2).to(torch.bfloat16)}
