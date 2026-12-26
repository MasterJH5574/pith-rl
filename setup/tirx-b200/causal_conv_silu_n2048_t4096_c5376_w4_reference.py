"""Shape n2048_t4096_c5376_w4 of causal_conv_silu: 2048 sequences with 4096 tokens of 5376 channels, most of them 0 to 4
tokens long. The oracle of causal_conv_silu_reference.py with this shape's constants; the rest of its code, its cases
and its tolerance are unchanged (test_task_oracles.ShapeOracleCopyTests compares the two modules).

Independent CPU oracle and cases for a per-channel causal convolution of width 4 with SiLU, over packed sequences
that continue from a history state: the convolution of a Mamba layer (FlashInfer's causal_conv1d_fn).

N = 2048 sequences have up to T = 4096 token rows of C = 5376 channels in all:

    X        bfloat16 [T, C]       rows OFFSETS[n] .. OFFSETS[n+1] - 1 are the tokens of sequence n
    W        float32 [C, 4]        the taps of each channel; W[c, 3] multiplies the current token
    BIAS     float32 [C]
    OFFSETS  int32 [N + 1]
    STATE    bfloat16 [N, 3, C]    the three inputs before each sequence's first token, the oldest first
    OUT      bfloat16 [T + 3 N, C] the output rows, then the three rows of each sequence's new state

With e = STATE[n] followed by the tokens of sequence n (so e[t + 3] is its token t):

    z[t, c] = BIAS[c] + sum_j W[c, j] e[t + j, c],   OUT[OFFSETS[n] + t, c] = z / (1 + exp(-z))
    OUT[T + 3 n + i] = row i of the last three rows of e, bit for bit

The new state of a sequence with fewer than three tokens thus keeps rows of the old one, all three without tokens. Rows
from OFFSETS[N] to T - 1 are padding, and stay as they are in OUT. FlashInfer updates the state in place; here the new
one goes to OUT, since a kernel writes one buffer.

An output may be off by one rounding to bfloat16 (half its spacing at the exact value) plus RELATIVE = 2^-18 of
|BIAS| + sum_j |W e| for FP32 arithmetic: five rounded operations and SiLU, whose slope is at most 1.1, take about
2^-20.6 of it with an exp that is off by 2^-22.
"""
import os

import numpy as np

from oracle_common import BF16, MIN_NORMAL, bf16_nan, bf16_rne, bf16_ulp, finite, same_bits

N, T, C, WIDTH = 2048, 4096, 5376, 4
HISTORY = WIDTH - 1
ROWS = T + HISTORY * N
RELATIVE = 2.0**-18
TASK_ID = 'causal_conv_silu_bf16_b200_2048_4096_5376_w4_v1'
ENTRY = 'causal_conv_silu'
BUFFERS = (('X', (T, C), 'bfloat16', 'input'), ('W', (C, WIDTH), 'float32', 'input'),
           ('BIAS', (C,), 'float32', 'input'), ('OFFSETS', (N + 1,), 'int32', 'input'),
           ('STATE', (N, HISTORY, C), 'bfloat16', 'input'), ('OUT', (ROWS, C), 'bfloat16', 'output'))
SHAPE = {'sequences': N, 'token_rows': T, 'channels': C, 'width': WIDTH,
         'layout': 'packed rows, then 3 state rows per sequence'}
TOLERANCE = ('outputs: half the bfloat16 spacing + 2^-18 x (|BIAS| + sum |W e|) + 2^-126; new state and padding rows '
             'bit-identical; inputs bit-identical')
# Sequences with fewer than SHORT tokens in the case of short ones, and with fewer than MOST in two others.
SHORT, MOST = 4, 3
# The timed case (the last): 0 to 4 tokens for each sequence, the same for every seed. They fill X.
TIMED = np.random.default_rng(1).permutation(np.append(np.resize(np.arange(5), N - 3), (2, 2, 2)))
# The visible case: 0 to 3 tokens but for one long sequence, 4095 in all, then one row of padding: a read of two rows past
# the last token leaves the buffer.
MIXED = np.concatenate([[0], np.resize((1, 3, 0, 2, 0, 1), 1000), [1706], np.resize((3, 1, 0, 2, 0, 1), N - 1003), [0]])
CHUNK = 256


def extended(inputs):
    """(e [live tokens + 3 N, C]: every sequence's state and then its tokens; the row of e that holds each token; the row
    of e after each sequence's last); raise unless OFFSETS follows the contract."""
    offsets = np.asarray(inputs['OFFSETS'], dtype='int64')
    lengths = np.diff(offsets)
    if offsets[0] != 0 or (lengths < 0).any() or offsets[-1] > T:
        raise ValueError(f'OFFSETS must start at 0, not decrease and end at {T} at most')
    n, history = np.arange(N), np.arange(HISTORY)
    token = np.arange(offsets[-1]) + HISTORY * (np.repeat(n, lengths) + 1)
    e = np.empty((offsets[-1] + HISTORY * N, C), dtype=BF16)
    e[token] = inputs['X'][:offsets[-1]]
    e[((offsets[:-1] + HISTORY * n)[:, None] + history).reshape(-1)] = inputs['STATE'].reshape(-1, C)
    return e, token, offsets[1:] + HISTORY * (n + 1)


def reference(inputs):
    """{'output': the live rows rounded from float64; 'exact' float64 and 'bound' float32 of them; 'state': [3 N, C]}."""
    finite(inputs['W'], inputs['BIAS'])
    if not (np.isfinite(inputs['X']).all() and np.isfinite(inputs['STATE']).all()):
        raise ValueError('Non-finite inputs are outside the task contract')
    e, token, ends = extended(inputs)
    w, bias = inputs['W'].astype('float64'), inputs['BIAS'].astype('float64')
    exact, bound = np.empty((len(token), C)), np.empty((len(token), C), dtype='float32')
    output = np.empty((len(token), C), dtype=BF16)
    for start in range(0, len(token), CHUNK):
        rows = slice(start, start + CHUNK)
        z = np.broadcast_to(bias, exact[rows].shape).copy()
        size = abs(z)
        for j in range(WIDTH):
            term = e[token[rows] - HISTORY + j].astype('float64') * w[:, j]
            z += term
            size += abs(term)
        with np.errstate(over='ignore'):
            exact[rows] = z / (1 + np.exp(-z))
        bound[rows] = bf16_ulp(exact[rows]) / 2 + RELATIVE * size + MIN_NORMAL
        output[rows] = bf16_rne(exact[rows])
    last = ((ends - HISTORY)[:, None] + np.arange(HISTORY)).reshape(-1)
    return {'output': output, 'exact': exact, 'bound': bound, 'state': e[last]}


def initial_outputs(inputs, expected):
    return {'OUT': bf16_nan((ROWS, C))}


def _normal(rng, shape, scale=1.0):
    return (rng.standard_normal(size=shape, dtype='float32') * np.float32(scale)).astype(BF16)


def _case(rng, lengths, scale=2.0, w_scale=1.0):
    """A case with these numbers of tokens; normal values everywhere, the rows of the padding included."""
    w = rng.standard_normal(size=(C, WIDTH)) * w_scale
    return {'X': _normal(rng, (T, C), scale), 'W': w.astype('float32'),
            'BIAS': rng.standard_normal(size=C, dtype='float32') / 2,
            'OFFSETS': np.append(0, np.cumsum(lengths)).astype('int32'), 'STATE': _normal(rng, (N, HISTORY, C), scale)}


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    cuts = np.sort(rng.integers(0, T + 1, size=N - 1))
    yield 'random_lengths', _case(rng, np.diff(np.concatenate([[0], cuts, [T]])))
    # Fewer tokens than the state has rows, as many, and a few more.
    yield 'short_sequences', _case(rng, rng.permutation(np.resize(np.arange(SHORT), N)))
    # A decode step.
    yield 'one_token_each', _case(rng, np.ones(N, dtype='int64'))
    # Sequences without tokens, the first and the last ones among them, and padding at the end.
    yield 'empty_sequences', _case(rng, np.where(np.isin(np.arange(N), (0, 1, 5, 6, 7, 20, 30, 31)), 0,
                                                 rng.integers(1, MOST, size=N)))
    # Every token belongs to one sequence in the middle.
    yield 'one_sequence', _case(rng, np.where(np.arange(N) == 13, T, 0))
    # Sums up to hundreds in size, where exp overflows FP32, and taps of very different sizes.
    yield 'large_values', _case(rng, rng.integers(1, MOST, size=N), scale=32.0,
                                w_scale=np.exp2(rng.integers(-10, 3, size=(C, WIDTH))))
    # The workers time the candidate on the last case: its lengths are the same for every seed.
    yield 'random', _case(rng, TIMED)


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Sequences of 0, 1, 2 and 3 tokens between long ones, the first and
    the last without tokens, padding, and in every eighth channel sums large enough for exp to overflow FP32."""
    return 'mixed', _case(np.random.default_rng(0), MIXED, w_scale=np.where(np.arange(C) % 8 == 0, 64.0, 1.0)[:, None])


def assess(before, after, expected):
    """Output rows within their bound; the new state and the rows of the padding bit for bit."""
    live = len(expected['exact'])
    output, state = after['OUT'][:live], after['OUT'][T:]
    output_ok, worst = np.empty(output.shape, dtype=bool), 0.0
    for start in range(0, live, CHUNK):
        rows = slice(start, start + CHUNK)
        with np.errstate(invalid='ignore'):
            error = np.abs(output[rows].astype('float64') - expected['exact'][rows]) / expected['bound'][rows]
        output_ok[rows] = error <= 1
        worst = max(worst, float(np.where(np.isfinite(error), error, np.inf).max()))
    state_ok = state.view('uint16') == expected['state'].view('uint16')
    padding_unchanged = same_bits(after['OUT'][live:T], before['OUT'][live:T])
    unchanged = all(same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input')
    failed_outputs, failed_state = int((~output_ok).sum()), int((~state_ok).sum())
    return {'ok': bool(failed_outputs == 0 and failed_state == 0 and padding_unchanged and unchanged),
            'failed_elements': failed_outputs + failed_state, 'failed_outputs': failed_outputs,
            'failed_state_elements': failed_state, 'padding_unchanged': padding_unchanged, 'inputs_unchanged': unchanged,
            'finite_complete': bool(np.isfinite(output).all() and np.isfinite(state).all()),
            'max_error_to_bound': worst if np.isfinite(worst) else None}


def _whole(X, W, BIAS, OFFSETS, STATE, OUT):
    """OUT as int16: the rows of X as one sequence, then the first three of each sequence again from its state, then the
    new states. Nothing waits for a value of the GPU: a row that a sequence does not have goes to the last row of OUT,
    which the states then overwrite."""
    import torch
    offsets = OFFSETS.long()
    n, tap, t = torch.arange(N, device=X.device), torch.arange(WIDTH, device=X.device), torch.arange(T, device=X.device)

    def source(place, start):  # rows of X, or of the state where place is above the sequence's start
        old = STATE[n.view(-1, *[1] * (place.ndim - 1)).expand_as(place), place.clamp(0, HISTORY - 1)]
        return torch.where((place < HISTORY)[..., None], old, X[(start + place - HISTORY).clamp(0, T - 1)])

    x = torch.nn.functional.pad(X, (0, 0, HISTORY, 0)).float()
    z = BIAS + W[:, 3] * x[3:]
    z = z + W[:, 0] * x[:-3] + W[:, 1] * x[1:-2] + W[:, 2] * x[2:-1]
    first = source((tap[:HISTORY, None] + tap).expand(N, HISTORY, WIDTH), offsets[:-1, None, None])
    first = torch.nn.functional.silu(BIAS + (first.float() * W.T).sum(2)).to(X.dtype)
    row = offsets[:-1, None] + tap[:HISTORY]
    # The result is put together as integers: compiled code may change the bits of padding that is not a number.
    out = torch.empty_like(OUT, dtype=torch.int16)
    y = torch.nn.functional.silu(z).to(X.dtype).view(torch.int16)
    out[:T] = torch.where((t < offsets[-1])[:, None], y, OUT[:T].view(torch.int16))
    kept = torch.where(row < offsets[1:, None], row, len(OUT) - 1)
    out[kept.flatten()] = first.flatten(0, 1).view(torch.int16)
    state = source((offsets[1:] - offsets[:-1])[:, None] + tap[:HISTORY], offsets[:-1, None])
    out[T:] = state.flatten(0, 1).view(torch.int16)
    return out


_compiled = []


def torch_reference(X, W, BIAS, OFFSETS, STATE, OUT):
    """Torch FP32: the timing baseline and a cross-check, the fastest of the correct Torch forms measured on the judge. On
    a GPU the calls after the first are compiled: the timer makes untimed ones, and a cross-check of a wrong kernel, one
    call, does not wait for the compiler."""
    import torch
    whole = _whole
    if X.is_cuda:
        if _compiled:
            whole = _compiled[0]
        else:
            os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', '/tmp/torchinductor')
            _compiled.append(torch.compile(_whole))
    return {'OUT': whole(X, W, BIAS, OFFSETS, STATE, OUT).view(torch.bfloat16)}
