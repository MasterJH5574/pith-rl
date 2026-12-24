"""Helpers shared by the registry task oracles (CPU numpy only).

Input policy for every registry task oracle:
- Correctness cases contain finite values only. NaN and infinity are outside the task contract:
  the oracles raise on them instead of defining a result.
- Subnormal inputs may be read as their value or flushed to zero (an FTZ kernel); an output is
  accepted if it is correct under either reading.
"""
import ml_dtypes
import numpy as np

BF16 = ml_dtypes.bfloat16
# The smallest normal float32 (and bfloat16) magnitude.
MIN_NORMAL = 2.0**-126


def finite(*arrays):
    for array in arrays:
        if not np.isfinite(np.asarray(array, dtype='float64')).all():
            raise ValueError('Non-finite inputs are outside the task contract')


def flush(array):
    """float64 copy with subnormal float32/bfloat16 magnitudes replaced by zero."""
    array = np.asarray(array, dtype='float64')
    return np.where(np.abs(array) < MIN_NORMAL, 0.0, array)


def to_bf16(values):
    """Round to float32, then to bfloat16 (nearest-even each time): what a kernel that computes in
    float32 and casts stores."""
    return np.asarray(values, dtype='float64').astype('float32').astype(BF16)


def bf16_ulp(values):
    """The bfloat16 spacing at each magnitude: 2^(floor(log2|v|) - 7), at least 2^-133."""
    magnitude = np.maximum(np.abs(np.asarray(values, dtype='float64')), MIN_NORMAL)
    _, exponent = np.frexp(magnitude)
    return np.ldexp(1.0, exponent - 1 - 7)


def bf16_rne(values):
    """Round float64 values to bfloat16 once, nearest-even (no intermediate float32 rounding)."""
    values = np.asarray(values, dtype='float64')
    step = bf16_ulp(values)
    return (np.rint(values / step) * step).astype(BF16)


def same_bits(a, b):
    """Bitwise equality of two arrays of the same dtype (NaN payloads included)."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(
        a.view(np.uint8), b.view(np.uint8))


def bf16_nan(shape):
    """A bfloat16 output prefill that no correct finite result can leave in place."""
    return np.full(shape, np.nan, dtype=BF16)


# Positions in a chunk of 64 tokens given future-token spikes: the chunk's first tokens and last
# token, its middle, and the first tokens of a 64-token chunk counted from 0 for sequences that start
# 40 tokens into one (24, 25).
SPIKE_OFFSETS = (0, 1, 2, 5, 24, 25, 32, 63)


def token_spikes(starts, lengths, heads, dims, offsets=SPIKE_OFFSETS, chunk=64, per_chunk=2):
    """[(token, head, dim)] of tokens whose value (and, by the caller, gate) is made to dominate: in
    every chunk of each sequence (counted from its start) and head, `per_chunk` of the `offsets`,
    rotating with the chunk and the head; each spike of a (sequence, head) gets its own value
    dimension, so a spike written into the state never hides the next one's leak."""
    spikes = []
    for n, (start, length) in enumerate(zip(starts, lengths)):
        for h in range(heads):
            first, count = (37 * n + 11 * h) % dims, 0
            for m in range(-(-length // chunk)):
                for j in range(per_chunk):
                    p = m * chunk + offsets[(m + h + j * (len(offsets) // per_chunk)) % len(offsets)]
                    if p < length and count < dims:
                        spikes.append((start + p, h, (first + count) % dims))
                        count += 1
    return spikes


def mixed_gated_delta(inputs):
    """The inputs of a gated delta task (Q, K, A, B lead with sequences or tokens, then heads) with rows of three
    more kinds, for a case that must fail the usual mistakes alone. Of every four: one with sum(x*x) of q and k
    near the epsilon, and there a zero q in head 0 and a zero k in head 1; one with beta near 0 or 1; one with
    A from -30 to 30."""
    rng = np.random.default_rng(0)
    q, k, a, b = (np.asarray(inputs[name], dtype='float32') for name in ('Q', 'K', 'A', 'B'))
    q[1::4] *= 1e-4
    k[1::4] *= 1e-4
    q[1, ..., 0, :], k[1, ..., 1, :] = 0, 0
    b[2::4] = np.resize([-40, 40, -8, 8], b[2::4].shape)
    a[3::4] = rng.permutation(np.linspace(-30, 30, a[3::4].size)).reshape(a[3::4].shape)
    return {**inputs, **{name: x.astype(BF16) for name, x in (('Q', q), ('K', k), ('A', a), ('B', b))}}


def mixed_gated_prefill(inputs):
    """The same for a prefill task, whose tokens may depend on the earlier ones of a chunk of 16. By position in every
    16: 3 has q and k near the epsilon, 7 beta near 0 or 1, 9 and 10 keep exp(-1) of the state, 11 has A from -30
    to 30 in some heads, and 12-15 write one key, 12 with a large v, under a decay that differs by channel in KDA."""
    rng = np.random.default_rng(0)
    q, k, v, a, b = (np.array(inputs[name], dtype='float32') for name in ('Q', 'K', 'V', 'A', 'B'))
    rate, dt_bias, at = np.exp(inputs['A_LOG'].astype('float32')), inputs['DT_BIAS'], np.arange(len(q)) % 16
    q[at == 3] *= 1e-4
    k[at == 3] *= 1e-4
    q[3], k[19] = 0, 0
    b[at == 7] = np.resize([-40, 40, -8, 8, 40], b[at == 7].shape)
    a[11::16, 1::4] = rng.permutation(np.linspace(-30, 30, a[11::16, 1::4].size)).reshape(a[11::16, 1::4].shape)
    level = 1 / rate + np.log(-np.expm1(-1 / rate))  # softplus(level) = 1 / rate
    a[(at == 9) | (at == 10)] = (level[:, None] if a.ndim == 3 else level) - dt_bias
    first = k[12::16] / np.linalg.norm(k[12::16], axis=-1, keepdims=True)
    for j in range(12, 16):
        k[j::16] = first[:len(k[j::16])]
    v[12::16] *= 4
    a[at >= 12] = (np.resize([0, -12], a.shape[-1]) if a.ndim == 3 else 0) - dt_bias
    b[at >= 12] = 4
    return {**inputs, **{name: x.astype(BF16) for name, x in (('Q', q), ('K', k), ('V', v), ('A', a), ('B', b))}}
