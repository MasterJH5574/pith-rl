"""Independent CPU oracle and cases for single-head causal window attention."""
import numpy as np
import ml_dtypes

SIZE, DIM, WINDOW = 128, 64, 17
TASK_ID = 'attention_bf16_b200_causal_window_128_64_17_stable_v4'


def reference(q, k, v):
    # Explicit per-row float64 computation is independent of the GPU schedule.
    q, k, v = [np.asarray(x, dtype='float64') for x in (q, k, v)]
    output = np.empty((SIZE, DIM), dtype='float64')
    for i in range(SIZE):
        start = max(0, i-WINDOW+1)
        scores = k[start:i+1] @ q[i] / np.sqrt(DIM)
        weights = np.exp(scores-scores.max())
        weights /= weights.sum()
        output[i] = weights @ v[start:i+1]
    return output.astype(ml_dtypes.bfloat16).astype('float32')


def cases(seed):
    rng = np.random.default_rng(seed)
    shape = (SIZE, DIM)
    for scale in (0.125, 1.0, 8.0):
        yield f'random_{scale}', *(rng.normal(size=shape).astype('float32')*scale for _ in range(3))
    zero = np.zeros(shape, dtype='float32')
    ramp = np.broadcast_to(np.arange(SIZE, dtype='float32')[:, None], shape).copy()
    values = ((np.arange(SIZE*DIM).reshape(shape)%31)-15).astype('float32')/8
    yield 'uniform_window_boundary', zero, zero, ramp
    yield 'zero_values', values, values[::-1].copy(), zero
    yield 'constant_values', values, -values, np.ones(shape, dtype='float32')
    yield 'asymmetric_positions', values, np.roll(values, 7, axis=0), np.roll(values, 3, axis=1)
    q, k = zero.copy(), zero.copy()
    q[:, 0] = 64
    k[:, 0] = np.arange(SIZE)%2*128-64
    yield 'extreme_softmax', q, k, values
    q, k = zero.copy(), zero.copy()
    q[:, 0] = 1
    k[:, 0] = np.arange(SIZE)/8
    yield 'window_expiry', q, k, ramp


def assess(actual, expected):
    actual = np.asarray(actual, dtype='float32')
    delta = np.abs(actual-expected)
    valid = np.isfinite(actual) & (delta <= 0.01+0.01*np.abs(expected))
    return {'ok':bool(valid.all()), 'failed_elements':int((~valid).sum()),
            'finite_complete':bool(np.isfinite(actual).all()),
            'max_abs_error':float(np.max(delta)) if np.isfinite(delta).all() else None}
