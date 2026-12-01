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


# Where a failed case is wrong. assess() states counts and the largest errors; a failed case also
# gets `diagnosis`, one entry per checked tensor with failures, in the tensor's own axes (as the
# task's documentation names them), so a kernel author can see which slices are wrong without
# re-deriving the check. It reports only the kernel's values, the expected values of a few elements
# and the allowed error there; the expected values come from the case's inputs, which the kernel
# never sees in advance.
EXAMPLES = 3
# At most this many index ranges are listed per axis and category.
RANGES = 8


def unchanged(after, before):
    """Elementwise bitwise equality of two arrays of one dtype (NaN payloads included)."""
    after, before = np.ascontiguousarray(after), np.ascontiguousarray(before)
    width = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[after.dtype.itemsize]
    return after.view(width) == before.view(width)


def index_ranges(indices, size):
    """Sorted indices as text: 'all', '3', '0-7', '0-126 step 2', '1, 4-6, 9' (capped at RANGES)."""
    indices = [int(i) for i in indices]
    if len(indices) == size:
        return 'all'
    if len(indices) >= 3:
        step = indices[1] - indices[0]
        if step > 1 and all(b - a == step for a, b in zip(indices, indices[1:])):
            return f'{indices[0]}-{indices[-1]} step {step}'
    runs = []
    for i in indices:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    text = [str(a) if a == b else f'{a}-{b}' for a, b in runs[:RANGES]]
    if len(runs) > RANGES:
        text.append(f'... ({len(runs)} ranges)')
    return ', '.join(text)


def _value(value):
    value = float(value)
    return value if np.isfinite(value) else str(value)


def _axes(failed, axes):
    """{axis: {'all_fail': ..., 'some_fail': ..., 'pass': ...}} over each axis's indices; a
    category without indices is left out."""
    summary = {}
    for position, axis in enumerate(axes):
        other = tuple(i for i in range(failed.ndim) if i != position)
        fraction = failed.mean(axis=other) if other else failed.astype('float64')
        size = failed.shape[position]
        groups = {'all_fail': np.flatnonzero(fraction == 1.0), 'some_fail': np.flatnonzero((fraction > 0) & (fraction < 1)),
                  'pass': np.flatnonzero(fraction == 0)}
        summary[axis] = {key: index_ranges(indices, size) for key, indices in groups.items() if len(indices)}
    return summary


def diagnose_tensor(name, axes, got, expected, allowed, ok, same):
    """The diagnosis of one checked tensor, or None when every element passes.

    got/expected/allowed are float64 arrays of one shape with `axes` names, ok the elementwise
    verdict assess() computed, same where the kernel left the pre-kernel bits in place."""
    # The oracles' bounds (and some references) broadcast over an axis, e.g. a per-row bound.
    expected = np.broadcast_to(expected, got.shape)
    allowed = np.broadcast_to(allowed, got.shape)
    failed = np.broadcast_to(~ok, got.shape)
    count = int(failed.sum())
    if not count:
        return None
    nonfinite = ~np.isfinite(got)
    entry = {'tensor': name, 'axes': list(axes), 'shape': list(got.shape), 'failed': count, 'elements': int(got.size),
             'non_finite': int(nonfinite.sum()), 'unchanged_since_launch': int((same & failed).sum()),
             'failing_indices': _axes(failed, axes)}
    measurable = failed & ~nonfinite
    if measurable.any():
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(measurable, np.abs(got - expected) / allowed, -1.0)
        worst = np.unravel_index(int(np.argmax(ratio)), got.shape)
        entry['worst'] = {'index': [int(i) for i in worst], 'got': _value(got[worst]),
                          'expected': _value(expected[worst]), 'allowed_error': _value(allowed[worst])}
    entry['first_failures'] = [{'index': [int(i) for i in index], 'got': _value(got[index]),
                                'expected': _value(expected[index])} for index in first_true(failed, EXAMPLES)]
    return entry


def first_true(mask, count, chunk=1 << 16):
    """The indices (tuples) of the first `count` true elements of `mask` in row-major order,
    without listing every true element."""
    flat, found = mask.reshape(-1), []
    for start in range(0, flat.size, chunk):
        found.extend(start + int(i) for i in np.flatnonzero(flat[start:start + chunk])[:count - len(found)])
        if len(found) == count:
            break
    return [tuple(int(i) for i in np.unravel_index(index, mask.shape)) for index in found]


def diagnosis(*tensors, changed_inputs=()):
    """A failed case's `diagnosis`: diagnose_tensor() of each (name, axes, got, expected, allowed,
    ok, same) with failures, and the inputs the kernel modified."""
    entries = [entry for entry in (diagnose_tensor(*tensor) for tensor in tensors) if entry]
    result = {'tensors': entries}
    if changed_inputs:
        result['changed_inputs'] = list(changed_inputs)
    return result
