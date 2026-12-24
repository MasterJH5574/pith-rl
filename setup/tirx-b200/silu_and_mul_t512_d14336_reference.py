"""Shape t512_d14336 of silu_and_mul: Llama 3.1 8B: the SwiGLU activation of the MLP, intermediate
14336, on 512 tokens.

The oracle of silu_mul_reference.py with this shape's constants (and task id); its code, cases and
tolerance rule are unchanged (test_task_oracles.ShapeOracleCopyTests compares the two modules).

Independent CPU oracle and cases for SiLU-and-multiply: Y = silu(X[:, :D]) * X[:, D:].

X is BF16 [T, 2D] (the gate half, then the up half of each row), Y is BF16 [T, D]. The oracle is
float64 per element; a kernel computes in float32 and stores BF16. Accepted: within two BF16 ULP of
the float64 value plus 2^-126, under either subnormal reading of X (oracle_common). One rounding
of the product is half an ULP; kernels that also round silu(a) to BF16 before multiplying (vLLM's
silu_and_mul) reach 1.5 ULP; the rest is margin for fast exp. Flushed subnormal results fit the
2^-126. Finite inputs only.
"""
import numpy as np

from oracle_common import BF16, MIN_NORMAL, bf16_nan, bf16_ulp, finite, flush, same_bits

T, D = 512, 14336
TASK_ID = 'silu_and_mul_bf16_b200_512_14336_v1'
ENTRY = 'silu_and_mul'
BUFFERS = (('X', (T, 2 * D), 'bfloat16', 'input'), ('Y', (T, D), 'bfloat16', 'output'))
SHAPE = {'T': T, 'D': D}
ULPS = 2
TOLERANCE = 'abs(Y - float64 silu(a)*b) <= 2 BF16 ULP + 2^-126, subnormal inputs read as-is or as zero'
# The gate magnitude stays below float32 exp overflow (88.7), where kernels legitimately
# return 0 for silu(a) and the float64 value is not.
GATE_LIMIT = 80.0


def _silu_mul(x):
    a, b = x[:, :D], x[:, D:]
    return a / (1.0 + np.exp(-a)) * b


def reference(inputs):
    """float64 Y for X as given and for X with subnormals flushed."""
    x = np.asarray(inputs['X'], dtype='float64')
    finite(x)
    return {'Y': _silu_mul(x), 'Y_flushed': _silu_mul(flush(x))}


def initial_outputs(inputs, expected):
    return {'Y': bf16_nan((T, D))}


def _bf16(values):
    return np.asarray(values, dtype='float32').astype(BF16)


def cases(seed):
    """(name, {'X': BF16 [T, 2D]}) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    for scale in (0.125, 1.0, 8.0):
        yield f'random_{scale}', {'X': _bf16(rng.normal(size=(T, 2 * D)) * scale)}
    # Gate and up halves with unrelated patterns: swapping them, or reading a stride of D
    # instead of 2D, changes every row.
    gate = np.linspace(-GATE_LIMIT / 4, GATE_LIMIT / 4, T * D).reshape(T, D)
    up = ((np.arange(T * D).reshape(T, D) % 37) - 18) / 4
    yield 'distinct_halves', {'X': _bf16(np.concatenate([gate, up], axis=1))}
    # silu saturates: a for large positive gates, 0 for large negative ones.
    gate = np.tile(np.linspace(-GATE_LIMIT, GATE_LIMIT, D), (T, 1))
    yield 'saturated_gate', {'X': _bf16(np.concatenate([gate, rng.uniform(-8, 8, size=(T, D))], axis=1))}
    # A zero gate gives an exact zero, whatever the up value.
    yield 'zero_gate', {'X': _bf16(np.concatenate([np.zeros((T, D)), rng.normal(size=(T, D)) * 1e4], axis=1))}
    # Large products near the top of the useful range.
    yield 'large_products', {'X': _bf16(np.concatenate([rng.uniform(20, GATE_LIMIT, size=(T, D)),
                                                        rng.uniform(-3e4, 3e4, size=(T, D))], axis=1))}
    # Subnormal gates and up values: silu(a) = a/2 for tiny a; FTZ kernels give zero.
    tiny = rng.integers(1, 128, size=(T, 2 * D)).astype('uint16') | (rng.integers(0, 2, size=(T, 2 * D)).astype('uint16') << 15)
    tiny[:, D::2] = _bf16(rng.normal(size=(T, D // 2))).view('uint16')
    yield 'subnormal', {'X': tiny.view(BF16)}
    # Each row a different magnitude: a per-tensor shortcut cannot match.
    rows = rng.normal(size=(T, 2 * D)) * np.logspace(-20, 20, T)[:, None]
    rows[:, :D] = np.clip(rows[:, :D], -GATE_LIMIT, GATE_LIMIT)
    yield 'row_magnitudes', {'X': _bf16(rows)}


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Gates over the whole range against an unrelated pattern of up
    values large enough for products beyond FP16's range."""
    gate = np.linspace(-GATE_LIMIT, GATE_LIMIT, T * D).reshape(T, D)
    up = ((np.arange(T * D).reshape(T, D) % 37) - 18) * 256.0
    return 'mixed', {'X': _bf16(np.concatenate([gate, up], axis=1))}


def assess(before, after, expected):
    """Check the kernel's buffers `after` against inputs `before` and reference()."""
    actual = np.asarray(after['Y'], dtype='float64')
    unchanged = same_bits(after['X'], before['X'])
    errors = [np.abs(actual - expected[key]) for key in ('Y', 'Y_flushed')]
    allowed = [ULPS * bf16_ulp(expected[key]) + MIN_NORMAL for key in ('Y', 'Y_flushed')]
    valid = np.isfinite(actual) & ((errors[0] <= allowed[0]) | (errors[1] <= allowed[1]))
    delta = errors[0]
    return {'ok': bool(valid.all() and unchanged), 'failed_elements': int((~valid).sum()),
            'inputs_unchanged': unchanged, 'finite_complete': bool(np.isfinite(actual).all()),
            'max_abs_error': float(np.max(delta)) if np.isfinite(delta).all() else None,
            'max_ulp_error': float(np.max(delta / bf16_ulp(expected['Y']))) if np.isfinite(delta).all() else None}


def torch_reference(X, Y):
    """Torch float32 Y (the timing baseline and a second implementation the worker cross-checks)."""
    import torch
    x = X.float()
    return {'Y': (torch.nn.functional.silu(x[:, :D]) * x[:, D:]).to(torch.bfloat16)}
