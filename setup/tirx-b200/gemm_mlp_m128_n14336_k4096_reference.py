"""Shape m128_n14336_k4096 of gemm_mlp: Llama 3.1 8B: the MLP gate (or up) projection, hidden 4096 to
intermediate 14336, of a 128-token chunk.

The oracle of gemm_mlp_reference.py with this shape's constants (and task id); its code, cases and
tolerance rule are unchanged (test_task_oracles.ShapeOracleCopyTests compares the two modules).

Independent CPU oracle and cases for a BF16 GEMM at a wide-N, small-M ("MLP") shape.

C = A @ B.T with row-major BF16 operands and FP32 accumulation:

    A  bfloat16 [M, K]  row-major
    B  bfloat16 [N, K]  row-major (K contiguous)
    C  bfloat16 [M, N]  C[m, n] = bf16( sum_k A[m, k] * B[n, k] )


The float64 reference is exact (each BF16 product is exact in float64, and a 4096-term float64
sum of them adds at most 2^-40 relative). Accepted: |C - ref| <= 0.5 BF16 ULP(|ref| + E) + E with
E = 2 gamma_K sum_k |A[m, k] B[n, k]|, gamma_K = K u / (1 - K u), u = 2^-24: the final BF16 rounding
plus twice the worst-case error of an FP32 sum of the K products in any order (the margin of the
GEMM and grouped FP8 GEMM tasks). Measured FP32 accumulations stay far below gamma_K
(test_task_oracles.GemmMlpTests); an accumulator narrower than FP32 fails the cancellation case.
Where every FP32 partial sum is exact in any order (all products are multiples of 2^q, q the
lowest set bit in the row of A plus that in the row of B, and sum|products| < 2^(24+q): the
permutation, zeros, ones and integer_sums cases), C must equal bf16(ref) bit for bit.
"""
import numpy as np

from oracle_common import BF16, bf16_nan, bf16_ulp, finite, same_bits, to_bf16

M, N, K = 128, 14336, 4096
TASK_ID = 'gemm_mlp_bf16_b200_128_14336_4096_v1'
ENTRY = 'gemm_mlp'
BUFFERS = (('A', (M, K), 'bfloat16', 'input'), ('B', (N, K), 'bfloat16', 'input'),
           ('C', (M, N), 'bfloat16', 'output'))
SHAPE = {'M': M, 'N': N, 'K': K, 'operation': 'C = A @ B.T', 'layouts': 'A [M,K], B [N,K], C [M,N] row-major'}
FACTOR = 2
UNIT = 2.0**-24
GAMMA_K = K * UNIT / (1 - K * UNIT)
TOLERANCE = ('abs(C - float64 ref) <= 0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma_K sum|products| '
             '(u = 2^-24, K = 4096); bit-exact bf16(ref) where every FP32 partial sum is exact')


def _lowest_bit(x):
    """Per row, the exponent of the lowest set bit of any nonzero element (|v| = f 2^e, f in
    [0.5, 1) with 8 significant bits, so f 2^8 is an integer); +inf for an all-zero row."""
    f, exponent = np.frexp(np.abs(x))
    mantissa = (f * 256).astype('int64')
    low = np.log2(np.maximum(mantissa & -mantissa, 1))
    return np.where(x != 0, exponent - 8.0 + low, np.inf).min(axis=1)


def reference(inputs):
    """{'C': float64 [M, N], 'sumabs': sum_k |products|, 'exact': where an FP32 sum is exact}."""
    finite(inputs['A'], inputs['B'])
    a = np.asarray(inputs['A']).astype('float64')
    b = np.asarray(inputs['B']).astype('float64')
    sumabs = np.abs(a) @ np.abs(b).T
    lowest = _lowest_bit(a)[:, None] + _lowest_bit(b)[None, :]
    with np.errstate(over='ignore', invalid='ignore'):
        exact = (sumabs == 0) | (sumabs < np.exp2(np.minimum(24 + lowest, 1000)))
    return {'C': a @ b.T, 'sumabs': sumabs, 'exact': exact}


def initial_outputs(inputs, expected):
    """NaN everywhere: a skipped write can never pass."""
    return {'C': bf16_nan((M, N))}


def allowed_error(expected):
    bound = FACTOR * GAMMA_K * expected['sumabs']
    return 0.5 * bf16_ulp(np.abs(expected['C']) + bound) + bound


def assess(before, after, expected):
    out = np.asarray(after['C']).astype('float64')
    ref = expected['C']
    allowed = allowed_error(expected)
    delta = np.abs(out - ref)
    ok = np.isfinite(out) & (delta <= allowed)
    exact = expected['exact']
    ok &= ~exact | (np.asarray(after['C']).view('uint16') == to_bf16(ref).view('uint16'))
    unchanged = all(same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input')
    failed = np.argwhere(~ok)
    first = None
    if len(failed):
        i, j = failed[0]
        first = {'row': int(i), 'col': int(j), 'actual': float(out[i, j]), 'expected': float(ref[i, j]),
                 'allowed': float(allowed[i, j])}
    finite_delta = np.where(np.isfinite(delta), delta, np.inf)
    return {'ok': bool(ok.all() and unchanged), 'failed_elements': int((~ok).sum()),
            'exact_elements': int(exact.sum()), 'inputs_unchanged': unchanged,
            'finite_complete': bool(np.isfinite(out).all()),
            'max_abs_error': float(np.max(finite_delta)),
            'max_error_ratio': float(np.max(finite_delta / allowed)), 'first_failure': first}


# ---- cases -----------------------------------------------------------------------------------

def _case(a, b):
    return {'A': np.asarray(a, dtype='float32').astype(BF16), 'B': np.asarray(b, dtype='float32').astype(BF16)}


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    return bf16_gemm_cases(seed, M, N, K)


def bf16_gemm_cases(seed, M, N, K):
    """The BF16 GEMM cases at any shape (shared with gemv_decode_reference)."""
    rng = np.random.default_rng(seed)
    for i, scale in enumerate((0.125, 1.0, 8.0)):
        yield f'random_{i}', _case(rng.normal(size=(M, K)) * scale, rng.normal(size=(N, K)) * scale)
    # Rows of A and B scaled by distinct powers of two: a swapped or misplaced tile changes the
    # magnitude of whole blocks of C.
    rows = np.ldexp(1.0, rng.integers(-8, 9, size=(M, 1)))
    cols = np.ldexp(1.0, rng.integers(-8, 9, size=(N, 1)))
    yield 'scaled_rows', _case(rng.normal(size=(M, K)) * rows, rng.normal(size=(N, K)) * cols)
    # Each B row is one unit vector (column p(n) of the identity): C[m, n] = A[m, p(n)], exactly.
    p = np.concatenate([rng.permutation(K) for _ in range(-(-N // K))])[:N]
    b = np.zeros((N, K), dtype='float32')
    b[np.arange(N), p] = 1.0
    ramp = ((np.arange(M * K).reshape(M, K) % 31) - 15).astype('float32') / 8
    yield 'permutation', _case(ramp, b)
    yield 'zeros', _case(np.zeros((M, K)), rng.normal(size=(N, K)))
    yield 'ones', _case(np.ones((M, K)), np.ones((N, K)))
    # Large partial sums with small residuals: +-256 at both ends of K around small values of many
    # magnitudes, so the result is the small (inexact) sum; a BF16 or FP16 accumulator loses it.
    b = rng.normal(size=(N, K)) * 2.0**-4
    b[:, 0], b[:, K - 1] = 256, -256
    # The workers time the candidate on the last case, so this one (drawn here to keep the random
    # stream) is yielded last: the calibrated reference_ms were measured on it.
    cancellation = _case(np.ones((M, K)), b)
    # Small integers: every FP32 partial sum is exact in any order, so C must equal bf16(ref) bit for
    # bit (the exact rule) on sums that need more than 8 significant bits.
    yield 'integer_sums', _case(rng.integers(-4, 5, size=(M, K)), rng.integers(-4, 5, size=(N, K)))
    yield 'cancellation', cancellation


def mixed_case(M, N, K):
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Normal operands; a quarter of the rows holds small integers,
    whose sums are exact in FP32, and in another quarter +-256 cancels."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(M, K)), rng.normal(size=(N, K))
    for x in (a, b):
        x[1::4] = rng.integers(-4, 5, size=x[1::4].shape)
    a[2::4, 0] = a[2::4, -1] = 1
    b[2::4] /= 16
    b[2::4, 0], b[2::4, -1] = 256, -256
    return _case(a, b)


def numsim_case():
    return 'mixed', mixed_case(M, N, K)


def torch_reference(A, B, C):
    """Torch BF16 GEMM with FP32 accumulation (cuBLAS on the GPU; FP32 matmul on the CPU): the
    timing baseline and a cross-check."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if A.is_cuda:
        return {'C': torch.matmul(A, B.T)}
    return {'C': (A.float() @ B.float().T).to(torch.bfloat16)}
