"""Independent CPU oracle and cases for a BF16 grouped (segment) GEMM with variable group sizes.

Rows of X are split into G consecutive segments by M_INDPTR (FlashInfer's segment GEMM layout);
segment g is multiplied by its own weight W[g]:

    X         bfloat16 [M, K]     row-major
    W         bfloat16 [G, N, K]  row-major (K contiguous), one weight per group
    M_INDPTR  int32 [G + 1]       0 = M_INDPTR[0] <= M_INDPTR[1] <= ... <= M_INDPTR[G] = M
    Y         bfloat16 [M, N]     Y[r, n] = bf16( sum_k X[r, k] W[g, n, k] ),  M_INDPTR[g] <= r < M_INDPTR[g+1]

Segment boundaries are arbitrary (not aligned to any tile), groups may be empty, and the sizes
change between cases. G = 4, M = 4096, N = 2048, K = 2048: the task set's row (4 groups, variable
M) at a size where an optimal kernel (34 GFLOP of BF16 MMA) takes about 15 us.

The float64 reference is exact. Accepted: |Y - ref| <= 0.5 BF16 ULP(|ref| + E) + E with
E = 2 gamma_K sum_k |products|, gamma_K = K u / (1 - K u), u = 2^-24 (the GEMM tasks' rule).
"""
import numpy as np

from oracle_common import BF16, bf16_nan, bf16_ulp, finite, same_bits

G, M, N, K = 4, 4096, 2048, 2048
TASK_ID = 'grouped_gemm_bf16_b200_4_4096_2048_2048_v2'
ENTRY = 'grouped_gemm'
BUFFERS = (('X', (M, K), 'bfloat16', 'input'), ('W', (G, N, K), 'bfloat16', 'input'),
           ('M_INDPTR', (G + 1,), 'int32', 'input'), ('Y', (M, N), 'bfloat16', 'output'))
SHAPE = {'groups': G, 'M': M, 'N': N, 'K': K, 'layout': 'segments of X rows given by M_INDPTR (G + 1 offsets)'}
FACTOR = 2
UNIT = 2.0**-24
GAMMA_K = K * UNIT / (1 - K * UNIT)
TOLERANCE = ('abs(Y - float64 ref) <= 0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma_K sum|products| '
             '(u = 2^-24, K = 2048)')


def check_indptr(indptr):
    indptr = np.asarray(indptr, dtype='int64')
    if indptr.shape != (G + 1,) or indptr[0] != 0 or indptr[-1] != M or (np.diff(indptr) < 0).any():
        raise ValueError(f'M_INDPTR must be nondecreasing from 0 to {M}')
    return indptr


def reference(inputs):
    """{'Y': float64 [M, N], 'sumabs': sum_k |products|}."""
    indptr = check_indptr(inputs['M_INDPTR'])
    finite(inputs['X'], inputs['W'])
    x = np.asarray(inputs['X']).astype('float64')
    w = np.asarray(inputs['W']).astype('float64')
    out, sumabs = np.zeros((M, N)), np.zeros((M, N))
    for g in range(G):
        rows = slice(indptr[g], indptr[g + 1])
        out[rows] = x[rows] @ w[g].T
        sumabs[rows] = np.abs(x[rows]) @ np.abs(w[g]).T
    return {'Y': out, 'sumabs': sumabs}


def initial_outputs(inputs, expected):
    return {'Y': bf16_nan((M, N))}


def allowed_error(expected):
    bound = FACTOR * GAMMA_K * expected['sumabs']
    return 0.5 * bf16_ulp(np.abs(expected['Y']) + bound) + bound


def assess(before, after, expected):
    out = np.asarray(after['Y']).astype('float64')
    ref = expected['Y']
    allowed = allowed_error(expected)
    delta = np.abs(out - ref)
    ok = np.isfinite(out) & (delta <= allowed)
    unchanged = all(same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input')
    failed = np.argwhere(~ok)
    first = None
    if len(failed):
        i, j = failed[0]
        first = {'row': int(i), 'col': int(j), 'actual': float(out[i, j]), 'expected': float(ref[i, j]),
                 'allowed': float(allowed[i, j])}
    finite_delta = np.where(np.isfinite(delta), delta, np.inf)
    return {'ok': bool(ok.all() and unchanged), 'failed_elements': int((~ok).sum()),
            'inputs_unchanged': unchanged, 'finite_complete': bool(np.isfinite(out).all()),
            'max_abs_error': float(np.max(finite_delta)),
            'max_error_ratio': float(np.max(finite_delta / allowed)), 'first_failure': first}


# ---- cases -----------------------------------------------------------------------------------

def _case(x, w, sizes):
    sizes = np.asarray(sizes, dtype='int64')
    assert sizes.sum() == M and len(sizes) == G
    return {'X': np.asarray(x, dtype='float32').astype(BF16), 'W': np.asarray(w, dtype='float32').astype(BF16),
            'M_INDPTR': np.concatenate([[0], np.cumsum(sizes)]).astype('int32')}


def cases(seed):
    """(name, inputs) in a fixed order; random values and group sizes come from `seed`."""
    rng = np.random.default_rng(seed)
    # Unequal groups with unaligned boundaries; the sizes change with the seed.
    sizes = rng.multinomial(M - 4, [0.4, 0.1, 0.3, 0.2]) + 1
    # Each group's weight has its own magnitude: a row multiplied by another group's weight is
    # off by a power of two.
    group_scale = np.ldexp(1.0, np.array([-3, 0, 3, -6]))[:, None, None]
    yield 'random_groups', _case(rng.normal(size=(M, K)), rng.normal(size=(G, N, K)) * group_scale, sizes)
    # Empty groups 0 and 2, a one-row group 1, the rest in group 3.
    yield 'empty_and_tiny_groups', _case(rng.normal(size=(M, K)), rng.normal(size=(G, N, K)) * group_scale,
                                         [0, 1, 0, M - 1])
    # One group owns every row: a kernel that reads only group 0's weights fails here.
    yield 'single_last_group', _case(rng.normal(size=(M, K)), rng.normal(size=(G, N, K)) * group_scale, [0, 0, 0, M])
    # Boundaries one row either side of 128-row multiples, rows scaled by distinct powers of two.
    rows = np.ldexp(1.0, rng.integers(-6, 7, size=(M, 1)))
    yield 'unaligned_boundaries', _case(rng.normal(size=(M, K)) * rows, rng.normal(size=(G, N, K)) * group_scale,
                                        [127, 1025, 1919, M - 127 - 1025 - 1919])
    # Large cancelling terms (+-256 at both ends of K) around a small sum: a BF16 or FP16
    # accumulator loses the small residual.
    w = rng.normal(size=(G, N, K)) * 2.0**-9
    w[:, :, 0], w[:, :, K - 1] = 256, -256
    yield 'cancellation', _case(np.ones((M, K)), w, rng.multinomial(M, [0.25] * 4))


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). The random groups, but group 1 is empty: its rows are group
    2's."""
    inputs = next(cases(0))[1]
    return 'mixed', {**inputs, 'M_INDPTR': inputs['M_INDPTR'][[0, 1, 1, 3, 4]]}


def torch_reference(X, W, M_INDPTR, Y):
    """Torch: one FP32 GEMM of the BF16 operands per group (TF32 off): the baseline and a cross-check."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    bounds = M_INDPTR.cpu().tolist()
    out = torch.empty((M, N), dtype=torch.float32, device=X.device)
    for g in range(G):
        out[bounds[g]:bounds[g + 1]] = X[bounds[g]:bounds[g + 1]].float() @ W[g].float().T
    return {'Y': out.to(torch.bfloat16)}
