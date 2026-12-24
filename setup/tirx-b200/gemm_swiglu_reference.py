"""Independent CPU oracle and cases for a BF16 GEMM with a fused SwiGLU epilogue.

    X  bfloat16 [M, K]     row-major
    W  bfloat16 [2N, K]    row-major (K contiguous): rows 0..N-1 are the gate weights, rows
                           N..2N-1 the up weights
    Y  bfloat16 [M, N]     Y[m, n] = bf16( silu(g) * u ),  silu(g) = g / (1 + exp(-g)),
                           g = sum_k X[m, k] W[n, k],  u = sum_k X[m, k] W[N + n, k]

g and u are accumulated in FP32 and the epilogue is computed from them in FP32 (neither rounded
to BF16 first). M = 4096, N = 1024, K = 2048: the task set's row (silu(gate) * up fused, 512-1024)
with M raised to 4096 so an optimal kernel (34 GFLOP of BF16 MMA) takes about 15 us.

The float64 reference is exact up to 2^-40 relative before silu, and silu is evaluated in float64.
Accepted: |Y - ref| <= 0.5 BF16 ULP(|ref| + E) + E with

    E = S Eg (|u| + Eu) + (|silu(g)| + S Eg) Eu + 2^-20 (1 + |g|) |silu(g) u| + 2^-126 (1 + |g u|),

Eg, Eu = 2 gamma_K sum_k |products| of g and u (gamma_K = K u / (1 - K u), unit roundoff 2^-24:
the GEMM tasks' FP32 accumulation margin), S = 1.1 >= max |silu'|, and 2^-20 (1 + |g|) the
relative error of an FP32 epilogue with approximate exp2 and reciprocal (ex2.approx's argument
g log2(e) carries 2^-24 |g| relative error into exp(-g); ex2/rcp/mul add a few 2^-23). The last
term admits a sigmoid factor flushed to zero below 2^-126 (FTZ reciprocal; oracle_common policy).
"""
import numpy as np

from oracle_common import BF16, bf16_nan, bf16_ulp, finite, same_bits

M, N, K = 4096, 1024, 2048
TASK_ID = 'gemm_swiglu_bf16_b200_4096_1024_2048_v2'
ENTRY = 'gemm_swiglu'
BUFFERS = (('X', (M, K), 'bfloat16', 'input'), ('W', (2 * N, K), 'bfloat16', 'input'),
           ('Y', (M, N), 'bfloat16', 'output'))
SHAPE = {'M': M, 'N': N, 'K': K, 'operation': 'Y = silu(X @ W[:N].T) * (X @ W[N:].T)',
         'layouts': 'X [M,K], W [2N,K] (gate rows then up rows), Y [M,N] row-major'}
FACTOR = 2
UNIT = 2.0**-24
GAMMA_K = K * UNIT / (1 - K * UNIT)
SILU_SLOPE = 1.1
EPILOGUE = 2.0**-20
TOLERANCE = ('abs(Y - float64 ref) <= 0.5 BF16 ULP(|ref| + E) + E, E = 1.1 Eg (|u| + Eu) + (|silu(g)| + 1.1 Eg) Eu '
             '+ 2^-20 (1 + |g|) |silu(g) u| + 2^-126 (1 + |g u|), Eg/Eu = 2 gamma_K sum|products| (eps = 2^-24, K = 2048)')


def silu(g):
    """float64 silu without overflow: g / (1 + e^-g) for g >= 0, g e^g / (1 + e^g) below."""
    g = np.asarray(g, dtype='float64')
    e = np.exp(-np.abs(g))
    return np.where(g >= 0, g / (1 + e), g * e / (1 + e))


def reference(inputs):
    """{'Y': float64 [M, N], 'allowed_extra': E}."""
    finite(inputs['X'], inputs['W'])
    x = np.asarray(inputs['X']).astype('float64')
    w = np.asarray(inputs['W']).astype('float64')
    gu = x @ w.T
    sumabs = np.abs(x) @ np.abs(w).T
    g, u = gu[:, :N], gu[:, N:]
    eg, eu = FACTOR * GAMMA_K * sumabs[:, :N], FACTOR * GAMMA_K * sumabs[:, N:]
    s = silu(g)
    y = s * u
    extra = (SILU_SLOPE * eg * (np.abs(u) + eu) + (np.abs(s) + SILU_SLOPE * eg) * eu
             + EPILOGUE * (1 + np.abs(g)) * np.abs(y) + 2.0**-126 * (1 + np.abs(g * u)))
    return {'Y': y, 'extra': extra}


def initial_outputs(inputs, expected):
    return {'Y': bf16_nan((M, N))}


def allowed_error(expected):
    return 0.5 * bf16_ulp(np.abs(expected['Y']) + expected['extra']) + expected['extra']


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

def _case(x, w):
    return {'X': np.asarray(x, dtype='float32').astype(BF16), 'W': np.asarray(w, dtype='float32').astype(BF16)}


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    # Gate pre-activations of standard deviation about 4 (silu's curved region and both tails) and
    # 64 (saturation to g or to 0, and sigmoid factors below 2^-126).
    for i, scale in enumerate((2.0**-3.5, 2.0**-0.5)):
        yield f'random_{i}', _case(rng.normal(size=(M, K)) * 0.5, rng.normal(size=(2 * N, K)) * scale)
    # Gate and up weights of very different magnitudes: swapping them, or reading one half of W
    # for both, changes Y by orders of magnitude.
    w = rng.normal(size=(2 * N, K)) * 2.0**-5
    w[N:] *= 64
    yield 'gate_up_asymmetric', _case(rng.normal(size=(M, K)), w)
    # Rows of X and columns of Y scaled by distinct powers of two: a misplaced tile is visible.
    rows = np.ldexp(1.0, rng.integers(-6, 4, size=(M, 1)))
    cols = np.ldexp(1.0, rng.integers(-6, 4, size=(N, 1)))
    w = rng.normal(size=(2 * N, K)) * 2.0**-5
    w[:N] *= cols
    w[N:] *= cols[::-1]
    yield 'scaled_rows', _case(rng.normal(size=(M, K)) * rows, w)
    # Sums of positive products only (sum|products| = |g|, |u|): the accumulation bound is tight,
    # so g or u rounded to BF16 before the epilogue exceeds it.
    yield 'positive_sums', _case(np.abs(rng.normal(size=(M, K))) * 2.0**-3,
                                 np.abs(rng.normal(size=(2 * N, K))) * 2.0**-5)
    # Large cancelling gate terms (+-64 at both ends of K) around a small sum: a BF16 or FP16
    # accumulator of g loses the small residual.
    x = np.ones((M, K))
    w = rng.normal(size=(2 * N, K)) * 2.0**-9
    w[:N, 0], w[:N, K - 1] = 64, -64
    yield 'cancellation', _case(x, w)


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Gates of deviation about 4; a quarter of the rows has positive
    sums only, in another quarter the deviation is about 100."""
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=(M, K)) * 0.5, rng.normal(size=(2 * N, K)) * 2.0**-3.5
    x[1::4], w[1::4] = np.abs(x[1::4]) / 8, np.abs(w[1::4]) / 32
    x[2::4] *= 25
    return 'mixed', _case(x, w)


def torch_reference(X, W, Y):
    """Torch: an FP32 GEMM of the BF16 operands (TF32 off), then silu(g) * u in FP32: the timing
    baseline and a cross-check."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    gu = X.float() @ W.float().T
    g, u = gu[:, :N], gu[:, N:]
    return {'Y': (torch.nn.functional.silu(g) * u).to(torch.bfloat16)}
