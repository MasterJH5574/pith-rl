"""Independent CPU oracle and cases for a dense FP8 blockwise-scaled GEMM (DeepGEMM's fp8_gemm_nt).

D = A @ B.T with FP8 E4M3 operands and power-of-two block scales (A per-token 1x128, B per-block
128x128), the scale scheme of grouped_fp8_gemm, whose oracle this one reuses with a single group
and no row layout:

    A    uint8 [M, K]             E4M3 (e4m3fn) codes, row-major
    SFA  float32 [M, K/128]       scale of A[m, 128j:128j+128]
    B    uint8 [N, K]             E4M3 codes, row-major (K contiguous)
    SFB  float32 [N/128, K/128]   scale of B[128i:128i+128, 128j:128j+128]
    D    bfloat16 [M, N]

    D[m, n] = bf16( sum_k e4m3(A[m, k]) * SFA[m, k/128] * e4m3(B[n, k]) * SFB[n/128, k/128] )

M = 4096, N = 2048, K = 2048: the task set's row (256 x 512 x 1024) scaled up so an optimal kernel
takes about 10 us; the judge's oracle work stays near its 25 s budget.

Scales are powers of two 2^e with |e| <= 40 (UE8M0 codes), SFA * SFB within [2^-60, 2^60], E4M3
codes never NaN. The float64 reference is exact up to 2^-40 relative. Accepted:
|D - ref| <= 0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma_K sum_k |product|, gamma_K = K u / (1 - K u),
u = 2^-24 (grouped_fp8_gemm's rule at K = 2048).
"""
import numpy as np

from grouped_fp8_gemm_reference import (BLOCK, PRODUCT_EXPONENT, SCALE_EXPONENT, _check_scales, mixed_fp8,
                                        _quantize, _random_codes)
from oracle_common import bf16_nan, bf16_ulp, same_bits
from quant_formats import e4m3_decode

M, N, K = 4096, 2048, 2048
KB, NB = K // BLOCK, N // BLOCK
TASK_ID = 'fp8_blockwise_gemm_e4m3_b200_4096_2048_2048_v2'
ENTRY = 'fp8_blockwise_gemm'
BUFFERS = (('A', (M, K), 'uint8', 'input'), ('SFA', (M, KB), 'float32', 'input'),
           ('B', (N, K), 'uint8', 'input'), ('SFB', (NB, KB), 'float32', 'input'),
           ('D', (M, N), 'bfloat16', 'output'))
SHAPE = {'M': M, 'N': N, 'K': K, 'scale_block': BLOCK,
         'scales': 'SFA per row and 128 K (1x128), SFB per 128 N x 128 K block, powers of two'}
FACTOR = 2
UNIT = 2.0**-24
GAMMA_K = K * UNIT / (1 - K * UNIT)
TOLERANCE = ('abs(D - float64 ref) <= 0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma_K sum|products| '
             '(u = 2^-24, K = 2048)')


def dequantize(inputs):
    """float64 (a [M, K], b [N, K]) of the scaled operands; exact."""
    sfa, sfb = _check_scales(inputs['SFA']), _check_scales(inputs['SFB'])
    ea, eb = np.log2(sfa), np.log2(sfb)
    if (ea.max(axis=0) + eb.max(axis=0) > PRODUCT_EXPONENT).any() or (
            ea.min(axis=0) + eb.min(axis=0) < -PRODUCT_EXPONENT).any():
        raise ValueError(f'SFA * SFB must lie in [2^-{PRODUCT_EXPONENT}, 2^{PRODUCT_EXPONENT}]')
    a = e4m3_decode(inputs['A']) * np.repeat(sfa, BLOCK, axis=1)
    b = e4m3_decode(inputs['B']) * np.repeat(np.repeat(sfb, BLOCK, axis=0), BLOCK, axis=1)
    return a, b


def reference(inputs):
    """{'D': float64 [M, N], 'sumabs': sum_k |products|}."""
    a, b = dequantize(inputs)
    return {'D': a @ b.T, 'sumabs': np.abs(a) @ np.abs(b).T}


def initial_outputs(inputs, expected):
    return {'D': bf16_nan((M, N))}


def allowed_error(expected):
    bound = FACTOR * GAMMA_K * expected['sumabs']
    return 0.5 * bf16_ulp(np.abs(expected['D']) + bound) + bound


def assess(before, after, expected):
    out = np.asarray(after['D']).astype('float64')
    ref = expected['D']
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

def _case(a, sfa, b, sfb):
    return {'A': np.asarray(a, dtype='uint8'), 'SFA': np.asarray(sfa, dtype='float32'),
            'B': np.asarray(b, dtype='uint8'), 'SFB': np.asarray(sfb, dtype='float32')}


def _quantized(rng, x_a=None, x_b=None):
    a, sfa = _quantize(rng.normal(size=(M, K)) if x_a is None else x_a, (1, BLOCK))
    b, sfb = _quantize(rng.normal(size=(N, K)) if x_b is None else x_b, (BLOCK, BLOCK))
    return a, sfa, b, sfb


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    yield 'random', _case(*_quantized(rng))
    # Rows and columns of very different magnitudes (DeepGEMM's per-token / per-block casts):
    # every scale index matters.
    rows = np.ldexp(1.0, rng.integers(-12, 13, size=(M, 1)))
    cols = np.ldexp(1.0, rng.integers(-12, 13, size=(N, 1)))
    yield 'scaled_rows_and_blocks', _case(*_quantized(rng, rng.normal(size=(M, K)) * rows,
                                                      rng.normal(size=(N, K)) * cols))
    # Arbitrary codes (E4M3 subnormals and +-448 included) with independent per-row and per-block
    # scales whose per-K-block sums stay within the product bound.
    ea = rng.integers(-SCALE_EXPONENT, SCALE_EXPONENT + 1, size=(M, KB))
    eb = rng.integers(-SCALE_EXPONENT, SCALE_EXPONENT + 1, size=(NB, KB))
    eb = np.clip(eb, (-PRODUCT_EXPONENT - ea.min(axis=0))[None, :], (PRODUCT_EXPONENT - ea.max(axis=0))[None, :])
    yield 'independent_scales', _case(_random_codes(rng, (M, K)), np.ldexp(1.0, ea), _random_codes(rng, (N, K)),
                                      np.ldexp(1.0, eb))
    # Scales that vary only along K: applying one K block's scale to every block fails.
    ek = rng.integers(-20, 21, size=KB)
    yield 'k_block_scales', _case(_random_codes(rng, (M, K)), np.tile(np.ldexp(1.0, ek), (M, 1)),
                                  _random_codes(rng, (N, K)), np.tile(np.ldexp(1.0, -ek[::-1] // 2), (NB, 1)))
    # Every operand saturated at +-448 (0x7E / 0xFE): the largest products and sums (exact in FP32).
    a = np.where(rng.integers(0, 2, size=(M, K)), 0x7E, 0xFE)
    b = np.where(rng.integers(0, 2, size=(N, K)), 0x7E, 0xFE)
    yield 'saturated_operands', _case(a, np.ones((M, KB)), b, np.ones((NB, KB)))
    # Only E4M3 subnormal codes (0x01-0x07, both signs) in A: decoding them as zero fails.
    a = rng.integers(1, 8, size=(M, K), dtype='uint8') | (rng.integers(0, 2, size=(M, K), dtype='uint8') << 7)
    b, sfb = _quantize(rng.normal(size=(N, K)), (BLOCK, BLOCK))
    yield 'e4m3_subnormal_codes', _case(a, np.ones((M, KB)), b, sfb)
    # Exact cancellation: B rows [w, -w] against A rows [x, x], x, w >= 0: D is exactly 0 after a
    # partial sum of half of sum|products|; an accumulator narrower than FP32 leaves residue.
    half = np.abs(rng.normal(size=(N, K // 2)))
    x = np.abs(rng.normal(size=(M, K // 2)))
    yield 'cancellation', _case(*_quantized(rng, np.concatenate([x, x], axis=-1),
                                            np.concatenate([half, -half], axis=-1)))


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). The random case with subnormal codes and scales far apart
    (grouped_fp8_gemm_reference.mixed_fp8)."""
    return 'mixed', mixed_fp8(next(cases(0))[1])


def torch_reference(A, SFA, B, SFB, D):
    """Torch FP32 dequantize-and-matmul: the baseline and a cross-check."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    a = A.view(torch.float8_e4m3fn).float() * SFA.repeat_interleave(BLOCK, dim=1)
    b = B.view(torch.float8_e4m3fn).float() * SFB.repeat_interleave(BLOCK, dim=0).repeat_interleave(BLOCK, dim=1)
    return {'D': (a @ b.T).to(torch.bfloat16)}
