"""Independent CPU oracle and cases for a dense MXFP8 GEMM: E4M3 operands, UE8M0 scales per 32 elements.

D = A @ B.T with OCP MXFP8 operands in the layout of mxfp8_quantize's output (row-major codes, plain
row-major scales):

    A    uint8 [M, K]      E4M3 (e4m3fn) codes, row-major
    SFA  uint8 [M, K/32]   UE8M0 code c (scale 2^(c - 127)) of A[m, 32j:32j+32]
    B    uint8 [N, K]      E4M3 codes, row-major (K contiguous)
    SFB  uint8 [N, K/32]   UE8M0 code of B[n, 32j:32j+32]
    D    bfloat16 [M, N]

    D[m, n] = bf16( sum_k e4m3(A[m, k]) 2^(SFA[m, k/32] - 127) e4m3(B[n, k]) 2^(SFB[n, k/32] - 127) )

M = 2048, N = 4096, K = 2048: 2048 tokens through an MLP up projection of ratio 2, the arithmetic of
fp8_blockwise_gemm (4096 x 2048 x 2048).

Scale codes lie in [97, 157] (2^-30 .. 2^30), or are 0 for a block whose 32 codes are all zero, as the
quantizer writes it; so every product and partial sum is zero or a normal float32. E4M3 codes are never
NaN (0x7F, 0xFF); -0 (0x80) is zero.

The float64 reference is exact up to 2^-40 relative. Accepted: |D - ref| <= 0.5 BF16 ULP(|ref| + E) + E,
E = 2 gamma_K sum_k |product|, gamma_K = K u / (1 - K u), u = 2^-24: the BF16 rounding of the output plus
twice the worst case of an FP32 accumulation of the K products in any order (the FP8 GEMM tasks' rule).
"""
import numpy as np

import block_scaled_gemm as common
from oracle_common import bf16_nan
from quant_formats import e4m3_decode, e4m3_encode, ue8m0_decode

M, N, K = 2048, 4096, 2048
BLOCK = 32
KB = K // BLOCK
TASK_ID = 'mxfp8_gemm_e4m3_b200_2048_4096_2048_v1'
ENTRY = 'mxfp8_gemm'
BUFFERS = (('A', (M, K), 'uint8', 'input'), ('SFA', (M, KB), 'uint8', 'input'),
           ('B', (N, K), 'uint8', 'input'), ('SFB', (N, KB), 'uint8', 'input'),
           ('D', (M, N), 'bfloat16', 'output'))
SHAPE = {'M': M, 'N': N, 'K': K, 'scale_block': BLOCK,
         'scales': 'UE8M0 codes per row and 32 K, plain row-major [rows, K/32]'}
BIAS = 127
SCALE_EXPONENT = 30
TOLERANCE = ('abs(D - float64 ref) <= 0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma_K sum|products| '
             '(u = 2^-24, K = 2048)')


def _dequantize(codes, scale_codes):
    """float64 [R, K] values; raises outside the contract."""
    codes, scale_codes = np.asarray(codes, dtype='uint8'), np.asarray(scale_codes, dtype='uint8')
    zero = scale_codes == 0
    if not (zero | (np.abs(scale_codes.astype('int64') - BIAS) <= SCALE_EXPONENT)).all():
        raise ValueError(f'Scale codes must be 0 or {BIAS} +- {SCALE_EXPONENT}')
    if zero.any() and (codes.reshape(len(codes), -1, BLOCK)[zero] & 0x7F).any():
        raise ValueError('A block with scale code 0 must hold only zero codes')
    return common.scale_blocks(e4m3_decode(codes), ue8m0_decode(scale_codes), BLOCK)


def reference(inputs):
    """{'D': float64 [M, N], 'sumabs': sum_k |products|}."""
    ref, sumabs = common.product(_dequantize(inputs['A'], inputs['SFA']), _dequantize(inputs['B'], inputs['SFB']))
    return {'D': ref, 'sumabs': sumabs}


def initial_outputs(inputs, expected):
    """NaN everywhere: a skipped write can never pass."""
    return {'D': bf16_nan((M, N))}


def allowed_error(expected):
    return common.allowed_error(expected['D'], expected['sumabs'], K)


def assess(before, after, expected):
    return common.assess(before, after, expected['D'], allowed_error(expected),
                         [name for name, *_, role in BUFFERS if role == 'input'])


# ---- cases -----------------------------------------------------------------------------------

def _normal_pool(rng):
    """2^16 E4M3 codes of normal values scaled as a quantizer does (largest magnitudes near 448)."""
    return e4m3_encode(np.clip(rng.normal(size=1 << 16) * 110.0, -448.0, 448.0))


def _finite_pool():
    """All 254 finite E4M3 codes, two of them twice."""
    codes = np.arange(256)
    return np.where((codes & 0x7F) == 0x7F, codes - 1, codes).astype('uint8')


def _exponents(rng, rows, low, high):
    return (BIAS + rng.integers(low, high + 1, size=(rows, KB))).astype('uint8')


def _case(a, sfa, b, sfb):
    return {'A': a, 'SFA': sfa, 'B': b, 'SFB': sfb}


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    normal, any_code = _normal_pool(rng), _finite_pool()
    unit = lambda rows: np.full((rows, KB), BIAS, dtype='uint8')
    # Normal data: blocks of similar magnitude, scales within a factor of 4.
    yield 'random', _case(common.draw(rng, normal, (M, K)), _exponents(rng, M, -8, -6),
                          common.draw(rng, normal, (N, K)), _exponents(rng, N, -8, -6))
    # Rows of very different magnitudes (every row index of a scale matters), and one block in eight all
    # zero with scale code 0, as the quantizer writes it.
    operands = []
    for rows in (M, N):
        codes = common.draw(rng, normal, (rows, K))
        scales = (_exponents(rng, rows, -1, 1).astype('int64') + rng.integers(-12, 13, size=(rows, 1))).astype('uint8')
        zero = rng.integers(0, 8, size=(rows, KB)) == 0
        codes.reshape(rows, KB, BLOCK)[zero] = 0
        scales[zero] = 0
        operands += [codes, scales]
    yield 'scaled_rows_and_zero_blocks', _case(*operands)
    # Scales that vary only along K, and moderately: every block contributes visibly.
    ek = rng.integers(-3, 4, size=(2, KB)) + BIAS
    yield 'k_block_scales', _case(
        common.draw(rng, any_code, (M, K)), np.tile(ek[0], (M, 1)).astype('uint8'),
        common.draw(rng, any_code, (N, K)), np.tile(ek[1], (N, 1)).astype('uint8'))
    # Every operand saturated at +-448 (0x7E / 0xFE): the largest products and sums (exact in FP32).
    signs = np.array([0x7E, 0xFE] * 128, dtype='uint8')
    yield 'saturated_operands', _case(common.draw(rng, signs, (M, K)), unit(M), common.draw(rng, signs, (N, K)), unit(N))
    # Only E4M3 subnormal codes (0x01-0x07) in A: decoding them as zero fails. Every row of A and of B has
    # one sign, so |D| is sum|products| and the allowance is little more than half a BF16 ULP: a D that is
    # truncated instead of rounded to nearest fails too.
    subnormal = np.resize(np.arange(1, 8), 256).astype('uint8')
    sa, sb = (rng.integers(0, 2, size=(rows, 1), dtype='uint8') << 7 for rows in (M, N))
    yield 'e4m3_subnormal_codes', _case(common.draw(rng, subnormal, (M, K)) | sa, unit(M),
                                        (common.draw(rng, normal, (N, K)) & 0x7F) | sb, _exponents(rng, N, -8, -6))
    # Exact cancellation: A rows [x, x] against B rows [w, -w], x, w >= 0, each half with its own scales:
    # D is exactly 0 after a partial sum of half of sum|products|; a narrower accumulator leaves residue.
    x, w = (common.draw(rng, normal, (rows, K // 2)) & 0x7F for rows in (M, N))
    sx, sw = (_exponents(rng, rows, -8, -6)[:, :KB // 2] for rows in (M, N))
    yield 'cancellation', _case(np.concatenate([x, x], axis=1), np.concatenate([sx, sx], axis=1),
                                np.concatenate([w, w | 0x80], axis=1), np.concatenate([sw, sw], axis=1))
    # Any finite codes under independent scales over the whole contract range: every scale index matters.
    yield 'independent_scales', _case(
        common.draw(rng, any_code, (M, K)), _exponents(rng, M, -SCALE_EXPONENT, SCALE_EXPONENT),
        common.draw(rng, any_code, (N, K)), _exponents(rng, N, -SCALE_EXPONENT, SCALE_EXPONENT))


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). The random case with E4M3 subnormal rows and row scales far apart
    (block_scaled_gemm.mixed_mxfp8)."""
    return 'mixed', common.mixed_mxfp8(next(cases(0))[1])


def torch_reference(A, SFA, B, SFB, D):
    """Torch FP32 dequantize-and-matmul: the baseline and a cross-check. Torch's own E4M3 decode; a scale
    code 0 (2^-127) only ever multiplies zeros."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False

    def dequantize(codes, scales):
        exponent = scales.to(torch.float32) - BIAS
        return codes.view(torch.float8_e4m3fn).float() * torch.exp2(exponent).repeat_interleave(BLOCK, dim=1)
    return {'D': (dequantize(A, SFA) @ dequantize(B, SFB).T).to(torch.bfloat16)}
