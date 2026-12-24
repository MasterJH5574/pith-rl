"""Independent CPU oracle and cases for a grouped (segment) MXFP8 GEMM with variable group sizes.

Rows of A are split into G consecutive segments by M_INDPTR, and segment g is multiplied by its own
weight B[g]; the operands are OCP MXFP8 in mxfp8_gemm's layout (E4M3 codes and plain row-major UE8M0
scale codes per 32 elements of K):

    A         uint8 [M, K]         E4M3 (e4m3fn) codes, row-major
    SFA       uint8 [M, K/32]      UE8M0 code c (scale 2^(c - 127)) of A[m, 32j:32j+32]
    B         uint8 [G, N, K]      E4M3 codes of each group's weight, row-major (K contiguous)
    SFB       uint8 [G, N, K/32]   UE8M0 code of B[g, n, 32j:32j+32]
    M_INDPTR  int32 [G + 1]        0 = M_INDPTR[0] <= M_INDPTR[1] <= ... <= M_INDPTR[G] = M
    D         bfloat16 [M, N]

    D[m, n] = bf16( sum_k e4m3(A[m, k]) 2^(SFA[m, k/32] - 127) e4m3(B[g, n, k]) 2^(SFB[g, n, k/32] - 127) ),
    M_INDPTR[g] <= m < M_INDPTR[g+1]

G = 4, M = 2048, N = 2048, K = 7168: 2048 tokens through the up projections of four DeepSeek-V3 experts
(hidden size 7168, intermediate size 2048). Segment boundaries are arbitrary (not aligned to any tile),
groups may be empty, and the sizes change between cases.

Scale codes lie in [97, 157] (2^-30 .. 2^30), or are 0 for a block whose 32 codes are all zero; so every
product and partial sum is zero or a normal float32. E4M3 codes are never NaN (0x7F, 0xFF); -0 (0x80) is
zero.

The float64 reference is exact up to 2^-40 relative. Accepted: |D - ref| <= 0.5 BF16 ULP(|ref| + E) + E,
E = 2 gamma_K sum_k |product|, gamma_K = K u / (1 - K u), u = 2^-24: the FP8 GEMM tasks' rule.
"""
import numpy as np

import block_scaled_gemm as common
from oracle_common import bf16_nan
from quant_formats import e4m3_decode, e4m3_encode, ue8m0_decode

G, M, N, K = 4, 2048, 2048, 7168
BLOCK = 32
KB = K // BLOCK
TASK_ID = 'grouped_mxfp8_gemm_e4m3_b200_4_2048_2048_7168_v1'
ENTRY = 'grouped_mxfp8_gemm'
BUFFERS = (('A', (M, K), 'uint8', 'input'), ('SFA', (M, KB), 'uint8', 'input'),
           ('B', (G, N, K), 'uint8', 'input'), ('SFB', (G, N, KB), 'uint8', 'input'),
           ('M_INDPTR', (G + 1,), 'int32', 'input'), ('D', (M, N), 'bfloat16', 'output'))
SHAPE = {'groups': G, 'M': M, 'N': N, 'K': K, 'scale_block': BLOCK,
         'layout': 'segments of A rows given by M_INDPTR (G + 1 offsets)',
         'scales': 'UE8M0 codes per row and 32 K, plain row-major [.., rows, K/32]'}
BIAS = 127
SCALE_EXPONENT = 30
# The last case's sizes, the same for every seed: the worker times the kernel on that case.
TIMED_SIZES = (613, 290, 747, 398)
TOLERANCE = ('abs(D - float64 ref) <= 0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma_K sum|products| '
             '(u = 2^-24, K = 7168)')


def check_indptr(indptr):
    indptr = np.asarray(indptr, dtype='int64')
    if indptr.shape != (G + 1,) or indptr[0] != 0 or indptr[-1] != M or (np.diff(indptr) < 0).any():
        raise ValueError(f'M_INDPTR must be nondecreasing from 0 to {M}')
    return indptr


def _check_operand(codes, scale_codes):
    """Raise outside the contract."""
    codes, scale_codes = np.asarray(codes, dtype='uint8'), np.asarray(scale_codes, dtype='uint8')
    if ((codes & 0x7F) == 0x7F).any():
        raise ValueError('E4M3 codes must not be NaN')
    zero = scale_codes == 0
    if not (zero | (np.abs(scale_codes.astype('int16') - BIAS) <= SCALE_EXPONENT)).all():
        raise ValueError(f'Scale codes must be 0 or {BIAS} +- {SCALE_EXPONENT}')
    if zero.any() and (codes.reshape(-1, BLOCK)[zero.reshape(-1)] & 0x7F).any():
        raise ValueError('A block with scale code 0 must hold only zero codes')


def _dequantize(codes, scale_codes):
    """float64 [R, K] values of codes [R, K]."""
    return common.scale_blocks(e4m3_decode(codes), ue8m0_decode(scale_codes), BLOCK)


def reference(inputs):
    """{'D': float64 [M, N], 'sumabs': sum_k |products|}."""
    indptr = check_indptr(inputs['M_INDPTR'])
    _check_operand(inputs['A'], inputs['SFA'])
    _check_operand(inputs['B'], inputs['SFB'])
    out, sumabs = np.zeros((M, N)), np.zeros((M, N))
    for g in range(G):
        rows = slice(indptr[g], indptr[g + 1])
        if indptr[g] < indptr[g + 1]:
            out[rows], sumabs[rows] = common.product(_dequantize(inputs['A'][rows], inputs['SFA'][rows]),
                                                     _dequantize(inputs['B'][g], inputs['SFB'][g]))
    return {'D': out, 'sumabs': sumabs}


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
    return (BIAS + rng.integers(low, high + 1, size=(*rows, KB))).astype('uint8')


def _case(a, sfa, b, sfb, sizes):
    sizes = np.asarray(sizes, dtype='int64')
    assert sizes.sum() == M and len(sizes) == G
    return {'A': a, 'SFA': sfa, 'B': b, 'SFB': sfb,
            'M_INDPTR': np.concatenate([[0], np.cumsum(sizes)]).astype('int32')}


def cases(seed):
    """(name, inputs) in a fixed order; random values and group sizes come from `seed`."""
    rng = np.random.default_rng(seed)
    normal, any_code = _normal_pool(rng), _finite_pool()
    rows_a, rows_b = (M,), (G, N)
    # Each group's weight has its own magnitude: a row multiplied by another group's weight is off by a
    # power of two.
    group_shift = np.array([-3, 0, 3, -6])[:, None, None]

    def scales_b(low, high):
        return (_exponents(rng, rows_b, low, high).astype('int16') + group_shift).astype('uint8')
    # Normal data, scales within a factor of 4, unequal groups with unaligned boundaries that change with
    # the seed.
    sizes = rng.multinomial(M - 4, [0.4, 0.1, 0.3, 0.2]) + 1
    yield 'random_groups', _case(common.draw(rng, normal, (M, K)), _exponents(rng, rows_a, -8, -6),
                                 common.draw(rng, normal, (G, N, K)), scales_b(-8, -6), sizes)
    # Empty groups 0 and 2, a one-row group 1, the rest in group 3.
    yield 'empty_and_tiny_groups', _case(common.draw(rng, normal, (M, K)), _exponents(rng, rows_a, -8, -6),
                                         common.draw(rng, normal, (G, N, K)), scales_b(-8, -6), [0, 1, 0, M - 1])
    # One group owns every row: a kernel that reads only group 0's weights fails here.
    yield 'single_last_group', _case(common.draw(rng, normal, (M, K)), _exponents(rng, rows_a, -8, -6),
                                     common.draw(rng, normal, (G, N, K)), scales_b(-8, -6), [0, 0, 0, M])
    # Boundaries one row either side of 128-row multiples; rows of very different magnitudes (every row
    # index of a scale matters), and one block in eight all zero with scale code 0, as a quantizer writes it.
    operands = []
    for rows in (rows_a, rows_b):
        codes = common.draw(rng, normal, (*rows, K))
        scales = (_exponents(rng, rows, -1, 1).astype('int16') + rng.integers(-12, 13, size=(*rows, 1))).astype('uint8')
        zero = rng.integers(0, 8, size=(*rows, KB)) == 0
        codes.reshape(*rows, KB, BLOCK)[zero] = 0
        scales[zero] = 0
        operands += [codes, scales]
    yield 'unaligned_boundaries', _case(*operands, [127, 513, 895, M - 127 - 513 - 895])
    # Scales that vary only along K, and moderately: every block contributes visibly.
    ek = (rng.integers(-3, 4, size=(2, KB)) + BIAS).astype('uint8')
    yield 'k_block_scales', _case(common.draw(rng, any_code, (M, K)), np.tile(ek[0], (M, 1)),
                                  common.draw(rng, any_code, (G, N, K)), np.tile(ek[1], (G, N, 1)),
                                  [256, 1000, 24, 768])
    # Only E4M3 subnormal codes (0x01-0x07) in A: decoding them as zero fails. Every row of A and of B has
    # one sign, so |D| is sum|products| and the allowance is little more than half a BF16 ULP: a D that is
    # truncated instead of rounded to nearest fails too.
    subnormal = np.resize(np.arange(1, 8), 256).astype('uint8')
    sa, sb = (rng.integers(0, 2, size=(*rows, 1), dtype='uint8') << 7 for rows in (rows_a, rows_b))
    yield 'e4m3_subnormal_codes', _case(common.draw(rng, subnormal, (M, K)) | sa, np.full((M, KB), BIAS, 'uint8'),
                                        (common.draw(rng, normal, (G, N, K)) & 0x7F) | sb, scales_b(-8, -6),
                                        rng.multinomial(M, [0.25] * 4))
    # Exact cancellation: A rows [x, x] against B rows [w, -w], x, w >= 0, each half with its own scales:
    # D is exactly 0 after a partial sum of half of sum|products|; a narrower accumulator leaves residue.
    x, w = (common.draw(rng, normal, (*rows, K // 2)) & 0x7F for rows in (rows_a, rows_b))
    sx, sw = (_exponents(rng, rows, -8, -6)[..., :KB // 2] for rows in (rows_a, rows_b))
    yield 'cancellation', _case(np.concatenate([x, x], axis=-1), np.concatenate([sx, sx], axis=-1),
                                np.concatenate([w, w | 0x80], axis=-1), np.concatenate([sw, sw], axis=-1),
                                rng.multinomial(M, [0.25] * 4))
    # Any finite codes under independent scales over the whole contract range: every scale index matters.
    yield 'independent_scales', _case(
        common.draw(rng, any_code, (M, K)), _exponents(rng, rows_a, -SCALE_EXPONENT, SCALE_EXPONENT),
        common.draw(rng, any_code, (G, N, K)), _exponents(rng, rows_b, -SCALE_EXPONENT, SCALE_EXPONENT), TIMED_SIZES)


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). The random groups, but group 1 is empty, with E4M3 subnormal rows
    and row scales far apart (block_scaled_gemm.mixed_mxfp8)."""
    inputs = common.mixed_mxfp8(next(cases(0))[1])
    inputs['M_INDPTR'] = inputs['M_INDPTR'][[0, 1, 1, 3, 4]]
    return 'mixed', inputs


def torch_reference(A, SFA, B, SFB, M_INDPTR, D):
    """Torch: FP32 dequantize-and-matmul, one GEMM per group: the baseline and a cross-check. A scale code 0
    (2^-127) only ever multiplies zeros."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False

    def dequantize(codes, scales):
        exponent = scales.to(torch.float32) - BIAS
        return codes.view(torch.float8_e4m3fn).float() * torch.exp2(exponent).repeat_interleave(BLOCK, dim=1)
    bounds = M_INDPTR.cpu().tolist()
    out = torch.empty((M, N), dtype=torch.float32, device=A.device)
    for g in range(G):
        rows = slice(bounds[g], bounds[g + 1])
        out[rows] = dequantize(A[rows], SFA[rows]) @ dequantize(B[g], SFB[g]).T
    return {'D': out.to(torch.bfloat16)}
