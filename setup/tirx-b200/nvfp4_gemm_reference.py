"""Independent CPU oracle and cases for a dense NVFP4 GEMM: packed E2M1 operands, E4M3 scales per 16
elements and one float32 global scale per operand.

D = A @ B.T with NVFP4 operands in the layout of nvfp4_quantize's output (packed codes, plain row-major
scales, and the global scale the quantizer multiplied by):

    A    uint8 [M, K/2]    E2M1 codes, row-major, two per byte: A[m, 2j] in the low nibble of byte j
    SFA  uint8 [M, K/16]   E4M3 code of the scale of A[m, 16j:16j+16]
    GA   float32 [1]       global scale of A
    B    uint8 [N, K/2]    E2M1 codes, packed as A (K contiguous)
    SFB  uint8 [N, K/16]   E4M3 code of the scale of B[n, 16j:16j+16]
    GB   float32 [1]       global scale of B
    D    bfloat16 [M, N]

    D[m, n] = bf16( sum_k e2m1(A[m, k]) e4m3(SFA[m, k/16]) e2m1(B[n, k]) e4m3(SFB[n, k/16]) / (GA GB) )

The quantizer stores q = x g / S, so a decoded value is q S / g and the product divides by both global
scales.

M = 2048, N = 4096, K = 4096: twice the arithmetic of the FP8 GEMM tasks, since FP4 tensor cores run at
twice the FP8 rate.

Scale codes are 0x00..0x7E: finite and non-negative, E4M3 subnormals and zero included (a quantizer
writes zero for a block too small to represent). GA and GB lie in [2^-30, 2^30], so every product and
partial sum, before or after the division, is zero or a normal float32.

The float64 reference is exact up to 2^-40 relative. Accepted: |D - ref| <= 0.5 BF16 ULP(|ref| + E) + E,
E = 2 gamma_(K+8) sum_k |product| / (GA GB), gamma_n = n u / (1 - n u), u = 2^-24: the BF16 rounding of the
output plus twice the worst case of an FP32 accumulation of the K products in any order and up to eight
more FP32 roundings for the global scales (an approximate reciprocal of 1 ULP counts as two).
"""
import numpy as np

import block_scaled_gemm as common
from oracle_common import bf16_nan
from quant_formats import e2m1_decode, e2m1_encode, e4m3_decode, pack_e2m1

M, N, K = 2048, 4096, 4096
BLOCK = 16
KB = K // BLOCK
TASK_ID = 'nvfp4_gemm_e2m1_b200_2048_4096_4096_v1'
ENTRY = 'nvfp4_gemm'
BUFFERS = (('A', (M, K // 2), 'uint8', 'input'), ('SFA', (M, KB), 'uint8', 'input'), ('GA', (1,), 'float32', 'input'),
           ('B', (N, K // 2), 'uint8', 'input'), ('SFB', (N, KB), 'uint8', 'input'), ('GB', (1,), 'float32', 'input'),
           ('D', (M, N), 'bfloat16', 'output'))
SHAPE = {'M': M, 'N': N, 'K': K, 'scale_block': BLOCK, 'packing': 'even element in the low nibble',
         'scales': 'E4M3 codes per row and 16 K, plain row-major [rows, K/16]; one float32 global scale per operand'}
GLOBAL_EXPONENT = 30
STEPS = K + 8
MAX_SCALE = 0x7E
TOLERANCE = ('abs(D - float64 ref) <= 0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma_(K+8) sum|products| / (GA GB) '
             '(u = 2^-24, K = 4096)')
# The two float64 values of each packed byte, low nibble first.
PAIRS = e2m1_decode(np.stack([np.arange(256) & 0xF, np.arange(256) >> 4], axis=-1))


def _dequantize(packed, scale_codes):
    """float64 [R, K] values before the global scale; raises outside the contract."""
    packed, scale_codes = np.asarray(packed, dtype='uint8'), np.asarray(scale_codes, dtype='uint8')
    if (scale_codes > MAX_SCALE).any():
        raise ValueError(f'Scale codes must lie in [0, {MAX_SCALE:#x}]')
    return common.scale_blocks(PAIRS[packed].reshape(len(packed), -1), e4m3_decode(scale_codes), BLOCK)


def _global(value):
    value = np.asarray(value, dtype='float32').reshape(-1)
    if value.shape != (1,) or not 2.0**-GLOBAL_EXPONENT <= value[0] <= 2.0**GLOBAL_EXPONENT:
        raise ValueError(f'A global scale must be one float32 in [2^-{GLOBAL_EXPONENT}, 2^{GLOBAL_EXPONENT}]')
    return float(value[0])


def reference(inputs):
    """{'D': float64 [M, N], 'sumabs': sum_k |products| / (GA GB)}."""
    scale = _global(inputs['GA']) * _global(inputs['GB'])  # exact: 48 bits
    ref, sumabs = common.product(_dequantize(inputs['A'], inputs['SFA']), _dequantize(inputs['B'], inputs['SFB']))
    ref /= scale
    sumabs /= scale
    return {'D': ref, 'sumabs': sumabs}


def initial_outputs(inputs, expected):
    """NaN everywhere: a skipped write can never pass."""
    return {'D': bf16_nan((M, N))}


def allowed_error(expected):
    return common.allowed_error(expected['D'], expected['sumabs'], STEPS)


def assess(before, after, expected):
    return common.assess(before, after, expected['D'], allowed_error(expected),
                         [name for name, *_, role in BUFFERS if role == 'input'])


# ---- cases -----------------------------------------------------------------------------------

SIGNS = 0x88  # the sign bits of both nibbles


def _normal_pool(rng):
    """2^16 packed pairs of E2M1 codes of normal values scaled as a quantizer does (|x| <= 6)."""
    return pack_e2m1(e2m1_encode(np.clip(rng.normal(size=(1 << 16, 2)) * 2.5, -6.0, 6.0)))[:, 0]


def _case(a, sfa, ga, b, sfb, gb):
    return {'A': a, 'SFA': sfa, 'GA': np.array([ga], dtype='float32'),
            'B': b, 'SFB': sfb, 'GB': np.array([gb], dtype='float32')}


def _scales(rng, rows, low, high):
    return rng.integers(low, high + 1, size=(rows, KB), dtype='uint8')


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    normal, any_byte = _normal_pool(rng), np.arange(256, dtype='uint8')
    codes = lambda pool, rows: common.draw(rng, pool, (rows, K // 2))
    # Normal data: scales within a factor of 4 of the largest (0x6E..0x7E is 112..448), and the global
    # scales 448 * 6 / amax of data with largest magnitudes about 5 and 0.3.
    ga, gb = 2688 / rng.uniform(4, 6), 2688 / rng.uniform(0.2, 0.4)
    yield 'random', _case(codes(normal, M), _scales(rng, M, 0x6E, 0x7E), ga, codes(normal, N), _scales(rng, N, 0x6E, 0x7E), gb)
    # Rows of very different magnitudes, down to E4M3 subnormal scales (every row index of a scale
    # matters), and one block in eight all zero with a zero scale.
    operands = []
    for rows in (M, N):
        packed = codes(normal, rows)
        scales = np.maximum(rng.integers(0x04, 0x7F, size=(rows, 1)) - rng.integers(0, 8, size=(rows, KB)), 1).astype('uint8')
        zero = rng.integers(0, 8, size=(rows, KB)) == 0
        packed.reshape(rows, KB, BLOCK // 2)[zero] = 0
        scales[zero] = 0
        operands.append((packed, scales))
    yield 'scaled_rows_and_zero_blocks', _case(*operands[0], gb, *operands[1], ga)
    # Every code +-6 under the largest scale, and the smallest global scales: the largest sums and outputs.
    six = np.resize(np.array([0x77, 0x7F, 0xF7, 0xFF], dtype='uint8'), 256)
    top = lambda rows: np.full((rows, KB), MAX_SCALE, dtype='uint8')
    yield 'saturated_operands', _case(codes(six, M), top(M), 2.0**-30, codes(six, N), top(N), 2.0**-30)
    # Only E4M3 subnormal scales (2^-9 .. 7 * 2^-9) in A and the largest global scales: reading such a
    # scale as zero fails. Every row of A and of B has one sign, so |D| is sum|products| and the allowance is
    # little more than half a BF16 ULP: a D that is truncated instead of rounded to nearest fails too.
    sa, sb = (rng.integers(0, 2, size=(rows, 1), dtype='uint8') * np.uint8(SIGNS) for rows in (M, N))
    yield 'e4m3_subnormal_scales', _case(codes(normal, M) & (0xFF ^ SIGNS) | sa, _scales(rng, M, 1, 7), 2.0**30,
                                         codes(normal, N) & (0xFF ^ SIGNS) | sb, _scales(rng, N, 0x6E, 0x7E), 2.0**30)
    # Exact cancellation: A rows [x, x] against B rows [w, -w], x, w >= 0, each half with its own scales:
    # D is exactly 0 after a partial sum of half of sum|products|; a narrower accumulator leaves residue.
    x, w = (common.draw(rng, normal, (rows, K // 4)) & (0xFF ^ SIGNS) for rows in (M, N))
    sx, sw = (_scales(rng, rows, 0x6E, 0x7E)[:, :KB // 2] for rows in (M, N))
    yield 'cancellation', _case(np.concatenate([x, x], axis=1), np.concatenate([sx, sx], axis=1), ga,
                                np.concatenate([w, w | SIGNS], axis=1), np.concatenate([sw, sw], axis=1), gb)
    # Any codes under any scales (zero scales over nonzero codes included), global scales far apart.
    yield 'independent_scales', _case(codes(any_byte, M), _scales(rng, M, 0, MAX_SCALE), 1.7 * 2.0**-29,
                                      codes(any_byte, N), _scales(rng, N, 0, MAX_SCALE), 1.3 * 2.0**22)


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). The random case with a quarter of the rows of A under E4M3
    subnormal scales; these and a quarter of B's rows hold no negative code, so their sums do not cancel."""
    inputs = {name: x.copy() for name, x in next(cases(0))[1].items()}
    inputs['SFA'][1::4] = _scales(np.random.default_rng(0), M // 4, 1, 7)
    inputs['A'][1::4] &= 0xFF ^ SIGNS
    inputs['B'][1::4] &= 0xFF ^ SIGNS
    return 'mixed', inputs


def torch_reference(A, SFA, GA, B, SFB, GB, D):
    """Torch FP32 dequantize-and-matmul: the baseline and a cross-check (Torch's own E4M3 decode; E2M1
    by its fields: exponent bias 1, one mantissa bit)."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False

    def dequantize(packed, scales):
        code = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(packed.shape[0], -1).to(torch.int32)
        exponent, mantissa = (code >> 1) & 3, (code & 1).float()
        magnitude = torch.where(exponent == 0, mantissa * 0.5, (1 + mantissa * 0.5) * torch.exp2(exponent.float() - 1))
        value = torch.where(code >= 8, -magnitude, magnitude)
        return value * scales.view(torch.float8_e4m3fn).float().repeat_interleave(BLOCK, dim=1)
    return {'D': ((dequantize(A, SFA) @ dequantize(B, SFB).T) * (1 / (GA * GB))).to(torch.bfloat16)}
