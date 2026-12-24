"""Independent CPU oracle and cases for an M-grouped FP8 GEMM, contiguous layout (DeepGEMM style).

D[r, :] = A[r, :] @ B[g].T for each row r of group g = M_INDICES[r], with FP8 E4M3 operands and
power-of-two block scales (DeepGEMM's m_grouped_fp8_gemm_nt_contiguous with UE8M0 scales: A
per-token 1x128, B per-block 128x128):

    A    uint8 [M, K]        E4M3 (e4m3fn) codes, row-major
    SFA  float32 [M, K/128]  scale of A[r, 128j:128j+128]
    B    uint8 [G, N, K]     E4M3 codes of each group's weight, row-major (K contiguous)
    SFB  float32 [G, N/128, K/128]  scale of B[g, 128i:128i+128, 128j:128j+128]
    M_INDICES int32 [M]      group of each row, or -1 for a padding row
    D    bfloat16 [M, N]     output

    D[r, n] = bf16( sum_k e4m3(A[r, k]) * SFA[r, k/128] * e4m3(B[g, n, k]) * SFB[g, n/128, k/128] )

The group layout is DeepGEMM's contiguous one: every 128-row block of A holds rows of at most one
group, starting at the block's first row, followed only by padding rows (-1). A block whose first
row is -1 is all padding. Groups can be empty, appear in any order and span several blocks. The
rows of padding are not checked (a kernel may skip or compute them).

Every scale is a power of two 2^e with -40 <= e <= 40 (its float32 exponent field is the UE8M0
code e + 127), and SFA * SFB lies in [2^-60, 2^60], so every product and partial sum is a normal
float32. E4M3 codes are never NaN (0x7F, 0xFF); -0 (0x80) is zero.

The float64 reference is exact up to 2^-40 relative (each product is exact; the K sum adds 1e-13).
Accepted: |D - ref| <= 0.5 BF16 ULP(|ref| + E) + E with E = 2 gamma_K sum_k |product|, gamma_K =
K u / (1 - K u), u = 2^-24: the final BF16 rounding plus twice the worst-case error of an FP32
accumulation of the K products in any order (FP32 block-scaled tensor-core accumulation, per-K-block
FP32 partial sums scaled afterwards, or a sequential FMA chain all fit; GEMM's 2 gamma_K margin).
Measured FP32 accumulations stay far below gamma_K (test_task_oracles.GroupedFp8GemmTests); an
accumulator narrower than FP32 fails the cancellation case.
"""
import numpy as np

from oracle_common import BF16, bf16_nan, bf16_ulp, finite, same_bits
from quant_formats import E4M3_MAX, e4m3_decode, e4m3_encode

G, M, N, K = 4, 16384, 512, 1024
BLOCK = 128
KB, NB, MB = K // BLOCK, N // BLOCK, M // BLOCK
TASK_ID = 'grouped_fp8_gemm_e4m3_b200_4_16384_512_1024_v2'
ENTRY = 'grouped_fp8_gemm'
BUFFERS = (('A', (M, K), 'uint8', 'input'), ('SFA', (M, KB), 'float32', 'input'),
           ('B', (G, N, K), 'uint8', 'input'), ('SFB', (G, NB, KB), 'float32', 'input'),
           ('M_INDICES', (M,), 'int32', 'input'), ('D', (M, N), 'bfloat16', 'output'))
SHAPE = {'groups': G, 'M': M, 'N': N, 'K': K, 'scale_block': BLOCK, 'm_alignment': BLOCK,
         'scales': 'SFA per row and 128 K (1x128), SFB per 128 N x 128 K block, powers of two'}
SCALE_EXPONENT = 40
PRODUCT_EXPONENT = 60
FACTOR = 2
UNIT = 2.0**-24
GAMMA_K = K * UNIT / (1 - K * UNIT)
TOLERANCE = ('abs(D - float64 ref) <= 0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma_K sum|products| '
             '(u = 2^-24, K = 1024), on rows whose M_INDICES is not -1')


def _check_scales(scales):
    scales = np.asarray(scales, dtype='float32')
    finite(scales)
    mantissa, exponent = np.frexp(scales)
    if not ((mantissa == 0.5) & (np.abs(exponent - 1) <= SCALE_EXPONENT)).all():
        raise ValueError(f'Scales must be powers of two 2^e with |e| <= {SCALE_EXPONENT}')
    return scales.astype('float64')


def check_layout(m_indices):
    """Raise unless M_INDICES is a contiguous layout: per 128-row block, rows of one group first,
    then only -1 padding. Returns each block's group (-1 for a padding block)."""
    rows = np.asarray(m_indices, dtype='int64').reshape(MB, BLOCK)
    if ((rows < -1) | (rows >= G)).any():
        raise ValueError('M_INDICES values must be -1 or a group in [0, G)')
    first = rows[:, 0]
    valid = (rows == first[:, None]) | (rows == -1)
    padding_first = np.maximum.accumulate(rows == -1, axis=1)
    if not (valid.all() and ((rows == -1) == padding_first).all()):
        raise ValueError('Each 128-row block holds one group, then only -1 padding rows')
    return first


def dequantize(inputs):
    """float64 (a [M, K], b [G, N, K]) of the scaled operands; exact."""
    a = e4m3_decode(inputs['A']) * np.repeat(_check_scales(inputs['SFA']), BLOCK, axis=1)
    sfb = np.repeat(np.repeat(_check_scales(inputs['SFB']), BLOCK, axis=1), BLOCK, axis=2)
    b = e4m3_decode(inputs['B']) * sfb
    # Every row's scale times every group's block scale, per K block (all pairs, not only used ones).
    ea, eb = np.log2(np.asarray(inputs['SFA'], 'float64')), np.log2(np.asarray(inputs['SFB'], 'float64'))
    if (ea.max(axis=0) + eb.max(axis=(0, 1)) > PRODUCT_EXPONENT).any() or (
            ea.min(axis=0) + eb.min(axis=(0, 1)) < -PRODUCT_EXPONENT).any():
        raise ValueError(f'SFA * SFB must lie in [2^-{PRODUCT_EXPONENT}, 2^{PRODUCT_EXPONENT}]')
    return a, b


def reference(inputs):
    """{'D': float64 [M, N], 'sumabs': sum_k |products| [M, N], 'rows': checked-row mask}."""
    groups = check_layout(inputs['M_INDICES'])
    a, b = dequantize(inputs)
    rows = np.asarray(inputs['M_INDICES']) >= 0
    out, sumabs = np.zeros((M, N)), np.zeros((M, N))
    for g in range(G):
        mine = np.repeat(groups == g, BLOCK)
        out[mine] = a[mine] @ b[g].T
        sumabs[mine] = np.abs(a[mine]) @ np.abs(b[g]).T
    return {'D': out, 'sumabs': sumabs, 'rows': rows}


def initial_outputs(inputs, expected):
    """NaN everywhere: a skipped write of a checked row can never pass."""
    return {'D': bf16_nan((M, N))}


def allowed_error(expected):
    bound = FACTOR * GAMMA_K * expected['sumabs']
    return 0.5 * bf16_ulp(np.abs(expected['D']) + bound) + bound


def assess(before, after, expected):
    rows = expected['rows']
    out = np.asarray(after['D']).astype('float64')[rows]
    ref = expected['D'][rows]
    allowed = allowed_error(expected)[rows]
    delta = np.abs(out - ref)
    ok = np.isfinite(out) & (delta <= allowed)
    unchanged = all(same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input')
    failed = np.argwhere(~ok)
    first = None
    if len(failed):
        i, j = failed[0]
        first = {'row': int(np.flatnonzero(rows)[i]), 'col': int(j), 'actual': float(out[i, j]),
                 'expected': float(ref[i, j]), 'allowed': float(allowed[i, j])}
    finite_delta = np.where(np.isfinite(delta), delta, np.inf)
    return {'ok': bool(ok.all() and unchanged), 'failed_elements': int((~ok).sum()),
            'checked_rows': int(rows.sum()), 'inputs_unchanged': unchanged,
            'finite_complete': bool(np.isfinite(out).all()),
            'max_abs_error': float(np.max(finite_delta)) if delta.size else 0.0,
            'max_error_ratio': float(np.max(finite_delta / allowed)) if delta.size else 0.0,
            'first_failure': first}


# ---- cases -----------------------------------------------------------------------------------

def _pow2_ceil(values):
    """2^ceil(log2(v)) of positive values (1 for zero)."""
    values = np.where(values > 0, values, 1.0)
    mantissa, exponent = np.frexp(values)
    return np.ldexp(1.0, np.where(mantissa == 0.5, exponent - 1, exponent))


def _quantize(x, block_shape):
    """DeepGEMM's UE8M0 cast (per_token / per_block_cast_to_fp8): per block, scale = 2^ceil(log2(
    amax / 448)) clamped to the contract range, codes = e4m3(x / scale). x [..., R, K]."""
    *lead, rows, cols = x.shape
    br, bc = block_shape
    blocks = x.reshape(*lead, rows // br, br, cols // bc, bc)
    amax = np.abs(blocks).max(axis=(-3, -1))
    scale = np.clip(_pow2_ceil(amax / E4M3_MAX), 2.0**-SCALE_EXPONENT, 2.0**SCALE_EXPONENT)
    codes = e4m3_encode(np.clip(blocks / scale[..., None, :, None], -E4M3_MAX, E4M3_MAX))
    return codes.reshape(x.shape), scale.astype('float32')


def _layout(spans):
    """M_INDICES from [(group, rows)] spans, each padded to 128 rows, then -1 to M (group -1: padding)."""
    m_indices = np.full(M, -1, dtype='int32')
    start = 0
    for group, rows in spans:
        m_indices[start:start + rows] = group
        start += -(-rows // BLOCK) * BLOCK
    if start > M:
        raise ValueError('spans exceed M')
    return m_indices


def _case(rng, spans, a=None, b=None, sfa=None, sfb=None):
    """Quantize float64 operands (random normal by default) or take given codes and scales."""
    if a is None:
        a, sfa = _quantize(rng.normal(size=(M, K)), (1, BLOCK))
    if b is None:
        b, sfb = _quantize(rng.normal(size=(G, N, K)), (BLOCK, BLOCK))
    return {'A': np.asarray(a, dtype='uint8'), 'SFA': np.asarray(sfa, dtype='float32'),
            'B': np.asarray(b, dtype='uint8'), 'SFB': np.asarray(sfb, dtype='float32'),
            'M_INDICES': _layout(spans)}


def _random_codes(rng, shape):
    """Uniform random finite E4M3 codes (no NaN)."""
    codes = rng.integers(0, 0x7F, size=shape, dtype='uint8')
    return codes | (rng.integers(0, 2, size=shape, dtype='uint8') << 7)


def _bounded_scales(rng):
    """Per-row SFA and per-block SFB exponents in [-40, 40] whose sums stay within [-60, 60]."""
    ea = rng.integers(-SCALE_EXPONENT, SCALE_EXPONENT + 1, size=(M, KB))
    eb = rng.integers(-SCALE_EXPONENT, SCALE_EXPONENT + 1, size=(G, NB, KB))
    # Keep every per-K-block exponent sum within the product bound: clamp B against A's extremes.
    lo = PRODUCT_EXPONENT * -1 - ea.min(axis=0)
    hi = PRODUCT_EXPONENT - ea.max(axis=0)
    eb = np.clip(eb, lo[None, None, :], hi[None, None, :])
    return np.ldexp(1.0, ea).astype('float32'), np.ldexp(1.0, eb).astype('float32')


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    # Unequal groups, each padded to 128 rows; group sizes vary with the seed.
    sizes = rng.multinomial(M - 8 * BLOCK, [0.4, 0.1, 0.3, 0.2]) + rng.integers(1, BLOCK, size=G)
    yield 'random_groups', _case(rng, list(enumerate(sizes)))
    # Empty groups 0 and 2, a one-row group, the rest in the last group, then a padding tail.
    yield 'empty_and_tiny_groups', _case(rng, [(1, 1), (3, M - 4 * BLOCK - 37)])
    # Spans out of group order, one group split across two spans: the group is per block.
    yield 'unsorted_split_groups', _case(rng, [(2, 3600), (0, 2560), (3, 1), (0, 1200), (1, 6000), (2, 128)])
    # One group owns every row: a kernel that reads only group 0's weights fails here.
    yield 'single_last_group', _case(rng, [(G - 1, M)])
    # Arbitrary codes (E4M3 subnormals and +-448 included) with independent per-row and
    # per-block scales: every scale index (row, N block, K block) matters.
    sfa, sfb = _bounded_scales(rng)
    a, b = _random_codes(rng, (M, K)), _random_codes(rng, (G, N, K))
    yield 'independent_scales', _case(rng, [(0, 4072), (1, 4000), (2, 4096), (3, 3970)], a, b, sfa, sfb)
    # Scales that vary only along K: a kernel applying one K block's scale to every block fails.
    ek = rng.integers(-20, 21, size=KB)
    sfa = np.tile(np.ldexp(1.0, ek), (M, 1)).astype('float32')
    sfb = np.tile(np.ldexp(1.0, -ek[::-1] // 2), (G, NB, 1)).astype('float32')
    yield 'k_block_scales', _case(rng, [(0, 3108), (1, 4800), (2, 64), (3, 8000)],
                                  _random_codes(rng, (M, K)), _random_codes(rng, (G, N, K)), sfa, sfb)
    # Every operand saturated at +-448 (0x7E / 0xFE): the largest products and sums (exact in FP32).
    a = np.where(rng.integers(0, 2, size=(M, K)), 0x7E, 0xFE).astype('uint8')
    b = np.where(rng.integers(0, 2, size=(G, N, K)), 0x7E, 0xFE).astype('uint8')
    ones = (np.ones((M, KB), 'float32'), np.ones((G, NB, KB), 'float32'))
    yield 'saturated_operands', _case(rng, [(3, 4096), (2, 4096), (1, 4096), (0, 4096)], a, b, *ones)
    # Only E4M3 subnormal codes (0x01-0x07, both signs) in A: decoding them as zero fails.
    a = rng.integers(1, 8, size=(M, K), dtype='uint8') | (rng.integers(0, 2, size=(M, K), dtype='uint8') << 7)
    b, sfb = _quantize(rng.normal(size=(G, N, K)), (BLOCK, BLOCK))
    yield 'e4m3_subnormal_codes', _case(rng, [(0, 6000), (2, 6000), (1, 4000)], a, b, ones[0], sfb)
    # Exact cancellation: each B row is [w, -w] against A rows [x, x] with x, w >= 0, so D is exactly
    # 0 after a partial sum of half of sum|products|; an accumulator narrower than FP32 leaves residue.
    half = np.abs(rng.normal(size=(G, N, K // 2)))
    b, sfb = _quantize(np.concatenate([half, -half], axis=-1), (BLOCK, BLOCK))
    x = np.abs(rng.normal(size=(M, K // 2)))
    a, sfa = _quantize(np.concatenate([x, x], axis=-1), (1, BLOCK))
    # The workers time the candidate on the last case, so this one (drawn here to keep the random
    # stream) is yielded last: the calibrated reference_ms were measured on it.
    cancellation = _case(rng, [(1, 8000), (0, 8000)], a, b, sfa, sfb)
    # All-padding blocks between groups, not only at the tail (group -1 spans).
    yield 'interior_padding_blocks', _case(rng, [(1, 700), (-1, 256), (3, 129), (-1, 128), (0, 3000),
                                                 (-1, 1024), (2, 1), (1, 2000)])
    yield 'cancellation', cancellation



def mixed_fp8(inputs):
    """The inputs of a block-scaled FP8 GEMM task with a quarter of the rows of A and of B in E4M3 subnormal and in
    positive codes, an own scale for every block of B, and a quarter of each operand's scale rows 2^-20 smaller."""
    rng = np.random.default_rng(0)
    a, sfa, b, sfb = (inputs[name].copy() for name in ('A', 'SFA', 'B', 'SFB'))
    a[1::4] &= 0x07
    b[..., 1::4, :] &= 0x7F
    sfb *= np.ldexp(np.float32(1), rng.integers(-4, 5, size=sfb.shape))
    sfa[2::4] *= 2.0**-20
    sfb[..., 2::4, :] *= 2.0**-20
    return {**inputs, 'A': a, 'SFA': sfa, 'B': b, 'SFB': sfb}


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Groups out of order with padding blocks between them, subnormal
    codes and scales far apart (mixed_fp8)."""
    inputs = mixed_fp8(next(cases(0))[1])
    inputs['M_INDICES'] = _layout([(2, 5000), (-1, 128), (0, 1500), (3, 2900), (-1, 256), (1, 6000)])
    return 'mixed', inputs


def torch_reference(A, SFA, B, SFB, M_INDICES, D):
    """Torch FP32 dequantize-and-matmul, one masked GEMM per group: the baseline and a cross-check."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    a = A.view(torch.float8_e4m3fn).float() * SFA.repeat_interleave(BLOCK, dim=1)
    b = B.view(torch.float8_e4m3fn).float() * SFB.repeat_interleave(BLOCK, dim=1).repeat_interleave(BLOCK, dim=2)
    out = torch.zeros((M, N), dtype=torch.float32, device=A.device)
    for g in range(G):
        out = torch.where((M_INDICES == g)[:, None], a @ b[g].T, out)
    return {'D': out.to(torch.bfloat16)}
