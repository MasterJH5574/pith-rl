import numpy as np
from oracle_common import bf16_nan, bf16_ulp, finite, same_bits
from quant_formats import E4M3_MAX, e4m3_decode, e4m3_encode
G, M, N, K = (4, 16384, 512, 1024)
BLOCK = 128
KB, NB, MB = (K // BLOCK, N // BLOCK, M // BLOCK)
BUFFERS = (('A', (M, K), 'uint8', 'input'), ('SFA', (M, KB), 'float32', 'input'), ('B', (G, N, K), 'uint8', 'input'), ('SFB', (G, NB, KB), 'float32', 'input'), ('M_INDICES', (M,), 'int32', 'input'), ('D', (M, N), 'bfloat16', 'output'))
SCALE_EXPONENT = 40
PRODUCT_EXPONENT = 60
FACTOR = 2
UNIT = 2.0 ** (-24)
GAMMA_K = K * UNIT / (1 - K * UNIT)

def _check_scales(scales):
    scales = np.asarray(scales, dtype='float32')
    finite(scales)
    mantissa, exponent = np.frexp(scales)
    if not ((mantissa == 0.5) & (np.abs(exponent - 1) <= SCALE_EXPONENT)).all():
        raise ValueError(f'Scales must be powers of two 2^e with |e| <= {SCALE_EXPONENT}')
    return scales.astype('float64')

def check_layout(m_indices):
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
    a = e4m3_decode(inputs['A']) * np.repeat(_check_scales(inputs['SFA']), BLOCK, axis=1)
    sfb = np.repeat(np.repeat(_check_scales(inputs['SFB']), BLOCK, axis=1), BLOCK, axis=2)
    b = e4m3_decode(inputs['B']) * sfb
    ea, eb = (np.log2(np.asarray(inputs['SFA'], 'float64')), np.log2(np.asarray(inputs['SFB'], 'float64')))
    if (ea.max(axis=0) + eb.max(axis=(0, 1)) > PRODUCT_EXPONENT).any() or (ea.min(axis=0) + eb.min(axis=(0, 1)) < -PRODUCT_EXPONENT).any():
        raise ValueError(f'SFA * SFB must lie in [2^-{PRODUCT_EXPONENT}, 2^{PRODUCT_EXPONENT}]')
    return (a, b)

def reference(inputs):
    groups = check_layout(inputs['M_INDICES'])
    a, b = dequantize(inputs)
    rows = np.asarray(inputs['M_INDICES']) >= 0
    out, sumabs = (np.zeros((M, N)), np.zeros((M, N)))
    for g in range(G):
        mine = np.repeat(groups == g, BLOCK)
        out[mine] = a[mine] @ b[g].T
        sumabs[mine] = np.abs(a[mine]) @ np.abs(b[g]).T
    return {'D': out, 'sumabs': sumabs, 'rows': rows}

def initial_outputs(inputs, expected):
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
    unchanged = all((same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input'))
    failed = np.argwhere(~ok)
    first = None
    if len(failed):
        i, j = failed[0]
        first = {'row': int(np.flatnonzero(rows)[i]), 'col': int(j), 'actual': float(out[i, j]), 'expected': float(ref[i, j]), 'allowed': float(allowed[i, j])}
    finite_delta = np.where(np.isfinite(delta), delta, np.inf)
    return {'ok': bool(ok.all() and unchanged), 'failed_elements': int((~ok).sum()), 'checked_rows': int(rows.sum()), 'inputs_unchanged': unchanged, 'finite_complete': bool(np.isfinite(out).all()), 'max_abs_error': float(np.max(finite_delta)) if delta.size else 0.0, 'max_error_ratio': float(np.max(finite_delta / allowed)) if delta.size else 0.0, 'first_failure': first}

def _pow2_ceil(values):
    values = np.where(values > 0, values, 1.0)
    mantissa, exponent = np.frexp(values)
    return np.ldexp(1.0, np.where(mantissa == 0.5, exponent - 1, exponent))

def _quantize(x, block_shape):
    *lead, rows, cols = x.shape
    br, bc = block_shape
    blocks = x.reshape(*lead, rows // br, br, cols // bc, bc)
    amax = np.abs(blocks).max(axis=(-3, -1))
    scale = np.clip(_pow2_ceil(amax / E4M3_MAX), 2.0 ** (-SCALE_EXPONENT), 2.0 ** SCALE_EXPONENT)
    codes = e4m3_encode(np.clip(blocks / scale[..., None, :, None], -E4M3_MAX, E4M3_MAX))
    return (codes.reshape(x.shape), scale.astype('float32'))

def _layout(spans):
    m_indices = np.full(M, -1, dtype='int32')
    start = 0
    for group, rows in spans:
        m_indices[start:start + rows] = group
        start += -(-rows // BLOCK) * BLOCK
    if start > M:
        raise ValueError('spans exceed M')
    return m_indices

def _case(rng, spans, a=None, b=None, sfa=None, sfb=None):
    if a is None:
        a, sfa = _quantize(rng.normal(size=(M, K)), (1, BLOCK))
    if b is None:
        b, sfb = _quantize(rng.normal(size=(G, N, K)), (BLOCK, BLOCK))
    return {'A': np.asarray(a, dtype='uint8'), 'SFA': np.asarray(sfa, dtype='float32'), 'B': np.asarray(b, dtype='uint8'), 'SFB': np.asarray(sfb, dtype='float32'), 'M_INDICES': _layout(spans)}

def numsim_case():
    seed = 0
    rng = np.random.default_rng(seed)
    sizes = rng.multinomial(15360, [0.4, 0.1, 0.3, 0.2]) + rng.integers(1, 128, size=4)
    return ('random_groups', _case(rng, list(enumerate(sizes))))
