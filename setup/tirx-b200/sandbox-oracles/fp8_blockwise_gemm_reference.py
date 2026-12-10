import numpy as np
from grouped_fp8_gemm_reference import BLOCK, PRODUCT_EXPONENT, _check_scales, _quantize
from oracle_common import bf16_nan, bf16_ulp, same_bits
from quant_formats import e4m3_decode
M, N, K = (4096, 2048, 2048)
KB, NB = (K // BLOCK, N // BLOCK)
BUFFERS = (('A', (M, K), 'uint8', 'input'), ('SFA', (M, KB), 'float32', 'input'), ('B', (N, K), 'uint8', 'input'), ('SFB', (NB, KB), 'float32', 'input'), ('D', (M, N), 'bfloat16', 'output'))
FACTOR = 2
UNIT = 2.0 ** (-24)
GAMMA_K = K * UNIT / (1 - K * UNIT)

def dequantize(inputs):
    sfa, sfb = (_check_scales(inputs['SFA']), _check_scales(inputs['SFB']))
    ea, eb = (np.log2(sfa), np.log2(sfb))
    if (ea.max(axis=0) + eb.max(axis=0) > PRODUCT_EXPONENT).any() or (ea.min(axis=0) + eb.min(axis=0) < -PRODUCT_EXPONENT).any():
        raise ValueError(f'SFA * SFB must lie in [2^-{PRODUCT_EXPONENT}, 2^{PRODUCT_EXPONENT}]')
    a = e4m3_decode(inputs['A']) * np.repeat(sfa, BLOCK, axis=1)
    b = e4m3_decode(inputs['B']) * np.repeat(np.repeat(sfb, BLOCK, axis=0), BLOCK, axis=1)
    return (a, b)

def reference(inputs):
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
    unchanged = all((same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input'))
    failed = np.argwhere(~ok)
    first = None
    if len(failed):
        i, j = failed[0]
        first = {'row': int(i), 'col': int(j), 'actual': float(out[i, j]), 'expected': float(ref[i, j]), 'allowed': float(allowed[i, j])}
    finite_delta = np.where(np.isfinite(delta), delta, np.inf)
    return {'ok': bool(ok.all() and unchanged), 'failed_elements': int((~ok).sum()), 'inputs_unchanged': unchanged, 'finite_complete': bool(np.isfinite(out).all()), 'max_abs_error': float(np.max(finite_delta)), 'max_error_ratio': float(np.max(finite_delta / allowed)), 'first_failure': first}

def _case(a, sfa, b, sfb):
    return {'A': np.asarray(a, dtype='uint8'), 'SFA': np.asarray(sfa, dtype='float32'), 'B': np.asarray(b, dtype='uint8'), 'SFB': np.asarray(sfb, dtype='float32')}

def _quantized(rng, x_a=None, x_b=None):
    a, sfa = _quantize(rng.normal(size=(M, K)) if x_a is None else x_a, (1, BLOCK))
    b, sfb = _quantize(rng.normal(size=(N, K)) if x_b is None else x_b, (BLOCK, BLOCK))
    return (a, sfa, b, sfb)

def numsim_case():
    seed = 0
    rng = np.random.default_rng(seed)
    return ('random', _case(*_quantized(rng)))
