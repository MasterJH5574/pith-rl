import numpy as np
from oracle_common import BF16, finite, flush, same_bits
from quant_formats import E2M1_VALUES, E4M3_VALUES, e2m1_decode, e2m1_encode, e4m3_encode, near_e2m1_tie, pack_e2m1, unpack_e2m1
T, D, BLOCK = (512, 4096, 16)
SCALES = D // BLOCK
DATA = T * D // 2
BUFFERS = (('X', (T, D), 'bfloat16', 'input'), ('G', (1,), 'float32', 'input'), ('Q', (DATA + T * SCALES,), 'uint8', 'output'))
SLACK = 2.0 ** (-20)

def _global(inputs):
    g = np.asarray(inputs['G'], dtype='float32').reshape(-1)
    if g.shape != (1,) or not np.isfinite(g).all() or (not g[0] > 0):
        raise ValueError('The global scale must be one finite positive float32')
    return g[0]

def _blocks(x, ftz):
    x = np.asarray(x, dtype='float32')
    return (flush(x).astype('float32') if ftz else x).reshape(T, SCALES, BLOCK)

def _codes(blocks, g, scale_values):
    safe = np.where(scale_values > 0, scale_values, 1.0).astype('float32')
    with np.errstate(over='ignore'):
        ratio = np.where(scale_values > 0, g / safe, np.float32(0))
    finite_ratio = np.isfinite(ratio)
    ratio = np.where(finite_ratio, ratio, np.float32(0)).astype('float32')
    return (e2m1_encode((blocks * ratio[..., None]).astype('float32')), finite_ratio)

def _scales(blocks, g):
    vmax = np.abs(blocks).max(axis=-1)
    s = g * (vmax / np.float32(6))
    exact = float(g) * vmax.astype('float64') / 6
    sixth_subnormal = np.abs(vmax / np.float32(6)) < np.float32(2.0 ** (-126))
    return (e4m3_encode(s.astype('float32')), exact, sixth_subnormal)

def reference(inputs):
    x = np.asarray(inputs['X'], dtype='float32')
    finite(x)
    g = _global(inputs)
    expected = {'g': g}
    for label, ftz in (('as_is', False), ('ftz', True)):
        blocks = _blocks(x, ftz)
        scales, exact, sixth_subnormal = _scales(blocks, g)
        codes, finite_ratio = _codes(blocks, g, E4M3_VALUES[scales])
        if not finite_ratio.all():
            raise ValueError('g / S overflows float32; the task cases keep it finite')
        expected[label] = {'blocks': blocks, 'scales': scales, 'exact_scale': exact, 'codes': codes, 'sixth_subnormal': sixth_subnormal}
    return expected

def pack(codes, scales):
    return np.concatenate([pack_e2m1(codes.reshape(T, D)).reshape(-1), scales.reshape(-1)]).astype('uint8')

def unpack(q):
    q = np.asarray(q, dtype='uint8')
    return (unpack_e2m1(q[:DATA].reshape(T, D // 2)).reshape(T, SCALES, BLOCK), q[DATA:].reshape(T, SCALES))

def initial_outputs(inputs, expected):
    return {'Q': ~pack(expected['as_is']['codes'], expected['as_is']['scales'])}

def _scale_accepted(candidate, reference, exact):
    valid = candidate < 127
    adjacent = valid & (np.abs(candidate.astype('int64') - reference.astype('int64')) == 1)
    lo = E4M3_VALUES[np.minimum(np.minimum(candidate, reference), 126)]
    hi = E4M3_VALUES[np.minimum(np.maximum(candidate, reference), 126)]
    midpoint = (lo + hi) / 2
    return (candidate == reference) | adjacent & (np.abs(exact - midpoint) <= SLACK * midpoint)

def _codes_accepted(candidate, blocks, g, scale_values):
    reference, finite_ratio = _codes(blocks, g, scale_values)
    canonical = lambda c: np.where(c == 8, 0, c)
    ok = (canonical(candidate) == canonical(reference)) & finite_ratio[..., None]
    safe = np.where(scale_values > 0, scale_values, 1.0)
    exact = blocks.astype('float64') * float(g) / safe[..., None]
    tie = near_e2m1_tie(np.minimum(np.abs(exact), 6.0), SLACK) & (scale_values[..., None] > 0)
    magnitude = np.minimum(np.abs(exact), 6.0)
    upper = np.clip(np.searchsorted(E2M1_VALUES, magnitude), 1, len(E2M1_VALUES) - 1)
    decoded = e2m1_decode(candidate)
    same_sign = (decoded == 0) | (np.sign(decoded) == np.sign(exact))
    bracket = (np.abs(decoded) == E2M1_VALUES[upper]) | (np.abs(decoded) == E2M1_VALUES[upper - 1])
    return ok | tie & same_sign & bracket & finite_ratio[..., None]

def assess(before, after, expected):
    codes, scales = unpack(after['Q'])
    unchanged = same_bits(after['X'], before['X']) and same_bits(after['G'], before['G'])
    g = expected['g']
    ok = np.zeros((T, SCALES), dtype=bool)
    for label in ('as_is', 'ftz'):
        reference = expected[label]
        scale_ok = _scale_accepted(scales, reference['scales'], reference['exact_scale'])
        zero_scale = scales == 0
        scale_ok |= zero_scale & reference['sixth_subnormal']
        scale_values = E4M3_VALUES[np.where(scales < 127, scales, 0)]
        codes_ok = _codes_accepted(codes, reference['blocks'], g, scale_values).all(axis=-1)
        codes_ok |= zero_scale
        ok |= scale_ok & codes_ok
    reference = expected['as_is']
    canonical = lambda c: np.where(c == 8, 0, c)
    return {'ok': bool(ok.all() and unchanged), 'failed_blocks': int((~ok).sum()), 'failed_elements': int((canonical(codes) != canonical(reference['codes'])).sum()), 'failed_scales': int((scales != reference['scales']).sum()), 'inputs_unchanged': unchanged, 'first_failed_block': [int(i) for i in np.argwhere(~ok)[0]] if not ok.all() else None}

def _bf16(values):
    return np.asarray(values, dtype='float32').astype(BF16)

def numsim_case():
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0])
    x = _bf16(np.tile(ties, (512, SCALES)))
    return ('rounding_ties', {'X': x, 'G': np.array([1.0], dtype='float32')})
