import numpy as np
from oracle_common import BF16, finite, flush, same_bits
from quant_formats import e4m3_encode, ue8m0_ceil
T, D, BLOCK = (2048, 4096, 32)
SCALES = D // BLOCK
BUFFERS = (('X', (T, D), 'bfloat16', 'input'), ('Q', (T * D + T * SCALES,), 'uint8', 'output'))
INV_E4M3_MAX = np.float32(1.0) / np.float32(448.0)

def _quantize(x, ftz):
    x = np.asarray(x, dtype='float32')
    if ftz:
        x = flush(x).astype('float32')
    blocks = x.reshape(T, SCALES, BLOCK)
    amax = np.abs(blocks).max(axis=-1)
    product = amax * INV_E4M3_MAX
    if ftz:
        product = flush(product).astype('float32')
    scales = ue8m0_ceil(product)
    inv = np.where(scales == 0, 0.0, np.ldexp(1.0, 127 - scales.astype('int64')))
    values = np.clip(blocks.astype('float64') * inv[..., None], -448.0, 448.0)
    return (e4m3_encode(values).reshape(T, D), scales)

def pack(codes, scales):
    return np.concatenate([codes.reshape(-1), scales.reshape(-1)]).astype('uint8')

def unpack(q):
    q = np.asarray(q, dtype='uint8')
    return (q[:T * D].reshape(T, D), q[T * D:].reshape(T, SCALES))

def reference(inputs):
    x = np.asarray(inputs['X'], dtype='float32')
    finite(x)
    return {'as_is': _quantize(x, False), 'ftz': _quantize(x, True)}

def initial_outputs(inputs, expected):
    return {'Q': ~pack(*expected['as_is'])}

def _canonical(codes):
    return np.where(codes == 128, 0, codes)

def assess(before, after, expected):
    codes, scales = unpack(after['Q'])
    unchanged = same_bits(after['X'], before['X'])
    block_codes = _canonical(codes).reshape(T, SCALES, BLOCK)
    ok = np.zeros((T, SCALES), dtype=bool)
    for ref_codes, ref_scales in expected.values():
        same_codes = (block_codes == _canonical(ref_codes).reshape(T, SCALES, BLOCK)).all(axis=-1)
        ok |= same_codes & (scales == ref_scales)
    ref_codes, ref_scales = expected['as_is']
    return {'ok': bool(ok.all() and unchanged), 'failed_blocks': int((~ok).sum()), 'failed_elements': int((_canonical(codes) != _canonical(ref_codes)).sum()), 'failed_scales': int((scales != ref_scales).sum()), 'inputs_unchanged': unchanged, 'first_failed_block': [int(i) for i in np.argwhere(~ok)[0]] if not ok.all() else None}

def _bf16(values):
    return np.asarray(values, dtype='float32').astype(BF16)

def numsim_case():
    seed = 0
    rng = np.random.default_rng(seed)
    rng.bit_generator.state = {'bit_generator': 'PCG64', 'state': {'state': 247429677005225316324619180906548006494, 'inc': 87136372517582989555478159403783844777}, 'has_uint32': 0, 'uinteger': 0}
    exponents = rng.integers(-100, 100, size=(2048, SCALES, 1))
    return ('block_magnitudes', {'X': _bf16((rng.normal(size=(2048, SCALES, 32)) * np.ldexp(1.0, exponents)).reshape(2048, 4096))})
