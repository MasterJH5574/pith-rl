import numpy as np
from oracle_common import BF16, MIN_NORMAL, bf16_rne, finite, flush, same_bits, to_bf16
T, D, PAD = (1536, 4096, 64)
S = D + PAD
EPS = 1e-06
BUFFERS = (('W', (D,), 'bfloat16', 'input'), ('XR', (2, T, S), 'bfloat16', 'inout'))
RELATIVE = 2.0 ** (-7)

def _normalize(z, w):
    rms = np.sqrt(np.mean(z * z, axis=-1, keepdims=True) + EPS)
    return z / rms * (1.0 + w)

def reference(inputs):
    xr = np.asarray(inputs['XR'], dtype='float64')
    w = np.asarray(inputs['W'], dtype='float64')
    finite(xr[:, :, :D], w)
    expected = {}
    for label, read in (('', lambda a: a), ('_flushed', flush)):
        x, r, weight = (read(xr[0, :, :D]), read(xr[1, :, :D]), read(w))
        z32 = (x.astype('float32') + r.astype('float32')).astype('float64')
        stored = to_bf16(z32).astype('float64')
        expected['residual' + label] = [to_bf16(z32), bf16_rne(x + r)]
        expected['output' + label] = [_normalize(z32, weight), _normalize(stored, weight)]
    return expected

def initial_outputs(inputs, expected):
    return {}

def _state(x, r, w, rng):
    xr = rng.integers(0, 2 ** 16, size=(2, T, S), dtype='uint16').view(BF16)
    xr[0, :, :D] = np.asarray(x, dtype='float32').astype(BF16)
    xr[1, :, :D] = np.asarray(r, dtype='float32').astype(BF16)
    xr[:, :, D] = np.array(np.nan, dtype=BF16)
    xr[:, :, D + 1] = np.array(np.inf, dtype=BF16)
    return {'W': np.asarray(w, dtype='float32').astype(BF16), 'XR': xr}

def numsim_case():
    seed = 0
    rng = np.random.default_rng(seed)
    normal = lambda scale=1.0: rng.normal(size=(1536, 4096)) * scale
    gemma_w = lambda: rng.normal(size=4096) * 0.1
    rng.bit_generator.state = {'bit_generator': 'PCG64', 'state': {'state': 316365753403792603151276668871788293586, 'inc': 87136372517582989555478159403783844777}, 'has_uint32': 0, 'uinteger': 1828717309}
    w = gemma_w()
    w[::3] = -1.0
    w[1::3] = 0.0
    return ('unit_offset_weight', _state(normal(), normal(), w, rng))

def _accepted_residual(actual, expected, key):
    rounded, single = (np.asarray(v, dtype='float64') for v in expected[key])
    return (actual == rounded) | (actual == single) | (actual == 0) & (np.abs(rounded) < MIN_NORMAL)

def _accepted_output(actual, expected, key):
    ok = np.zeros(actual.shape, dtype=bool)
    for value in expected[key]:
        ok |= np.abs(actual - value) <= RELATIVE * np.abs(value) + MIN_NORMAL
    return ok

def assess(before, after, expected):
    xr = np.asarray(after['XR'])
    output = xr[0, :, :D].astype('float64')
    residual = xr[1, :, :D].astype('float64')
    weight_unchanged = same_bits(after['W'], before['W'])
    padding_unchanged = same_bits(xr[:, :, D:], np.asarray(before['XR'])[:, :, D:])
    finite_complete = bool(np.isfinite(output).all() and np.isfinite(residual).all())
    residual_ok = np.isfinite(residual) & (_accepted_residual(residual, expected, 'residual') | _accepted_residual(residual, expected, 'residual_flushed'))
    output_ok = np.isfinite(output) & (_accepted_output(output, expected, 'output') | _accepted_output(output, expected, 'output_flushed'))
    delta = np.abs(output - expected['output'][0])
    return {'ok': bool(residual_ok.all() and output_ok.all() and weight_unchanged and padding_unchanged), 'failed_elements': int((~residual_ok).sum() + (~output_ok).sum()), 'failed_residual_elements': int((~residual_ok).sum()), 'failed_output_elements': int((~output_ok).sum()), 'inputs_unchanged': weight_unchanged, 'padding_unchanged': padding_unchanged, 'finite_complete': finite_complete, 'max_abs_error': float(np.max(delta)) if np.isfinite(delta).all() else None}
