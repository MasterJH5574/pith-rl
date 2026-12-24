"""Shape t768_d7168 of add_rmsnorm: DeepSeek-V3: hidden size 7168, on 768 tokens.

The oracle of add_rmsnorm_reference.py with this shape's constants (and task id); its code, cases
and tolerance rule are unchanged (test_task_oracles.ShapeOracleCopyTests compares the two modules).

Independent CPU oracle and cases for in-place fused residual add + RMSNorm with (1 + w) scaling.

The source contract lets a kernel write only its last parameter, so the two in-place tensors share
one buffer: XR is BF16 [2, T, S] with x = XR[0, :, :D] and residual = XR[1, :, :D]. Each row has
S - D trailing padding elements that are not part of either tensor; they hold arbitrary bits
(including NaN) and must be left untouched. W is BF16 [D] and must be preserved.

Per row, in float32 with z = x + residual:
    XR[1, :, :D] = bf16(z)
    XR[0, :, :D] = bf16(z * rsqrt(mean(z * z) + EPS) * (1 + w))
the update FlashInfer's gemma_fused_add_rmsnorm makes. Both tensors are read before either is
written, so a kernel that lets one CTA overwrite x or residual while another still reads them fails.

Accepted: the residual exactly bf16(float32(x + r)) or the single-rounded bf16(x + r) (or zero
where that sum is subnormal); the normalized output within 2^-7 relative + 2^-126 of the float64
value computed from either z or bf16(z) (normalizing the stored residual, as vLLM does). Subnormal
inputs may be read as-is or flushed (oracle_common). Finite inputs only.
"""
import numpy as np

from oracle_common import BF16, MIN_NORMAL, bf16_rne, finite, flush, same_bits, to_bf16

T, D, PAD = 768, 7168, 64
S = D + PAD
EPS = 1e-6
TASK_ID = 'gemma_add_rmsnorm_bf16_b200_768_7168_v1'
ENTRY = 'add_rmsnorm'
BUFFERS = (('W', (D,), 'bfloat16', 'input'), ('XR', (2, T, S), 'bfloat16', 'inout'))
SHAPE = {'T': T, 'D': D, 'row_stride': S, 'eps': EPS}
RELATIVE = 2.0**-7
TOLERANCE = ('residual exactly bf16(fp32(x+r)) or bf16(x+r); output abs error <= 2^-7 |ref| + 2^-126 '
             'against float64 from z or bf16(z); padding and W bit-identical')


def _normalize(z, w):
    rms = np.sqrt(np.mean(z * z, axis=-1, keepdims=True) + EPS)
    return z / rms * (1.0 + w)


def reference(inputs):
    """float64 normalized outputs and the accepted residual values, for both subnormal readings."""
    xr = np.asarray(inputs['XR'], dtype='float64')
    w = np.asarray(inputs['W'], dtype='float64')
    finite(xr[:, :, :D], w)
    expected = {}
    for label, read in (('', lambda a: a), ('_flushed', flush)):
        x, r, weight = read(xr[0, :, :D]), read(xr[1, :, :D]), read(w)
        z32 = (x.astype('float32') + r.astype('float32')).astype('float64')  # float32 add, as a kernel
        stored = to_bf16(z32).astype('float64')
        expected['residual' + label] = [to_bf16(z32), bf16_rne(x + r)]
        expected['output' + label] = [_normalize(z32, weight), _normalize(stored, weight)]
    return expected


def initial_outputs(inputs, expected):
    return {}


def _state(x, r, w, rng):
    """W and XR with random padding bits (NaN and infinity patterns included)."""
    xr = rng.integers(0, 2**16, size=(2, T, S), dtype='uint16').view(BF16)
    xr[0, :, :D] = np.asarray(x, dtype='float32').astype(BF16)
    xr[1, :, :D] = np.asarray(r, dtype='float32').astype(BF16)
    xr[:, :, D] = np.array(np.nan, dtype=BF16)
    xr[:, :, D + 1] = np.array(np.inf, dtype=BF16)
    return {'W': np.asarray(w, dtype='float32').astype(BF16), 'XR': xr}


def cases(seed):
    """(name, {'W', 'XR'}) in a fixed order; random values and padding bits come from `seed`."""
    rng = np.random.default_rng(seed)
    normal = lambda scale=1.0: rng.normal(size=(T, D)) * scale
    gemma_w = lambda: rng.normal(size=D) * 0.1
    for scale in (1.0, 8.0):
        yield f'random_{scale}', _state(normal(scale), normal(scale), gemma_w(), rng)
    # w = -1 zeroes a column exactly and w = 0 leaves plain RMSNorm: (1 + w), not w.
    w = gemma_w()
    w[::3] = -1.0
    w[1::3] = 0.0
    yield 'unit_offset_weight', _state(normal(), normal(), w, rng)
    # mean(z^2) near EPS: a wrong epsilon or an eps added outside the root changes the result.
    yield 'small_rows', _state(normal(1e-3), normal(1e-3), gemma_w(), rng)
    # x = -residual: z = 0, residual and output exactly zero.
    x = normal()
    yield 'cancelling_rows', _state(x, -x, gemma_w(), rng)
    # Rows whose sums are BF16 ties: 1 + 2^-8 rounds to even (1.0), 1 + 3 * 2^-8 up.
    x = np.ones((T, D))
    r = np.where(np.arange(D) % 2 == 0, 2.0**-8, 3 * 2.0**-8) * np.ones((T, 1))
    yield 'rounding_ties', _state(x, r, gemma_w(), rng)
    # One dominant element per row: the sum of squares must not lose it or overflow.
    x = normal(1e-2)
    x[np.arange(T), rng.integers(0, D, size=T)] = 3e4
    yield 'dominant_element', _state(x, normal(1e-2), gemma_w(), rng)
    # Each row its own scale: a per-tensor or per-column statistic cannot match.
    scales = np.logspace(-15, 15, T)[:, None]
    yield 'row_scales', _state(normal() * scales, normal() * scales, gemma_w(), rng)
    # Subnormal x with normal residual, and a row of only subnormals.
    tiny = rng.integers(1, 128, size=(T, D)).astype('uint16').view(BF16).astype('float64')
    r = normal()
    r[0] = tiny[0]
    yield 'subnormal_inputs', _state(tiny, r, gemma_w(), rng)


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). The weights of unit_offset_weight; a quarter of the rows has a
    mean square near EPS, another quarter one dominant element."""
    rng = np.random.default_rng(0)
    x, r, w = rng.normal(size=(T, D)), rng.normal(size=(T, D)), rng.normal(size=D) * 0.1
    w[::3], w[1::3] = -1.0, 0.0
    x[1::4] *= 1e-3
    r[1::4] *= 1e-3
    x[np.arange(2, T, 4), rng.integers(0, D, size=T // 4)] = 3e4
    return 'mixed', _state(x, r, w, rng)


def _accepted_residual(actual, expected, key):
    rounded, single = (np.asarray(v, dtype='float64') for v in expected[key])
    return ((actual == rounded) | (actual == single)
            | ((actual == 0) & (np.abs(rounded) < MIN_NORMAL)))


def _accepted_output(actual, expected, key):
    ok = np.zeros(actual.shape, dtype=bool)
    for value in expected[key]:
        ok |= np.abs(actual - value) <= RELATIVE * np.abs(value) + MIN_NORMAL
    return ok


def assess(before, after, expected):
    """Check the kernel's buffers `after` against `before` and reference()."""
    xr = np.asarray(after['XR'])
    output = xr[0, :, :D].astype('float64')
    residual = xr[1, :, :D].astype('float64')
    weight_unchanged = same_bits(after['W'], before['W'])
    padding_unchanged = same_bits(xr[:, :, D:], np.asarray(before['XR'])[:, :, D:])
    finite_complete = bool(np.isfinite(output).all() and np.isfinite(residual).all())
    residual_ok = np.isfinite(residual) & (_accepted_residual(residual, expected, 'residual')
                                           | _accepted_residual(residual, expected, 'residual_flushed'))
    output_ok = np.isfinite(output) & (_accepted_output(output, expected, 'output')
                                       | _accepted_output(output, expected, 'output_flushed'))
    delta = np.abs(output - expected['output'][0])
    return {'ok': bool(residual_ok.all() and output_ok.all() and weight_unchanged and padding_unchanged),
            'failed_elements': int((~residual_ok).sum() + (~output_ok).sum()),
            'failed_residual_elements': int((~residual_ok).sum()), 'failed_output_elements': int((~output_ok).sum()),
            'inputs_unchanged': weight_unchanged, 'padding_unchanged': padding_unchanged,
            'finite_complete': finite_complete,
            'max_abs_error': float(np.max(delta)) if np.isfinite(delta).all() else None}


def torch_reference(W, XR):
    """Torch float32 update, returned as the new XR (timing baseline and cross-check)."""
    import torch
    z = XR[0, :, :D].float() + XR[1, :, :D].float()
    normed = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + EPS) * (1.0 + W.float())
    out = XR.clone()
    out[1, :, :D] = z.to(torch.bfloat16)
    out[0, :, :D] = normed.to(torch.bfloat16)
    return {'XR': out}
