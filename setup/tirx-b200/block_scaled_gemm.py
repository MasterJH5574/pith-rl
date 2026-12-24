"""What the block-scaled GEMM oracles share (mxfp8_gemm_reference, nvfp4_gemm_reference; CPU numpy only).

D = A @ B.T from exactly dequantized float64 operands, the forward error bound of an FP32 accumulation,
the comparison with a candidate's BF16 D, and fast draws of codes for the cases.
"""
import numpy as np

from oracle_common import bf16_ulp, same_bits

UNIT = 2.0**-24
FACTOR = 2


def gamma(n):
    """n u / (1 - n u), u = 2^-24: the relative error bound of n FP32 rounding steps."""
    return n * UNIT / (1 - n * UNIT)


def scale_blocks(values, scales, block):
    """values [R, K] times scales [R, K/block] per block of K, in place."""
    rows, columns = values.shape
    values.reshape(rows, columns // block, block)[...] *= scales[..., None]
    return values


def product(a, b):
    """(a @ b.T, |a| @ |b|.T): the reference in float64, and the products' magnitude in float32, whose
    relative error (below gamma(K) < 2^-11) is immaterial to a bound with a factor-2 margin."""
    return a @ b.T, (np.abs(a).astype('float32') @ np.abs(b).astype('float32').T).astype('float64')


def allowed_error(ref, sumabs, steps):
    """0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma(steps) sum|products|."""
    bound = FACTOR * gamma(steps) * sumabs
    return 0.5 * bf16_ulp(np.abs(ref) + bound) + bound


def assess(before, after, ref, allowed, inputs):
    """The verdict on after['D'], with the named inputs unchanged bit for bit."""
    out = np.asarray(after['D']).astype('float64')
    delta = np.abs(out - ref)
    ok = np.isfinite(out) & (delta <= allowed)
    unchanged = all(same_bits(after[name], before[name]) for name in inputs)
    first = None
    if not ok.all():
        i, j = np.unravel_index(np.argmin(ok), ok.shape)
        first = {'row': int(i), 'col': int(j), 'actual': float(out[i, j]), 'expected': float(ref[i, j]),
                 'allowed': float(allowed[i, j])}
    finite_delta = np.where(np.isfinite(delta), delta, np.inf)
    # A zero allowance (every product of the element is zero) admits only an exact zero.
    ratio = np.divide(finite_delta, allowed, out=np.where(finite_delta > 0, np.inf, 0.0), where=allowed > 0)
    return {'ok': bool(ok.all() and unchanged), 'failed_elements': int((~ok).sum()),
            'inputs_unchanged': unchanged, 'finite_complete': bool(np.isfinite(out).all()),
            'max_abs_error': float(np.max(finite_delta)), 'max_error_ratio': float(np.max(ratio)),
            'first_failure': first}


def draw(rng, pool, shape):
    """uint8 codes [shape] picked uniformly from a pool of 2^16 (or 2^8) codes: as good as encoding fresh
    values for a GEMM case, at a fraction of the cost."""
    index = {1 << 8: 'uint8', 1 << 16: 'uint16'}[len(pool)]
    return pool[rng.integers(0, len(pool), size=shape, dtype=index)]


def mixed_mxfp8(inputs):
    """The inputs of an MXFP8 GEMM task with a quarter of the rows of A and of B in E4M3 subnormal codes and
    positive codes only, and each row's scales moved by 2^-20, 1 or 2^24, for a case that must fail the usual
    mistakes alone."""
    rng = np.random.default_rng(0)
    a, b = inputs['A'].copy(), inputs['B'].copy()
    a[1::4] &= 0x07
    b[..., 1::4, :] &= 0x7F
    scales = {}
    for name in ('SFA', 'SFB'):
        code = inputs[name].astype('int64')
        code += rng.choice([-20, 0, 24], size=(*code.shape[:-1], 1))
        scales[name] = np.clip(code, 127 - 30, 127 + 30).astype('uint8')
    return {**inputs, 'A': a, 'B': b, **scales}
