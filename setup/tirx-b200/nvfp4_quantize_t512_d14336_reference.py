"""Shape t512_d14336 of nvfp4_quantize: Llama 3.1 8B: the down-projection input (intermediate 14336) of
512 tokens.

The oracle of nvfp4_reference.py with this shape's constants (and task id); its code, cases and
tolerance rule are unchanged (test_task_oracles.ShapeOracleCopyTests compares the two modules).

Independent CPU oracle and cases for NVFP4 quantization: BF16 -> packed E2M1 with E4M3 per-16
scales and a float32 global scale.

Inputs: X is BF16 [T, D]; G is float32 [1], the global scale g > 0 (the usual recipe is
g = 448 * 6 / amax(X), which the cases use alongside others). Output Q is one uint8 buffer of
T*D/2 + T*D/16 bytes (the contract lets a kernel write only its last parameter):
- bytes [0, T*D/2): E2M1 codes, row-major [T, D/2], two per byte: X[t, 2j] in the low nibble and
  X[t, 2j+1] in the high nibble;
- bytes [T*D/2, T*D/2 + T*D/16): E4M3 block scales, row-major [T, D/16] (linear, not the
  swizzled 128x4 tile layout), scale j of row t covering X[t, 16j:16j+16].

Per block of 16, in float32 with IEEE (round-to-nearest-even) operations:
    vmax  = max |x|
    s     = g * (vmax / 6)
    sf    = e4m3_rn_satfinite(s)                # positive, so the sign bit is 0
    S     = float(sf)
    q     = 0 if S == 0 else e2m1_rn_satfinite(x * (g / S))
The decoded value is e2m1(q) * S / g. This is the recipe of TensorRT-LLM/FlashInfer fp4_quantize
(sf_vec_size=16, UE4M3 scales) with exact division where they use approximate reciprocals, so
the oracle allows exactly the rounding decisions those reciprocals can move:

Accepted, per block: the scale byte equals the oracle's, or is the adjacent code when the exact
g * vmax / 6 lies within 2^-20 (relative) of the midpoint between the two; each E2M1 code, taken
against the block's own accepted scale S, equals e2m1(x * (g / S)) or, when x * g / S lies within
2^-20 of an E2M1 midpoint, the other neighbour; +0 and -0 are equivalent. Subnormal x may be
flushed (FTZ); a block is accepted under either reading. Two FlashInfer/TensorRT-LLM conventions are
accepted too: a zero scale byte when vmax / 6 is float32-subnormal (the FTZ reading of that
intermediate, as the MXFP8 oracle allows for its product), and any codes in a block whose scale byte
is zero, since every code then decodes to zero. Finite inputs and a finite positive g
only, and the cases keep g / S finite in float32 (a block whose vmax is subnormal would overflow it).
"""
import numpy as np

from oracle_common import BF16, finite, flush, same_bits
from quant_formats import (E2M1_VALUES, E4M3_VALUES, e2m1_decode, e2m1_encode, e4m3_encode,
                           near_e2m1_tie, pack_e2m1, unpack_e2m1)

T, D, BLOCK = 512, 14336, 16
SCALES = D // BLOCK
DATA = T * D // 2
TASK_ID = 'nvfp4_quantize_bf16_b200_512_14336_v1'
ENTRY = 'nvfp4_quantize'
BUFFERS = (('X', (T, D), 'bfloat16', 'input'), ('G', (1,), 'float32', 'input'),
           ('Q', (DATA + T * SCALES,), 'uint8', 'output'))
SHAPE = {'T': T, 'D': D, 'block': BLOCK, 'packing': 'even element in the low nibble',
         'scale_layout': 'linear row-major [T, D/16] E4M3 after the data'}
SLACK = 2.0**-20
TOLERANCE = ('E4M3 scale and E2M1 codes exact (+0 == -0) except within 2^-20 relative of a rounding '
             'midpoint, codes judged against the block\'s own scale; as-is or FTZ subnormal reading; '
             'a zero scale accepted when vmax/6 is float32-subnormal, and any codes under a zero scale')


def _global(inputs):
    g = np.asarray(inputs['G'], dtype='float32').reshape(-1)
    if g.shape != (1,) or not np.isfinite(g).all() or not g[0] > 0:
        raise ValueError('The global scale must be one finite positive float32')
    return g[0]


def _blocks(x, ftz):
    x = np.asarray(x, dtype='float32')
    return (flush(x).astype('float32') if ftz else x).reshape(T, SCALES, BLOCK)


def _codes(blocks, g, scale_values):
    """(E2M1 codes [T, SCALES, BLOCK] against the given decoded scales, whether each block's
    g / S is finite); a block whose ratio overflows gets zero codes."""
    safe = np.where(scale_values > 0, scale_values, 1.0).astype('float32')
    with np.errstate(over='ignore'):
        ratio = np.where(scale_values > 0, g / safe, np.float32(0))  # float32 division
    finite_ratio = np.isfinite(ratio)
    ratio = np.where(finite_ratio, ratio, np.float32(0)).astype('float32')
    return e2m1_encode((blocks * ratio[..., None]).astype('float32')), finite_ratio  # float32 multiply


def _scales(blocks, g):
    vmax = np.abs(blocks).max(axis=-1)
    s = g * (vmax / np.float32(6))  # float32 operations
    exact = float(g) * vmax.astype('float64') / 6
    sixth_subnormal = np.abs(vmax / np.float32(6)) < np.float32(2.0**-126)
    return e4m3_encode(s.astype('float32')), exact, sixth_subnormal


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
        expected[label] = {'blocks': blocks, 'scales': scales, 'exact_scale': exact, 'codes': codes,
                           'sixth_subnormal': sixth_subnormal}
    return expected


def pack(codes, scales):
    return np.concatenate([pack_e2m1(codes.reshape(T, D)).reshape(-1), scales.reshape(-1)]).astype('uint8')


def unpack(q):
    q = np.asarray(q, dtype='uint8')
    return unpack_e2m1(q[:DATA].reshape(T, D // 2)).reshape(T, SCALES, BLOCK), q[DATA:].reshape(T, SCALES)


def initial_outputs(inputs, expected):
    """Every byte the complement of the expected one: a skipped write can never match."""
    return {'Q': ~pack(expected['as_is']['codes'], expected['as_is']['scales'])}


def _scale_accepted(candidate, reference, exact):
    valid = candidate < 0x7F  # positive, finite
    adjacent = valid & (np.abs(candidate.astype('int64') - reference.astype('int64')) == 1)
    lo = E4M3_VALUES[np.minimum(np.minimum(candidate, reference), 0x7E)]
    hi = E4M3_VALUES[np.minimum(np.maximum(candidate, reference), 0x7E)]
    midpoint = (lo + hi) / 2
    return (candidate == reference) | (adjacent & (np.abs(exact - midpoint) <= SLACK * midpoint))


def _codes_accepted(candidate, blocks, g, scale_values):
    reference, finite_ratio = _codes(blocks, g, scale_values)
    canonical = lambda c: np.where(c == 0x8, 0, c)
    ok = (canonical(candidate) == canonical(reference)) & finite_ratio[..., None]
    safe = np.where(scale_values > 0, scale_values, 1.0)
    exact = blocks.astype('float64') * float(g) / safe[..., None]
    tie = near_e2m1_tie(np.minimum(np.abs(exact), 6.0), SLACK) & (scale_values[..., None] > 0)
    # Near a midpoint either bracketing grid value (with the value's sign, or zero) is accepted.
    magnitude = np.minimum(np.abs(exact), 6.0)
    upper = np.clip(np.searchsorted(E2M1_VALUES, magnitude), 1, len(E2M1_VALUES) - 1)
    decoded = e2m1_decode(candidate)
    same_sign = (decoded == 0) | (np.sign(decoded) == np.sign(exact))
    bracket = (np.abs(decoded) == E2M1_VALUES[upper]) | (np.abs(decoded) == E2M1_VALUES[upper - 1])
    return ok | (tie & same_sign & bracket & finite_ratio[..., None])


def assess(before, after, expected):
    codes, scales = unpack(after['Q'])
    unchanged = same_bits(after['X'], before['X']) and same_bits(after['G'], before['G'])
    g = expected['g']
    ok = np.zeros((T, SCALES), dtype=bool)
    for label in ('as_is', 'ftz'):
        reference = expected[label]
        scale_ok = _scale_accepted(scales, reference['scales'], reference['exact_scale'])
        zero_scale = scales == 0
        scale_ok |= zero_scale & reference['sixth_subnormal']  # vmax / 6 flushed to zero
        scale_values = E4M3_VALUES[np.where(scales < 0x7F, scales, 0)]
        codes_ok = _codes_accepted(codes, reference['blocks'], g, scale_values).all(axis=-1)
        codes_ok |= zero_scale  # every code decodes to zero under a zero scale
        ok |= scale_ok & codes_ok
    reference = expected['as_is']
    canonical = lambda c: np.where(c == 0x8, 0, c)
    return {'ok': bool(ok.all() and unchanged), 'failed_blocks': int((~ok).sum()),
            'failed_elements': int((canonical(codes) != canonical(reference['codes'])).sum()),
            'failed_scales': int((scales != reference['scales']).sum()), 'inputs_unchanged': unchanged,
            'first_failed_block': [int(i) for i in np.argwhere(~ok)[0]] if not ok.all() else None}


def _bf16(values):
    return np.asarray(values, dtype='float32').astype(BF16)


def _recipe(x):
    """The usual global scale, 448 * 6 / amax(X), in float32."""
    amax = np.float32(np.abs(np.asarray(x, dtype='float32')).max())
    return np.array([np.float32(448 * 6) / amax], dtype='float32')


def cases(seed):
    """(name, {'X': BF16 [T, D], 'G': float32 [1]}) in a fixed order; random values from `seed`."""
    rng = np.random.default_rng(seed)
    for scale in (1.0, 1e-3, 1e3):
        x = _bf16(rng.normal(size=(T, D)) * scale)
        yield f'random_{scale:g}', {'X': x, 'G': _recipe(x)}
    # Per-block magnitudes over 2^-30..2^30 under the recipe scale: small blocks reach the
    # E4M3 subnormal scales and the zero scale.
    x = _bf16((rng.normal(size=(T, SCALES, BLOCK)) * np.ldexp(1.0, rng.integers(-30, 30, size=(T, SCALES, 1)))).reshape(T, D))
    yield 'block_magnitudes', {'X': x, 'G': _recipe(x)}
    # g = 1: scales saturate at 448 (codes saturate at 6) and underflow to 0 (all-zero blocks).
    x = _bf16((rng.normal(size=(T, SCALES, BLOCK)) * np.ldexp(1.0, rng.integers(-16, 16, size=(T, SCALES, 1)))).reshape(T, D))
    yield 'unit_global_saturation', {'X': x, 'G': np.array([1.0], dtype='float32')}
    # Values on E2M1 midpoints after scaling (0.25, 0.75, ..., 5 times S/g): ties to even.
    # With vmax = 6 and g = 1 the scale is exactly 1, so x itself is the scaled value.
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0])
    x = _bf16(np.tile(ties, (T, SCALES)))
    yield 'rounding_ties', {'X': x, 'G': np.array([1.0], dtype='float32')}
    # Exact E2M1 grid values under a power-of-two scale, and sparse / all-zero blocks.
    grid = np.concatenate([E2M1_VALUES, -E2M1_VALUES[::-1]])
    x = np.tile(grid, (T, SCALES)) * np.ldexp(1.0, rng.integers(-8, 8, size=(T, 1)))
    x[:, ::5] = 0.0
    x[::3, :BLOCK * 4] = 0.0
    x = _bf16(x)
    yield 'grid_and_zero_blocks', {'X': x, 'G': _recipe(x)}
    # A global scale that is not a power of two, so g / S is inexact in float32.
    x = _bf16(rng.uniform(-3, 3, size=(T, D)))
    yield 'inexact_global', {'X': x, 'G': np.array([np.float32(1.7) * np.float32(np.pi)], dtype='float32')}
    # The largest BF16 values with a tiny global scale; subnormal inputs under a huge one.
    bf16_max = float(np.array([0x7F7F], dtype='uint16').view(BF16)[0])
    x = rng.normal(size=(T, SCALES, BLOCK))
    x[..., 0] = bf16_max * np.where(rng.integers(0, 2, size=(T, SCALES)), 1, -1)
    x = _bf16(x.reshape(T, D))
    yield 'bf16_extremes', {'X': x, 'G': _recipe(x)}
    # Subnormal inputs next to one small normal value per block (vmax in 2^-124..2^-120) under
    # g = 2^122: the subnormals get nonzero codes unless flushed, and g / S stays finite.
    x = (rng.integers(1, 128, size=(T, D)) | (rng.integers(0, 2, size=(T, D)) << 15)).astype('uint16')
    x[:, ::BLOCK] = _bf16(rng.uniform(2.0**-124, 2.0**-120, size=(T, SCALES))
                          * np.where(rng.integers(0, 2, size=(T, SCALES)), 1, -1)).view('uint16')
    yield 'subnormal_inputs', {'X': x.view(BF16), 'G': np.array([2.0**122], dtype='float32')}


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail
    the usual mistakes (test_task_oracles.py, NVFP4_MISTAKES). Blocks of every kind side by side under
    g = 4: random ones over 2^-20..2^12, which reach zero, subnormal and saturated scales, shuffled
    rounding ties, and zeros."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(T, SCALES, BLOCK)) * np.ldexp(1.0, rng.integers(-20, 12, size=(T, SCALES, 1)))
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0])
    kind = rng.integers(0, 16, size=(T, SCALES, 1))
    tied = (rng.permuted(np.broadcast_to(ties, x.shape), axis=-1)
            * np.ldexp(1.0, rng.integers(-6, 6, size=(T, SCALES, 1)))
            * rng.choice([-1.0, 1.0], size=(T, SCALES, 1)))
    x = np.where(kind < 4, tied, np.where(kind == 4, 0.0, x))
    return 'mixed_blocks', {'X': _bf16(x.reshape(T, D)), 'G': np.array([4.0], dtype='float32')}


def torch_reference(X, G, Q):
    """Torch NVFP4 (Torch's own E4M3 cast, bucketized E2M1): the baseline and a cross-check."""
    import torch
    blocks = X.float().reshape(T, SCALES, BLOCK)
    g = G.float().reshape(())
    s = g * (blocks.abs().amax(dim=-1) / 6.0)
    sf = torch.clamp(s, max=448.0).to(torch.float8_e4m3fn)
    scale = sf.float()
    ratio = torch.where(scale > 0, g / torch.where(scale > 0, scale, torch.ones_like(scale)), torch.zeros_like(scale))
    values = torch.clamp(blocks * ratio[..., None], -6.0, 6.0)
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=X.device)
    midpoints = (grid[1:] + grid[:-1]) / 2
    magnitude = values.abs()
    index = torch.bucketize(magnitude, midpoints)  # midpoint[i-1] < m <= midpoint[i] -> i
    tie = magnitude == midpoints[torch.clamp(index, max=len(midpoints) - 1)]
    index = torch.where(tie & (index % 2 == 1), index + 1, index)
    codes = (index | torch.where(torch.signbit(values), 8, 0)).to(torch.uint8).reshape(T, D)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return {'Q': torch.cat([packed.reshape(-1), sf.view(torch.uint8).reshape(-1)])}
