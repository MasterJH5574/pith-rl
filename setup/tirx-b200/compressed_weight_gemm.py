"""The CPU oracles and cases of the GEMMs of a BF16 operand with compressed weights (gemm_bf16_*_reference.py name
the sizes): D = A @ W.T, accumulated in FP32, with A bfloat16 [M, K] and D bfloat16 [M, N] row-major.

nvfp4():  B    uint8 [N, K/2]    E2M1 codes of W, row-major, two per byte: element 2j in the low nibble of byte j
          SFB  uint8 [N, K/16]   E4M3 code of the scale of W[n, 16j:16j+16], plain row-major
          GB   float32 [1]       global scale: W[n, k] = e2m1(B[n, k]) e4m3(SFB[n, k/16]) / GB
fp8():    B    uint8 [N, K]      E4M3 codes of W, row-major
          SB   float32 [1]       the scale of the whole matrix: W[n, k] = e4m3(B[n, k]) SB

Contract, enforced by reference(): E4M3 codes are finite, scale codes are 0x00..0x7E (subnormals and zero included),
GB and SB lie in [2^-30, 2^30], and A's elements are 0 or of magnitude 2^-40..2^40. So every product and partial sum,
before or after the scale, is zero or a normal float32.

A decoded weight without GB or SB has at most 6 significant bits and its product with a BF16 element at most 14: both
are exact, in BF16 and FP32. The float64 reference is exact up to 2^-40 relative. Accepted: |D - ref| <= 0.5 BF16
ULP(|ref| + E) + E, E = 2 gamma_(K+8) sum_k |A[m, k] W[n, k]|, gamma_n = n u / (1 - n u), u = 2^-24: the BF16 rounding
of the output plus twice the worst case of an FP32 accumulation of the K products in any order and up to eight more
FP32 roundings for the scale (an approximate reciprocal of 1 ULP counts as two).
"""
import functools
import os

import numpy as np

import block_scaled_gemm as common
from oracle_common import BF16, bf16_nan, finite
from quant_formats import e2m1_decode, e2m1_encode, e4m3_decode, e4m3_encode, pack_e2m1

BLOCK = 16
SCALE_EXPONENT = 30
A_EXPONENT = 40
MAX_SCALE = 0x7E
SIGNS = 0x88  # the sign bits of a byte of two E2M1 codes
# A byte of two E2M1 codes, and an E4M3 code, with one nonzero value.
ONE_E2M1 = [code << shift for code in range(16) if code & 7 for shift in (0, 4)]
ONE_E4M3 = [code for code in range(256) if (code & 0x7F) not in (0, 0x7F)]
CHUNK = 2048  # rows of W decoded at a time
# The two float64 values of each byte of E2M1 codes, low nibble first; the value of each E4M3 code (NaN: 0x7F, 0xFF).
PAIRS = e2m1_decode(np.stack([np.arange(256) & 0xF, np.arange(256) >> 4], axis=-1))
E4M3 = np.concatenate([np.append(e4m3_decode(np.arange(first, first + 127)), np.nan) for first in (0, 128)])


def _one_scale(value):
    value = np.asarray(value, dtype='float32').reshape(-1)
    if value.shape != (1,) or not 2.0**-SCALE_EXPONENT <= value[0] <= 2.0**SCALE_EXPONENT:
        raise ValueError(f'The scale must be one float32 in [2^-{SCALE_EXPONENT}, 2^{SCALE_EXPONENT}]')
    return float(value[0])


def _activations(rng):
    """2^16 normal BF16 values, none closer to 0 than 2^-10."""
    x = rng.normal(size=1 << 16).astype('float32')
    return np.where(np.abs(x) < 2.0**-10, np.float32(2.0**-10), x).astype(BF16)


def _scaled(a, factors):
    return (a.astype('float32') * np.asarray(factors, dtype='float32')).astype(BF16)


def _one_weight(rng, b, codes):
    """Rows 3, 7, 11, .. of the codes b with one nonzero element each, at a random place: with a single product, the
    allowance is little more than half a BF16 ULP."""
    rows = np.arange(3, len(b), 4)
    b[rows] = 0
    b[rows, rng.integers(0, b.shape[1], size=len(rows))] = rng.choice(codes, size=len(rows))
    return b


def _oracle(m, n, k, task_id, entry, weights, layout, decode, factor, cases, numsim_case, torch_weights,
            torch_table=lambda device: None):
    """The attributes of an oracle module (task_worker.py). weights: the buffers between A and D; decode(inputs, rows):
    float64 [rows, K] of W without its scale; factor(inputs): (that scale as a factor, or its divisor: one of the
    two is 1); torch_weights(buffers, table): (W in BF16 without its scale, the scale's factor);
    torch_table(device): that table, or None."""
    buffers = (('A', (m, k), 'bfloat16', 'input'), *weights, ('D', (m, n), 'bfloat16', 'output'))
    names = [name for name, *_, role in buffers if role == 'input']

    def reference(inputs):
        """{'D': float64 [M, N], 'sumabs': sum_k |products|}, both with the scale."""
        finite(inputs['A'])
        a = np.asarray(inputs['A']).astype('float64')
        magnitude = np.abs(a[a != 0])
        if len(magnitude) and not 2.0**-A_EXPONENT <= magnitude.min() <= magnitude.max() <= 2.0**A_EXPONENT:
            raise ValueError(f'Nonzero elements of A must have magnitudes in [2^-{A_EXPONENT}, 2^{A_EXPONENT}]')
        times, divisor = factor(inputs)
        parts = [common.product(a, decode(inputs, slice(row, row + CHUNK))) for row in range(0, n, CHUNK)]
        ref, sumabs = (np.concatenate(part, axis=1) for part in zip(*parts))
        return {'D': ref * times / divisor, 'sumabs': sumabs * times / divisor}

    def initial_outputs(inputs, expected):
        """NaN everywhere: a skipped write can never pass."""
        return {'D': bf16_nan((m, n))}

    def allowed_error(expected):
        return common.allowed_error(expected['D'], expected['sumabs'], k + 8)

    def assess(before, after, expected):
        return common.assess(before, after, expected['D'], allowed_error(expected), names)

    def multiply(table, *tensors):
        """Torch decodes the weights, exactly, to BF16 (part of the time, since reading compressed weights is the task),
        then a BF16 matmul with an FP32 result, the scale and the rounding. A user who keeps the BF16 weights in memory
        saves the decoding."""
        import torch
        given = dict(zip([name for name, *_ in buffers], tensors))
        w, times = torch_weights(given, table)
        if w.is_cuda:
            d = torch.mm(given['A'], w.T, out_dtype=torch.float32)
        else:
            d = given['A'].float() @ w.float().T
        return (d * times).to(torch.bfloat16)

    compiled = []  # multiply under torch.compile, from the second call on a GPU on

    def torch_reference(*tensors):
        """The timing baseline and a cross-check. The first call on a GPU runs without the compiler, so the cross-check
        of a wrong kernel does not wait for it; the timer's untimed launches make the second, which compiles."""
        import torch
        run = multiply
        if tensors[0].is_cuda:
            if compiled:
                run = compiled[0]
            else:
                os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', '/tmp/torchinductor')
                compiled.append(torch.compile(multiply))
        return {'D': run(torch_table(tensors[0].device), *tensors)}

    return {'M': m, 'N': n, 'K': k, 'TASK_ID': task_id, 'ENTRY': entry, 'BUFFERS': buffers,
            'SHAPE': {'M': m, 'N': n, 'K': k, 'operation': 'D = A @ W.T', **layout},
            'TOLERANCE': 'abs(D - float64 ref) <= 0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma_(K+8) sum|products| '
                         f'(u = 2^-24, K = {k})',
            'cases': cases, 'numsim_case': numsim_case, 'reference': reference, 'initial_outputs': initial_outputs,
            'allowed_error': allowed_error, 'assess': assess, 'torch_reference': torch_reference}


# ---- NVFP4 weights ---------------------------------------------------------------------------

@functools.lru_cache
def _torch_e2m1(device):
    """[16] BF16 on the device: the value of each E2M1 code."""
    import torch
    return torch.tensor(e2m1_decode(np.arange(16)), dtype=torch.bfloat16, device=device)


def nvfp4(m, n, k, task_id):
    weights = (('B', (n, k // 2), 'uint8', 'input'), ('SFB', (n, k // BLOCK), 'uint8', 'input'),
               ('GB', (1,), 'float32', 'input'))
    layout = {'scale_block': BLOCK, 'packing': 'even element in the low nibble',
              'scales': 'E4M3 codes per row and 16 K, plain row-major [N, K/16]; W is divided by one float32 GB'}

    def decode(inputs, rows):
        packed, scales = (np.asarray(inputs[name][rows], dtype='uint8') for name in ('B', 'SFB'))
        if (scales > MAX_SCALE).any():
            raise ValueError(f'Scale codes must lie in [0, {MAX_SCALE:#x}]')
        return common.scale_blocks(PAIRS[packed].reshape(len(packed), -1), E4M3[scales], BLOCK)

    def factor(inputs):
        return 1.0, _one_scale(inputs['GB'])

    def case(a, b, sfb, gb):
        return {'A': a, 'B': b, 'SFB': sfb, 'GB': np.array([gb], dtype='float32')}

    def scales(rng, low, high):
        return rng.integers(low, high + 1, size=(n, k // BLOCK), dtype='uint8')

    def cases(seed):
        """(name, inputs) in a fixed order; random values come from `seed`."""
        rng = np.random.default_rng(seed)
        values = _activations(rng)
        # Pairs of codes of normal values scaled as a quantizer does (|x| <= 6).
        pairs = pack_e2m1(e2m1_encode(np.clip(rng.normal(size=(1 << 16, 2)) * 2.5, -6.0, 6.0)))[:, 0]
        activations = lambda: common.draw(rng, values, (m, k))
        codes = lambda: common.draw(rng, pairs, (n, k // 2))
        # Scales within a factor of 4 of the largest, and the global scale 448 * 6 / amax of weights up to 0.3.
        gb = 2688 / rng.uniform(0.2, 0.4)
        yield 'random', case(activations(), codes(), scales(rng, 0x6E, 0x7E), gb)
        # Rows of very different magnitudes, down to E4M3 subnormal scales, one block in eight all zero with a zero
        # scale, and in every fourth row of W one nonzero weight.
        packed = _one_weight(rng, codes(), ONE_E2M1)
        sfb = np.maximum(rng.integers(0x04, 0x7F, size=(n, 1)) - rng.integers(0, 8, size=(n, k // BLOCK)), 1).astype('uint8')
        zero = rng.integers(0, 8, size=sfb.shape) == 0
        packed.reshape(n, k // BLOCK, BLOCK // 2)[zero] = 0
        sfb[zero] = 0
        yield 'scaled_rows_and_zero_blocks', case(
            _scaled(activations(), 2.0**rng.integers(-20, 21, size=(m, 1))), packed, sfb, gb)
        # Every weight +-6 under the largest scale, every activation +-2^40, the smallest global scale.
        sixes = np.resize(np.array([0x77, 0x7F, 0xF7, 0xFF], dtype='uint8'), 256)
        signs = np.resize(np.array([2.0**A_EXPONENT, -2.0**A_EXPONENT], dtype=BF16), 256)
        yield 'saturated_operands', case(common.draw(rng, signs, (m, k)), common.draw(rng, sixes, (n, k // 2)),
                                         np.full((n, k // BLOCK), MAX_SCALE, dtype='uint8'), 2.0**-SCALE_EXPONENT)
        # Only E4M3 subnormal scales (2^-9 .. 7 * 2^-9) and a large global scale. Every row of A and of W has one
        # sign, so |D| is sum|products| and the allowance little more than half a BF16 ULP: a D that is truncated
        # or rounded twice fails too.
        positive = codes() & (0xFF ^ SIGNS)
        yield 'e4m3_subnormal_scales', case(
            _scaled(np.abs(activations()), rng.choice([-1, 1], size=(m, 1))),
            positive | rng.integers(0, 2, size=(n, 1), dtype='uint8') * np.uint8(SIGNS), scales(rng, 1, 7),
            1.7 * 2.0**(SCALE_EXPONENT - 1))
        # Exact cancellation: A rows [x, x] against W rows [w, -w], x, w >= 0: D is exactly 0 after a partial sum of
        # half of sum|products|; a narrower accumulator leaves residue.
        x, w = np.abs(activations())[:, :k // 2], (codes() & (0xFF ^ SIGNS))[:, :k // 4]
        half = scales(rng, 0x6E, 0x7E)[:, :k // BLOCK // 2]
        yield 'cancellation', case(np.concatenate([x, x], axis=1), np.concatenate([w, w | SIGNS], axis=1),
                                   np.concatenate([half, half], axis=1), gb)
        # Any codes under any scales (zero scales over nonzero codes included). The workers time this case.
        yield 'independent_scales', case(activations(), common.draw(rng, np.arange(256, dtype='uint8'), (n, k // 2)),
                                         scales(rng, 0, MAX_SCALE), 1.7 * 2.0**-9)

    def numsim_case():
        """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
        mistakes (examples/tirx_agent, assert_rejected). The random case with a quarter of the rows of W under E4M3
        subnormal scales; these and a quarter of A's rows hold nothing negative, so their sums do not cancel. Another
        quarter of the rows of W has one nonzero weight each. GB and 1 / GB both lie far from any BF16 value."""
        rng = np.random.default_rng(0)
        inputs = {name: x.copy() for name, x in next(cases(0))[1].items()}
        inputs['SFB'][1::4] = scales(rng, 1, 7)[1::4]
        inputs['B'][1::4] &= 0xFF ^ SIGNS
        _one_weight(rng, inputs['B'], ONE_E2M1)
        inputs['GB'][0] = 11617
        inputs['A'][1::4] = np.abs(inputs['A'][1::4])
        return 'mixed', inputs

    def torch_weights(given, table):
        import torch
        values = table[torch.stack([given['B'] & 0xF, given['B'] >> 4], -1).int()]
        blocks = given['SFB'].view(torch.float8_e4m3fn).to(torch.bfloat16)
        return (values.view(n, k // BLOCK, BLOCK) * blocks[..., None]).view(n, k), 1 / given['GB']

    return _oracle(m, n, k, task_id, 'gemm_bf16_nvfp4', weights, layout, decode, factor, cases, numsim_case, torch_weights,
                   _torch_e2m1)


# ---- FP8 weights with one scale --------------------------------------------------------------

def fp8(m, n, k, task_id):
    weights = (('B', (n, k), 'uint8', 'input'), ('SB', (1,), 'float32', 'input'))
    layout = {'weights': 'E4M3 codes, row-major [N, K]; W is multiplied by one float32 SB'}

    def decode(inputs, rows):
        w = E4M3[np.asarray(inputs['B'][rows], dtype='uint8')]
        finite(w)
        return w

    def factor(inputs):
        return _one_scale(inputs['SB']), 1.0

    def case(a, b, sb):
        return {'A': a, 'B': b, 'SB': np.array([sb], dtype='float32')}

    def cases(seed):
        """(name, inputs) in a fixed order; random values come from `seed`."""
        rng = np.random.default_rng(seed)
        values = _activations(rng)
        # Codes of normal values whose largest magnitude is E4M3's, as a quantizer writes.
        normal = e4m3_encode(np.clip(rng.normal(size=1 << 16) * 100, -448, 448))
        activations = lambda: common.draw(rng, values, (m, k))
        codes = lambda: common.draw(rng, normal, (n, k))
        sb = rng.uniform(0.2, 0.4) / 448
        yield 'random', case(activations(), codes(), sb)
        # Rows of very different magnitudes, down to E4M3 subnormals, one row in 64 all zero, and in every fourth row of
        # W one nonzero weight.
        pools = e4m3_encode(np.clip(rng.normal(size=(16, 1 << 8)), -3.5, 3.5) * 2.0**np.arange(-8, 8)[:, None])
        b = pools[rng.integers(0, 16, size=(n, 1)), rng.integers(0, 256, size=(n, k), dtype='uint8')]
        b[rng.integers(0, 64, size=n) == 0] = 0
        _one_weight(rng, b, ONE_E4M3)
        yield 'scaled_rows', case(_scaled(activations(), 2.0**rng.integers(-20, 21, size=(m, 1))), b, sb)
        # Every weight +-448 and every activation +-2^40 under the largest scale.
        largest = np.resize(np.array([0x7E, 0xFE], dtype='uint8'), 256)
        signs = np.resize(np.array([2.0**A_EXPONENT, -2.0**A_EXPONENT], dtype=BF16), 256)
        yield 'saturated_operands', case(common.draw(rng, signs, (m, k)), common.draw(rng, largest, (n, k)),
                                         2.0**SCALE_EXPONENT)
        # Only E4M3 subnormal codes (0 .. 7 * 2^-9). Every row of A and of W has one sign, so |D| is sum|products| and
        # the allowance little more than half a BF16 ULP: a D that is truncated or rounded twice fails too.
        b = common.draw(rng, np.arange(256, dtype='uint8') & 7, (n, k))
        b |= rng.integers(0, 2, size=(n, 1), dtype='uint8') * np.uint8(0x80)
        yield 'e4m3_subnormal_codes', case(_scaled(np.abs(activations()), rng.choice([-1, 1], size=(m, 1))), b,
                                           1.3 * 2.0**-SCALE_EXPONENT)
        # Exact cancellation: A rows [x, x] against W rows [w, -w], x, w >= 0: D is exactly 0 after a partial sum of
        # half of sum|products|; a narrower accumulator leaves residue.
        x, w = np.abs(activations())[:, :k // 2], (codes() & 0x7F)[:, :k // 2]
        yield 'cancellation', case(np.concatenate([x, x], axis=1), np.concatenate([w, w | 0x80], axis=1), sb)
        # Any codes. The workers time this case.
        anything = np.resize(np.array([c for c in range(256) if c & 0x7F != 0x7F], dtype='uint8'), 1 << 16)
        yield 'independent_codes', case(activations(), common.draw(rng, anything, (n, k)), 1.7 * 2.0**-9)

    def numsim_case():
        """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
        mistakes (examples/tirx_agent, assert_rejected). The random case with a quarter of the rows of W in E4M3
        subnormal codes; these and a quarter of A's rows hold nothing negative, so their sums do not cancel. Another
        quarter of the rows of W has one nonzero weight each. SB lies far from any BF16 value."""
        inputs = {name: x.copy() for name, x in next(cases(0))[1].items()}
        inputs['B'][1::4] &= 7
        _one_weight(np.random.default_rng(0), inputs['B'], ONE_E4M3)
        inputs['SB'][0] = 0.000494
        inputs['A'][1::4] = np.abs(inputs['A'][1::4])
        return 'mixed', inputs

    def torch_weights(given, table):
        import torch
        return given['B'].view(torch.float8_e4m3fn).to(torch.bfloat16), given['SB']

    return _oracle(m, n, k, task_id, 'gemm_bf16_fp8', weights, layout, decode, factor, cases, numsim_case, torch_weights)
