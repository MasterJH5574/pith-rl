"""Independent CPU oracle and cases for paged GQA decode attention over an FP8 KV cache.

paged_gqa_decode_reference.py with the cache in FP8 E4M3 and one FP32 scale per tensor, which multiplies:

    Q          bfloat16 [B, HQ, D]
    K_CACHE    uint8    [P, PAGE, HKV, D]        E4M3 codes, finite
    V_CACHE    uint8    [P, PAGE, HKV, D]
    K_SCALE    float32  [1]                      in [2^-30, 2^30]
    V_SCALE    float32  [1]
    PAGE_TABLE int32    [B, MAXP]
    KV_LEN     int32    [B]
    O          bfloat16 [B, HQ, D]

A key element is e4m3(code) K_SCALE and a value element e4m3(code) V_SCALE. The page table, the lengths, the attention,
the float64 reference and the accepted error are paged_gqa_decode's, on these values. The rows of a last partial page
past KV_LEN and the pages no sequence uses hold E4M3's largest magnitude.
"""
import numpy as np

import attention_oracle as ao
import paged_gqa_decode_reference as base
from oracle_common import finite
from paged_gqa_decode_reference import (B, D, GROUP, HKV, HQ, MAXP, MAX_LEN, MIN_LEN, P, PAGE, SCALE,  # noqa: F401
                                        TIMED_LENGTHS, TOKENS, check_layout, gather, initial_outputs)
from quant_formats import E4M3_MAX, E4M3_VALUES, e4m3_encode

TASK_ID = 'paged_gqa_decode_fp8kv_e4m3_b200_16_16_4_256_p64_v1'
ENTRY = 'paged_gqa_decode_fp8kv'
BUFFERS = (('Q', (B, HQ, D), 'bfloat16', 'input'), ('K_CACHE', (P, PAGE, HKV, D), 'uint8', 'input'),
           ('V_CACHE', (P, PAGE, HKV, D), 'uint8', 'input'), ('K_SCALE', (1,), 'float32', 'input'),
           ('V_SCALE', (1,), 'float32', 'input'), ('PAGE_TABLE', (B, MAXP), 'int32', 'input'),
           ('KV_LEN', (B,), 'int32', 'input'), ('O', (B, HQ, D), 'bfloat16', 'output'))
INPUTS = tuple(name for name, *_ in BUFFERS[:-1])
SHAPE = {**base.SHAPE, 'cache': 'E4M3 codes; keys are multiplied by the float32 K_SCALE, values by V_SCALE'}
TOLERANCE = base.TOLERANCE
SCALE_EXPONENT = 30
# The value of each code; NaN for the two codes that are not finite.
E4M3 = np.concatenate([E4M3_VALUES, [np.nan], -E4M3_VALUES, [np.nan]])


def cache_scale(value):
    scale = float(np.asarray(value).reshape(()))
    if not 2.0**-SCALE_EXPONENT <= scale <= 2.0**SCALE_EXPONENT:
        raise ValueError(f'K_SCALE and V_SCALE lie in [2^-{SCALE_EXPONENT}, 2^{SCALE_EXPONENT}]')
    return scale


def reference(inputs):
    q = ao.check_inputs(inputs, ('Q',))[0]
    table, lengths = inputs['PAGE_TABLE'], inputs['KV_LEN']
    check_layout(table, lengths)
    scales = cache_scale(inputs['K_SCALE'].item()), cache_scale(inputs['V_SCALE'].item())
    out, bound = np.empty((B, HQ, D)), np.empty((B, HQ, D))
    for b in range(B):
        n = int(lengths[b])
        k, v = (E4M3[gather(inputs[name], table[b], n)] * scale for name, scale in zip(('K_CACHE', 'V_CACHE'), scales))
        finite(k, v)
        for g in range(HKV):
            heads = slice(g * GROUP, (g + 1) * GROUP)
            lo, hi = np.zeros(GROUP, dtype='int64'), np.full(GROUP, n)
            out[b, heads], bound[b, heads] = ao.attend(q[b, heads], k[:, g], v[:, g], lo, hi, SCALE)
    return {'O': out, 'bound': bound}


def _quantized(inputs, k_scale=None, v_scale=None):
    """A case of paged_gqa_decode with its cache in E4M3. Unless given, a scale maps the largest magnitude a sequence
    holds to E4M3's largest, as a quantizer's does; unowned positions saturate."""
    scales = {}
    values = np.arange(1 << 16, dtype='uint16').view(ao.BF16).astype('float32')
    for name, scale in (('K', k_scale), ('V', v_scale)):
        # Each BF16 number is encoded once, and the cache is translated a page at a time: a cache has 38 million elements.
        cache = np.ascontiguousarray(inputs[name + '_CACHE'].astype(ao.BF16)).view('uint16')
        used = np.zeros(1 << 16, dtype=bool)
        for page in cache:
            used[page] = True
        if scale is None:
            magnitude = np.abs(values[used])
            scale = magnitude[magnitude != base.GARBAGE].max() / E4M3_MAX or 0.3
        scales[name] = np.array([scale], dtype='float32')
        code = np.zeros(1 << 16, dtype='uint8')
        code[used] = e4m3_encode(values[used] / scales[name])
        code[values == base.GARBAGE], code[values == -base.GARBAGE] = 0x7E, 0xFE
        codes = np.empty(cache.shape, dtype='uint8')
        for page, out in zip(cache, codes):
            out[...] = code[page]
        inputs[name + '_CACHE'] = codes
    return {'Q': inputs['Q'], 'K_CACHE': inputs['K_CACHE'], 'V_CACHE': inputs['V_CACHE'], 'K_SCALE': scales['K'],
            'V_SCALE': scales['V'], 'PAGE_TABLE': inputs['PAGE_TABLE'], 'KV_LEN': inputs['KV_LEN']}


def _exact_ramp(inputs):
    """newest_key_dominates with the position in three digits, which E4M3 holds exactly: j = 128 a + 8 b + c."""
    k, q = inputs['K_CACHE'].astype('float32'), np.zeros((B, HQ, D), dtype='float32')
    owned = k[..., 2] == 0
    j = (32 * k[..., 0] + k[..., 1])[owned].astype('int64')
    k[..., 0][owned], k[..., 1][owned], k[..., 2][owned] = j // 128, j // 8 % 16, j % 8
    q[:, :, 0], q[:, :, 1], q[:, :, 2] = 128 * 64.0, 8 * 64.0, 64.0
    inputs['Q'], inputs['K_CACHE'] = *ao.bf16_inputs(q), k
    # The digits are the codes' values; the scale steepens the ramp from 4 to 5 per position.
    quantized = _quantized(inputs, k_scale=1.0)
    quantized['K_SCALE'][0] = 1.25
    return quantized


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`. The cases of paged_gqa_decode, and two more."""
    rng = np.random.default_rng([seed, 1])
    normal = lambda *dims: rng.standard_normal(size=dims, dtype='float32')
    for name, inputs in base.cases(seed):
        if name == 'newest_key_dominates':
            yield name, _exact_ramp(inputs)
            continue
        if name == 'negative_scores':
            # The workers time this case, the last one.
            timed = _quantized(inputs)
            continue
        yield name, _quantized(inputs)
    unit = lambda n: (normal(n, HKV, D), normal(n, HKV, D))
    # Codes of standard normal values times 100, under a key scale near the lower bound and a value scale near the upper.
    k_scale, v_scale = 1.3 * 2.0**-SCALE_EXPONENT, 0.7 * 2.0**SCALE_EXPONENT
    far = _quantized(base._case(rng, base._lengths(rng, 'random'), normal(B, HQ, D) / np.float32(100 * k_scale), unit),
                     k_scale=0.01, v_scale=0.01)
    far['K_SCALE'][0], far['V_SCALE'][0] = k_scale, v_scale
    yield 'far_apart_scales', far
    # Keys and values within the subnormal codes (0 .. 7 * 2^-9) and the first normal ones.
    step = lambda n: rng.integers(-15, 16, size=(n, HKV, D)).astype('float32')
    small = _quantized(base._case(rng, base._lengths(rng, 'random'), normal(B, HQ, D), lambda n: (step(n), step(n))),
                       k_scale=512.0, v_scale=512.0)
    small['K_SCALE'][0], small['V_SCALE'][0] = 0.21 * 512, 0.37 * 512
    yield 'e4m3_subnormal_codes', small
    yield 'negative_scores', timed


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). paged_gqa_decode's, with the last key/value head 2^-15 times as
    large, which leaves it subnormal codes only; its query heads make up for it. The peaked heads of the others each
    give two keys the same score, far above the rest, so an error in the scores moves the weight between the two."""
    name, inputs = base.numsim_case()
    small = 2.0**-15
    q, caches = inputs['Q'].astype('float32'), {}
    q[:, -GROUP:] /= small
    for cache in ('K_CACHE', 'V_CACHE'):
        values = inputs[cache].astype('float32')
        last = values[:, :, -1]
        last[np.abs(last) != base.GARBAGE] *= small
        caches[cache] = values
    case = _quantized({**inputs, **caches, 'Q': ao.bf16_inputs(q)[0]})
    rng = np.random.default_rng(1)
    for b in range(B):
        n = int(case['KV_LEN'][b])
        for h in range(2, HQ - GROUP, GROUP):
            positions = rng.choice(n, 2, replace=False)
            pages = case['PAGE_TABLE'][b, positions // PAGE]
            one, other = E4M3[case['K_CACHE'][pages, positions % PAGE, h // GROUP]] * float(case['K_SCALE'][0])
            both = one + other - (one + other).mean()
            dims = np.argsort(-np.abs(both))[:16]  # few, as the accepted error grows with sum|q k|
            both, apart = both[dims] - both[dims].mean(), (one - other)[dims]
            both -= both @ apart / (apart @ apart) * apart
            q[b, h] = 0
            q[b, h, dims] = 256 * both / np.sqrt((both**2).mean())
    return name, {**case, 'Q': ao.bf16_inputs(q)[0]}


def assess(before, after, expected):
    ok, report = ao.output_check(after['O'], expected['O'], expected['bound'])
    inputs_unchanged = ao.unchanged(before, after, INPUTS)
    return {'ok': bool(ok.all() and inputs_unchanged), 'failed_elements': int((~ok).sum()),
            'finite_complete': bool(np.isfinite(np.asarray(after['O'], dtype='float64')).all()),
            'inputs_unchanged': inputs_unchanged, **report}


def torch_reference(Q, K_CACHE, V_CACHE, K_SCALE, V_SCALE, PAGE_TABLE, KV_LEN, O):
    """paged_gqa_decode's Torch attention over the decoded pages of each sequence, BF16 output (timing baseline and
    cross-check). Decoding is part of the timed work, as it is for a kernel; the scales are applied to the scores and
    to the output."""
    import torch
    k_cache, v_cache = (x.view(torch.float8_e4m3fn) for x in (K_CACHE, V_CACHE))
    out = torch.empty((B, HQ, D), dtype=torch.float32, device=Q.device)
    lengths = KV_LEN.tolist()
    for b in range(B):
        n = lengths[b]
        pages = PAGE_TABLE[b, :(n + PAGE - 1) // PAGE].long()
        k = k_cache[pages].reshape(-1, HKV, D)[:n].float().repeat_interleave(GROUP, dim=1)  # [n, HQ, D]
        v = v_cache[pages].reshape(-1, HKV, D)[:n].float().repeat_interleave(GROUP, dim=1)
        scores = torch.einsum('hd,nhd->hn', Q[b].float(), k) * (SCALE * K_SCALE)
        out[b] = torch.einsum('hn,nhd->hd', torch.softmax(scores, dim=-1), v)
    return {'O': (out * V_SCALE).to(torch.bfloat16)}
