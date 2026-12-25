"""Shape m2048_k2_h7168 of attention_residual: 2048 tokens and 2 earlier blocks, as in the first layers of a model. The
oracle of attention_residual_reference.py with this shape's constants; the rest of its code, its cases and its
tolerance are unchanged (test_task_oracles.ShapeOracleCopyTests compares the two modules).

Independent CPU oracle and cases for attention-residual mixing: each token replaces its residual by a softmax-weighted
mix of the outputs of earlier layer blocks (Kimi K3's AttnRes; FlashInfer's kimi_k3_attn_res with a residual increment
and the output norm).

M = 2048 tokens of H = 7168 channels, K = 2 blocks:

    PREFIX, DELTA         bfloat16 [M, H]     the running residual and its increment
    BLOCKS                bfloat16 [M, K, H]  the outputs of the earlier blocks
    NORM_W, QK_W, OUT_W   bfloat16 [H]
    OUT                   bfloat16 [2, M, H]  [0] the new residual, [1] the mix

For every token, with p = BF16(PREFIX + DELTA), the sum in FP32, and the candidates c_0, c_1 = BLOCKS[t], c_2 = p:

    s_i = sum_h c_i[h] NORM_W[h] QK_W[h] / sqrt(mean(c_i^2) + EPS)
    m = sum_i softmax(s)_i c_i
    OUT[0, t] = p,   OUT[1, t] = m OUT_W / sqrt(mean(m^2) + EPS)

FlashInfer adds DELTA to PREFIX in place; here the new residual goes to OUT, since a kernel writes one buffer.

The new residual is exact. The mix may be off by one rounding to bfloat16 (half its spacing at the exact value) plus
RELATIVE = 2^-19 times a forward error bound for FP32 arithmetic. With a_i = sum_h |c_i NORM_W QK_W| / sqrt(...), an error of
RELATIVE a_i in each score changes softmax(s)_i by the factor a_i + sum_j softmax(s)_j a_j, hence

    dm = sum_i softmax(s)_i |c_i| (1 + a_i + sum_j softmax(s)_j a_j)
    bound = |OUT_W| r (dm + |m| r rms(dm)) + |exact|,   r = 1 / sqrt(mean(m^2) + EPS)
"""
import os

import numpy as np

from oracle_common import BF16, MIN_NORMAL, bf16_nan, bf16_rne, bf16_ulp, finite, same_bits, to_bf16

M, K, H = 2048, 2, 7168
EPS = 1e-5
RELATIVE = 2.0**-19
TASK_ID = 'attention_residual_bf16_b200_2048_2_7168_v1'
ENTRY = 'attention_residual'
BUFFERS = (('PREFIX', (M, H), 'bfloat16', 'input'), ('DELTA', (M, H), 'bfloat16', 'input'),
           ('BLOCKS', (M, K, H), 'bfloat16', 'input'), ('NORM_W', (H,), 'bfloat16', 'input'),
           ('QK_W', (H,), 'bfloat16', 'input'), ('OUT_W', (H,), 'bfloat16', 'input'),
           ('OUT', (2, M, H), 'bfloat16', 'output'))
SHAPE = {'tokens': M, 'blocks': K, 'channels': H, 'eps': EPS, 'layout': 'new residual, then mix'}
TOLERANCE = ('new residual bit-identical to bf16(fp32(PREFIX + DELTA)); mix: half the bfloat16 spacing + 2^-19 x a forward '
             'error bound of the scores, softmax, mix and norm + 2^-126; inputs bit-identical')
CHUNK = 32


def reference(inputs):
    """{'prefix': [M, H]; 'mix': [M, H] rounded from float64; 'exact' float64 and 'bound' float32 of the mix;
    'scores': float64 [M, K + 1]}."""
    finite(*(inputs[name] for name in ('NORM_W', 'QK_W', 'OUT_W')))
    if not all(np.isfinite(inputs[name]).all() for name in ('PREFIX', 'DELTA', 'BLOCKS')):
        raise ValueError('Non-finite inputs are outside the task contract')
    prefix = (inputs['PREFIX'].astype('float32') + inputs['DELTA'].astype('float32')).astype(BF16)
    weight = inputs['NORM_W'].astype('float64') * inputs['QK_W'].astype('float64')
    out_w = inputs['OUT_W'].astype('float64')
    exact, bound, scores = np.empty((M, H)), np.empty((M, H), dtype='float32'), np.empty((M, K + 1))
    for start in range(0, M, CHUNK):
        rows = slice(start, start + CHUNK)
        c = np.concatenate([inputs['BLOCKS'][rows], prefix[rows, None]], axis=1).astype('float64')
        scale = 1 / np.sqrt((c * c).mean(axis=2) + EPS)
        s = (c @ weight) * scale
        size = abs(c)
        a = (size @ abs(weight)) * scale
        p = np.exp(s - s.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        m = np.einsum('ti,tih->th', p, c)
        dm = np.einsum('ti,tih->th', p * (1 + a + (p * a).sum(axis=1, keepdims=True)), size)
        r = 1 / np.sqrt((m * m).mean(axis=1, keepdims=True) + EPS)
        exact[rows], scores[rows] = m * r * out_w, s
        error = abs(out_w) * r * (dm + abs(m) * r * np.sqrt((dm * dm).mean(axis=1, keepdims=True))) + abs(exact[rows])
        bound[rows] = bf16_ulp(exact[rows]) / 2 + RELATIVE * error + MIN_NORMAL
    return {'prefix': prefix, 'mix': bf16_rne(exact), 'exact': exact, 'bound': bound, 'scores': scores}


def initial_outputs(inputs, expected):
    return {'OUT': bf16_nan((2, M, H))}


KINDS = ('plain', 'small_rows', 'large_scores', 'negative_scores', 'rounded_prefix', 'wide_range')


def _case(rng, kinds):
    """A case whose token t is of the kind kinds[t % len(kinds)]:

    plain            every candidate normal, with a scale of its own from 1/4 to 4
    small_rows       mean squares around EPS, and one block of zeros
    large_scores     two candidates with scores around 100, where exp overflows FP32
    negative_scores  every score around -110, where exp is zero in FP32
    rounded_prefix   the prefix has the largest score, and DELTA is a fraction of its bfloat16 spacing
    wide_range       candidates with scales from 2^-20 to 2^20"""
    normal = lambda *shape: rng.standard_normal(size=shape, dtype='float32')
    norm_w, qk_w, out_w = (to_bf16(x) for x in (1 + normal(H) / 20, normal(H) / 50, 1 + normal(H) / 20))
    sign = np.sign(norm_w.astype('float32') * qk_w.astype('float32'))  # the direction of the largest score
    c, delta = normal(M, K + 1, H), rng.uniform(-1 / 64, 1 / 64, size=(M, H)).astype('float32')
    kind = np.arange(M) % len(kinds)
    for i, name in enumerate(kinds):
        t = np.flatnonzero(kind == i)
        if name == 'plain':
            c[t] *= np.exp2(rng.uniform(-2, 2, size=(len(t), K + 1, 1))).astype('float32')
        elif name == 'small_rows':
            c[t] *= np.exp2(rng.uniform(-10, -7, size=(len(t), K + 1, 1))).astype('float32')
            c[t, rng.integers(0, K, size=len(t))] = 0
            delta[t] /= 256
        elif name == 'large_scores':
            for shift in (0, 1 + rng.integers(0, K, size=len(t))):
                j = (t + shift) % (K + 1)
                c[t, j] = sign * (1 + c[t, j] / 8)
        elif name == 'negative_scores':
            c[t] = -sign * (1 + c[t] / 8)
        elif name == 'rounded_prefix':
            c[t, K] += sign / 8
            delta[t] = c[t, K] * rng.uniform(-(2.0**-8), 2.0**-8, size=(len(t), H)).astype('float32')
        elif name == 'wide_range':
            c[t] *= np.exp2(rng.integers(-20, 21, size=(len(t), K + 1, 1))).astype('float32')
    return {'PREFIX': c[:, K].astype(BF16), 'DELTA': delta.astype(BF16), 'BLOCKS': c[:, :K].astype(BF16),
            'NORM_W': norm_w, 'QK_W': qk_w, 'OUT_W': out_w}


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    for name in KINDS[1:]:
        yield name, _case(rng, (name,))
    # The workers time the candidate on the last case.
    yield 'random', _case(rng, ('plain',))


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). The tokens take turns in the kinds of cases()."""
    return 'mixed', _case(np.random.default_rng(0), KINDS)


def assess(before, after, expected):
    """The new residual bit for bit; the mix within its bound."""
    prefix, mix = after['OUT'][0], after['OUT'][1]
    prefix_ok = prefix.view('uint16') == expected['prefix'].view('uint16')
    with np.errstate(invalid='ignore'):
        error = np.abs(mix.astype('float64') - expected['exact']) / expected['bound']
    mix_ok = error <= 1
    unchanged = all(same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input')
    failed_prefix, failed_mix = int((~prefix_ok).sum()), int((~mix_ok).sum())
    return {'ok': bool(failed_prefix == 0 and failed_mix == 0 and unchanged),
            'failed_elements': failed_prefix + failed_mix, 'failed_residual_elements': failed_prefix,
            'failed_mix_elements': failed_mix, 'inputs_unchanged': unchanged,
            'finite_complete': bool(np.isfinite(mix).all() and np.isfinite(prefix).all()),
            'max_error_to_bound': float(error.max()) if np.isfinite(error).all() else None}


def _mixed(prefix, BLOCKS, NORM_W, QK_W, OUT_W):
    """The new residual, rounded, and the mix, as FlashInfer's reference_kimi_k3_attn_res computes it."""
    import torch
    c = torch.cat([BLOCKS.float(), prefix[:, None].float()], dim=1)
    scale = torch.rsqrt(c.square().mean(dim=-1) + EPS)
    scores = (c * scale[..., None] * (NORM_W.float() * QK_W.float())).sum(dim=-1)
    mix = (torch.softmax(scores, dim=1)[..., None] * c).sum(dim=1)
    mix = mix * torch.rsqrt(mix.square().mean(dim=-1, keepdim=True) + EPS) * OUT_W.float()
    return torch.stack([prefix, mix.to(torch.bfloat16)])


_calls = []


def torch_reference(PREFIX, DELTA, BLOCKS, NORM_W, QK_W, OUT_W, OUT):
    """Torch FP32: the timing baseline and a cross-check. On a GPU the calls after the first are compiled: the timer makes
    untimed ones, and a cross-check of a wrong kernel, one call, does not load the compiler. PREFIX + DELTA stays outside:
    compiled with the rest, it is not rounded before the mix uses it."""
    import torch
    if PREFIX.is_cuda and len(_calls) < 2:
        if _calls:
            os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', '/tmp/torchinductor')
        _calls.append(torch.compile(_mixed) if _calls else _mixed)
    mixed = _calls[-1] if PREFIX.is_cuda else _mixed
    return {'OUT': mixed(PREFIX + DELTA, BLOCKS, NORM_W, QK_W, OUT_W)}
