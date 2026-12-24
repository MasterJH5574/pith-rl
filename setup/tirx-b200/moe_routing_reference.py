"""Independent CPU oracle and cases for mixture-of-experts routing with grouped expert choice.

T = 32768 tokens, E = 256 experts in G = 8 groups of 32 (group g holds experts 32g .. 32g + 31). For each
token t (DeepSeek-V3's MoE gate; FlashInfer's fused_topk_deepseek):

    p[e] = sigmoid(LOGITS[t, e]),  s[e] = p[e] + BIAS[e]
    group score = the sum of the group's two largest s; the KG = 4 groups with the largest scores stay
    the K = 8 experts with the largest s among the groups that stay, in decreasing order of s
    weight[k] = 2.5 p[e_k] / sum_k p[e_k]          (p without the bias)

Equal group scores and equal s go to the lower group and the lower expert first. LOGITS is FP32 [T, E], BIAS
FP32 [E]. OUT is one int32 buffer [T, 2, K], since a kernel writes only its last parameter: OUT[t, 0] holds the
expert ids, OUT[t, 1] the bits of the FP32 weights.

Ids must be exact. So that rounding never decides a choice, the inputs of every case follow a contract that
reference() enforces: |LOGITS| <= 32, |BIAS| <= 4, and two scores whose comparison decides the result (the 4th
and the 5th group; neighbours among the first nine experts of the groups that stay) come from the same inputs,
an exact tie, or differ by at least MARGIN = 2^-16. An FP32 score is off by less than 2^-20 and a group score
by less than 2^-18, with an approximate exp; one rounded to BF16 is off by up to 2^-9 of its value.
Weights: a relative error of 2^-16. Over |x| <= 32, exp(-x) through x log2(e) and an exp2 of relative error 2^-22
is off by at most 49 x 2^-24, and a weight by twice that plus a few roundings: under 2^-17. BF16 is off by 2^-9.
"""
import numpy as np

from oracle_common import finite, same_bits

T, E, G, KG, K = 32768, 256, 8, 4, 8
PER_GROUP = E // G
FACTOR = 2.5
LOGIT_LIMIT, BIAS_LIMIT = 32.0, 4.0
MARGIN = 2.0**-16
RELATIVE = 2.0**-16
TASK_ID = 'moe_routing_fp32_b200_32768_256_g8_4_k8_v1'
ENTRY = 'moe_routing'
BUFFERS = (('LOGITS', (T, E), 'float32', 'input'), ('BIAS', (E,), 'float32', 'input'),
           ('OUT', (T, 2, K), 'int32', 'output'))
SHAPE = {'tokens': T, 'experts': E, 'groups': G, 'groups_kept': KG, 'experts_kept': K, 'weight_sum': FACTOR,
         'out': 'OUT[t,0] expert ids, OUT[t,1] FP32 weight bits, by decreasing score'}
TOLERANCE = ('expert ids exact (scores that decide a choice are exactly tied or at least 2^-16 apart); '
             'abs(weight - float64 ref) <= 2^-16 ref; inputs bit-identical')


def _choose(logits, bias):
    """(ids [n, K], p [n, K], decided [n]) of rows of logits; decided: every choice follows the contract."""
    rows = np.arange(len(logits))[:, None]
    x = np.asarray(logits, dtype='float64')
    p = 1.0 / (1.0 + np.exp(-x))
    s = p + np.asarray(bias, dtype='float64')

    def decided(values, sources):
        """Neighbours along the last axis: a gap of MARGIN, or all the inputs behind the two values equal."""
        same = np.all([source[:, 1:] == source[:, :-1] for source in sources], axis=0)
        return ((values[:, :-1] - values[:, 1:] >= MARGIN) | same).all(axis=1)

    # A stable sort by decreasing score keeps equal scores in the order of their ids.
    top2 = np.argsort(-s.reshape(-1, G, PER_GROUP), axis=2, kind='stable')[:, :, :2]
    top2 = top2 + np.arange(G)[None, :, None] * PER_GROUP
    pair = s[rows[:, :, None], top2]
    group_score = pair.sum(axis=2)
    groups = np.argsort(-group_score, axis=1, kind='stable')
    edge = groups[:, KG - 1:KG + 1]
    sources = [source[rows, top2[rows, edge, i]] for source in (x, np.broadcast_to(bias, x.shape)) for i in (0, 1)]
    ok = decided(group_score[rows, edge], sources)

    kept = np.zeros((len(x), G), dtype=bool)
    kept[rows, groups[:, :KG]] = True
    masked = np.where(np.repeat(kept, PER_GROUP, axis=1), s, -np.inf)
    order = np.argsort(-masked, axis=1, kind='stable')[:, :K + 1]
    ok &= decided(masked[rows, order], [x[rows, order], np.broadcast_to(bias, x.shape)[rows, order]])
    ids = order[:, :K]
    return ids, p[rows, ids], ok


def reference(inputs):
    """{'ids': int32 [T, K], 'weights': float64 [T, K]}; raise when the inputs break the contract."""
    logits, bias = inputs['LOGITS'], inputs['BIAS']
    finite(logits, bias)
    if np.abs(logits).max() > LOGIT_LIMIT or np.abs(bias).max() > BIAS_LIMIT:
        raise ValueError(f'|LOGITS| must be at most {LOGIT_LIMIT} and |BIAS| at most {BIAS_LIMIT}')
    ids, p, decided = _choose(logits, bias)
    if not decided.all():
        raise ValueError(f'{int((~decided).sum())} tokens have scores that are too close to decide a choice')
    return {'ids': ids.astype('int32'), 'weights': FACTOR * p / p.sum(axis=1, keepdims=True)}


def initial_outputs(inputs, expected):
    """-1 everywhere: no expert's id, and a NaN as a weight."""
    return {'OUT': np.full((T, 2, K), -1, dtype='int32')}


def _case(bias, draw):
    """LOGITS from draw(n) -> [n, E], drawn again for the tokens whose choices would depend on rounding."""
    bias = np.clip(np.asarray(bias, dtype='float32'), -BIAS_LIMIT, BIAS_LIMIT)
    rows = lambda n: np.clip(draw(n), -LOGIT_LIMIT, LOGIT_LIMIT).astype('float32')
    logits = rows(T)
    todo = np.arange(T)
    for _ in range(100):
        todo = todo[~_choose(logits[todo], bias)[2]]
        if not len(todo):
            return {'LOGITS': logits, 'BIAS': bias}
        logits[todo] = rows(len(todo))
    raise RuntimeError('The case keeps drawing scores that are too close')


def _separating_bias(rng):
    """A random order of the biases 0/256 .. 255/256 that alone decides every choice. Group scores are sums of two
    multiples of 1/256: an order whose 4th and 5th groups are equal is drawn again, since no small probabilities
    can separate them."""
    while True:
        bias = (rng.permutation(E) / 256).astype('float32')
        if _choose(np.full((1, E), -LOGIT_LIMIT), bias)[2].all():
            return bias


def _chosen_groups(rng, n):
    """[n, G] booleans, KG of them true in each row."""
    return np.argsort(rng.random((n, G)), axis=1) < KG


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    rng = np.random.default_rng(seed)
    normal = lambda *shape: rng.normal(size=shape)
    # A bias as wide as the probabilities: it changes most choices, and must not enter the weights.
    yield 'large_bias', _case(normal(E), lambda n: normal(n, E) * 2)
    # Every score is negative.
    yield 'negative_scores', _case(rng.uniform(-3.5, -2.0, size=E), lambda n: normal(n, E) * 2)
    # Few distinct logits and biases: exact ties between experts and between groups in most tokens.
    yield 'ties', _case(rng.integers(0, 2, size=E) * 0.375, lambda n: rng.integers(-2, 3, size=(n, E)) * 0.75)
    # One value per token: experts 0 to 7.
    yield 'all_equal', _case(np.full(E, 0.25), lambda n: np.repeat(rng.uniform(-8, 8, size=(n, 1)), E, axis=1))

    def lone_experts(n):
        # Four groups have the token's best expert each and nothing else; the other four have two good ones.
        single = _chosen_groups(rng, n)
        x = rng.uniform(-9, -5, size=(n, G, PER_GROUP))
        slots = np.argsort(rng.random((n, G, PER_GROUP)), axis=2)[:, :, :2]
        best = np.where(single[:, :, None], np.stack([rng.uniform(3, 6, (n, G)), rng.uniform(-9, -5, (n, G))], axis=2),
                        rng.uniform(0.5, 1.5, size=(n, G, 2)))
        np.put_along_axis(x, slots, best, axis=2)
        return x.reshape(n, E)
    yield 'best_experts_in_dropped_groups', _case(np.zeros(E), lone_experts)

    def one_group(n):
        # All eight experts come from one group.
        x = normal(n, G, PER_GROUP) - 4
        x[np.arange(n), rng.integers(0, G, size=n)] += 6
        return x.reshape(n, E)
    yield 'one_group_holds_all', _case(normal(E) * 0.01, one_group)

    def group_edges(n):
        # The best experts are the first and the last of each group, expert 0 and expert 255 included.
        x = normal(n, G, PER_GROUP) - 5
        x[:, :, [0, -1]] += 6
        return x.reshape(n, E)
    yield 'first_and_last_of_each_group', _case(normal(E) * 0.01, group_edges)
    # Probabilities from 1e-12 to 1e-6: the bias alone orders the experts, the weights span the whole range.
    yield 'small_probabilities', _case(_separating_bias(rng), lambda n: rng.uniform(-28, -14, size=(n, E)))
    # The workers time the candidate on the last case.
    yield 'random', _case(normal(E) * 0.05, lambda n: normal(n, E) * 2)


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected). Tokens with ties between experts and between groups, tokens with
    probabilities around 3e-4, and normal ones; the bias makes every score negative."""
    rng = np.random.default_rng(0)

    def draw(n):
        kind, x = rng.integers(0, 4, size=(n, 1)), rng.normal(size=(n, E))
        return np.where(kind == 0, rng.integers(-2, 3, size=(n, E)) * 0.75, np.where(kind == 1, x - 8, x * 2))
    return 'mixed', _case(rng.integers(0, 2, size=E) / 32 - 2.5, draw)


def assess(before, after, expected):
    ids = np.ascontiguousarray(after['OUT'][:, 0])
    weights = np.ascontiguousarray(after['OUT'][:, 1]).view('float32').astype('float64')
    ids_ok = ids == expected['ids']
    delta = np.abs(weights - expected['weights'])
    weights_ok = np.isfinite(weights) & (delta <= RELATIVE * expected['weights'])
    unchanged = all(same_bits(after[name], before[name]) for name, *_, role in BUFFERS if role == 'input')
    ratio = np.where(np.isfinite(weights), delta / (RELATIVE * expected['weights']), np.inf)
    return {'ok': bool(ids_ok.all() and weights_ok.all() and unchanged),
            'failed_elements': int((~ids_ok).sum() + (~weights_ok).sum()),
            'failed_ids': int((~ids_ok).sum()), 'failed_weights': int((~weights_ok).sum()),
            'tokens_with_other_experts': int((np.sort(ids, axis=1) != np.sort(expected['ids'], axis=1)).any(axis=1).sum()),
            'inputs_unchanged': unchanged, 'finite_complete': bool(np.isfinite(weights).all()),
            'max_error_ratio': float(ratio.max())}


def torch_reference(LOGITS, BIAS, OUT):
    """Torch FP32 routing: the timing baseline and a cross-check. Stable sorts, for the order of ties."""
    import torch
    p = torch.sigmoid(LOGITS)
    s = p + BIAS
    group_score = s.view(T, G, PER_GROUP).topk(2, dim=2).values.sum(dim=2)
    groups = group_score.sort(dim=1, descending=True, stable=True).indices[:, :KG]
    kept = torch.zeros((T, G), dtype=torch.bool, device=s.device).scatter_(1, groups, True)
    masked = s.masked_fill(~kept.repeat_interleave(PER_GROUP, dim=1), -torch.inf)
    ids = masked.sort(dim=1, descending=True, stable=True).indices[:, :K]
    weights = p.gather(1, ids)
    weights = weights * (FACTOR / weights.sum(dim=1, keepdim=True))
    return {'OUT': torch.stack([ids.to(torch.int32), weights.view(torch.int32)], dim=1)}
