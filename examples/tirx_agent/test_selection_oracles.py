"""CPU oracles of the tasks whose output is a choice made by float32 inputs: exact ids, ties and near ties.

As in test_task_oracles, each "kernel" is a NumPy stand-in run through task_worker.check_cases."""
import unittest

import numpy as np

from .test_task_oracles import BF16, OracleContract, mutate, worker

F32 = np.float32


class SelectionContract(OracleContract):
    """OracleContract for a task without a BF16 input. REJECTED: {name: (kernel options, the cases that must fail)}."""
    REJECTED = {}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.prepared = {}
        for name, inputs in cls.oracle.cases(0):
            expected = cls.oracle.reference(inputs)
            cls.prepared[name] = worker.initial_state(cls.oracle, inputs, expected), expected

    def assert_rejected(self, run, cases=None, seed=0):
        """OracleContract's, on seed 0's cases and references, made once."""
        failed = {}
        for name in cases or self.prepared:
            state, expected = self.prepared[name]
            failed[name] = not self.oracle.assess(state, run({k: v.copy() for k, v in state.items()}), expected)['ok']
            if cases is None and failed[name]:
                return
        self.assertTrue(cases and all(failed.values()), failed)

    def test_non_finite_inputs_are_outside_the_contract(self):
        name, inputs = next(iter(self.oracle.cases(0)))
        for buffer in (n for n, _, dtype, role in self.oracle.BUFFERS if role == 'input' and dtype == 'float32'):
            for bad in (np.nan, np.inf, -np.inf):
                broken = {k: v.copy() for k, v in inputs.items()}
                broken[buffer].reshape(-1)[0] = bad
                with self.subTest(buffer=buffer, value=bad), self.assertRaises(ValueError):
                    self.oracle.reference(broken)

    def test_the_float32_stand_in_passes(self):
        for seed in (0, 1, 2):
            _, failure, _ = self.kernel_result(self.kernel(), seed)
            self.assertIsNone(failure)

    def test_wrong_kernels_are_rejected(self):
        for name, (options, cases) in self.REJECTED.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**options), cases)

    def test_misplaced_writes_are_rejected(self):
        output = self.oracle.BUFFERS[-1][0]

        def last_row_missing(before, after):
            after[output][-1] = before[output][-1]
            return after

        def rows_shifted(before, after):
            return {**after, output: np.roll(after[output], 1, axis=0)}

        def input_clobbered(before, after):
            name = self.oracle.BUFFERS[0][0]
            after[name] = after[name].copy()
            after[name].reshape(-1)[-1] += 1
            return after
        for name, change in (('last_row_missing', last_row_missing), ('rows_shifted', rows_shifted),
                             ('input_clobbered', input_clobbered)):
            with self.subTest(kernel=name):
                self.assert_rejected(mutate(self.oracle, change))


class MoeRoutingTests(SelectionContract, unittest.TestCase):
    TASK = 'moe_routing'
    DROPPED = 'best_experts_in_dropped_groups'
    REJECTED = {
        'groups_ignored': ({'groups': 'ignored'}, [DROPPED, 'random']),
        'group_score_of_one': ({'top': 1}, [DROPPED, 'random']),
        'group_score_of_three': ({'top': 3}, ['random', 'large_bias']),
        'group_score_of_all': ({'top': 32}, ['random', 'large_bias']),
        'group_score_without_bias': ({'group_bias': False}, ['large_bias', 'negative_scores']),
        'groups_interleaved': ({'groups': 'interleaved'}, ['random', 'one_group_holds_all', 'first_and_last_of_each_group']),
        'three_groups_kept': ({'kept': 3}, ['random', DROPPED]),
        'bias_ignored': ({'bias': 0}, ['large_bias', 'random', 'small_probabilities']),
        'bias_in_the_weights': ({'weights': 'biased'}, ['large_bias', 'random', 'small_probabilities']),
        'weights_not_normalized': ({'weights': 'raw'}, ['random']),
        'weights_sum_to_one': ({'factor': 1.0}, ['random', 'all_equal']),
        'softmax': ({'probability': 'softmax'}, ['random']),
        'bf16_probabilities': ({'probability': 'bf16'}, ['random', 'large_bias']),
        'bf16_weights': ({'weights': 'bf16'}, ['random']),
        # 1 - 1 / (1 + e^x) loses every digit of a small probability.
        'complement_probability': ({'probability': 'complement'}, ['small_probabilities']),
        # Dropped experts get the score 0, or a running maximum starts at 0, instead of -inf.
        'dropped_experts_score_zero': ({'dropped': 0.0}, ['negative_scores']),
        'ties_to_the_higher_expert': ({'expert_ties': 'higher'}, ['ties', 'all_equal']),
        'ties_to_the_higher_group': ({'group_ties': 'higher'}, ['ties', 'all_equal']),
        'ordered_by_id': ({'order': 'id'}, ['random', 'ties']),
        'last_expert_ignored': ({'experts': 255}, ['first_and_last_of_each_group'])}

    def kernel(self, *, groups='contiguous', top=2, group_bias=True, kept=None, bias=1, weights='normalized',
               factor=None, probability='sigmoid', dropped=-np.inf, expert_ties='lower', group_ties='lower',
               order='score', experts=None):
        o = self.oracle
        kept, factor = kept or o.KG, F32(factor or o.FACTOR)

        def first(score, ties):
            """Indices by decreasing score, ties to the lower or the higher index."""
            if ties == 'lower':
                return np.argsort(-score, axis=1, kind='stable')
            return score.shape[1] - 1 - np.argsort(-score[:, ::-1], axis=1, kind='stable')

        def run(state):
            x, b = state['LOGITS'], state['BIAS'] * F32(bias)
            p = 1 / (1 + np.exp(-x))
            if probability == 'softmax':
                p = np.exp(x - x.max(axis=1, keepdims=True))
                p = p / p.sum(axis=1, keepdims=True)
            elif probability == 'bf16':
                p = p.astype(BF16).astype(F32)
            elif probability == 'complement':
                p = 1 - 1 / (1 + np.exp(x))
            s = p + b
            if experts is not None:
                s[:, experts:] = -np.inf
            member = np.arange(o.E) % o.G if groups == 'interleaved' else np.arange(o.E) // o.PER_GROUP
            if groups != 'ignored':
                by_group = (s if group_bias else p)[:, np.argsort(member, kind='stable')].reshape(o.T, o.G, o.PER_GROUP)
                score = -np.sort(-by_group, axis=2)[:, :, :top]
                score = score.sum(axis=2, dtype=F32)
                keep = np.zeros((o.T, o.G), dtype=bool)
                np.put_along_axis(keep, first(score, group_ties)[:, :kept], True, axis=1)
                s = np.where(keep[:, member], s, F32(dropped))
            ids = first(s, expert_ties)[:, :o.K]
            if order == 'id':
                ids = np.sort(ids, axis=1)
            w = np.take_along_axis(p + b if weights == 'biased' else p, ids, axis=1)
            w = w * factor if weights == 'raw' else w / w.sum(axis=1, keepdims=True) * factor
            if weights == 'bf16':
                w = w.astype(BF16)
            return {**state, 'OUT': np.stack([ids.astype('int32'), w.astype(F32).view('int32')], axis=1)}
        return run

    def test_reference_matches_a_plain_loop(self):
        """The rule written out for single tokens, with (score, id) sorted as pairs."""
        o = self.oracle
        for name, (inputs, expected) in self.prepared.items():
            bias = [float(v) for v in inputs['BIAS']]
            for t in (0, 1, 4095, 17001, o.T - 1):
                p = [1 / (1 + np.exp(-float(v))) for v in inputs['LOGITS'][t]]
                s = [a + b for a, b in zip(p, bias)]
                score = {g: sum(sorted(s[32 * g:32 * g + 32])[-2:]) for g in range(8)}
                groups = sorted(range(8), key=lambda g: (-score[g], g))[:4]
                ids = sorted((e for g in groups for e in range(32 * g, 32 * g + 32)), key=lambda e: (-s[e], e))[:8]
                total = sum(p[e] for e in ids)
                with self.subTest(case=name, token=t):
                    self.assertEqual(expected['ids'][t].tolist(), ids)
                    np.testing.assert_allclose(expected['weights'][t], [2.5 * p[e] / total for e in ids], rtol=1e-12)

    def test_cases_hold_what_they_are_made_for(self):
        o = self.oracle
        cases = {name: state for name, (state, _) in self.prepared.items()}
        ids = {name: expected['ids'] for name, (_, expected) in self.prepared.items()}
        self.assertTrue((ids['all_equal'] == np.arange(8)).all())
        self.assertGreater((ids['one_group_holds_all'] // 32 == ids['one_group_holds_all'][:, :1] // 32).mean(), 0.9)
        self.assertGreater(np.isin(ids['first_and_last_of_each_group'] % 32, (0, 31)).mean(), 0.9)
        self.assertTrue({0, 255} <= set(ids['first_and_last_of_each_group'].reshape(-1).tolist()))
        # The token's best expert is dropped with its group.
        x = cases[self.DROPPED]['LOGITS']
        self.assertFalse((ids[self.DROPPED] == x.argmax(axis=1)[:, None]).any())
        negative = cases['negative_scores']
        self.assertLess((1 / (1 + np.exp(-negative['LOGITS'])) + negative['BIAS']).max(), 0)
        # Ties: among the experts chosen, and between the 4th and the 5th group.
        x, bias = (cases['ties'][n].astype('float64') for n in ('LOGITS', 'BIAS'))
        s = 1 / (1 + np.exp(-x)) + bias
        group = np.sort(np.sort(s.reshape(-1, 8, 32), axis=2)[:, :, -2:].sum(axis=2), axis=1)
        self.assertGreater((group[:, 3] == group[:, 4]).mean(), 0.1)
        chosen = np.take_along_axis(s, ids['ties'], axis=1)
        self.assertGreater((np.diff(chosen, axis=1) == 0).any(axis=1).mean(), 0.5)

    def test_scores_that_rounding_could_reorder_are_outside_the_contract(self):
        o = self.oracle
        _, good = o.numsim_case()

        def near_tie(x, bias):
            # The two best experts of token 5, one float32 step apart.
            bias[:] = 0
            x[5] = np.linspace(-3, -1, o.E)
            x[5, -2] = np.nextafter(x[5, -1], F32(-9))

        def large_logit(x, bias):
            x[9, 9] = 33

        def large_bias(x, bias):
            bias[3] = -4.5
        for change in (near_tie, large_logit, large_bias):
            inputs = {k: v.copy() for k, v in good.items()}
            change(inputs['LOGITS'], inputs['BIAS'])
            with self.subTest(contract=change.__name__), self.assertRaises(ValueError):
                o.reference(inputs)


class TopKTopPTests(SelectionContract, unittest.TestCase):
    TASK = 'top_k_top_p'
    REJECTED = {
        'top_k_ignored': ({'top_k': False}, ['random', 'top_p_of_the_rest', 'last_bit_differences']),
        'top_p_ignored': ({'top_p': False}, ['random', 'top_p_of_the_rest', 'one_token']),
        # Top-p of the whole row's mass, not of the tokens that top-k left.
        'top_p_of_the_row': ({'mass': 'row'}, ['top_p_of_the_rest']),
        'top_p_below_the_bound': ({'reach': False}, ['random', 'top_p_of_the_rest']),
        # Exactly k tokens, or no more tokens than the mass needs, whatever is tied.
        'ties_cut': ({'ties': False}, ['ties']),
        'zeros_dropped': ({'zeros': False}, ['no_filter', 'k_above_the_support']),
        'zeros_kept_by_top_p': ({'zeros': True}, ['k_above_the_support']),
        'bf16_ranking': ({'rounding': 'bfloat16'}, ['last_bit_differences']),
        'fp16_ranking': ({'rounding': 'float16'}, ['last_bit_differences']),
        'draw_not_renormalized': ({'draw': 'row'}, ['random', 'top_p_of_the_rest']),
        'draw_in_ranked_order': ({'draw': 'ranked'}, ['random', 'ends_of_the_vocabulary']),
        'draw_at_least_u': ({'draw': 'at_least'}, ['top_p_of_the_rest']),
        'next_token_drawn': ({'offset': 1}, ['random', 'ends_of_the_vocabulary']),
        'last_token_ignored': ({'tokens': -1}, ['ends_of_the_vocabulary']),
        # Only 16384 candidates fit a kernel's buffer.
        'candidates_cut': ({'most': 16384}, ['no_filter', 'k_above_the_support', 'random'])}

    def kernel(self, *, top_k=True, top_p=True, mass='rest', reach=True, ties=True, zeros=None, rounding=None,
               draw='kept', offset=0, tokens=None, most=None):
        o = self.oracle

        def sample(p, k, q, u):
            if tokens is not None:
                p = np.append(p[:tokens], F32(0))
            rank = p if rounding is None else p.astype(BF16 if rounding == 'bfloat16' else rounding).astype(F32)
            order = np.argsort(-rank, kind='stable')
            ranked, size = rank[order], k if top_k else len(p)
            if ties:
                size = int((rank >= ranked[size - 1]).sum())
            if q < 1 and top_p:
                running = np.cumsum(p[order[:size]])
                count = int(np.searchsorted(running, q * (running[-1] if mass == 'rest' else F32(1)))) + reach
                count = min(max(count, 1), size)
                size = count if not ties else size if zeros else int((rank >= ranked[count - 1]).sum())
            if most is not None:
                size = min(size, most)
            kept = np.zeros(len(p), dtype=bool)
            kept[order[:size]] = True
            if zeros is False:
                kept &= p > 0
            path = order if draw == 'ranked' else np.arange(len(p))
            running = np.cumsum(np.where(kept, p, F32(0))[path])
            total = F32(1) if draw == 'row' else running[-1]
            at = np.searchsorted(running, u * total, side='left' if draw == 'at_least' else 'right')
            return path[min(at, len(p) - 1)] + offset, kept.sum()

        def run(state):
            rows = zip(state['PROBS'], state['TOP_K'], state['TOP_P'], state['U'])
            return {**state, 'OUT': np.array([sample(*row) for row in rows], dtype='int32')}
        return run

    def test_reference_matches_a_plain_loop(self):
        """The rule written out with exact fractions for a few rows of every case."""
        from fractions import Fraction
        o = self.oracle
        for name, (inputs, expected) in self.prepared.items():
            for b in (0, 1, 2, o.B - 1):
                p = [Fraction(float(x)) for x in inputs['PROBS'][b]]
                ranked = sorted(p, reverse=True)
                bound = ranked[int(inputs['TOP_K'][b]) - 1]
                q, u = (Fraction(float(inputs[n][b])) for n in ('TOP_P', 'U'))
                if q < 1:
                    top = sum(x for x in p if x >= bound)
                    running = Fraction(0)
                    for x in ranked:
                        running += x
                        if running >= q * top:
                            bound = x
                            break
                kept = [x if x >= bound else Fraction(0) for x in p]
                limit, running = u * sum(kept), Fraction(0)
                for token, x in enumerate(kept):
                    running += x
                    if running > limit:
                        break
                with self.subTest(case=name, row=b):
                    self.assertEqual(expected['OUT'][b].tolist(), [token, sum(x >= bound for x in p)])

    def test_cases_hold_what_they_are_made_for(self):
        o = self.oracle
        out = {name: expected['OUT'] for name, (_, expected) in self.prepared.items()}
        self.assertTrue((out['no_filter'][:, 1] == o.V).all())
        self.assertTrue((out['one_token'][:, 1] == 1).all())
        self.assertGreater((out['ties'][:, 1] > self.prepared['ties'][0]['TOP_K']).mean(), 0.2)
        self.assertEqual(set(out['k_above_the_support'][1::2, 1]), {o.V})
        self.assertLess(out['k_above_the_support'][::2, 1].max(), 100)
        drawn = out['ends_of_the_vocabulary'][:, 0].tolist()
        self.assertGreater(min(drawn.count(0), drawn.count(o.V - 1)), o.B // 6)
        rows = self.prepared['top_p_of_the_rest'][0]
        self.assertTrue(((rows['U'] == 0) & (out['top_p_of_the_rest'][:, 0] > 0)).any())

    def test_timed_case_has_the_same_filters_for_every_seed(self):
        """Up to the small moves of TOP_P away from a sum."""
        timed = [list(self.oracle.cases(seed))[-1] for seed in (0, 1)]
        self.assertEqual([name for name, _ in timed], ['random', 'random'])
        (_, a), (_, b) = timed
        np.testing.assert_array_equal(a['TOP_K'], b['TOP_K'])
        self.assertLess(np.abs(a['TOP_P'] - b['TOP_P']).max(), 0.05)
        self.assertFalse(np.array_equal(a['PROBS'], b['PROBS']))

    def test_every_seed_makes_cases_the_reference_accepts(self):
        for seed in range(3, 6):
            for name, inputs in self.oracle.cases(seed):
                with self.subTest(seed=seed, case=name):
                    self.oracle.reference(inputs)

    def test_inputs_that_rounding_could_decide_are_outside_the_contract(self):
        o = self.oracle
        _, good = o.numsim_case()
        token = int(o.reference(good)['OUT'][2, 0])

        def draw_at_a_sum(x):
            kept = np.where(x['PROBS'][2] >= np.sort(x['PROBS'][2])[-20], x['PROBS'][2].astype('float64'), 0)
            x['U'][2] = kept[:token + 1].sum() / kept.sum()

        def k_of_zero(x):
            x['TOP_K'][3] = 0

        def draw_of_one(x):
            x['U'][3] = 1

        def negative(x):
            x['PROBS'][3, 5] = -0.0

        def subnormal(x):
            x['PROBS'][3, 5] = 2.0**-130

        def sum_of_two(x):
            x['PROBS'][3] *= 2
        for change in (draw_at_a_sum, k_of_zero, draw_of_one, negative, subnormal, sum_of_two):
            inputs = {k: v.copy() for k, v in good.items()}
            change(inputs)
            with self.subTest(contract=change.__name__), self.assertRaises(ValueError):
                o.reference(inputs)


if __name__ == '__main__':
    unittest.main()
