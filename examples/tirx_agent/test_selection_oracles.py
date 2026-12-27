"""CPU oracles of the tasks that choose or place by their inputs: routing and sampling (exact ids, ties, near ties)
and the KV cache append (positions).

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

    def assert_rejected(self, run, cases=None, seed=0, numsim=True):
        """OracleContract's, on seed 0's cases and references, made once."""
        if numsim:
            self.assertFalse(self.numsim_check(run)['ok'], 'the NumSim case passes a kernel that grading rejects')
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
    ACTIVE = True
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
        'second_best_from_zero': ({'second': 'from_zero'}, ['negative_scores']),
        'second_best_differs': ({'second': 'differs'}, ['ties']),
        'weight_sum_plus_1e-6': ({'sum_eps': 1e-6}, ['small_probabilities']),
        'ties_to_the_higher_expert': ({'expert_ties': 'higher'}, ['ties', 'all_equal']),
        'ties_to_the_higher_group': ({'group_ties': 'higher'}, ['ties', 'all_equal']),
        'ordered_by_id': ({'order': 'id'}, ['random', 'ties']),
        'last_expert_ignored': ({'experts': 255}, ['first_and_last_of_each_group'])}

    def kernel(self, *, groups='contiguous', top=2, group_bias=True, kept=None, bias=1, weights='normalized',
               factor=None, probability='sigmoid', dropped=-np.inf, expert_ties='lower', group_ties='lower',
               order='score', experts=None, second='any', sum_eps=0.0):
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
                if second == 'from_zero':
                    score[:, :, 1] = np.maximum(score[:, :, 1], 0)
                elif second == 'differs':  # from the best one
                    score[:, :, 1] = np.where(by_group < score[:, :, :1], by_group, -np.inf).max(axis=2)
                score = score.sum(axis=2, dtype=F32)
                keep = np.zeros((o.T, o.G), dtype=bool)
                np.put_along_axis(keep, first(score, group_ties)[:, :kept], True, axis=1)
                s = np.where(keep[:, member], s, F32(dropped))
            ids = first(s, expert_ties)[:, :o.K]
            if order == 'id':
                ids = np.sort(ids, axis=1)
            w = np.take_along_axis(p + b if weights == 'biased' else p, ids, axis=1)
            w = w * factor if weights == 'raw' else w / (w.sum(axis=1, keepdims=True) + F32(sum_eps)) * factor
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

    def test_every_seed_draws_a_bias_that_separates_the_groups(self):
        o, redrawn = self.oracle, 0
        logits = np.random.default_rng(0).uniform(-28, -14, size=(4, o.E)).astype('float32')
        for seed in range(1000):
            bias = o._separating_bias(np.random.default_rng(seed))
            self.assertTrue(o._choose(logits, bias)[2].all(), seed)
            first = np.random.default_rng(seed).permutation(o.E) / 256
            if o._choose(logits, first)[2].all():
                np.testing.assert_array_equal(bias, first)  # the seeds that never needed it keep their cases
            else:
                redrawn += 1
        self.assertGreater(redrawn, 0)

    def test_scores_that_rounding_could_reorder_are_outside_the_contract(self):
        o = self.oracle
        good, _ = self.prepared['random']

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
    ACTIVE = True
    REJECTED = {
        'top_k_ignored': ({'top_k': False}, ['random', 'top_p_of_the_rest', 'last_bit_differences']),
        'top_p_ignored': ({'top_p': False}, ['random', 'top_p_of_the_rest', 'one_token']),
        # Top-p of the whole row's mass, not of the tokens that top-k left.
        'top_p_of_the_row': ({'mass': 'row'}, ['top_p_of_the_rest']),
        'top_p_below_the_bound': ({'reach': False}, ['random', 'top_p_of_the_rest']),
        # Exactly k tokens, or no more tokens than the mass needs, whatever is tied.
        'ties_cut': ({'ties': False}, ['ties']),
        'zeros_dropped': ({'zeros': False}, ['no_filter', 'k_above_the_support']),
        'top_p_of_one_applied': ({'unfiltered': False}, ['no_filter', 'k_above_the_support']),
        'zeros_kept_by_top_p': ({'zeros': True}, ['k_above_the_support']),
        'bf16_ranking': ({'rounding': 'bfloat16'}, ['last_bit_differences']),
        'fp16_ranking': ({'rounding': 'float16'}, ['last_bit_differences']),
        'last_bit_ignored': ({'rounding': lambda p: (p.view('int32') & ~1).view(F32)}, ['last_bit_differences']),
        'low_4_bits_ignored': ({'rounding': lambda p: (p.view('int32') & ~15).view(F32)}, ['last_bit_differences']),
        'draw_not_renormalized': ({'draw': 'row'}, ['random', 'top_p_of_the_rest']),
        'draw_in_ranked_order': ({'draw': 'ranked'}, ['random', 'ends_of_the_vocabulary']),
        'draw_at_least_u': ({'draw': 'at_least'}, ['top_p_of_the_rest']),
        'next_token_drawn': ({'offset': 1}, ['random', 'ends_of_the_vocabulary']),
        'last_token_ignored': ({'tokens': -1}, ['ends_of_the_vocabulary']),
        # Only 16384 candidates fit a kernel's buffer.
        'candidates_cut': ({'most': 16384}, ['no_filter', 'k_above_the_support', 'random'])}

    def kernel(self, *, top_k=True, top_p=True, mass='rest', reach=True, ties=True, zeros=None, rounding=None,
               draw='kept', offset=0, tokens=None, most=None, unfiltered=True):
        o = self.oracle

        def sample(p, k, q, u):
            if tokens is not None:
                p = np.append(p[:tokens], F32(0))
            rank = p if rounding is None else rounding(p) if callable(rounding) else p.astype(BF16 if rounding == 'bfloat16' else rounding).astype(F32)
            order = np.argsort(-rank, kind='stable')
            ranked, size = rank[order], k if top_k else len(p)
            if ties:
                size = int((rank >= ranked[size - 1]).sum())
            if (q < 1 or not unfiltered) and top_p:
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

    def test_the_visible_case_rejects_searches_that_stop_early(self):
        """Kernels that find each bound by halving the range [0, 2^30) of the bits of a probability. Five of a run
        (5498018.2247) took too few steps and passed the visible case of that time."""
        def kernel(top_k_steps=30, top_p_steps=30):
            def search(holds, low, steps):
                high = 1 << 30
                for _ in range(steps):
                    middle = (low + high) // 2
                    low, high = (middle, high) if holds(middle) else (low, middle)
                return low

            def sample(p, k, q, u):
                bits, p = p.view('int32'), p.astype('float64')
                ranked = np.sort(bits)
                mass = np.append(np.cumsum(np.sort(p)[::-1])[::-1], 0)
                at = lambda value: np.searchsorted(ranked, value)
                bound = search(lambda value: len(p) - at(value) >= k, 0, top_k_steps)
                if q < 1:
                    needed = float(q) * mass[at(bound)]
                    bound = search(lambda value: mass[at(value)] >= needed, bound, top_p_steps)
                running = np.cumsum(np.where(bits >= bound, p, 0))
                return np.searchsorted(running, float(u) * running[-1], side='right'), (bits >= bound).sum()

            def run(state):
                rows = zip(state['PROBS'], state['TOP_K'], state['TOP_P'], state['U'])
                return {**state, 'OUT': np.array([sample(*row) for row in rows], dtype='int32')}
            return run
        self.assertTrue(self.numsim_check(kernel())['ok'])
        for steps in (29, 28, 26, 24, 19):
            for options in ({'top_k_steps': steps}, {'top_p_steps': steps}):
                with self.subTest(**options):
                    self.assertFalse(self.numsim_check(kernel(**options))['ok'])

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
        good, _ = self.prepared['random']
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


class TopKVarlenTests(SelectionContract, unittest.TestCase):
    TASK = 'top_k_varlen'
    ACTIVE = True
    REJECTED = {
        'length_ignored': ({'length': lambda n: np.full_like(n, 65536)}, ['random_lengths', 'boundary_lengths', 'timed_lengths']),
        'one_score_past_the_length': ({'length': lambda n: np.minimum(n + 1, 65536)}, ['random_lengths', 'boundary_lengths']),
        'last_score_ignored': ({'length': lambda n: np.maximum(n - 1, 0)}, ['last_positions', 'boundary_lengths']),
        'last_64_dropped_unless_full': ({'length': lambda n: n // 64 * 64}, ['last_positions', 'boundary_lengths']),
        'length_of_the_next_row': ({'length': lambda n: np.roll(n, -1)}, ['random_lengths', 'timed_lengths']),
        'ordered_by_score': ({'order': 'score'}, ['random_lengths', 'last_positions', 'timed_lengths']),
        # The chosen positions of one of 16 chunks after those of another.
        'ordered_inside_chunks': ({'order': 'chunks'}, ['random_lengths', 'timed_lengths']),
        'ties_to_the_higher_position': ({'ties': 'higher'}, ['ties_at_the_cut', 'all_equal', 'first_positions']),
        'ties_inside_chunks': ({'ties': 'chunks'}, ['ties_at_the_cut', 'all_equal']),
        'ties_all_kept': ({'ties': 'all'}, ['ties_at_the_cut']),
        'ties_dropped': ({'ties': 'none'}, ['ties_at_the_cut', 'all_equal']),
        # The equal scores in the incomplete group of 4 at the end of a row are not counted against the cut, so all of
        # them are chosen (a kernel of a rollout, 5543506.484): the positions too many go into the next row's entries.
        'ties_of_the_last_group_not_counted': ({'ties': 'last_group'}, ['ties_at_the_row_end']),
        'bf16_ranking': ({'rank': lambda x: x.astype(BF16)}, ['last_bit_differences', 'random_lengths']),
        'fp16_ranking': ({'rank': lambda x: x.astype('float16')}, ['last_bit_differences', 'random_lengths']),
        'low_10_bits_ignored': ({'rank': lambda x: (x.view('int32') & ~1023).view(F32)}, ['last_bit_differences']),
        'last_bit_ignored': ({'rank': lambda x: (x.view('int32') & ~1).view(F32)}, ['last_bit_differences']),
        'magnitudes_ranked': ({'rank': np.abs}, ['random_lengths', 'all_negative', 'wide_magnitudes']),
        # The bits compared as signed integers: negative scores in the reverse order.
        'bits_ranked': ({'rank': lambda x: x.view('int32')}, ['all_negative', 'first_positions']),
        'negative_scores_never_chosen': ({'rank': lambda x: np.maximum(x, 0)}, ['all_negative']),
        'one_less_chosen': ({'k': 2047}, ['random_lengths', 'timed_lengths']),
        'short_rows_filled_with_0': ({'fill': 0}, ['random_lengths', 'boundary_lengths']),
        'short_rows_filled_with_the_length': ({'fill': 65536}, ['random_lengths', 'boundary_lengths']),
        'short_rows_not_filled': ({'fill': None}, ['random_lengths', 'boundary_lengths']),
        'row_of_2048_as_empty': ({'length': lambda n: np.where(n == 2048, 0, n)}, ['boundary_lengths'])}

    def kernel(self, *, length=None, rank=None, order='position', ties='lower', k=None, fill=-1):
        o = self.oracle
        chunk = o.S // 16

        def choose(x):
            place = np.arange(len(x))
            most = min(k or o.K, len(x))
            first = {'lower': place, 'higher': -place, 'chunks': place % chunk}.get(ties, place)
            ranked = np.lexsort((place, first, -x.astype('float64')))
            chosen = ranked[:most]
            if ties in ('all', 'none') and most < len(x):
                tied = x[ranked] == x[ranked[most]]
                chosen = ranked[(np.arange(len(x)) < most) & ~tied] if ties == 'none' else \
                    ranked[(np.arange(len(x)) < most) | tied]
            elif ties == 'last_group' and most < len(x):
                last = ranked[most - 1]
                if last >= len(x) // 4 * 4:
                    return np.sort(np.append(chosen, last + 1 + np.flatnonzero(x[last + 1:] == x[last])))
            if order == 'position':
                chosen = np.sort(chosen)
            elif order == 'chunks':
                chosen = chosen[np.lexsort((chosen, -(chosen // chunk)))]
            return chosen[:o.K]

        def run(state):
            lengths = state['SEQ_LEN'] if length is None else length(state['SEQ_LEN'])
            out, spilled = state['OUT'].copy(), []
            for b, n in enumerate(lengths):
                x = state['SCORES'][b, :n]
                chosen, more = np.split(choose(x if rank is None else rank(x)), [o.K])
                spilled.append(more)
                out[b, :len(chosen)] = chosen
                if fill is not None:
                    out[b, len(chosen):] = fill
            for b, more in enumerate(spilled[:-1], 1):
                out[b, :len(more)] = more
            return {**state, 'OUT': out}
        return run

    def test_reference_matches_sorted_pairs(self):
        """The rule written out: (score, position) pairs sorted by falling score, then rising position."""
        for name, (state, expected) in self.prepared.items():
            for b in (0, 1, 2, 3, 17):
                n = int(state['SEQ_LEN'][b])
                pairs = sorted((-float(x), i) for i, x in enumerate(state['SCORES'][b, :n]))[:2048]
                want = sorted(i for _, i in pairs)
                with self.subTest(case=name, row=b):
                    self.assertEqual(expected['OUT'][b].tolist(), want + [-1] * (2048 - len(want)))

    def test_cases_hold_what_they_are_made_for(self):
        o, state = self.oracle, {name: state for name, (state, _) in self.prepared.items()}
        out = {name: expected['OUT'] for name, (_, expected) in self.prepared.items()}
        for name, inputs in [*state.items(), o.numsim_case()]:
            for x, n in zip(inputs['SCORES'], inputs['SEQ_LEN']):  # what follows a row is larger than its scores
                if name != 'wide_magnitudes' and name != 'mixed' and n < o.S:
                    self.assertGreater(x[n], x[:n].max(initial=-np.inf))
        lengths = state['random_lengths']['SEQ_LEN']
        self.assertGreaterEqual((lengths > o.K).sum(), 48)
        self.assertGreaterEqual((lengths <= o.K).sum(), 16)
        self.assertEqual(set(state['boundary_lengths']['SEQ_LEN'].tolist()), set(o.EDGES))
        self.assertEqual(set(state['timed_lengths']['SEQ_LEN'].tolist()), set(o.TIMED_LENGTHS))
        self.assertEqual((min(o.TIMED_LENGTHS), max(o.TIMED_LENGTHS)), (2048, 65536))
        for b, n in enumerate(state['ties_at_the_cut']['SEQ_LEN']):
            if n > 4096:  # the last chosen score has equal ones that are not chosen
                x = state['ties_at_the_cut']['SCORES'][b, :n]
                self.assertGreater((x >= x[out['ties_at_the_cut'][b]].min()).sum(), o.K)
        for b, n in enumerate(state['last_positions']['SEQ_LEN']):
            self.assertEqual(out['last_positions'][b].max(), n - 1)
        rows = zip(state['ties_at_the_row_end']['SCORES'], state['ties_at_the_row_end']['SEQ_LEN'], out['ties_at_the_row_end'])
        chosen_ties = set()
        for x, n, chosen in rows:
            if n > o.K:  # equal scores up to the row's end, some of them chosen and some not
                ties = np.flatnonzero(x[:n] == x[n - 1])
                self.assertEqual(ties.tolist(), list(range(n - len(ties), n)))
                chosen_ties.add((len(ties), int(np.isin(ties, chosen).sum())))
        self.assertTrue(all(2 <= ties <= 5 and 1 <= chosen < ties for ties, chosen in chosen_ties), chosen_ties)
        self.assertGreaterEqual(len(chosen_ties), 6)
        lengths = state['ties_at_the_row_end']['SEQ_LEN']
        self.assertEqual(np.unique(lengths[(lengths > o.K) & (lengths <= o.K + 8)]).tolist(), list(range(o.K + 1, o.K + 9)))
        x, n = state['last_bit_differences']['SCORES'][0], state['last_bit_differences']['SEQ_LEN'][0]
        self.assertEqual(len(np.unique(x[:n])), n)

    def test_scores_and_lengths_outside_the_contract_are_refused(self):
        good, _ = self.prepared['random_lengths']
        for name, (buffer, at, value) in {'negative_zero': ('SCORES', (0, 0), -0.0), 'subnormal': ('SCORES', (3, 5), 1e-40),
                                          'subnormal_past_the_length': ('SCORES', (3, 65535), 1e-40),
                                          'negative_length': ('SEQ_LEN', 7, -1), 'long_row': ('SEQ_LEN', 7, 65537)}.items():
            inputs = {k: v.copy() for k, v in good.items()}
            inputs[buffer][at] = value
            with self.subTest(contract=name), self.assertRaises(ValueError):
                self.oracle.reference(inputs)


class RopeKvAppendTests(SelectionContract, unittest.TestCase):
    TASK = 'rope_kv_append'
    ACTIVE = True
    LENGTHS = ['random', 'random_lengths', 'empty_sequences']
    REJECTED = {
        'cached_length_ignored_by_the_rotation': ({'angle_from': 'token'}, ['random', 'decode_step']),
        'rotation_one_position_late': ({'angle_shift': 1}, ['random', 'decode_step', 'page_edges']),
        'neighbours_paired': ({'pairs': 'interleaved'}, ['random', 'magnitudes']),
        'rotated_backwards': ({'sine': -1}, ['random']),
        'keys_not_rotated': ({'sine': 0, 'cosine': 1}, ['random']),
        'values_rotated': ({'values': 'rotated'}, ['random']),
        'keys_and_values_swapped': ({'halves': (1, 0)}, ['random']),
        'rope_in_bf16': ({'rope': BF16}, ['random', 'magnitudes']),
        'products_in_bf16': ({'products': BF16}, ['random', 'magnitudes']),
        'keys_truncated_to_bf16': ({'rounding': 'down'}, ['random']),
        'page_table_ignored': ({'pages': 'in_order'}, LENGTHS),
        'append_at_the_next_page': ({'place': 'next_page'}, ['random', 'page_edges']),
        'append_at_row_zero': ({'place': 'row_zero'}, ['random', 'page_edges']),
        # The first page of a sequence is looked up once, for all of its tokens.
        'one_page_per_sequence': ({'place': 'first_page'}, ['page_edges', 'random', 'full_sequences']),
        'padding_appended': ({'padding': True}, ['decode_step', 'empty_sequences']),
        'token_given_to_an_empty_sequence': ({'side': 'left'}, ['empty_sequences', 'random']),
        'last_token_dropped': ({'dropped': 1}, ['random', 'decode_step']),
        'rest_of_the_page_cleared': ({'cleared': True}, ['random', 'page_edges', 'decode_step'])}

    def kernel(self, *, angle_from='position', angle_shift=0, pairs='halves', sine=1, cosine=None, values='copied',
               halves=(0, 1), rope=F32, products=F32, rounding='nearest', pages='table', place='position',
               padding=False, side='right', dropped=0, cleared=False):
        o = self.oracle

        def run(state):
            offsets, cache = state['OFFSETS'], state['KV_CACHE'].copy()
            token = np.arange(o.T if padding else max(offsets[-1] - dropped, 0))
            starts = offsets[:-1]
            sequence = np.searchsorted(starts, token, side=side) - (side == 'right')
            sequence = np.clip(sequence, 0, o.B - 1)
            index = token - starts[sequence]
            position = np.clip(state['POS'][sequence] + index, 0, o.MAXL - 1)
            angle = np.minimum((position if angle_from == 'position' else index) + angle_shift, o.MAXL - 1)
            cos, sin = (state['ROPE'][angle, None, :, i].astype(rope).astype(F32) for i in (0, 1))
            cos, sin = cos if cosine is None else np.full_like(cos, cosine), sin * F32(sine)

            def rotate(x):
                x = x[token].astype(F32)
                low, high = (x[..., :o.HALF], x[..., o.HALF:]) if pairs == 'halves' else (x[..., ::2], x[..., 1::2])
                product = lambda a, b: (a * b).astype(products).astype(F32)
                parts = product(low, cos) - product(high, sin), product(high, cos) + product(low, sin)
                y = np.concatenate(parts, axis=-1) if pairs == 'halves' else np.stack(parts, axis=-1).reshape(x.shape)
                return (y.view('uint32') >> 16).astype('uint16').view(BF16) if rounding == 'down' else y.astype(BF16)
            keys = rotate(state['K_NEW'])
            new = rotate(state['V_NEW']) if values == 'rotated' else state['V_NEW'][token]
            slot, row = position // o.PAGE, position % o.PAGE
            if place == 'next_page':
                first = -(-state['POS'][sequence] // o.PAGE) * o.PAGE + index
                slot, row = np.minimum(first // o.PAGE, o.MAXP - 1), first % o.PAGE
            elif place == 'row_zero':
                slot, row = index // o.PAGE, index % o.PAGE
            elif place == 'first_page':
                slot = state['POS'][sequence] // o.PAGE
            page = state['PAGE_TABLE'][sequence, slot] if pages == 'table' else (sequence * 16 + slot) % o.P
            if cleared:
                for b in range(o.B):
                    end = int(state['POS'][b] + offsets[b + 1] - offsets[b])
                    if end % o.PAGE:
                        cache[:, state['PAGE_TABLE'][b, end // o.PAGE], end % o.PAGE:] = 0
            cache[halves[0], page, row], cache[halves[1], page, row] = keys, new
            return {**state, 'KV_CACHE': cache}
        return run

    def test_a_read_past_the_last_row_of_the_page_table_leaves_the_buffer(self):
        o = self.oracle
        for name, inputs in (o.numsim_case(), *((n, i) for n, i in o.cases(0) if n == 'full_sequences')):
            with self.subTest(case=name):
                new = np.diff(inputs['OFFSETS'])
                self.assertGreater(new[-1], 0)
                self.assertGreaterEqual(inputs['PAGE_TABLE'][-1, -1], 0)  # its whole row is in use
                self.assertIn(o.MAXL, (inputs['POS'] + new)[new > 0])  # the last position is written
                self.assertIn(0, new)

    def test_the_visible_case_rejects_wrong_ends_of_a_sequence(self):
        """Kernels that work sequence by sequence and write only positions below MAXL."""
        o = self.oracle

        def kernel(end=None, sequences=o.B, limit=o.MAXL, most=o.T):
            def run(state):
                offsets, cache = state['OFFSETS'].astype('int64').copy(), state['KV_CACHE'].copy()
                offsets[-1] = end or offsets[-1]
                token = np.arange(offsets[sequences])
                b = np.repeat(np.arange(sequences), np.diff(offsets[:sequences + 1]))
                position = state['POS'][b] + token - offsets[b]
                kept = (position < limit) & (token - offsets[b] < most)
                b, token, position = (x[kept] for x in (b, token, position))
                page, row = state['PAGE_TABLE'][b, position // o.PAGE], position % o.PAGE
                k = state['K_NEW'][token].astype(F32)
                cos, sin = (state['ROPE'][position, None, :, i] for i in (0, 1))
                low, high = k[..., :o.HALF], k[..., o.HALF:]
                cache[0, page, row] = np.concatenate([low * cos - high * sin, high * cos + low * sin], axis=-1).astype(BF16)
                cache[1, page, row] = state['V_NEW'][token]
                return {**state, 'KV_CACHE': cache}
            return run
        self.assertTrue(self.numsim_check(kernel())['ok'])
        for name, wrong in (('padding appended to the last sequence', {'end': o.T}),
                            ('last sequence skipped', {'sequences': o.B - 1}),
                            ('last position dropped', {'limit': o.MAXL - 1}),
                            ('at most 2048 new tokens per sequence', {'most': 2048})):
            with self.subTest(kernel=name):
                self.assertFalse(self.numsim_check(kernel(**wrong))['ok'])

    def test_reference_matches_a_plain_loop(self):
        """The rule written out token by token, in every case, for some of the tokens."""
        o = self.oracle
        for name, (inputs, expected) in self.prepared.items():
            offsets, seen = inputs['OFFSETS'].tolist(), 0
            for b in range(o.B):
                for t in range(offsets[b], offsets[b + 1]):
                    p = int(inputs['POS'][b]) + t - offsets[b]
                    page = int(inputs['PAGE_TABLE'][b, p // o.PAGE])
                    self.assertEqual((page, p % o.PAGE), (expected['page'][t], expected['row'][t]))
                    seen += 1
                    if t % 97:
                        continue
                    k, (g, i) = inputs['K_NEW'][t].astype('float64'), (t % o.HKV, t % o.HALF)
                    cos, sin = (float(x) for x in inputs['ROPE'][p, i])
                    exact = k[g, i] * cos - k[g, i + 64] * sin, k[g, i + 64] * cos + k[g, i] * sin
                    self.assertEqual(expected['keys'][t, g, [i, i + 64]].tolist(), list(exact))
            with self.subTest(case=name):
                self.assertEqual(seen, len(expected['page']))
                changed = (expected['KV_CACHE'].view('uint16') != inputs['KV_CACHE'].view('uint16')).any(axis=(0, 3, 4))
                self.assertEqual(int(changed.sum()), seen)

    def test_one_changed_element_of_the_old_cache_is_found(self):
        inputs, expected = self.prepared['random']
        free = np.ones(inputs['KV_CACHE'].shape[1:3], dtype=bool)
        free[expected['page'], expected['row']] = False
        page, row = np.argwhere(free)[-1]
        after = {**inputs, 'KV_CACHE': expected['KV_CACHE'].copy()}
        self.assertTrue(self.oracle.assess(inputs, after, expected)['ok'])
        after['KV_CACHE'].view('uint16')[1, page, row, 7, 127] ^= 1
        check = self.oracle.assess(inputs, after, expected)
        self.assertEqual((check['ok'], check['failed_other_elements'], check['failed_elements']), (False, 1, 1))

    def test_timed_case_has_the_same_lengths_for_every_seed(self):
        timed = [list(self.oracle.cases(seed))[-1] for seed in (0, 1)]
        self.assertEqual([name for name, _ in timed], ['random', 'random'])
        (_, a), (_, b) = timed
        for name in ('OFFSETS', 'POS'):
            np.testing.assert_array_equal(a[name], b[name])
        self.assertEqual(int(a['OFFSETS'][-1]), self.oracle.T)
        self.assertFalse(np.array_equal(a['PAGE_TABLE'], b['PAGE_TABLE']))

    def test_broken_integers_are_outside_the_contract(self):
        o = self.oracle
        good, _ = self.prepared['random']

        def decreasing(x):
            x['OFFSETS'][5] = x['OFFSETS'][6] + 1

        def too_long(x):
            x['POS'][0] = o.MAXL

        def shared_page(x):
            x['PAGE_TABLE'][2, 0] = x['PAGE_TABLE'][1, 0]

        def missing_page(x):
            x['PAGE_TABLE'][0, 0] = -1
        for change in (decreasing, too_long, shared_page, missing_page):
            inputs = {k: v.copy() for k, v in good.items()}
            change(inputs)
            with self.subTest(contract=change.__name__), self.assertRaises(ValueError):
                o.reference(inputs)


if __name__ == '__main__':
    unittest.main()
