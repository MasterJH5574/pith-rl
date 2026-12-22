"""CPU-only checks of credit.py: python3 -m unittest examples.tirx_agent.test_credit -v."""
import math
import unittest

from .credit import DEFAULTS, loss_scales, metrics, optimization_advantages, pieces, plan, resolve

REFERENCE = .04  # ms; speedup = REFERENCE / latency


def candidate(number, latency, context, end, correct=True):
    return {'id': number, 'sha256': f'k{number}', 'response_end': end, 'costs': {'context_segment': context},
            'report': {'correct': correct, 'eligible': True, 'latency_ms': latency}}


def meta(candidates, graded=None, reward=None):
    """An episode whose final grade is candidate `graded` at its evaluate latency (or `reward`)."""
    score = {'task_id': 'smoke', 'reference_ms': REFERENCE, 'reward': -1.}
    if graded is not None:
        best = next(c for c in candidates if c['id'] == graded)
        latency = best['report']['latency_ms']
        score.update(sha256=best['sha256'], median_latency_ms=latency, reward=math.log1p(REFERENCE / latency))
    if reward is not None:
        score['reward'] = reward
    return {'tirx_performance_score': score, 'tirx_candidates': candidates}


def opt_rewards(result):
    return [s['reward'] for s in result['segments'] if s['phase'] == 'optimization']


class TwoPhase(unittest.TestCase):
    mode, options = resolve('two_phase')

    def run_plan(self, episode):
        return plan(episode, self.mode, self.options)

    def test_no_correct_kernel_is_one_acquisition_segment(self):
        result = self.run_plan(meta([candidate(1, .01, 0, 5, correct=False)]))
        self.assertEqual(result['cuts'], [])
        self.assertEqual(result['segments'], [{'phase': 'acquisition', 'reward': None}])
        self.assertFalse(result['summary']['first_correct'])

    def test_cut_at_the_end_of_the_first_correct_turn(self):
        cands = [candidate(1, .02, 0, 5, correct=False), candidate(2, .01, 0, 9), candidate(3, .02, 2, 4)]
        result = self.run_plan(meta(cands, graded=2))
        self.assertEqual(result['cuts'], [(0, 9)])
        self.assertEqual(opt_rewards(result), [0.])  # graded kernel is the first correct one
        self.assertAlmostEqual(result['summary']['first_speedup'], 4.)

    def test_improvement_threshold_and_clip(self):
        for later, expected in ((.005, math.log(2)), (.0096, 0.), (.0094, math.log(.01 / .0094)), (.001, math.log(3))):
            result = self.run_plan(meta([candidate(1, .01, 0, 5), candidate(2, later, 0, 9)], graded=2))
            self.assertAlmostEqual(opt_rewards(result)[0], expected, msg=later)

    def test_incumbent_is_floored_at_the_reference(self):
        # First correct at speedup 0.5 (sandbagged), later 2.0: credited from 1.0, log 2, not log 4.
        result = self.run_plan(meta([candidate(1, .08, 0, 5), candidate(2, .02, 0, 9)], graded=2))
        self.assertAlmostEqual(opt_rewards(result)[0], math.log(2))
        self.assertAlmostEqual(result['summary']['first_speedup'], .5)
        self.assertAlmostEqual(result['summary']['incumbent_speedup'], 1.)

    def test_failed_final_grade_earns_nothing(self):
        result = self.run_plan(meta([candidate(1, .01, 0, 5), candidate(2, .005, 0, 9)], reward=-1.))
        self.assertEqual(result['cuts'], [(0, 5)])
        self.assertEqual(opt_rewards(result), [0.])

    def test_the_final_grades_latency_is_preferred_for_its_kernel(self):
        # The winner measured again after its candidate record (a deferred re-measure): the graded latency.
        metadata = meta([candidate(1, .01, 0, 5), candidate(2, .005, 0, 9)], graded=2)
        metadata['tirx_performance_score']['median_latency_ms'] = .004
        self.assertAlmostEqual(opt_rewards(self.run_plan(metadata))[0], math.log(.01 / .004))


class Stairs(unittest.TestCase):
    def test_cuts_at_each_thresholded_improvement(self):
        mode, options = resolve('stairs', {'gamma': .5})
        cands = [candidate(1, .01, 0, 10), candidate(2, .0099, 0, 11),     # 1% faster: no stair
                 candidate(3, .001, 1, 5, correct=False),                    # incorrect: ignored
                 candidate(4, .008, 2, 7), candidate(5, .0079, 2, 9),        # stair; then 1.3%: no stair
                 candidate(6, .006, 2, 12)]
        result = plan(meta(cands, graded=6), mode, options)
        self.assertEqual(result['cuts'], [(0, 10), (2, 7), (2, 12)])
        d1, d2 = math.log(.01 / .008), math.log(.008 / .006)
        for got, want in zip(opt_rewards(result), [d1 + .5 * d2, d2, 0.], strict=True):
            self.assertAlmostEqual(got, want)
        self.assertEqual(result['summary']['stairs'], 2)
        # The stairs telescope to the two-phase total.
        two = plan(meta(cands, graded=6), *resolve('two_phase'))
        self.assertAlmostEqual(result['summary']['improvement'], opt_rewards(two)[0])

    def test_cumulative_clip(self):
        mode, options = resolve('stairs', {'gamma': 1.})
        cands = [candidate(1, .01, 0, 1), candidate(2, .005, 0, 2), candidate(3, .002, 0, 3)]
        result = plan(meta(cands, graded=3), mode, options)
        self.assertAlmostEqual(result['summary']['improvement'], math.log(3))
        self.assertAlmostEqual(opt_rewards(result)[1], math.log(3) - math.log(2))


class Pieces(unittest.TestCase):
    def test_pieces_cover_every_position_once(self):
        contexts = [{'response_length': 12}, {'response_length': 3}, {'response_length': 15}]
        got = list(pieces(contexts, [(0, 10), (2, 7), (2, 12)]))
        self.assertEqual(got, [(0, 0, 10, 0), (0, 10, 12, 1), (1, 0, 3, 1), (2, 0, 7, 1), (2, 7, 12, 2),
                               (2, 12, 15, 3)])

    def test_cuts_at_context_edges(self):
        contexts = [{'response_length': 4}, {'response_length': 6}]
        self.assertEqual(list(pieces(contexts, [(0, 4)])), [(0, 0, 4, 0), (1, 0, 6, 1)])
        self.assertEqual(list(pieces(contexts, [(1, 0)])), [(0, 0, 4, 0), (1, 0, 6, 1)])
        self.assertEqual(list(pieces(contexts, [(1, 6)])), [(0, 0, 4, 0), (1, 0, 6, 0)])
        self.assertEqual(list(pieces(contexts, [])), [(0, 0, 4, 0), (1, 0, 6, 0)])
        with self.assertRaises(ValueError):
            list(pieces(contexts, [(1, 7)]))
        with self.assertRaises(ValueError):
            list(pieces(contexts, [(1, 2), (0, 1)]))


class Normalization(unittest.TestCase):
    def test_leave_one_out_without_std(self):
        self.assertEqual(optimization_advantages([]), [])
        self.assertEqual(optimization_advantages([('a', .7)]), [0.])          # fewer than two
        self.assertEqual(optimization_advantages([('a', 0.), ('b', 0.), ('c', 0.)]), [0.] * 3)
        got = optimization_advantages([('a', 0.), ('b', 0.), ('c', math.log(2))])
        for value, want in zip(got, [-math.log(2) / 2, -math.log(2) / 2, math.log(2)], strict=True):
            self.assertAlmostEqual(value, want)
        # Stairs: one episode's segments are compared with the other episodes' only.
        got = optimization_advantages([('a', .3), ('a', .1), ('b', 0.)])
        for value, want in zip(got, [.3, .1, -.2], strict=True):
            self.assertAlmostEqual(value, want)
        self.assertEqual(optimization_advantages([('a', .3), ('a', .1)]), [0., 0.])

    def test_segment_mean_loss_scales(self):
        scales = loss_scales({0: 30, 1: 10, 2: 0})
        self.assertEqual(set(scales), {0, 1})
        # Under the per-rollout token mean (1/40 per token), each segment then weighs 1/2.
        self.assertAlmostEqual(30 * scales[0] / 40, .5)
        self.assertAlmostEqual(10 * scales[1] / 40, .5)

    def test_options(self):
        self.assertEqual(resolve('episode'), ('episode', {**DEFAULTS, 'segment_mean_loss': False}))
        self.assertTrue(resolve('stairs')[1]['segment_mean_loss'])
        self.assertFalse(resolve('two_phase')[1]['segment_mean_loss'])
        for mode, options in (('steps', None), ('stairs', {'gama': .1}), ('stairs', {'gamma': 2})):
            with self.assertRaises(ValueError):
                resolve(mode, options)


class Metrics(unittest.TestCase):
    def test_step_metrics(self):
        def record(first, speedup=None, improvement=0., opt=(), stairs=0):
            return {'summary': {'first_correct': first, 'first_speedup': speedup, 'improvement': improvement,
                                'stairs': stairs},
                    'acquisition_segments': 1, 'optimization_segments': len(opt), 'optimization_rewards': list(opt)}
        got = metrics([record(False), record(True, 4., 0., [0.]), record(True, 2., .5, [.5], 1), record(True, 6.)])
        self.assertEqual(got['credit/episodes'], 4)
        self.assertEqual(got['credit/optimization_segments'], 2)
        self.assertEqual(got['credit/first_correct_episodes'], 3)
        self.assertEqual(got['credit/optimization_episodes'], 2)
        self.assertAlmostEqual(got['credit/first_speedup_mean'], 4.)
        self.assertAlmostEqual(got['credit/optimization_improvement_rate'], .5)
        self.assertAlmostEqual(got['credit/optimization_reward_mean'], .25)
        self.assertEqual(metrics([]), {})


if __name__ == '__main__':
    unittest.main()
