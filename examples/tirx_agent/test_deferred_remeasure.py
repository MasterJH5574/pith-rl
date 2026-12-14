"""Deferred re-measure of candidates the judge left without a verdict: CPU-only.

python3 -m unittest examples.tirx_agent.test_deferred_remeasure -v
"""
import json
import unittest
from hashlib import sha256
from unittest.mock import AsyncMock, patch

from .deferred_remeasure import DEFERRED, Deferral, deferrable, parse
from .performance_reward import final_evaluation
from .test_core import Environment, Sample, Tokenizer
from .test_performance_reward import SOURCE, TASK, reports

KILL = {'correct': False, 'eligible': False, 'numerically_correct': None, 'failure_kind': 'gpu_worker_cpu_limit',
        'phase': 'trusted_setup', 'exit_code': 152, 'evaluated_by': 'gpu'}
HANG = {**KILL, 'phase': 'candidate_run case 1'}
OWN_TIMEOUT = {**KILL, 'failure_kind': 'gpu_timeout', 'phase': 'trusted_check case 2'}
WRONG = {'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'correctness',
         'evaluated_by': 'gpu', 'correctness_cases': [{'case': 'a', 'ok': False}]}


class Clock:
    """A fake monotonic clock its sleeps advance."""

    def __init__(self):
        self.t, self.slept = 0.0, []

    def now(self):
        return self.t

    async def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += seconds


class DeferrableTests(unittest.TestCase):
    def test_only_our_own_limits_are_deferred(self):
        for report in (KILL, OWN_TIMEOUT, {**KILL, 'failure_kind': 'gpu_worker_killed'},
                       {**KILL, 'failure_kind': 'gpu_worker_teardown', 'phase': None},
                       {**KILL, 'failure_kind': 'gpu_worker_timeout', 'phase': None},
                       {**KILL, 'phase': None}):
            with self.subTest(report=report):
                self.assertTrue(deferrable(report))
        for report in (HANG, {**HANG, 'phase': 'candidate_timing'}, {**OWN_TIMEOUT, 'phase': 'candidate_run case 1'},
                       {**OWN_TIMEOUT, 'phase': None}, WRONG,
                       {**KILL, 'failure_kind': 'kernel_timeout'}, {**KILL, 'failure_kind': 'cpu_check_budget_exceeded'},
                       {'correct': True, 'eligible': True, 'numerically_correct': True}):
            with self.subTest(report=report):
                self.assertFalse(deferrable(report))

    def test_config(self):
        self.assertIsNone(parse(None))
        self.assertIsNone(parse(False))
        self.assertEqual(parse(True), {'delays_seconds': [120, 300, 600, 1200], 'horizon_seconds': 2400,
                                       'max_candidates': 2})
        self.assertEqual(parse({'delays_seconds': [60], 'horizon_seconds': 600})['delays_seconds'], [60])
        for bad in ({'delays_seconds': []}, {'horizon_seconds': 0}, {'max_candidates': -1}, {'other': 1}, 'yes'):
            with self.subTest(config=bad), self.assertRaises(ValueError):
                parse(bad)


class DeferralTests(unittest.IsolatedAsyncioTestCase):
    async def test_backoff_stops_at_a_verdict_or_the_horizon(self):
        clock = Clock()
        deferral = Deferral([120, 300, 600, 1200], 1200, 2, now=clock.now, sleep=clock.sleep)
        seen = []

        async def attempt():
            seen.append(DEFERRED.get())
            return KILL

        self.assertEqual(await deferral.repeat(attempt, 'a'), KILL)
        # 120 + 300 + 600 = 1020 s fits the 1200 s horizon; the next 1200 s does not.
        self.assertEqual(clock.slept, [120, 300, 600])
        self.assertEqual(seen, [True] * 3)
        self.assertFalse(DEFERRED.get())
        # The horizon is the episode's: a later item gets only what is left (180 s: one 120 s wait).
        self.assertEqual(await deferral.repeat(attempt, 'b'), KILL)
        self.assertEqual(clock.slept, [120, 300, 600, 120])
        self.assertIsNone(await deferral.repeat(attempt, 'c'))
        clock = Clock()
        deferral = Deferral([120, 300], 2400, 2, now=clock.now, sleep=clock.sleep)
        outcomes = {'a': [KILL, WRONG], 'b': [{'correct': True}]}
        found = await deferral.repeat_all({k: (lambda k=k: _pop(outcomes[k])) for k in outcomes})
        self.assertEqual(found, {'a': WRONG, 'b': {'correct': True}})
        self.assertEqual([(e['item'], e['delay_seconds']) for e in deferral.log], [('a', 120), ('b', 120), ('a', 300)])


async def _pop(items):
    return items.pop(0)


class RecheckDeferralTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_recheck_slot_without_a_verdict_is_measured_again_later(self):
        good = reports([.002, .00201, .00202])
        clock = Clock()
        evaluate = AsyncMock(side_effect=[good[0], good[1], KILL, KILL, KILL, KILL, good[2]])
        deferral = Deferral([120, 300], 2400, 2, now=clock.now, sleep=clock.sleep)
        r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK}, deferral=deferral)
        self.assertEqual(evaluate.await_count, 7)
        self.assertEqual(clock.slept, [120, 300])
        self.assertEqual(r['performance_score']['median_latency_ms'], .00201)
        self.assertTrue(r['performance_score']['infrastructure_retries'][-1]['deferred'])
        # Without a deferral the slot stays without a verdict, as before.
        evaluate = AsyncMock(side_effect=[good[0], good[1], KILL, KILL, KILL])
        r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK})
        self.assertIsNone(r['performance_score']['reward'])
        # A hang while the kernel ran is never deferred.
        evaluate = AsyncMock(side_effect=[good[0], good[1], HANG, HANG, HANG])
        r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK},
                                   deferral=Deferral([120], 2400, 2, now=clock.now, sleep=clock.sleep))
        self.assertEqual(evaluate.await_count, 5)


class EpisodeTests(unittest.IsolatedAsyncioTestCase):
    """run_episode's end: a calibrated task whose only candidate the judge left without a verdict."""
    ACTIONS = ['{"name":"run_command","arguments":{"command":"write"}}', '{"name":"evaluate","arguments":{}}']

    async def episode(self, outcomes, deferred=None):
        from .core import run_episode
        sample, tokenizer = Sample(), Tokenizer()
        sample.metadata['task_id'] = TASK
        actions, requests, calls = list(self.ACTIONS), [], []

        async def infer(ids, remaining):
            requests.append(list(ids))
            tokens = tokenizer.encode(actions.pop(0))
            return {'text': '', 'meta_info': {'output_token_logprobs': [[-0.3, t, None] for t in tokens],
                                              'finish_reason': {'type': 'stop'}}}

        async def evaluate(source, metadata):
            calls.append(source)
            return outcomes.pop(0)

        clock = Clock()
        with patch('examples.tirx_agent.deferred_remeasure.asyncio.sleep', clock.sleep):
            result = await run_episode(None, sample, tokenizer, infer, Environment(), evaluate,
                                       max_turns=2, deferred_remeasure=deferred)
        return result, calls, requests, clock

    def passing(self):
        return reports([.002, .00201, .00202, .00203], Environment().source or '# mock kernel, not TIRx')

    async def test_a_later_pass_is_scored_and_the_model_sees_the_same(self):
        good = self.passing()
        result, calls, requests, clock = await self.episode([KILL, good[3], *good[:3]], parse(True))
        self.assertEqual(len(calls), 5)
        self.assertEqual(clock.slept, [120])
        self.assertIsNotNone(result.reward)
        self.assertEqual(result.metadata['tirx_performance_score']['median_latency_ms'], .00201)
        candidate = result.metadata['tirx_candidates'][0]
        self.assertEqual(candidate['report'], KILL)  # what the model was shown stays
        self.assertTrue(candidate['deferred_report']['correct'])
        self.assertTrue(result.metadata['tirx_best']['deferred'])
        before, _, before_requests, _ = await self.episode([KILL])
        self.assertIsNone(before.reward)  # today: ungraded, excluded
        self.assertEqual(requests, before_requests)
        self.assertEqual(result.tokens, before.tokens)

    async def test_a_later_failure_grades_the_episode(self):
        result, calls, _, clock = await self.episode([OWN_TIMEOUT, KILL, WRONG], parse(True))
        self.assertEqual((len(calls), clock.slept), (3, [120, 300]))
        self.assertEqual(result.reward, -1.)

    async def test_a_kernel_hang_or_no_deferral_sends_nothing_more(self):
        for outcomes, deferred in (([HANG], parse(True)), ([KILL], None)):
            with self.subTest(outcomes=outcomes, deferred=deferred):
                result, calls, _, clock = await self.episode(list(outcomes), deferred)
                self.assertEqual((len(calls), clock.slept, result.reward), (1, [], None))

    async def test_the_horizon_bounds_the_wait(self):
        result, calls, _, clock = await self.episode([KILL] * 5, parse(True))
        self.assertEqual(clock.slept, [120, 300, 600, 1200])  # 2220 s, within 2400 s
        self.assertEqual((len(calls), result.reward), (5, None))
        self.assertEqual(len(result.metadata['tirx_deferred_remeasure']['attempts']), 4)


class JudgeClientTests(unittest.TestCase):
    def test_a_deferred_attempt_is_sent_once_but_a_hang_is_still_confirmed(self):
        from .test_kernel_timeout import run
        token = DEFERRED.set(True)
        try:
            report, calls, _ = run([('kill', 'trusted_setup')] * 3)
            self.assertEqual((report['failure_kind'], calls), ('gpu_worker_cpu_limit', 1))
            report, calls, _ = run([('kill', 'candidate_run case 1')] * 2)
            self.assertEqual((report['failure_kind'], calls), ('kernel_timeout', 2))
        finally:
            DEFERRED.reset(token)

    def test_a_kcoral_request_timeout_is_an_ungraded_worker_timeout(self):
        from kcoral.errors import KCoralError
        from .performance_reward import failure_credit
        from .test_kernel_timeout import run
        with patch('examples.tirx_agent.kcoral_evaluator.execute_or_busy',
                   side_effect=KCoralError(504, 'execution timed out', kind='timeout')):
            report, _, root = run([])
        self.assertEqual((report['failure_kind'], failure_credit(report)), ('gpu_worker_timeout', None))
        self.assertEqual(len(report['worker_timeout_retries']), 2)
        self.assertTrue(deferrable(report))
        self.assertEqual(json.loads((root / 'evaluation.json').read_text())['failure_kind'], 'gpu_worker_timeout')


if __name__ == '__main__':
    unittest.main()
