"""Deferred re-measure of candidates the judge left without a verdict: CPU-only.

python3 -m unittest examples.tirx_agent.test_deferred_remeasure -v
"""
import json
from copy import deepcopy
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


# The first-correct recheck of v12q q-lc128 gemm_mlp episodes 1, 3, 10, 11 and 14 (2026-12-17 08:17-08:46
# UTC): the kernel passed its evaluate, then the recheck's first slot was killed at the worker CPU limit
# in a trusted phase with ~4 s user / ~215 s system CPU on every proven retry until the episode's proven
# allowance ran out, and the episode was excluded as needing evaluator adjudication.
BURST = {**KILL, 'phase': 'trusted_plan', 'worker_step': 'measure', 'stage': 'gpu_worker',
         'worker_cpu_seconds': {'user': 3.836, 'system': 217.725}, 'host_pressure_suspected': True,
         'proven_budget': {'measure_seconds': 240, 'k': 3, 'slowest_seconds': 52.1},
         'proven_retries_exhausted': {'used_seconds': 1680, 'limit_seconds': 1800},
         'worker_kill_retries': [{'attempt': f'evaluation-002-retry{i}'} for i in range(7)]}


class FirstCorrectTests(unittest.IsolatedAsyncioTestCase):
    """The first-correct boundary: its passing kernel's recheck deferred past a judge-host burst."""

    def setUp(self):
        from types import SimpleNamespace
        self.clock = Clock()
        # The deferral reads the same fake clock its sleeps advance (only that module's time).
        patcher = patch('examples.tirx_agent.deferred_remeasure.time', SimpleNamespace(monotonic=self.clock.now))
        patcher.start()
        self.addCleanup(patcher.stop)

    async def phase(self, sample, env, outcomes, deferred, deadline, *, action='evaluate', continuation=None,
                    measure_seconds=0):
        """One run_episode phase: acquisition (stop_on_correct), or the optimization phase after it.
        Each judge request takes measure_seconds of the fake clock."""
        from .core import run_episode
        from .episode_clock import CLOCK
        from .test_core import Tokenizer
        from .test_performance_reward import no_infer
        calls = []

        async def evaluate(source, metadata):
            calls.append(DEFERRED.get())
            self.clock.t += measure_seconds
            return outcomes.pop(0)

        token = CLOCK.set(deadline if hasattr(deadline, 'exclude') else None)
        try:
            with patch('examples.tirx_agent.deferred_remeasure.asyncio.sleep', self.clock.sleep):
                await run_episode(None, sample, Tokenizer(), no_infer, env, evaluate, max_turns=1,
                                  stop_on_correct=continuation is None, evaluate_final_candidate=True,
                                  action_parser=lambda text: (action, {}), deferred_remeasure=deferred,
                                  deadline=deadline, continuation_observation=continuation)
        finally:
            CLOCK.reset(token)
        return calls

    async def acquire(self, outcomes, deferred, deadline=None, measure_seconds=0):
        from .test_core import Sample
        sample, env = Sample(), Environment()
        sample.metadata['task_id'] = TASK
        env.source = SOURCE
        calls = await self.phase(sample, env, outcomes, deferred, deadline, measure_seconds=measure_seconds)
        return sample, env, calls

    async def test_a_burst_at_the_recheck_is_waited_out(self):
        from .generate import optimization_follows
        good = reports([.002, .002, .00201, .00202])
        sample, _, calls = await self.acquire([good[0], BURST, BURST, good[1], good[2], good[3]], parse(True))
        # The evaluate, the burst's slot, two deferred attempts (2 and 5 min later), then slots 2 and 3.
        self.assertEqual(calls, [False, False, True, True, False, False])
        self.assertEqual(self.clock.slept, [120, 300])
        self.assertEqual(sample.metadata['tirx_termination'], 'first_correct')
        self.assertTrue(sample.metadata['tirx_report']['correct'])
        self.assertEqual(sample.metadata['tirx_performance_score']['median_latency_ms'], .00201)
        self.assertGreater(sample.reward, -1)
        self.assertTrue(optimization_follows(sample.metadata))
        record = sample.metadata['tirx_deferred_remeasure_acquisition']
        self.assertEqual((record['slept_seconds'], record['used_seconds'], len(record['attempts'])), (420, 420, 2))
        self.assertNotIn('tirx_deferred_remeasure', sample.metadata)
        self.assertEqual(len(sample.metadata['tirx_rechecks']), 1)

    async def test_the_model_clock_and_its_cap_keep_the_optimization_phase(self):
        # Each judge request takes 100 s: the burst's slot and the two deferred attempts, with 420 s of
        # waits, take the episode past its 1000 s real-time cap. The cap moves by the deferral's own
        # 620 s and the model clock leaves out the 420 s of waits, so the optimization phase runs its
        # turn instead of ending at once as wait_cap.
        from .episode_clock import EpisodeClock
        good = reports([.002, .002, .00201, .00202])
        episode = EpisodeClock(1000, 1000, now=self.clock.now)
        sample, env, _ = await self.acquire([good[0], BURST, BURST, good[1], good[2], good[3]], parse(True),
                                            episode, measure_seconds=100)
        self.assertEqual(self.clock.t, 1020)
        self.assertEqual(sample.metadata['tirx_deferred_remeasure_acquisition']['used_seconds'], 620)
        self.assertEqual(episode.record()['excluded_seconds'], {'deferred_remeasure': 420})
        self.assertEqual((episode.cap_seconds, episode.capped(), episode.model_seconds()), (1620, False, 600))
        await self.phase(sample, env, [], parse(True), episode, action='finish',
                         continuation={'phase': 'optimization', 'instruction': 'Optimize'})
        self.assertNotIn(sample.metadata['tirx_termination'], ('wait_cap', 'wall_clock'))
        self.assertGreater(sample.reward, -1)

    async def test_a_wall_clock_deadline_moves_by_the_deferral(self):
        # Wall mode: each judge request takes 100 s, so the deferral's own time is its 420 s of waits and
        # its two 100 s attempts. The deadline, as generate.py sets it, ran out 550 s ago in that time
        # (the fake clock takes no real time): moved by the waits alone it is still past; moved by the
        # deferral's own time, as the model clock's cap is, the optimization phase gets its turn.
        import time
        from .generate import continuation_deadline
        good = reports([.002, .002, .00201, .00202])
        started = time.monotonic()
        sample, env, _ = await self.acquire([good[0], BURST, BURST, good[1], good[2], good[3]], parse(True),
                                            started + 3600, measure_seconds=100)
        record = sample.metadata['tirx_deferred_remeasure_acquisition']
        self.assertEqual((record['slept_seconds'], record['used_seconds']), (420, 620))
        deadline = started - 550
        self.assertEqual(continuation_deadline(deadline, sample.metadata), deadline + 620)
        for name, moved, ended in (('unmoved', deadline, True), ('waits only', deadline + 420, True),
                                   ('continuation_deadline', continuation_deadline(deadline, sample.metadata), False)):
            with self.subTest(name):
                copy = deepcopy(sample)
                await self.phase(copy, env, [], parse(True), moved, action='finish',
                                 continuation={'phase': 'optimization', 'instruction': 'Optimize'})
                self.assertEqual(copy.metadata['tirx_termination'] == 'wall_clock', ended)

    async def test_the_episode_end_gets_the_horizon_the_boundary_left(self):
        # One episode: the boundary waits 120 + 300 + 600 s for its recheck; the optimization phase's
        # new candidate is left without a verdict, and the end measures it again within the 1380 s left:
        # 120 + 300 + 600 s fit, the next 1200 s do not. Those end waits are not on the model clock.
        from .episode_clock import EpisodeClock
        good = reports([.002, .002, .00201, .00202])
        episode = EpisodeClock(5400, 16200, now=self.clock.now)
        sample, env, _ = await self.acquire([good[0], *[BURST] * 3, good[1], good[2], good[3]], parse(True),
                                            episode)
        self.assertEqual(sample.metadata['tirx_deferred_remeasure_acquisition']['used_seconds'], 1020)
        env.source = SOURCE + '\n# faster'
        await self.phase(sample, env, [KILL] * 4, parse(True), episode,
                         continuation={'phase': 'optimization', 'instruction': 'Optimize'})
        end = sample.metadata['tirx_deferred_remeasure']
        self.assertEqual((end['horizon_seconds'], end['slept_seconds'], len(end['attempts'])), (1380, 1020, 3))
        self.assertEqual(self.clock.slept, [120, 300, 600, 120, 300, 600])
        self.assertEqual(episode.record()['excluded_seconds'], {'deferred_remeasure': 1020})
        self.assertGreater(sample.reward, -1)  # the acquisition's incumbent, its recheck reused

    async def test_without_a_deferral_the_episode_stays_ungraded(self):
        good = reports([.002])
        sample, _, calls = await self.acquire([good[0], BURST], None)
        self.assertEqual((len(calls), self.clock.slept, sample.reward), (2, [], None))
        self.assertEqual(sample.metadata['tirx_performance_score']['failure_kind'], 'gpu_worker_cpu_limit')

    async def test_a_verdict_or_a_burst_past_the_horizon_is_kept(self):
        from .generate import optimization_follows
        good = reports([.002])
        # A wrong answer after the burst is the kernel's verdict: the recheck fails conservatively.
        sample, _, calls = await self.acquire([good[0], BURST, WRONG], parse(True))
        self.assertEqual((len(calls), self.clock.slept, sample.reward), (3, [120], -1.))
        self.assertFalse(optimization_follows(sample.metadata))
        self.assertEqual(sample.metadata['tirx_termination'], 'first_correct_recheck_failed')
        # No verdict within the horizon: never a positive reward, still excluded.
        self.clock.slept = []
        sample, _, calls = await self.acquire([good[0], *[BURST] * 5], parse(True))
        self.assertEqual((len(calls), self.clock.slept, sample.reward), (6, [120, 300, 600, 1200], None))
        self.assertEqual(sample.status, sample.Status.ABORTED)
        # A hang while the kernel ran is never deferred.
        self.clock.slept = []
        sample, _, calls = await self.acquire([good[0], {**BURST, 'phase': 'candidate_run case 1'}], parse(True))
        self.assertEqual((len(calls), self.clock.slept, sample.reward), (2, [], None))

    async def test_remaining_horizon(self):
        from .deferred_remeasure import remaining_horizon
        config = parse(True)
        self.assertEqual(remaining_horizon(config, None), config)
        self.assertEqual(remaining_horizon(config, {'used_seconds': 2000})['horizon_seconds'], 400)
        self.assertEqual(remaining_horizon(config, {'used_seconds': 9000})['horizon_seconds'], 0)
        clock = Clock()
        deferral = Deferral(**remaining_horizon(config, {'used_seconds': 2400}), now=clock.now, sleep=clock.sleep)
        self.assertIsNone(await deferral.repeat(lambda: _pop([KILL]), 'a'))
        self.assertEqual(clock.slept, [])

    def test_the_sandbox_step_outlives_the_episode(self):
        from .enroot_environment import STEP_MINUTES, step_minutes
        from .generate import episode_step_seconds
        v12o = {'episode_seconds': 5400, 'episode_clock': 'model', 'episode_wait_cap': 3}
        # 16200 s cap + 2400 s horizon + 1800 s proven allowance, then the step's 1800 s margin.
        self.assertEqual(episode_step_seconds(v12o, parse(True)), 20400)
        self.assertEqual(step_minutes(episode_step_seconds(v12o, parse(True))), 370)
        self.assertEqual(episode_step_seconds({'episode_seconds': 2700}, None), 4500)
        self.assertEqual(step_minutes(4500), STEP_MINUTES)
        self.assertEqual(step_minutes(None), STEP_MINUTES)


class InfraFailureTimeTests(unittest.TestCase):
    """A judge attempt that failed for a reason of ours is not the model's time; the kernel's are."""

    def test_the_line(self):
        from .deferred_remeasure import infra_failure
        measure_pressure = {'worker_step': 'measure', 'host_pressure_suspected': True}
        timeout = {**KILL, 'failure_kind': 'gpu_worker_timeout', 'phase': None, 'stage': 'gpu_worker'}
        ours = [{**BURST},  # trusted phase, mostly system time
                {**KILL, 'phase': 'trusted_plan'}, {**OWN_TIMEOUT},
                {**KILL, 'phase': None, **measure_pressure},
                {**KILL, 'failure_kind': 'gpu_worker_teardown', 'phase': None},
                {**timeout, 'phase': 'trusted_plan'}, {**timeout, **measure_pressure}]
        kernel_or_ambiguous = [WRONG, HANG, {**HANG, **measure_pressure},
                               {**KILL, 'phase': 'candidate_load', **measure_pressure},
                               {**KILL, 'phase': None}, {**KILL, 'phase': None, 'host_pressure_suspected': False},
                               # Pressure while our build compiles the model's kernel, or with no step named.
                               {**KILL, 'phase': None, 'worker_step': 'prepare', 'host_pressure_suspected': True},
                               {**KILL, 'phase': None, 'host_pressure_suspected': True},
                               # kcoral's request timeout without our phase or measure-step pressure.
                               timeout, {**timeout, 'worker_step': 'prepare', 'host_pressure_suspected': True},
                               {**timeout, 'phase': 'candidate_run case 1'},
                               {**KILL, 'failure_kind': 'kernel_timeout'},
                               {**KILL, 'failure_kind': 'gpu_runtime_error', 'numerically_correct': False},
                               {'correct': True, 'eligible': True, 'numerically_correct': True}]
        for report in ours:
            with self.subTest(report=report):
                self.assertTrue(infra_failure(report))
        for report in kernel_or_ambiguous:
            with self.subTest(report=report):
                self.assertFalse(infra_failure(report))

    def test_the_judge_client_leaves_out_only_our_failures(self):
        from .episode_clock import CLOCK, EpisodeClock
        from .test_kernel_timeout import run
        cases = [([('kill', 'trusted_setup'), ('pass', 1.0)], 1, 'model evaluate: a trusted-phase kill'),
                 ([('pressure', 'trusted_plan')] * 3, 3, 'every quick retry of a burst'),
                 ([('kill', 'candidate_run case 1')] * 2, 0, 'a hang while the kernel runs'),
                 ([('pressure', 'candidate_run case 1'), ('pass', 1.0)], 0, 'pressure in a candidate phase'),
                 ([('memory', 'candidate_run case 1'), ('pass', 1.0)], 1,
                  'a host memory stall in a candidate phase, shown by the judge'),
                 ([('pressure', None), ('pass', 1.0)], 1, 'measure-step pressure in no known phase'),
                 ([('kill', None), ('pass', 1.0)], 0, 'an ambiguous kill')]
        for outcomes, excluded, name in cases:
            with self.subTest(name):
                clock = EpisodeClock(5400, 16200)
                token = CLOCK.set(clock)
                try:
                    run(outcomes)
                finally:
                    CLOCK.reset(token)
                self.assertEqual(clock.counts.get('judge_infra_failure', 0), excluded)
                self.assertGreaterEqual(clock.model_seconds(), 0)

    def test_exclude_since_leaves_out_only_new_time(self):
        from .episode_clock import EpisodeClock
        now = [0.0]
        clock = EpisodeClock(100, 200, now=lambda: now[0])
        clock.exclude('judge_slot', 5)
        mark = clock.mark()
        now[0] = 50
        clock.exclude('judge_queue', 20)  # inside the attempt: not left out twice
        clock.exclude_since('judge_infra_failure', mark)
        self.assertEqual((clock.waits['judge_infra_failure'], clock.model_seconds()), (30, 0))


class HostMemoryPressureTests(unittest.TestCase):
    """A CPU-limit kill in a candidate_* phase is the host's only with the judge's memory evidence."""

    def stalled(self, cpu=None, **evidence):
        from .test_kernel_timeout import STALLED
        found = {**STALLED, **evidence}
        return {**KILL, 'phase': 'candidate_run case 1', 'worker_step': 'measure', 'stage': 'gpu_worker',
                'worker_cpu_seconds': cpu or {'user': 4.0, 'system': 70.0}, 'host_pressure_suspected': True,
                'memory_pressure': {k: v for k, v in found.items() if v is not None}}

    def test_the_host_stalled_the_worker(self):
        from .deferred_remeasure import host_memory_pressure, infra_failure
        from .kcoral_evaluator import hang_phase
        for phase in ('candidate_load', 'candidate_run case 2', 'candidate_timing'):
            with self.subTest(phase=phase):
                report = {**self.stalled(), 'phase': phase}
                self.assertTrue(host_memory_pressure(report))
                self.assertTrue(deferrable(report) and infra_failure(report))
                self.assertIsNone(hang_phase(report))
        # The edges: 50 us per fault, 2 ms per fault, PSI full 5% of the window; reclaim alone.
        for report in (self.stalled(minflt=1400000), self.stalled(minflt=35000),
                       self.stalled(psi_us={'full': 5000000, 'some': 5000000}),
                       self.stalled(vmstat={'allocstall': 1, 'compact_stall': 0})):
            with self.subTest(evidence=report['memory_pressure']):
                self.assertTrue(host_memory_pressure(report))

    def test_without_every_part_of_the_evidence_it_stays_the_model(self):
        from .deferred_remeasure import host_memory_pressure, infra_failure
        cases = {
            'faults at the healthy cost (5 us)': self.stalled(minflt=14000000),
            'just under 50 us per fault': self.stalled(minflt=1400001),
            # System time that page faults cannot account for: a kernel's own syscalls or driver calls.
            'far more system time than faults (a yielding spin)': self.stalled(minflt=1000),
            'no faults at all': self.stalled(minflt=0),
            'user time dominates (a kernel spinning on the GPU)': self.stalled({'user': 87.0, 'system': 3.0}, minflt=10000),
            'equal user and system time': self.stalled({'user': 40.0, 'system': 40.0}),
            'no compaction or reclaim on the host': self.stalled(vmstat={'compact_stall': 0, 'allocstall': 0,
                                                                         'pgscan_direct': 0}),
            'PSI full below 5%': self.stalled(psi_us={'full': 4999999, 'some': 30000000}),
            'only PSI some': self.stalled(psi_us={'some': 90000000}),
            'vmstat unreadable on the judge': self.stalled(vmstat=None),
            'PSI unreadable on the judge': self.stalled(psi_us=None),
            'an empty window': self.stalled(window_seconds=0.0),
            'malformed evidence': self.stalled(minflt='many'),
            'no evidence (an older executor)': {k: v for k, v in self.stalled().items() if k != 'memory_pressure'},
            'no CPU split': {**self.stalled(), 'worker_cpu_seconds': None},
            'a wall timeout': {**self.stalled(), 'failure_kind': 'gpu_timeout'},
            'a kill without the CPU-limit signal': {**self.stalled(), 'failure_kind': 'gpu_worker_killed'},
            'our build step compiling the kernel': {**self.stalled(), 'worker_step': 'prepare'},
            'no phase': {**self.stalled(), 'phase': None},
        }
        for name, report in cases.items():
            with self.subTest(name):
                self.assertFalse(host_memory_pressure(report))
                if str(report.get('phase') or '').startswith('candidate_'):
                    self.assertFalse(deferrable(report) or infra_failure(report))

    def test_our_own_phases_keep_their_rule(self):
        from .deferred_remeasure import host_memory_pressure, infra_failure
        report = {**self.stalled(minflt=14000000), 'phase': 'trusted_plan'}
        self.assertFalse(host_memory_pressure(report))  # the rule is for candidate phases only
        self.assertTrue(deferrable(report) and infra_failure(report))  # ours already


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
