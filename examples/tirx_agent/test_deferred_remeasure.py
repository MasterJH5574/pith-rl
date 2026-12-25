"""Deferred re-measure of candidates the judge left without a verdict: CPU-only.

python3 -m unittest examples.tirx_agent.test_deferred_remeasure -v
"""
import contextlib
import io
import json
import unittest
from hashlib import sha256
from unittest.mock import AsyncMock, patch

from .deferred_remeasure import DEFERRED, Deferral, deferrable, parse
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
                       {**KILL, 'failure_kind': 'gpu_worker_unreadable', 'phase': 'trusted_timing'},
                       {**KILL, 'phase': None}):
            with self.subTest(report=report):
                self.assertTrue(deferrable(report))
        for report in (HANG, {**HANG, 'phase': 'candidate_timing'}, {**OWN_TIMEOUT, 'phase': 'candidate_run case 1'},
                       {**OWN_TIMEOUT, 'phase': None}, WRONG,
                       {**KILL, 'failure_kind': 'gpu_worker_unreadable', 'phase': 'candidate_run case 1'},
                       {**KILL, 'failure_kind': 'gpu_worker_unreadable', 'phase': 'candidate_build'},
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

        self.assertEqual(await deferral.repeat_all({'a': attempt}), {'a': KILL})
        # 120 + 300 + 600 = 1020 s fits the 1200 s horizon; the next 1200 s does not.
        self.assertEqual(clock.slept, [120, 300, 600])
        self.assertEqual(seen, [True] * 3)
        self.assertFalse(DEFERRED.get())
        # The horizon is the episode's: a later item gets only what is left (180 s: one 120 s wait).
        self.assertEqual(await deferral.repeat_all({'b': attempt}), {'b': KILL})
        self.assertEqual(clock.slept, [120, 300, 600, 120])
        self.assertEqual(await deferral.repeat_all({'c': attempt}), {})
        clock = Clock()
        deferral = Deferral([120, 300], 2400, 2, now=clock.now, sleep=clock.sleep)
        outcomes = {'a': [KILL, WRONG], 'b': [{'correct': True}]}
        found = await deferral.repeat_all({k: (lambda k=k: _pop(outcomes[k])) for k in outcomes})
        self.assertEqual(found, {'a': WRONG, 'b': {'correct': True}})
        self.assertEqual([(e['item'], e['delay_seconds']) for e in deferral.log], [('a', 120), ('b', 120), ('a', 300)])


async def _pop(items):
    return items.pop(0)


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
        result, calls, requests, clock = await self.episode([KILL, good[1]], parse(True))
        self.assertEqual(len(calls), 2)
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

    async def test_a_later_verdict_settles_an_earlier_candidate(self):
        # a is lost, b fails: ungraded, until a's deferred measure fails as well (or passes).
        from .core import run_episode

        class Files(Environment):
            async def run(self, command):
                self.source = command
                return {'exit_code': 0, 'output': ''}
        for later, expected in ((None, None), (KILL, None), (WRONG, -1), (self.reports_of('a'), 1)):
            with self.subTest(later=later and later.get('failure_kind')):
                sample, tokenizer, steps, judged = Sample(), Tokenizer(), ['a', '!', 'b', '!'], []
                sample.metadata['task_id'] = TASK

                async def infer(ids, remaining):
                    step = steps.pop(0)
                    tokens = tokenizer.encode('{"name":"evaluate","arguments":{}}' if step == '!' else
                                              '{"name":"run_command","arguments":{"command":"%s"}}' % step)
                    return {'text': '', 'meta_info': {'output_token_logprobs': [[-0.3, t, None] for t in tokens],
                                                      'finish_reason': {'type': 'stop'}}}

                async def evaluate(source, metadata):
                    judged.append(source)
                    return WRONG if source == 'b' else KILL if judged.count('a') == 1 else later
                deferred = later and {'delays_seconds': [0], 'horizon_seconds': 10, 'max_candidates': 2}
                result = await run_episode(None, sample, tokenizer, infer, Files(), evaluate, max_turns=4,
                                           evaluate_final_candidate=True, deferred_remeasure=deferred)
                self.assertEqual(judged, ['a', 'b'] + ['a'] * (later is not None))
                self.assertEqual(result.reward if result.reward is None or result.reward < 0 else 1, expected)
                if expected is None:
                    self.assertEqual(result.metadata['tirx_performance_score']['unjudged_candidates'], [1])

    async def test_a_later_failure_grades_the_episode(self):
        result, calls, _, clock = await self.episode([OWN_TIMEOUT, KILL, WRONG], parse(True))
        self.assertEqual((len(calls), clock.slept), (3, [120, 300]))
        self.assertEqual(result.reward, -1.)

    async def test_an_episode_fails_only_when_every_kernel_did(self):
        """core.run_episode with the finalizer: kernel.py is what the last command wrote."""
        from .core import run_episode
        class Files(Environment):
            async def run(self, command):
                self.source = command
                return {'exit_code': 0, 'output': ''}
        good = lambda source: self.reports_of(source)
        cases = [  # commands and evaluates in order, the reports by kernel, the reward's sign (None: ungraded)
            ('a ! b !', {'a': good, 'b': WRONG}, 1), ('a ! b !', {'a': good, 'b': KILL}, 1),
            ('a ! b !', {'a': KILL, 'b': WRONG}, None), ('a ! b !', {'a': WRONG, 'b': KILL}, None),
            ('a ! b !', {'a': WRONG, 'b': WRONG}, -1),
            ('a ! b', {'a': WRONG, 'b': KILL}, None), ('a ! b', {'a': KILL, 'b': WRONG}, None),
            ('a ! b', {'a': WRONG, 'b': good}, 1), ('a ! b ! a', {'a': KILL, 'b': WRONG}, None),
            ('a ! b ! a', {'a': WRONG, 'b': KILL}, None), ('a ! b !', {'a': KILL, 'b': KILL}, None)]
        for steps, outcomes, expected in cases:
            with self.subTest(steps=steps, outcomes={k: 'good' if v is good else v for k, v in outcomes.items()}):
                sample, tokenizer, judged = Sample(), Tokenizer(), []
                sample.metadata['task_id'] = TASK
                actions = ['{"name":"evaluate","arguments":{}}' if step == '!' else
                           '{"name":"run_command","arguments":{"command":"%s"}}' % step for step in steps.split()]

                async def infer(ids, remaining):
                    tokens = tokenizer.encode(actions.pop(0))
                    return {'text': '', 'meta_info': {'output_token_logprobs': [[-0.3, t, None] for t in tokens],
                                                      'finish_reason': {'type': 'stop'}}}

                async def evaluate(source, metadata):
                    judged.append(source)
                    return good(source) if outcomes[source] is good else outcomes[source]
                result = await run_episode(None, sample, tokenizer, infer, Files(), evaluate,
                                           max_turns=len(actions), evaluate_final_candidate=True)
                self.assertEqual(judged, ['a', 'b'])
                self.assertEqual(result.reward if result.reward is None or result.reward < 0 else 1, expected)
                self.assertEqual(result.status == 'aborted', expected is None)

    async def test_no_usable_final_kernel_is_a_failure(self):
        """The final read finds no usable file, whatever was evaluated before; one that failed is tried once more."""
        from . import episode_clock
        from .core import run_episode
        from .environment import SandboxInfrastructureError
        from .training import exclusion_causes
        timed_out, killed = (RuntimeError(f'Artifact read failed: {why}') for why in ('timed out', 'exit 137'))
        missing, large = FileNotFoundError('kernel.py'), RuntimeError("Artifact exceeds prototype's 1 MB limit")
        binary, dead = UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'no'), SandboxInfrastructureError('probe failed')
        good = self.reports_of('a')
        cases = [  # the evaluated kernel's report, the final reads, the reward's sign (None: ungraded, 'raises')
            *((report, [error], sign) for error in (missing, large, binary)
              for report, sign in ((None, -1), (WRONG, -1), (KILL, -1), (good, 1))),
            *((report, [timed_out, killed], sign) for report, sign in ((None, -1), (WRONG, -1), (KILL, -1), (good, 1))),
            # The second read works: the file is graded as any other, or is missing after all.
            (WRONG, [timed_out, 'late'], None), (None, [killed, 'late'], None), (KILL, [timed_out, 'wrong'], None),
            (KILL, [timed_out, 'a'], None), (KILL, [timed_out, missing], -1), (WRONG, [killed, 'fast'], 1),
            # No answer to the health check, at once or at the second read: the sandbox's failure.
            (KILL, [dead], 'raises'), (KILL, [timed_out, dead], 'raises'), (None, [timed_out, dead], 'raises'),
            (good, [timed_out, dead], 1)]
        for report, reads, expected in cases:
            with self.subTest(report=(report or {}).get('failure_kind', report and 'good'), reads=[str(r) for r in reads]):
                now, pending, slept = [0.], [], []

                async def sleep(seconds):
                    slept.append(seconds)
                    now[0] += seconds

                class Files(Environment):
                    async def run(self, command):
                        self.source = command
                        return {'exit_code': 0, 'output': ''}

                    async def artifact(self):
                        if not commands and submitted:
                            now[0] += 60
                            read = pending.pop(0)
                            if isinstance(read, Exception):
                                raise read
                            return read
                        return await super().artifact()
                commands, submitted = (['a', '!'] if report else []) + ['submit'], []
                pending.extend(reads)
                sample, tokenizer = Sample(), Tokenizer()
                sample.metadata['task_id'] = TASK

                async def infer(ids, remaining):
                    step = commands.pop(0)
                    submitted.extend([True] * (step == 'submit'))
                    tokens = tokenizer.encode('{"name":"evaluate","arguments":{}}' if step == '!' else
                                              '{"name":"submit","arguments":{}}' if step == 'submit' else
                                              '{"name":"run_command","arguments":{"command":"%s"}}' % step)
                    return {'text': '', 'meta_info': {'output_token_logprobs': [[-0.3, t, None] for t in tokens],
                                                      'finish_reason': {'type': 'stop'}}}

                async def evaluate(source, metadata):
                    return {'a': report, 'late': KILL, 'wrong': WRONG}.get(source) or self.reports_of(source)
                clock = episode_clock.EpisodeClock(1000, now=lambda: now[0])
                token = episode_clock.CLOCK.set(clock)
                try:
                    with contextlib.redirect_stdout(io.StringIO()), patch('examples.tirx_agent.core.asyncio.sleep', sleep):
                        result = await run_episode(None, sample, tokenizer, infer, Files(), evaluate, max_turns=9,
                                                   deadline=clock, evaluate_final_candidate=True)
                except SandboxInfrastructureError:
                    self.assertEqual(expected, 'raises')
                    continue
                finally:
                    episode_clock.CLOCK.reset(token)
                self.assertEqual(pending, [])
                self.assertEqual(result.reward if result.reward is None or result.reward < 0 else 1, expected)
                self.assertEqual(result.status == 'aborted', expected is None)
                self.assertEqual(exclusion_causes(result) is None, expected is not None)
                self.assertEqual(clock.model_seconds(), 60.)  # the first read; the pause and the second are left out
                self.assertEqual(slept, [5] * (len(reads) - 1))
                self.assertEqual(result.metadata.get('tirx_terminal_read_failures'),
                                 [{timed_out: 'timed out', killed: 'exit 137'}[r] for r in reads if r in (timed_out, killed)]
                                 or None)

    async def test_a_failed_final_sandbox_costs_no_reward(self):
        """The last kernel's evaluation, its deferred repeat or the final read without a sandbox."""
        from .core import run_episode
        from .environment import SandboxInfrastructureError
        good = self.reports_of('a')

        async def episode(first, where):
            class Files(Environment):
                async def run(self, command):
                    self.source = command
                    return {'exit_code': 0, 'output': ''}

                async def artifact(self):
                    if where == 'read' and ended:
                        raise SandboxInfrastructureError('Enroot worker disconnected')
                    return await super().artifact()
            ended = []  # the model submitted
            commands = ['a', '!', 'b', '!'] if where == 'deferred' else ['a', '!', 'b']
            sample, tokenizer, judged = Sample(), Tokenizer(), []
            sample.metadata['task_id'] = TASK

            async def infer(ids, remaining):
                if not commands:
                    ended.append(True)
                step = commands.pop(0) if commands else 'none'
                text = {'!': '{"name":"evaluate","arguments":{}}', 'none': '{"name":"submit","arguments":{}}'}.get(
                    step, '{"name":"run_command","arguments":{"command":"%s"}}' % step)
                tokens = tokenizer.encode(text)
                return {'text': '', 'meta_info': {'output_token_logprobs': [[-0.3, t, None] for t in tokens],
                                                  'finish_reason': {'type': 'stop'}}}

            async def evaluate(source, metadata):
                judged.append(source)
                if source == 'a':
                    return first
                if where == 'deferred' and judged.count('b') == 1:
                    return KILL
                raise SandboxInfrastructureError('Unable to create step')
            options = {'deferred_remeasure': {'delays_seconds': [0], 'horizon_seconds': 10, 'max_candidates': 2}
                       } if where == 'deferred' else {}
            with contextlib.redirect_stdout(io.StringIO()):
                return await run_episode(None, sample, tokenizer, infer, Files(), evaluate, max_turns=len(commands) + 1,
                                         evaluate_final_candidate=True, **options)
        for where in ('evaluate', 'deferred', 'read'):
            with self.subTest(where=where):
                result = await episode(good, where)
                self.assertGreaterEqual(result.reward, 0)
                self.assertEqual(result.metadata['tirx_best']['source'], 'a')
                self.assertIn('tirx_terminal_sandbox_failure', result.metadata)
                # Without a correct kernel the episode is excluded, as before.
                with self.assertRaises(SandboxInfrastructureError):
                    await episode(WRONG, where)

    async def test_a_repeat_that_passed_counts_when_a_later_one_has_no_sandbox(self):
        from .core import run_episode
        from .environment import SandboxInfrastructureError

        class Files(Environment):
            async def run(self, command):
                self.source = command
                return {'exit_code': 0, 'output': ''}
        sample, tokenizer, judged = Sample(), Tokenizer(), []
        sample.metadata['task_id'] = TASK
        commands = ['b', '!', 'c', '!']

        async def infer(ids, remaining):
            step = commands.pop(0)
            tokens = tokenizer.encode('{"name":"evaluate","arguments":{}}' if step == '!' else
                                      '{"name":"run_command","arguments":{"command":"%s"}}' % step)
            return {'text': '', 'meta_info': {'output_token_logprobs': [[-0.3, t, None] for t in tokens],
                                              'finish_reason': {'type': 'stop'}}}

        async def evaluate(source, metadata):
            judged.append(source)
            if judged.count(source) == 1:
                return KILL
            if source == 'b':
                raise SandboxInfrastructureError('Unable to create step')
            return self.reports_of(source)
        with contextlib.redirect_stdout(io.StringIO()):
            result = await run_episode(None, sample, tokenizer, infer, Files(), evaluate, max_turns=4,
                                       evaluate_final_candidate=True, deferred_remeasure={
                                           'delays_seconds': [0], 'horizon_seconds': 10, 'max_candidates': 2})
        self.assertEqual(judged, ['b', 'c', 'c', 'b'])  # the newest first
        self.assertGreaterEqual(result.reward, 0)
        self.assertEqual(result.metadata['tirx_best']['source'], 'c')
        self.assertEqual([a['correct'] for a in result.metadata['tirx_deferred_remeasure']['attempts']], [True])
        self.assertIn('tirx_terminal_sandbox_failure', result.metadata)

    def reports_of(self, source):
        return reports([.002], source)[0]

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


# The judge-host burst of v12q q-lc128 gemm_mlp (2026-12-17 08:17-08:46 UTC): proven bytes killed at the
# worker CPU limit in a trusted phase with ~4 s user / ~215 s system CPU on every proven retry.
BURST = {**KILL, 'phase': 'trusted_plan', 'worker_step': 'measure', 'stage': 'gpu_worker',
         'worker_cpu_seconds': {'user': 3.836, 'system': 217.725}, 'host_pressure_suspected': True,
         'proven_budget': {'measure_seconds': 240, 'k': 3, 'slowest_seconds': 52.1},
         'proven_retries_exhausted': {'used_seconds': 1680, 'limit_seconds': 1800},
         'worker_kill_retries': [{'attempt': f'evaluation-002-retry{i}'} for i in range(7)]}


class FirstCorrectTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_boundary_defers_nothing_and_the_end_has_the_whole_horizon(self):
        # An earlier candidate the judge left without a verdict waits at the boundary: the kernel that ends
        # acquisition has passed. A later one is measured again at the episode's end.
        from .core import run_episode
        from .test_performance_reward import no_infer
        sample, env, clock, calls = Sample(), Environment(), Clock(), []
        sample.metadata['task_id'] = TASK

        async def phase(source, outcomes, **options):
            env.source = source

            async def evaluate(source, metadata):
                calls.append(DEFERRED.get())
                return outcomes.pop(0)
            with patch('examples.tirx_agent.deferred_remeasure.asyncio.sleep', clock.sleep):
                await run_episode(None, sample, Tokenizer(), no_infer, env, evaluate, max_turns=1,
                                  evaluate_final_candidate=True, action_parser=lambda text: ('evaluate', {}),
                                  deferred_remeasure=parse(True), **options)

        await phase(SOURCE, reports([.002]), stop_on_correct=True)
        self.assertEqual((sample.metadata['tirx_termination'], calls, clock.slept), ('first_correct', [False], []))
        self.assertNotIn('tirx_deferred_remeasure', sample.metadata)
        faster = SOURCE + '\n# faster'
        await phase(faster, [BURST, BURST, *reports([.001], faster)],
                    continuation_observation={'phase': 'optimization', 'instruction': 'Optimize'})
        self.assertEqual((calls[1:], clock.slept), ([False, True, True], [120, 300]))
        end = sample.metadata['tirx_deferred_remeasure']
        self.assertEqual((end['horizon_seconds'], end['slept_seconds'], len(end['attempts'])), (2400, 420, 2))
        self.assertEqual(sample.metadata['tirx_performance_score']['median_latency_ms'], .001)

    def test_the_sandbox_step_outlives_the_episode(self):
        from .enroot_environment import STEP_MINUTES, step_minutes
        from .generate import episode_step_seconds
        v12o = {'episode_seconds': 5400, 'episode_clock': 'model', 'episode_wait_cap': 3}
        # 16200 s cap + 2400 s horizon + 1800 s proven allowance + a last CPU gate (600 s, its 1800 s
        # restart and that restart's repeat), then the step's 1800 s margin.
        self.assertEqual(episode_step_seconds(v12o, parse(True)), 24600)
        self.assertEqual(step_minutes(episode_step_seconds(v12o, parse(True))), 440)
        self.assertEqual(episode_step_seconds({'episode_seconds': 2700}, None), 8700)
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
