"""Judge resilience: no-verdict retries, timeout attribution, the baseline drift guard and SIGTERM
cleanup, with mocked kcoral responses. python3 -m unittest examples.tirx_agent.test_judge_resilience"""
import asyncio
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from dataclasses import make_dataclass
from unittest.mock import MagicMock, patch

from kcoral.errors import KCoralError, TransportError

from . import kcoral_evaluator as module
from .core import GPU_TIMEOUT, run_episode, tool_result
from .generate import evaluate_with_retries, judge_backoff
from .kcoral_evaluator import (JUDGE_BASELINE_DRIFT, JUDGE_EXECUTION_TIMEOUT, JUDGE_LEASE, JUDGE_LEFTOVER,
                               JUDGE_STALLED, JUDGE_TIMEOUT_UNCONFIRMED, JUDGE_UNAVAILABLE, KCORAL_MAX_IN_FLIGHT,
                               EvaluationInfrastructureError, _try_slot, no_verdict_condition, timeout_attribution)
from . import performance_reward
from .performance_reward import BASELINE_DRIFT_CALIBRATION, CALIBRATION, baseline_drift, calibration_spread
from .test_b200 import DIGESTS, judge_hashes, make_evaluator, ready_build
from .test_core import Environment, Sample, Tokenizer

ROOT = Path(__file__).resolve().parents[2]
Result = make_dataclass('Result', ['status', 'results', 'request_id', 'lease_wait_ms', 'lease_held_ms'])
Failed = make_dataclass('Failed', ['status', 'results', 'request_id', 'error', 'lease_wait_ms', 'lease_held_ms'])
HEALTH = {'status': 'ok', 'versions': {'tvm_tirx': '0.1.0'}, 'target': {'arch': 'sm_100a'}, 'instance_id': 'test'}
HANG = {'kind': 'engine', 'message': "TimeoutExpired: Command '['/usr/bin/bwrap']' timed out after 120 seconds"}


def setUpModule():
    global SLOTS, ENVIRONMENT
    SLOTS = tempfile.TemporaryDirectory()
    ENVIRONMENT = patch.dict('os.environ', {'TIRX_RL_RUNTIME': SLOTS.name})
    ENVIRONMENT.start()


def tearDownModule():
    ENVIRONMENT.stop()
    SLOTS.cleanup()


class Clock:
    """A fake monotonic clock that only the fake sleep advances."""
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def all_slots_free():
    held = [_try_slot(os.environ['TIRX_RL_RUNTIME']) for _ in range(KCORAL_MAX_IN_FLIGHT)]
    try:
        return all(held)
    finally:
        for taken in held:
            if taken:
                taken[1].close()


class JudgeHarness:
    """A KcoralEvaluator on a mocked kcoral client: execute() returns or raises `outcomes` in order;
    an outcome 'pass' is a passing report (baseline_ms from `baseline`)."""
    def __init__(self, directory, outcomes, *, baseline=None, health=None, **kwargs):
        self.evaluator = make_evaluator(directory, **kwargs)
        self.outcomes = list(outcomes)
        self.baseline = baseline
        self.client = MagicMock()
        self.client.__enter__.return_value = self.client
        self.client.health.side_effect = health or (lambda: HEALTH)
        self.client.execute.side_effect = self.execute

    def passing(self, program):
        files = next(i for i in program.instructions if i['op'] == 'run')['args'][0]
        source = files['kernel.py']
        evaluator = self.evaluator
        report = {'sha256': hashlib.sha256(source.encode()).hexdigest(), 'task_id': evaluator.task_id,
                  'reference_sha256': evaluator.hashes[evaluator.reference_name], 'compiler_version': '0.1.0',
                  'correct': True, 'eligible': True, 'numerically_correct': True, 'latency_ms': 0.02,
                  'baseline': 'trusted TIRx native_reference.py',
                  'baseline_ms': self.baseline or CALIBRATION[evaluator.task_id][0]}
        envelope = {'exit_code': 0, 'stdout': json.dumps(report), 'stderr': '', 'isolation': 'test',
                    'device_uuid': evaluator.expected_device_uuid, 'source_hashes': judge_hashes(evaluator, source),
                    'artifact_sha256': DIGESTS, 'worker_step': 'measure'}
        return Result('COMPLETED', {'evaluation': envelope}, f'request-{self.client.execute.call_count}', 100., 9000.)

    def execute(self, program, **kwargs):
        outcome = self.outcomes.pop(0)
        if outcome == 'pass':
            return self.passing(program)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def checked(self, source, metadata):
        return await self.evaluator(source, metadata)

    def run(self, clock=None, sleep=None, **kwargs):
        clock = clock or Clock()

        async def fake_build(runtime, image, task, files, entry, *, large_compile=False, log_dir=None):
            return ready_build(files)

        async def go():
            return await evaluate_with_retries(self.checked, 'candidate', {'task_id': self.evaluator.task_id},
                                               name='episode', sleep=sleep or clock.sleep, clock=clock, **kwargs)
        with patch.object(module, 'Client', return_value=self.client), \
                patch.object(module, 'build_judge_artifacts', side_effect=fake_build):
            return asyncio.run(go())


class NoVerdictRetryTests(unittest.TestCase):
    def test_no_verdict_errors_are_retried_then_succeed(self):
        for failure in (KCoralError(504, 'execution timed out'), KCoralError(499, 'client closed request'),
                        KCoralError(502, 'bad gateway'), KCoralError(503, 'no worker slot'),
                        TransportError('Server disconnected without sending a response.'),
                        KCoralError(500, 'program left background processes running'),
                        Failed('FAILED', {}, 'r', {'kind': 'engine', 'message': 'program left background processes running'}, None, None),
                        Failed('FAILED', {}, 'r', {'kind': 'engine', 'message': 'GPU lease wait timed out'}, None, None)):
            with self.subTest(failure=repr(failure)), tempfile.TemporaryDirectory() as root:
                harness = JudgeHarness(root, [failure, 'pass'])
                clock, excluded = Clock(), []
                with contextlib.redirect_stdout(io.StringIO()):
                    report = harness.run(clock, on_retried=excluded.append)
                self.assertTrue(report['correct'])
                self.assertEqual(harness.client.execute.call_count, 2)
                self.assertEqual(len(clock.sleeps), 1)
                # The episode's clock excludes the failed attempt and the backoff.
                self.assertEqual(len(excluded), 1)
                self.assertAlmostEqual(excluded[0], clock.sleeps[0])

    def test_backoff_never_holds_a_kcoral_slot(self):
        with tempfile.TemporaryDirectory() as root:
            harness = JudgeHarness(root, [KCoralError(504, 'execution timed out')] * 2 + ['pass'])
            free = []

            async def sleep(seconds):
                free.append(all_slots_free())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(harness.run(sleep=sleep)['correct'])
        self.assertEqual(free, [True, True])

    def test_exhausted_retries_are_an_infrastructure_error(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'PITH_TIRX_JUDGE_ATTEMPTS': '4'}):
            harness = JudgeHarness(root, [KCoralError(504, 'execution timed out')] * 5)
            clock, excluded, log = Clock(), [], io.StringIO()
            with contextlib.redirect_stdout(log), self.assertRaises(EvaluationInfrastructureError) as caught:
                harness.run(clock, on_retried=excluded.append)
            self.assertEqual(harness.client.execute.call_count, 4)
            self.assertTrue(list(Path(root, 'gpu').glob('*.noverdict.json')))
        self.assertEqual(str(caught.exception), JUDGE_STALLED)
        self.assertEqual(len(clock.sleeps), 3)
        self.assertEqual(excluded, [])
        self.assertIn('kcoral gave no verdict in 4 attempts', log.getvalue())
        self.assertIn('dropping the sample as an infrastructure failure', log.getvalue())

    def test_retry_window_caps_the_total_wait(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'PITH_TIRX_JUDGE_WAIT_SECONDS': '20'}):
            harness = JudgeHarness(root, [KCoralError(504, 'execution timed out')] * 5)
            clock = Clock()
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(EvaluationInfrastructureError):
                harness.run(clock, rng=lambda: 1.0)
        # 15 s, then 30 s would start past the 20 s window.
        self.assertEqual(clock.sleeps, [15.0])

    def test_backoff_is_exponential_bounded_and_jittered(self):
        self.assertEqual([judge_backoff(n, lambda: 1.0) for n in (1, 2, 3, 4, 10)], [15, 30, 60, 120, 240])
        self.assertEqual([judge_backoff(n, lambda: 0.0) for n in (1, 2, 10)], [7.5, 15, 120])

    def test_a_verdict_error_is_never_retried(self):
        with tempfile.TemporaryDirectory() as root:
            harness = JudgeHarness(root, [Failed('FAILED', {}, 'r', {'kind': 'engine', 'message': 'worker crashed'},
                                                 None, None)])
            with self.assertRaisesRegex(EvaluationInfrastructureError, 'worker crashed'):
                harness.run()
            self.assertEqual(harness.client.execute.call_count, 1)

    def test_a_transport_error_that_is_a_kcoral_error_is_still_retried(self):
        class Dropped(KCoralError):
            pass

        class Client:
            def execute(self, *args, **kwargs):
                raise Dropped(None, 'connection reset')
        with patch.object(module, 'TransportError', Dropped), self.assertRaises(EvaluationInfrastructureError) as caught:
            module.execute_or_busy(Client(), None, 600)
        self.assertEqual(str(caught.exception), module.JUDGE_DISCONNECTED)

    def test_conditions(self):
        self.assertEqual(no_verdict_condition('anything', 504), JUDGE_EXECUTION_TIMEOUT)
        self.assertEqual(no_verdict_condition('anything', 502), JUDGE_UNAVAILABLE)
        self.assertEqual(no_verdict_condition('Program left background processes running'), JUDGE_LEFTOVER)
        self.assertEqual(no_verdict_condition('could not acquire the GPU lease: busy'), JUDGE_LEASE)
        self.assertIsNone(no_verdict_condition('worker crashed', 500))
        self.assertIsNone(no_verdict_condition('illegal memory access'))


class TimeoutAttributionTests(unittest.TestCase):
    def test_request_timeout_with_room_for_the_kernel_budget_is_the_judge(self):
        self.assertEqual(timeout_attribution('request', large_compile=False), 'judge')
        self.assertEqual(timeout_attribution('request', large_compile=True), 'unknown')
        self.assertEqual(timeout_attribution('request', large_compile=True, lease_held_ms=30_000), 'judge')
        self.assertEqual(timeout_attribution('measure', large_compile=False), 'unknown')
        self.assertEqual(timeout_attribution('measure', large_compile=False, lease_held_ms=5_000), 'judge')
        self.assertEqual(timeout_attribution('measure', large_compile=False, lease_held_ms=121_000), 'unknown')

    def test_genuine_kernel_hang_is_still_reported_to_the_model(self):
        # The kernel held the lease for its whole budget twice and the judge is healthy: the model
        # sees the same gpu_timeout result as before, after one confirming request.
        with tempfile.TemporaryDirectory() as root:
            harness = JudgeHarness(root, [Failed('FAILED', {}, 'r1', HANG, 10., 121_000.),
                                          Failed('FAILED', {}, 'r2', HANG, 10., 121_000.)])
            clock = Clock()
            with contextlib.redirect_stdout(io.StringIO()):
                report = harness.run(clock)
            outcomes = [json.loads(p.read_text())['outcome'] for p in sorted(Path(root, 'gpu').glob('*.timeout.json'))]
        self.assertEqual(report['failure_kind'], 'gpu_timeout')
        self.assertEqual(harness.client.execute.call_count, 2)
        self.assertEqual(outcomes, [JUDGE_TIMEOUT_UNCONFIRMED, 'gpu_timeout'])
        shown = tool_result({**report, 'evaluated_by': 'gpu'}, 3, None)
        self.assertEqual(shown, {'candidate': 3, 'status': 'not_graded', 'stage': 'gpu_run', 'message': GPU_TIMEOUT,
                                 'best': None})

    def test_repeat_timeout_with_an_unhealthy_judge_is_not_blamed_on_the_kernel(self):
        answers = iter([HEALTH, HEALTH, TransportError('refused')] + [HEALTH] * 10)

        def health():
            answer = next(answers)
            if isinstance(answer, BaseException):
                raise answer
            return answer
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'PITH_TIRX_JUDGE_ATTEMPTS': '2'}):
            harness = JudgeHarness(root, [Failed('FAILED', {}, 'r', HANG, None, None)] * 2, health=health)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(EvaluationInfrastructureError) as caught:
                harness.run()
        self.assertEqual(str(caught.exception), JUDGE_STALLED)

    def test_measure_timeout_without_the_lease_for_the_budget_is_never_the_kernel(self):
        with tempfile.TemporaryDirectory() as root:
            harness = JudgeHarness(root, [Failed('FAILED', {}, 'r', HANG, 2_700_000., 4_000.)] * 4)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(EvaluationInfrastructureError) as caught:
                harness.run()
            self.assertFalse(list(Path(root, 'gpu').glob('evaluation-*[0-9].json')))
        self.assertEqual(str(caught.exception), JUDGE_STALLED)
        self.assertEqual(harness.client.execute.call_count, 4)

    def test_judge_stall_then_verdict(self):
        # A timeout attributed to the judge (no lease held for the budget) may be retried into a pass.
        with tempfile.TemporaryDirectory() as root:
            harness = JudgeHarness(root, [Failed('FAILED', {}, 'r', HANG, 600_000., 4_000.), 'pass'])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(harness.run()['correct'])

    def test_intermittent_hang_is_never_retried_into_a_verdict(self):
        # An unattributed timeout, then a pass or a failure: ungraded gpu_timeout, as before the
        # retry existed, with the same model-visible result.
        for second in ('pass', KCoralError(504, 'execution timed out')):
            with self.subTest(second=repr(second)), tempfile.TemporaryDirectory() as root:
                harness = JudgeHarness(root, [Failed('FAILED', {}, 'r1', HANG, 10., 121_000.), second, 'pass'])
                with contextlib.redirect_stdout(io.StringIO()):
                    report = harness.run()
                self.assertEqual(report['failure_kind'], 'gpu_timeout')
                self.assertTrue(report['timeout_rerun']['correct'])
                self.assertEqual(tool_result({**report, 'evaluated_by': 'gpu'}, 1, None)['message'], GPU_TIMEOUT)

    def test_large_compile_gets_a_second_attempt_in_the_window(self):
        # Each attempt takes the whole 895 s large-compile limit; the 900 s window alone would
        # allow only the first.
        clock, calls = Clock(), []

        async def checked(source, metadata):
            calls.append(clock())
            clock.now += 895
            raise EvaluationInfrastructureError(JUDGE_STALLED)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(EvaluationInfrastructureError):
            asyncio.run(evaluate_with_retries(checked, 'candidate', {}, name='episode', sleep=clock.sleep,
                                              clock=clock, rng=lambda: 1.0))
        self.assertEqual(len(calls), 2)


class BaselineDriftTests(unittest.TestCase):
    def test_drift_guard(self):
        with tempfile.TemporaryDirectory() as root:
            expected = CALIBRATION[make_evaluator(root + '/probe').task_id][0]
        for factor, limit, refused in ((1.05, None, False), (0.95, None, False), (1.2, None, True),
                                       (0.8, None, True), (1.05, BASELINE_DRIFT_CALIBRATION, True)):
            with self.subTest(factor=factor, limit=limit), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'PITH_TIRX_JUDGE_ATTEMPTS': '1'}):
                harness = JudgeHarness(root, ['pass'], baseline=expected * factor, baseline_drift=limit)
                with contextlib.redirect_stdout(io.StringIO()):
                    if refused:
                        with self.assertRaises(EvaluationInfrastructureError) as caught:
                            harness.run()
                        self.assertEqual(str(caught.exception), JUDGE_BASELINE_DRIFT)
                        # Kept as evidence, never as the evaluation's report.
                        self.assertTrue(list(Path(root, 'gpu').glob('*.drift.json')))
                        self.assertFalse(list(Path(root, 'gpu').glob('evaluation-*[0-9].json')))
                    else:
                        self.assertTrue(harness.run()['correct'])

    def test_drift_is_retried_like_a_no_verdict_error(self):
        with tempfile.TemporaryDirectory() as root:
            expected = CALIBRATION[make_evaluator(root + '/probe').task_id][0]
            harness = JudgeHarness(root, ['pass', 'pass'], baseline=expected * 1.3)
            original = harness.passing

            def recovered(program):
                harness.baseline = expected if harness.client.execute.call_count > 1 else expected * 1.3
                return original(program)
            harness.passing = recovered
            with contextlib.redirect_stdout(io.StringIO()):
                report = harness.run()
        self.assertTrue(report['correct'])
        self.assertEqual(report['baseline_ms'], expected)

    def test_a_torch_baseline_is_never_pinned(self):
        # Even an entry that recorded a Torch baseline_ms is not guarded: Torch jitter is not drift.
        task = next(iter(performance_reward.HARNESS_CALIBRATION['tasks']))
        entry = {**performance_reward.HARNESS_CALIBRATION['tasks'][task], 'baseline_ms': 1.0}
        with patch.dict(performance_reward.HARNESS_CALIBRATION['tasks'], {task: entry}):
            self.assertIsNone(baseline_drift(task, {'correct': True, 'baseline': 'Torch reference',
                                                    'baseline_ms': 5.0}, 0.1))

    def test_stored_calibrations_pass_the_spread_check(self):
        stored = json.loads((Path(__file__).with_name('testdata') / 'stored-calibrations.json').read_text())
        found = dict(stored['calibrations'])
        # Any calibration result.json present in this checkout too.
        for path in ROOT.glob('artifacts/**/result.json'):
            data = json.loads(path.read_text())
            if isinstance(data, dict) and data.get('triples') and data.get('status') == 'completed':
                found[str(path)] = data['reports']
        for name, reports in found.items():
            with self.subTest(calibration=name):
                spread = calibration_spread(reports)
                self.assertTrue(spread is None or spread <= BASELINE_DRIFT_CALIBRATION, spread)
        # GEMM times the trusted reference kernel (checked); attention a Torch baseline (not).
        self.assertLess(calibration_spread(stored['calibrations']['gemm']), 0.01)
        self.assertIsNone(calibration_spread(stored['calibrations']['attention']))

    def test_spread_check_applies_only_to_the_trusted_reference(self):
        def reports(label, spread):
            return [{'baseline': label, 'baseline_ms': 1.0 * (1 + spread * k)} for k in (-1, 0, 1)]
        # Registry Torch-baseline spreads stored with calibrations in use: never refused.
        for spread in (0.27, 0.64, 0.41, 0.045):
            self.assertIsNone(calibration_spread(reports('Torch reference', spread)))
        self.assertAlmostEqual(calibration_spread(reports('trusted TIRx native_reference.py', 0.05)), 0.05)

    def test_no_pinned_baseline_is_not_guarded(self):
        task = next(iter(CALIBRATION))
        torch = {'correct': True, 'baseline': 'Torch reference', 'baseline_ms': 99.0}
        self.assertIsNone(baseline_drift(task, torch, 0.1))
        self.assertIsNone(baseline_drift(task, {'correct': False}, 0.1))
        drift = baseline_drift(task, {'correct': True, 'baseline': 'trusted', 'baseline_ms': CALIBRATION[task][0] * 1.5}, 0.1)
        self.assertTrue(drift['exceeded'])
        self.assertAlmostEqual(drift['relative'], 0.5)


class TranscriptTests(unittest.IsolatedAsyncioTestCase):
    """Retries are invisible: the model-visible token stream is byte-identical with and without them,
    even when the retries take longer than the episode's wall-clock budget had left."""
    ACTIONS = ['{"name":"run_command","arguments":{"command":"write"}}',
               '{"name":"evaluate","arguments":{}}',
               '{"name":"run_command","arguments":{"command":"write again"}}',
               '{"name":"evaluate","arguments":{}}',
               '{"name":"submit","arguments":{}}']

    async def episode(self, failures):
        sample, env, tokenizer = Sample(), Environment(), Tokenizer()
        actions, requests = list(self.ACTIONS), []
        reports = iter([{'correct': False, 'failure_kind': 'correctness', 'error': 'case 3 differs'},
                        {'correct': True, 'baseline_ms': 2.0, 'latency_ms': 1.0},
                        {'correct': True, 'baseline_ms': 2.0, 'latency_ms': 1.0}])
        pending = list(failures)

        async def infer(ids, remaining):
            requests.append(list(ids))
            tokens = tokenizer.encode(actions.pop(0))
            return {'meta_info': {'output_token_logprobs': [[-0.3, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}}}

        async def checked(source, metadata):
            if pending:
                raise EvaluationInfrastructureError(pending.pop(0), detail='injected')
            return next(reports)
        retried = [0.0]

        def exclude(seconds):
            retried[0] += seconds

        async def evaluate(source, metadata):
            return await evaluate_with_retries(checked, source, metadata, name='episode', on_retried=exclude)
        deadline = time.monotonic() + 0.4
        with patch('examples.tirx_agent.generate.judge_backoff', return_value=0.25), \
                contextlib.redirect_stdout(io.StringIO()):
            await run_episode(None, sample, tokenizer, infer, env, evaluate, max_turns=8, max_context=16384,
                              evaluate_final_candidate=True, include_progress=True,
                              deadline=lambda: deadline + retried[0])
        return sample, requests

    async def test_transcript_is_byte_identical_with_injected_retries(self):
        plain, plain_requests = await self.episode([])
        retried, retried_requests = await self.episode([JUDGE_EXECUTION_TIMEOUT, JUDGE_LEFTOVER, JUDGE_STALLED])
        self.assertEqual(retried_requests, plain_requests)
        self.assertEqual(bytes(retried.tokens), bytes(plain.tokens))
        self.assertEqual(retried.loss_mask, plain.loss_mask)
        self.assertEqual(retried.metadata['tirx_termination'], plain.metadata['tirx_termination'])
        self.assertNotEqual(plain.metadata['tirx_termination'], 'wall_clock')
        self.assertEqual(retried.reward, plain.reward)


EPISODE_SCRIPT = textwrap.dedent('''
    import asyncio, signal, sys, threading
    from examples.tirx_agent import cancellation
    mode, marker = sys.argv[1], sys.argv[2]

    class Sandbox:
        async def __aenter__(self):
            self.proc = await asyncio.create_subprocess_exec('sleep', '60')
            open(marker + '.child', 'w').write(str(self.proc.pid))
            return self

        async def __aexit__(self, kind, error, trace):
            self.proc.terminate()
            await self.proc.wait()
            open(marker + '.closed', 'w').write(kind.__name__ if kind else 'none')

    async def episode(ready):
        release = cancellation.track()
        try:
            async with Sandbox():
                ready.set()
                await asyncio.sleep(60)
        finally:
            release()

    if mode == 'chained':
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    cancellation.install()
    ready = threading.Event()
    if mode == 'main':
        async def main():
            task = asyncio.create_task(episode(ready))
            while not ready.is_set():
                await asyncio.sleep(0.01)
            print('ready', flush=True)
            await task
        asyncio.run(main())
    else:
        loop = asyncio.new_event_loop()
        threading.Thread(target=loop.run_forever, daemon=True).start()
        future = asyncio.run_coroutine_threadsafe(episode(ready), loop)
        ready.wait()
        print('ready', flush=True)
        future.result()
''')


class SigtermCleanupTests(unittest.TestCase):
    def terminate(self, mode):
        with tempfile.TemporaryDirectory() as directory:
            script, marker = Path(directory, 'episode.py'), Path(directory, 'marker')
            script.write_text(EPISODE_SCRIPT)
            process = subprocess.Popen([sys.executable, str(script), mode, str(marker)], stdout=subprocess.PIPE,
                                       text=True, cwd=directory, env={**os.environ, 'PYTHONPATH': str(ROOT)})
            try:
                self.assertEqual(process.stdout.readline().strip(), 'ready')
                process.send_signal(signal.SIGTERM)
                code = process.wait(timeout=20)
            finally:
                if process.poll() is None:
                    process.kill()
                process.stdout.close()
            closed = Path(str(marker) + '.closed').read_text()
            child = int(Path(str(marker) + '.child').read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(child, 0)  # the sandbox's subprocess was stopped and reaped
        return code, closed

    def test_sigterm_closes_sandboxes_of_episodes_on_another_thread(self):
        # As in the rollout actor: the handler is on the main thread, the episodes on a loop thread.
        self.assertEqual(self.terminate('thread'), (-signal.SIGTERM, 'CancelledError'))

    def test_sigterm_closes_sandboxes_of_episodes_on_the_main_loop(self):
        self.assertEqual(self.terminate('main'), (-signal.SIGTERM, 'CancelledError'))

    def test_sigterm_then_runs_the_previous_handler(self):
        # one_step_driver's handler exits 143 (srun's 128 + SIGTERM) after the cleanup.
        self.assertEqual(self.terminate('chained'), (143, 'CancelledError'))


if __name__ == '__main__':
    unittest.main()
