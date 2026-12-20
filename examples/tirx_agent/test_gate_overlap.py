"""The judge request started beside the CPU gate (checked_evaluator gate_overlap): which result decides the
candidate, how the request is withdrawn, the episode clock, and the per-call slot and per-check gate records."""
import asyncio
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

from . import episode_clock
from .episode_clock import EpisodeClock, GatedClock
from .performance_reward import COMPILER, failure_credit

SOURCE = 'kernel source'
DIGEST = hashlib.sha256(SOURCE.encode()).hexdigest()
PASS = {'correct': True, 'eligible': True, 'numerically_correct': True, 'latency_ms': 1.0, 'baseline_ms': 2.0}
WRONG = {'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'correctness',
         'case': 'random', 'error': 'case random failed'}
HANG = {'correct': False, 'eligible': False, 'numerically_correct': None, 'failure_kind': 'kernel_timeout',
        'phase': 'candidate_run case 1', 'error': 'The kernel did not finish within the time limit.'}
OURS = {'correct': False, 'eligible': False, 'numerically_correct': None, 'failure_kind': 'gpu_worker_cpu_limit',
        'phase': 'trusted_reference', 'error': 'worker CPU limit'}


def item(tool, verdict='clean', kind=None, status='passed', **extra):
    return {'source_sha256': DIGEST, 'tool': tool, 'status': status, 'stage': tool, 'failure_kind': kind,
            'report': {'verdict': verdict, 'findings': [], **extra}}


GATES = {
    'clean': {'synccheck': item('synccheck'), 'racecheck': item('racecheck')},
    'reject': {'racecheck': item('racecheck', 'error', 'checker_findings', 'failed',
                                 summary='racecheck found 1 race')},
    'unfinished': {'synccheck': item('synccheck'),
                   'racecheck': item('racecheck', 'error', 'checker_execution', 'failed')},
    'large': {'synccheck': item('synccheck'),
              'racecheck': item('racecheck', analysis_normalization={'verified_refolded_loops': 2})},
}


class Gate:
    """The CPU gate's run (CheckedEvaluator._run_cpu_gate), finishing when `go` is set."""

    def __init__(self, outcome, seconds=12.0, error=None):
        self.outcome, self.seconds, self.error = outcome, seconds, error
        self.go = asyncio.Event()
        self.started = self.stopped = False

    async def __call__(self, source, stem, escalated=False):
        self.started = True
        try:
            await self.go.wait()
        except asyncio.CancelledError:
            self.stopped = True
            raise
        if self.error is not None:
            raise self.error
        checks = json.loads(json.dumps(GATES[self.outcome]))
        result = subprocess.CompletedProcess([], 0, json.dumps(checks), '')
        result.gate_seconds, result.limit_seconds = self.seconds, 600
        return result


class Judge:
    """CheckedEvaluator.gpu: returns `report` (or raises `error`) when `go` is set."""

    def __init__(self, report=None, error=None):
        self.report, self.error, self.calls = report, error, []
        self.go = asyncio.Event()
        self.cancelled = False

    async def __call__(self, source, metadata, **kwargs):
        self.calls.append(kwargs)
        try:
            await self.go.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        if self.error is not None:
            raise self.error
        return json.loads(json.dumps(self.report))


class Sequence:
    """CheckedEvaluator.gpu answering each call with the next outcome (a report, or an exception raised)."""

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []
        self.go = asyncio.Event()  # DecisionTests.run_case sets it; the answers do not wait for it

    async def __call__(self, source, metadata, **kwargs):
        self.calls.append(kwargs)
        await asyncio.sleep(0)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return json.loads(json.dumps(outcome))


def checked(directory, overlap=True):
    from .checked_evaluator import CheckedEvaluator
    return CheckedEvaluator(Path(directory), 'img', 'http://unused', execution_runtime={'backend': 'docker'},
                            gate_overlap=overlap)


async def settle(rounds=20):
    for _ in range(rounds):
        await asyncio.sleep(0)


class DecisionTests(unittest.IsolatedAsyncioTestCase):
    """Which result decides the candidate, with the judge and the gate replaced."""

    async def run_case(self, gate, judge, order, overlap=True):
        """The report when `order` names which side finishes first ('gate', 'judge' or 'tie')."""
        with tempfile.TemporaryDirectory() as directory:
            evaluator = checked(directory, overlap)
            evaluator._run_cpu_gate = gate
            evaluator.gpu = judge
            call = asyncio.ensure_future(evaluator(SOURCE, {}))
            await settle()
            if order == 'tie':
                gate.go.set()
                judge.go.set()
            else:
                (gate if order == 'gate' else judge).go.set()
                await settle()
                (judge if order == 'gate' else gate).go.set()
            report = await call
            self.evaluator = evaluator
        return report

    async def test_the_switch_off_keeps_the_sequential_order(self):
        for outcome, gpu in (('clean', PASS), ('clean', WRONG), ('reject', PASS), ('unfinished', PASS),
                             ('unfinished', WRONG), ('large', PASS)):
            with self.subTest(outcome=outcome, gpu=gpu.get('failure_kind')):
                gate, judge = Gate(outcome), Judge(gpu)
                judge.go.set()
                report = await self.run_case(gate, judge, 'gate', overlap=False)
                self.assertNotIn('gate_overlap', report)
                expected_calls = {'clean': [{}], 'reject': [], 'unfinished': [{'large_compile': False, 'record_proof': False}],
                                  'large': [{'large_compile': True}]}[outcome]
                self.assertEqual(judge.calls, expected_calls)

    async def test_the_verdicts_match_the_sequential_order_when_the_gate_finishes_first(self):
        from .core import tool_result
        for outcome in ('clean', 'reject', 'unfinished', 'large'):
            for gpu in (PASS, WRONG, HANG, OURS):
                with self.subTest(outcome=outcome, gpu=gpu.get('failure_kind', 'pass')):
                    sequential_judge = Judge(gpu)
                    sequential_judge.go.set()
                    sequential = await self.run_case(Gate(outcome), sequential_judge, 'gate', overlap=False)
                    overlapped = await self.run_case(Gate(outcome), Judge(gpu), 'gate')
                    record = overlapped.pop('gate_overlap')
                    self.assertEqual(overlapped, sequential)
                    self.assertEqual(tool_result(overlapped, 1, None, next_steps='v2', cpu_time=True),
                                     tool_result(sequential, 1, None, next_steps='v2', cpu_time=True))
                    self.assertEqual(record['decided_by'], 'gate_order')

    async def test_gate_rejection_first_withdraws_the_request(self):
        gate, judge = Gate('reject'), Judge(PASS)
        report = await self.run_case(gate, judge, 'gate')
        self.assertEqual((report['failure_kind'], failure_credit(report), report['evaluated_by']),
                         ('checker_findings', -1., 'cpu_gate'))
        self.assertTrue(judge.cancelled)  # still on our side (the build): its task is cancelled
        self.assertEqual((report['gate_overlap']['gpu'], report['gate_overlap']['gpu_outcome']), ('withdrawn', 'withdrawn'))

    async def test_a_decisive_judge_failure_first_is_the_verdict_and_stops_the_gate(self):
        from .core import tool_result
        for outcome in ('clean', 'reject', 'unfinished', 'large'):
            with self.subTest(outcome=outcome):
                gate, judge = Gate(outcome), Judge(WRONG)
                report = await self.run_case(gate, judge, 'judge')
                self.assertTrue(gate.stopped)
                self.assertEqual((report['failure_kind'], failure_credit(report), report['evaluated_by']),
                                 ('correctness', -1., 'gpu'))
                self.assertEqual(report['gate_overlap']['decided_by'], 'judge_first')
                self.assertTrue(report['gate_overlap']['gate_stopped'])
                self.assertNotIn('cpu_checks', report)
                self.assertEqual(judge.calls, [{'large_compile': False, 'record_proof': False}])
                # Shown as any GPU failure.
                plain = {**WRONG, 'evaluated_by': 'gpu'}
                self.assertEqual(tool_result(report, 1, None, next_steps='v2'), tool_result(plain, 1, None, next_steps='v2'))

    async def test_the_gpu_first_report_is_written(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator = checked(directory)
            gate, judge = Gate('clean'), Judge(WRONG)
            evaluator._run_cpu_gate, evaluator.gpu = gate, judge
            call = asyncio.ensure_future(evaluator(SOURCE, {}))
            await settle()
            judge.go.set()
            report = await call
            written = json.loads((Path(directory) / 'preflight-001.json').read_text())
        self.assertEqual((written['failure_kind'], written['gate_overlap']['decided_by']), ('correctness', 'judge_first'))
        self.assertEqual(report['sha256'], DIGEST)

    async def test_a_gate_rejection_after_the_judge_passed_is_the_gate_s(self):
        gate, judge = Gate('reject'), Judge(PASS)
        report = await self.run_case(gate, judge, 'judge')
        self.assertEqual((report['failure_kind'], failure_credit(report)), ('checker_findings', -1.))
        self.assertEqual((report['gate_overlap']['gpu'], report['gate_overlap']['gpu_outcome']), ('discarded', 'correct'))

    async def test_a_tie_goes_to_the_gate(self):
        gate, judge = Gate('reject'), Judge(WRONG)
        report = await self.run_case(gate, judge, 'tie')
        self.assertEqual(report['failure_kind'], 'checker_findings')
        self.assertEqual(report['gate_overlap']['decided_by'], 'gate_order')

    async def test_both_pass(self):
        gate, judge = Gate('clean'), Judge(PASS)
        report = await self.run_case(gate, judge, 'judge')
        self.assertEqual((report['correct'], report['evaluated_by'], sorted(report['cpu_checks'])),
                         (True, 'gpu', ['racecheck', 'synccheck']))
        self.assertEqual(report['gate_overlap']['gpu'], 'used')
        self.assertIn(DIGEST, self.evaluator.cpu_cache)

    async def test_an_undecisive_judge_result_first_waits_for_the_gate(self):
        # kernel_timeout: a limit, which large_compile may raise; an ungraded outcome of ours; a pass.
        for gpu in (HANG, OURS, PASS):
            with self.subTest(gpu=gpu.get('failure_kind', 'pass')):
                gate, judge = Gate('clean'), Judge(gpu)
                report = await self.run_case(gate, judge, 'judge')
                self.assertFalse(gate.stopped)
                self.assertEqual(report['failure_kind'] if not gpu['correct'] else 'pass',
                                 gpu.get('failure_kind', 'pass'))
                self.assertIn('cpu_checks', report)
                self.assertEqual(len(judge.calls), 1)

    async def test_large_compile_repeats_a_result_a_larger_limit_could_change(self):
        for gpu, calls in ((HANG, 2), (OURS, 2), (PASS, 1), (WRONG, 1)):
            with self.subTest(gpu=gpu.get('failure_kind', 'pass')):
                gate, judge = Gate('large'), Judge(gpu)
                judge.go.set()
                report = await self.run_case(gate, judge, 'gate')
                self.assertEqual(len(judge.calls), calls)
                if calls == 2:
                    self.assertEqual(judge.calls[1], {'large_compile': True})
                    self.assertEqual(report['gate_overlap']['gpu'], 'repeated_large_compile')

    async def test_large_compile_withdraws_an_unfinished_request_and_repeats_it(self):
        gate, judge = Gate('large'), Judge(PASS)
        with tempfile.TemporaryDirectory() as directory:
            evaluator = checked(directory)
            evaluator._run_cpu_gate, evaluator.gpu = gate, judge
            call = asyncio.ensure_future(evaluator(SOURCE, {}))
            await settle()
            gate.go.set()
            await settle()
            judge.go.set()  # the repeat's (the first was cancelled in our build)
            report = await call
        self.assertTrue(judge.cancelled)
        self.assertEqual(judge.calls, [{'large_compile': False, 'record_proof': False}, {'large_compile': True}])
        self.assertTrue(report['correct'])

    async def test_an_unfinished_gate_with_a_judge_pass_stays_ungraded(self):
        gate, judge = Gate('unfinished'), Judge(PASS)
        report = await self.run_case(gate, judge, 'judge')
        self.assertEqual((report['failure_kind'], report['correct'], failure_credit(report)),
                         ('checker_execution', False, None))
        self.assertTrue(report['gpu_unchecked_pass']['correct'])

    async def test_a_judge_infrastructure_error_waits_for_the_gate(self):
        from .kcoral_evaluator import JUDGE_BUSY, EvaluationInfrastructureError
        # Rejected: the request's error does not matter, as in the sequential order (no request then).
        error = EvaluationInfrastructureError(JUDGE_BUSY)
        error.submitted_at = time.monotonic()
        report = await self.run_case(Gate('reject'), Judge(error=error), 'judge')
        self.assertEqual(report['failure_kind'], 'checker_findings')
        self.assertEqual(report['gate_overlap']['gpu_outcome'], 'raised EvaluationInfrastructureError')
        # Cleared, or unfinished: the early error is stale; the request is made afresh after the gate's
        # verdict, as the sequential order makes it then, and that request's own outcome is the answer.
        for outcome, fresh_calls in (('clean', [{}]), ('unfinished', [{'large_compile': False, 'record_proof': False}])):
            for fresh in (PASS, 'error'):
                with self.subTest(outcome=outcome, fresh=fresh if fresh == 'error' else 'pass'):
                    early_error = EvaluationInfrastructureError('judge silent')
                    later_error = EvaluationInfrastructureError(JUDGE_BUSY)
                    judge = Sequence([early_error, later_error if fresh == 'error' else PASS])
                    clock = EpisodeClock(1000, 2000)
                    token = episode_clock.CLOCK.set(clock)
                    try:
                        with tempfile.TemporaryDirectory() as directory:
                            evaluator = checked(directory)
                            gate = Gate(outcome)
                            evaluator._run_cpu_gate, evaluator.gpu = gate, judge
                            call = asyncio.ensure_future(evaluator(SOURCE, {}))
                            await settle()
                            gate.go.set()
                            if fresh == 'error':
                                with self.assertRaises(EvaluationInfrastructureError) as caught:
                                    await call
                                self.assertIs(caught.exception, later_error)  # the fresh request's error
                                continue
                            report = await call
                    finally:
                        episode_clock.CLOCK.reset(token)
                    self.assertEqual(judge.calls, [{'large_compile': False, 'record_proof': False}, *fresh_calls])
                    self.assertEqual((report['gate_overlap']['gpu'], report['gate_overlap']['gpu_outcome']),
                                     ('repeated_after_error', 'raised EvaluationInfrastructureError'))
                    if outcome == 'clean':
                        self.assertTrue(report['correct'])
                    else:
                        self.assertEqual((report['correct'], report['gpu_unchecked_pass']['correct']), (False, True))

    async def test_the_episode_cap_reached_by_the_early_request_is_raised(self):
        judge = Sequence([episode_clock.WaitCapExceeded('cap'), PASS])
        with self.assertRaises(episode_clock.WaitCapExceeded):
            await self.run_case(Gate('clean'), judge, 'gate')
        self.assertEqual(len(judge.calls), 1)

    async def test_a_gate_infrastructure_error_raises_and_withdraws_the_request(self):
        from .environment import SandboxInfrastructureError
        gate = Gate('clean', error=SandboxInfrastructureError('CPU evaluation sandbox could not start'))
        judge = Judge(PASS)
        with self.assertRaises(SandboxInfrastructureError):
            await self.run_case(gate, judge, 'gate')
        self.assertTrue(judge.cancelled)


class GatedClockTests(unittest.TestCase):
    def clock(self):
        now = mock.Mock(return_value=0.0)
        parent = EpisodeClock(1000, 2000, now=now)
        return now, parent, GatedClock(parent)

    def test_waits_before_the_gate_s_verdict_are_the_gate_s_time(self):
        now, parent, gated = self.clock()
        now.return_value = 50.0
        gated.exclude('judge_slot', 50)  # all while the gate ran
        self.assertEqual(parent.excluded_seconds(), 0)
        gated.open()  # the verdict at 50
        now.return_value = 80.0
        gated.exclude('judge_slot', 60)  # waited 20..80: only 50..80 is left out
        gated.exclude('judge_queue', 10)  # 70..80
        self.assertEqual(dict(parent.waits), {'judge_slot': 30, 'judge_queue': 10})
        self.assertEqual(parent.model_seconds(), 40)

    def test_the_charge_is_never_above_the_sequential_order(self):
        # Gate G, then (sequentially) a slot wait W and a judge run R: the model pays G + R. Overlapped, the
        # wait starts with the gate; the charge is G + the run after the gate, for any G, W and R.
        for gate in (10, 40, 90):
            for wait in (0, 20, 60, 120):
                for run in (5, 30):
                    now, parent, gated = self.clock()
                    if wait >= gate:  # the slot comes after the verdict
                        now.return_value = gate
                        gated.open()
                        now.return_value = wait
                        gated.exclude('judge_slot', wait)
                        now.return_value = wait + run
                    else:  # the slot comes during the gate; the run may outlast it
                        now.return_value = wait
                        gated.exclude('judge_slot', wait)
                        now.return_value = max(gate, wait + run)
                        gated.open()
                    with self.subTest(gate=gate, wait=wait, run=run):
                        self.assertLessEqual(parent.model_seconds(), gate + run)
                        self.assertGreaterEqual(parent.model_seconds(), gate)

    def test_frozen_waits_are_left_to_the_caller_and_the_cap_is_checked_only_when_open(self):
        now, parent, gated = self.clock()
        now.return_value = 2500.0  # past the cap
        gated.check_cap()  # the gate is running: the sequential order would not be waiting yet
        gated.open()
        with self.assertRaises(episode_clock.WaitCapExceeded):
            gated.check_cap()
        now2, parent2, gated2 = self.clock()
        gated2.open()
        gated2.freeze()
        now2.return_value = 10.0
        gated2.exclude('judge_slot', 10)
        self.assertEqual(parent2.excluded_seconds(), 0)

    def test_exclude_since_through_the_gated_clock(self):
        now, parent, gated = self.clock()
        mark = gated.mark()  # an attempt starts at 0, while the gate runs
        now.return_value = 30.0
        gated.exclude('judge_slot', 30)  # its slot wait, all before the verdict
        now.return_value = 40.0
        gated.open()
        now.return_value = 70.0
        gated.exclude_since('judge_infra_failure', mark)  # failed for a reason of ours at 70
        self.assertEqual(dict(parent.waits), {'judge_infra_failure': 30})  # 40..70, after the verdict


class OverlapClockTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_model_pays_the_gate_and_the_run_after_it(self):
        # The gate takes 0.3 s; the request waits 0.4 s for a slot from the start, then runs 0.2 s. The model
        # pays the gate (0.3 s) and the run (0.2 s), and none of the 0.1 s of slot wait after the verdict.
        class TimedJudge(Judge):
            async def __call__(self, source, metadata, **kwargs):
                self.calls.append(kwargs)
                await asyncio.sleep(.4)
                episode_clock.exclude('judge_slot', .4)
                await asyncio.sleep(.2)
                return dict(PASS)

        class TimedGate(Gate):
            async def __call__(self, source, stem, escalated=False):
                await asyncio.sleep(.3)
                return await Gate.__call__(self, source, stem, escalated)

        clock = EpisodeClock(1000, 2000)
        token = episode_clock.CLOCK.set(clock)
        try:
            with tempfile.TemporaryDirectory() as directory:
                evaluator = checked(directory)
                gate = TimedGate('clean')
                gate.go.set()
                evaluator._run_cpu_gate, evaluator.gpu = gate, TimedJudge()
                report = await evaluator(SOURCE, {})
        finally:
            episode_clock.CLOCK.reset(token)
        self.assertTrue(report['correct'])
        self.assertAlmostEqual(clock.real_seconds(), .6, delta=.1)
        self.assertAlmostEqual(clock.waits['judge_slot'], .1, delta=.06)
        self.assertAlmostEqual(clock.model_seconds(), .5, delta=.08)  # sequentially: 0.3 + 0.2

    async def test_the_time_to_end_an_unused_request_is_not_the_model_s(self):
        class SlowJudge(Judge):
            async def __call__(self, source, metadata, **kwargs):
                from .kcoral_evaluator import WITHDRAWAL
                WITHDRAWAL.get().phase = 'measure'  # a measure already sent: it is waited out
                await asyncio.sleep(.5)
                return dict(PASS)

        clock = EpisodeClock(1000, 2000)
        token = episode_clock.CLOCK.set(clock)
        try:
            with tempfile.TemporaryDirectory() as directory:
                evaluator = checked(directory)
                gate = Gate('reject')
                gate.go.set()
                evaluator._run_cpu_gate, evaluator.gpu = gate, SlowJudge()
                report = await evaluator(SOURCE, {})
        finally:
            episode_clock.CLOCK.reset(token)
        self.assertEqual(report['failure_kind'], 'checker_findings')
        self.assertEqual(report['gate_overlap']['gpu'], 'discarded')
        self.assertAlmostEqual(clock.waits['gate_overlap'], .5, delta=.08)
        self.assertLess(clock.model_seconds(), .08)


def ready_build(files):
    artifacts = {'prepare.json': b'{"identity": {}}', 'reference.so': b'reference', 'candidate.so': b'candidate'}
    return {'exit_code': 0, 'timed_out': False, 'truncated': False, 'stdout': '{"prepared": true}\n', 'stderr': '',
            'artifacts': dict(artifacts),
            'artifact_sha256': {k: hashlib.sha256(v).hexdigest() for k, v in artifacts.items()},
            'source_hashes': {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()},
            'worker_cpu_seconds': {'user': 5.0, 'system': .5}, 'wall_seconds': 7.0, 'large_compile': False}


class JudgeQueueTests(unittest.IsolatedAsyncioTestCase):
    """The real judge client (kcoral_slot, the withdrawal, the measure thread) with a fake service."""

    def setUp(self):
        self.runtime = tempfile.TemporaryDirectory()
        self.environment = mock.patch.dict(os.environ, {'TIRX_RL_RUNTIME': self.runtime.name})
        self.environment.start()
        self.sent, self.release = threading.Event(), threading.Event()

    def tearDown(self):
        self.release.set()
        self.environment.stop()
        self.runtime.cleanup()

    @contextlib.contextmanager
    def slots_held(self):
        from .kcoral_evaluator import KCORAL_MAX_IN_FLIGHT
        handles = []
        for index in range(KCORAL_MAX_IN_FLIGHT):
            handle = open(os.path.join(self.runtime.name, f'kcoral-slot-{index}.lock'), 'a')
            fcntl.flock(handle, fcntl.LOCK_EX)
            handles.append(handle)
        try:
            yield handles
        finally:
            for handle in handles:
                handle.close()

    def queued(self):
        tickets = os.path.join(self.runtime.name, 'kcoral-tickets')
        return os.path.isdir(tickets) and any(not name.startswith('.') for name in os.listdir(tickets))

    def service(self, gpu, report):
        """A fake judge Client whose execute waits for `release`, and the patches around it."""
        from dataclasses import make_dataclass
        from . import kcoral_evaluator as module
        judge_files = {**gpu.files, 'kernel.py': SOURCE, module.LAUNCHER: gpu.launcher,
                       **({module.STAGED: gpu.staged} if gpu.staged else {})}
        envelope = {'exit_code': 0, 'stdout': json.dumps({**report, 'sha256': DIGEST, 'task_id': gpu.task_id,
                                                          'reference_sha256': gpu.hashes[gpu.reference_name],
                                                          'compiler_version': COMPILER if report.get('correct') else None}),
                    'stderr': '', 'source_hashes': {k: hashlib.sha256(v.encode()).hexdigest() for k, v in judge_files.items()},
                    'device_uuid': gpu.expected_device_uuid, 'isolation': 'test', 'marks': {'go': 1.0, 'measure': [1.0, 3.0]},
                    'artifact_sha256': ready_build({})['artifact_sha256']}
        Result = make_dataclass('Result', ['status', 'results', 'request_id', 'error'])
        client = mock.MagicMock()
        client.__enter__.return_value = client

        def execute(*args, **kwargs):
            self.sent.set()
            self.release.wait(10)
            return Result('COMPLETED', {'evaluation': envelope}, 'req', None)
        client.execute.side_effect = execute

        async def build(runtime, image, task, files, entry, *, large_compile=False, log_dir=None):
            return ready_build(files)
        stack = contextlib.ExitStack()
        Client = stack.enter_context(mock.patch.object(module, 'Client', return_value=client))
        stack.enter_context(mock.patch.object(module, 'check_judge', return_value={'instance_id': 'test'}))
        stack.enter_context(mock.patch.object(module, 'judge_silent', return_value=False))
        stack.enter_context(mock.patch.object(module, 'build_judge_artifacts', side_effect=build))
        return stack, client, Client

    async def wait_for(self, condition, call, seconds=5):
        deadline = time.monotonic() + seconds
        while not condition():
            if call.done():
                call.result()  # raises the evaluation's error
                self.fail('the evaluation ended first')
            self.assertLess(time.monotonic(), deadline, 'timed out')
            await asyncio.sleep(.02)

    async def test_a_gate_rejection_before_a_slot_withdraws_the_request_and_sends_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator = checked(directory)
            gate = Gate('reject')
            evaluator._run_cpu_gate = gate
            stack, client, Client = self.service(evaluator.gpu, PASS)
            with stack, self.slots_held():
                call = asyncio.ensure_future(evaluator(SOURCE, {'task_id': evaluator.gpu.task_id}))
                await self.wait_for(self.queued, call)  # the request waits in our client queue
                gate.go.set()
                report = await call
            slot = json.loads((Path(directory) / 'gpu' / 'evaluation-001.slot.json').read_text())
        self.assertEqual((report['failure_kind'], failure_credit(report)), ('checker_findings', -1.))
        self.assertEqual(report['gate_overlap']['gpu_outcome'], 'withdrawn')
        Client.assert_not_called()
        client.execute.assert_not_called()
        self.assertFalse(self.queued())  # it left the queue
        self.assertEqual((slot['acquired'], slot['kind'], slot['class'], slot['error'][:16]),
                         (False, 'evaluate', 'arm', 'RequestCancelled'))
        self.assertGreater(slot['wait_seconds'], 0)

    async def test_a_gate_pass_before_a_slot_lets_the_request_go_on(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator = checked(directory)
            gate = Gate('clean')
            evaluator._run_cpu_gate = gate
            stack, client, _ = self.service(evaluator.gpu, PASS)
            self.release.set()
            with stack:
                with self.slots_held():
                    call = asyncio.ensure_future(evaluator(SOURCE, {'task_id': evaluator.gpu.task_id}))
                    await self.wait_for(self.queued, call)
                    gate.go.set()
                    await asyncio.sleep(.3)
                    self.assertFalse(self.sent.is_set())
                report = await call  # the slots are free again
        self.assertEqual((report['correct'], report['evaluated_by']), (True, 'gpu'))
        self.assertEqual(report['gate_overlap']['gpu'], 'used')
        self.assertEqual(report['judge_slot']['acquired'], True)
        self.assertGreater(report['judge_slot']['wait_seconds'], .3)
        self.assertEqual([w['attempt'] for w in report['judge_slot_waits']], ['evaluation-001'])

    async def test_a_slot_before_the_gate_runs_the_measure_beside_it(self):
        for gate_outcome, judge_report, expected in (('reject', PASS, 'checker_findings'),
                                                     ('clean', WRONG, 'correctness'),
                                                     ('clean', PASS, None)):
            with self.subTest(gate=gate_outcome, judge=judge_report.get('failure_kind', 'pass')):
                self.sent.clear()
                self.release.clear()
                with tempfile.TemporaryDirectory() as directory:
                    evaluator = checked(directory)
                    gate = Gate(gate_outcome)
                    evaluator._run_cpu_gate = gate
                    stack, client, _ = self.service(evaluator.gpu, judge_report)
                    with stack:
                        call = asyncio.ensure_future(evaluator(SOURCE, {'task_id': evaluator.gpu.task_id}))
                        await self.wait_for(self.sent.is_set, call)  # the measure runs while the gate does
                        self.assertTrue(gate.started)
                        if gate_outcome == 'reject':
                            gate.go.set()  # the gate rejects while the measure runs: waited out, not used
                            await asyncio.sleep(.2)
                            self.assertFalse(call.done())
                            self.release.set()
                        else:
                            self.release.set()
                            await asyncio.sleep(.2)
                            gate.go.set()
                        report = await call
                    self.assertEqual(report.get('failure_kind'), expected)
                    if gate_outcome == 'reject':
                        self.assertEqual(report['gate_overlap']['gpu'], 'discarded')
                        self.assertGreater(report['gate_overlap']['withdraw_seconds'], .15)
                    elif judge_report is WRONG:
                        self.assertEqual(report['gate_overlap']['decided_by'], 'judge_first')
                        self.assertTrue(gate.stopped)
                    else:
                        self.assertTrue(report['correct'])
                        # The gate cleared the bytes after the measure: they are proven as in the sequential order.
                        self.assertIn(DIGEST, evaluator.gpu.proven)


    async def test_an_early_pass_used_under_large_compile_proves_the_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator = checked(directory)
            gate = Gate('large')
            evaluator._run_cpu_gate = gate
            stack, client, _ = self.service(evaluator.gpu, PASS)
            self.release.set()
            with stack:
                call = asyncio.ensure_future(evaluator(SOURCE, {'task_id': evaluator.gpu.task_id}))
                await self.wait_for(lambda: evaluator.gpu.count and client.execute.call_count, call)
                await asyncio.sleep(.2)  # the early pass is back before the gate asks for large_compile
                gate.go.set()
                report = await call
        self.assertTrue(report['correct'])
        self.assertEqual(report['gate_overlap']['gpu'], 'used')
        self.assertEqual(client.execute.call_count, 1)
        # As the sequential order's large_compile request would: the bytes are proven (PROVEN_K).
        self.assertEqual(evaluator.gpu.proven[DIGEST]['measured_in'], 'evaluation-001')

    def free(self):
        """Whether every slot (and, with the audit class, its token) can be taken now."""
        from .kcoral_evaluator import KCORAL_MAX_IN_FLIGHT
        handles = []
        try:
            for name in [f'kcoral-slot-{i}.lock' for i in range(KCORAL_MAX_IN_FLIGHT)] + ['kcoral-class-audit-0.lock']:
                handle = open(os.path.join(self.runtime.name, name), 'a')
                handles.append(handle)
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        finally:
            for handle in handles:
                handle.close()

    def leftover_tasks(self):
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]

    async def test_cancelling_the_evaluation_mid_overlap_leaks_no_slot_token_or_task(self):
        with mock.patch.dict(os.environ, {'TIRX_SLOT_CLASS': 'audit'}):
            # Queued for a slot (holding the audit class's token) while the gate runs.
            with tempfile.TemporaryDirectory() as directory:
                evaluator = checked(directory)
                gate = Gate('clean')
                evaluator._run_cpu_gate = gate
                stack, client, Client = self.service(evaluator.gpu, PASS)
                with stack, self.slots_held():
                    call = asyncio.ensure_future(evaluator(SOURCE, {'task_id': evaluator.gpu.task_id}))
                    await self.wait_for(self.queued, call)
                    call.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await call
                    self.assertTrue(gate.stopped)
                    self.assertFalse(self.queued())
                    Client.assert_not_called()
                self.assertTrue(self.free())
                self.assertEqual(self.leftover_tasks(), [])
            # A measure already sent: it is waited out, then its slot and token are free.
            self.sent.clear()
            self.release.clear()
            with tempfile.TemporaryDirectory() as directory:
                evaluator = checked(directory)
                gate = Gate('clean')
                evaluator._run_cpu_gate = gate
                stack, client, _ = self.service(evaluator.gpu, PASS)
                with stack:
                    call = asyncio.ensure_future(evaluator(SOURCE, {'task_id': evaluator.gpu.task_id}))
                    await self.wait_for(self.sent.is_set, call)
                    call.cancel()
                    await asyncio.sleep(.2)
                    self.assertFalse(call.done())  # the measure's thread holds the slot: waited out
                    self.release.set()
                    with self.assertRaises(asyncio.CancelledError):
                        await call
                self.assertTrue(gate.stopped)
                self.assertTrue(self.free())
                self.assertEqual(self.leftover_tasks(), [])


class SandboxQueueCancelTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_sandbox_cancelled_while_srun_waits_leaves_its_wait_out_of_the_clock(self):
        # A gate stopped by a judge verdict that came first, while its step still waited for the allocation's
        # CPUs: the wait was recorded nowhere before (the worker's ready line never came).
        from .enroot_environment import EnrootEnvironment

        class Pending:
            returncode = None

            def __init__(self):
                self.stdin = mock.Mock()
                self.stdin.drain = mock.AsyncMock()
                self.stdout = mock.Mock()
                self.stdout.readline = lambda: asyncio.Event().wait()  # srun pending: no ready line

            async def wait(self):
                self.returncode = 0
                return 0

        clock = EpisodeClock(1000, 2000)
        token = episode_clock.CLOCK.set(clock)
        try:
            with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), \
                    mock.patch('asyncio.create_subprocess_exec', new=mock.AsyncMock(return_value=Pending())):
                runtime = {'validated': True, 'runtime_id': 'test', 'python': 'python', 'state_directory': directory,
                           'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/rootfs'}}}
                entering = asyncio.ensure_future(EnrootEnvironment('img', task='gemm', runtime=runtime).__aenter__())
                await asyncio.sleep(.3)
                entering.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await entering
        finally:
            episode_clock.CLOCK.reset(token)
        self.assertAlmostEqual(clock.waits['sandbox_queue'], clock.real_seconds(), delta=.05)
        self.assertGreaterEqual(clock.waits['sandbox_queue'], .3)
        self.assertLess(clock.model_seconds(), .05)


class ClassTokenWithdrawalTests(unittest.TestCase):
    def test_a_capped_class_token_wait_can_be_withdrawn(self):
        from .kcoral_evaluator import RequestCancelled, kcoral_slot
        with tempfile.TemporaryDirectory() as runtime, \
                mock.patch.dict(os.environ, {'TIRX_RL_RUNTIME': runtime, 'TIRX_SLOT_CLASS': 'audit'}):
            with kcoral_slot(.01):  # holds the audit class's only token
                cancelled, timing = threading.Event(), {}
                threading.Timer(.2, cancelled.set).start()
                with self.assertRaises(RequestCancelled):
                    with kcoral_slot(.01, timing=timing, cancelled=cancelled):
                        pass
        self.assertEqual(timing['slot_class'], 'audit')
        self.assertGreaterEqual(timing['slot_wait_seconds'], .15)


if __name__ == '__main__':
    unittest.main()
