"""Timeout attribution from kcoral's timeout_evidence and our harness's phase lines and watchdog,
with synthetic evidence and fake runtime modules (no GPU).
python3 -m unittest examples.tirx_agent.test_timeout_attribution"""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from dataclasses import make_dataclass
from unittest.mock import MagicMock, patch

from kcoral.errors import KCoralError

from . import kcoral_evaluator as module
from .core import GPU_TIMEOUT, GPU_TIMEOUT_CAUSES, tool_result
from .kcoral_evaluator import (JUDGE_TIMEOUT_UNATTRIBUTED, JUDGE_TIMEOUT_UNCLEAR, JUDGE_TIMEOUT_UNCONFIRMED,
                               RETRYABLE_JUDGE_ERRORS, EvaluationInfrastructureError, accepts_progress_file,
                               evidence_verdict, parse_phase_markers, timeout_evidence, timeout_verdict)
from .test_b200 import LAUNCH
from .test_judge_resilience import HANG, Failed, JudgeHarness

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
Evidenced = make_dataclass('Evidenced', ['status', 'results', 'request_id', 'error', 'lease_wait_ms', 'lease_held_ms',
                                         'timeout_evidence'])


def setUpModule():
    global SLOTS, ENVIRONMENT
    SLOTS = tempfile.TemporaryDirectory()
    ENVIRONMENT = patch.dict('os.environ', {'TIRX_RL_RUNTIME': SLOTS.name})
    ENVIRONMENT.start()


def tearDownModule():
    ENVIRONMENT.stop()
    SLOTS.cleanup()


def load_launcher():
    spec = importlib.util.spec_from_file_location('measure_launcher_under_test', BASE / 'measure_launcher.py')
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    return launcher


def line(phase, **fields):
    return 'TIRX_PHASE ' + json.dumps({'phase': phase, 't': 1.0, 'wall': 1.7e9, **fields})


def watchdog(call='sync', target='candidate', busy=True, state='S'):
    return line('watchdog', event='watchdog', call=call, target=target, stream_busy=busy, main_state=state,
                main_wchan='futex_wait_queue')


def evidence(*, states=('S', 'S'), io=0.0, memory=0.0, phase='running', progress=None, **extra):
    """kcoral's timeout_evidence for a measure stuck at the harness's `progress` lines."""
    lines = [line('imports_done'), line('go', budget=120), line('load', event='enter', target='candidate'),
             line('load', event='exit', target='candidate'), line('launch', event='enter', target='candidate'),
             line('launch', event='exit', target='candidate'), line('sync', event='enter', target='candidate'),
             watchdog()] if progress is None else progress
    found = {'pids': [{'pid': 10 + i, 'ppid': 9 + i, 'comm': 'python3', 'state': s, 'wchan': '0'}
                      for i, s in enumerate(states)],
             'gpu': {'tree_holds_gpu': True, 'utilization': [100, 100, 100]},
             'host': {'io': {'some': {'avg10': io}, 'full': {'avg10': io}},
                      'memory': {'some': {'avg10': memory}, 'full': {'avg10': memory}},
                      'meminfo': {'Dirty': 2048, 'Writeback': 0}},
             'output_tail': {'stdout': '', 'stderr': '', 'progress_file': '\n'.join(lines) + '\n'},
             'lease_wait_ms': 10, 'lease_held_ms': 121_000, 'phase': phase}
    found.update(extra)
    return found


class EvidenceVerdictTests(unittest.TestCase):
    def assert_verdict(self, found, attribution, cause=None):
        verdict = evidence_verdict(found)
        self.assertEqual((verdict['attribution'], verdict['cause']), (attribution, cause), verdict)
        return verdict

    def test_judge_paths(self):
        self.assertIn('folio_wait', self.assert_verdict(
            evidence(states=('S', 'D'), pids=[{'pid': 1, 'comm': 'python3', 'state': 'D',
                                               'wchan': 'folio_wait_bit_common'}]), 'judge')['reasons'][0])
        self.assert_verdict(evidence(states=('S', 'D')), 'judge')
        self.assert_verdict(evidence(io=10.5), 'judge')
        self.assert_verdict(evidence(memory=25), 'judge')
        self.assert_verdict(evidence(host={'io': {'full': 0.0}, 'memory': {'full': 0.0}, 'Writeback': '2097152 kB'}),
                            'judge')
        for phase in ('queued', 'waiting_lease', 'preparing', 'tearing_down'):
            self.assert_verdict(evidence(phase=phase), 'judge')
        # The harness never got past its imports, with the host stalled: still the judge.
        self.assert_verdict(evidence(progress=[line('imports_done')], states=('D',), io=40), 'judge')
        # The harness's own main thread in D state, seen by its watchdog.
        self.assert_verdict(evidence(progress=[line('go'), watchdog(state='D')]), 'judge')
        # Judge signals win over a busy candidate stream.
        self.assert_verdict(evidence(io=50), 'judge')

    def test_kernel_hang_on_the_gpu(self):
        self.assert_verdict(evidence(), 'kernel', 'gpu')
        for call in ('sync', 'timing', 'launch'):
            self.assert_verdict(evidence(progress=[line('go'), watchdog(call=call, busy=True)]), 'kernel', 'gpu')
        # Stream state unknown inside a sync of the candidate: its kernel is what the sync waits on.
        self.assert_verdict(evidence(progress=[line('go'), watchdog(call='sync', busy=None)]), 'kernel', 'gpu')
        # Flat pressure fields are read too; pressure below the limits is normal.
        self.assert_verdict(evidence(host={'io': {'full_avg10': 9.9}, 'memory': {'full_avg10': 0.5}}), 'kernel', 'gpu')

    def test_kernel_hang_on_the_cpu(self):
        self.assert_verdict(evidence(progress=[line('go'), watchdog(call='load', busy=False, state='R')]), 'kernel', 'cpu')
        self.assert_verdict(evidence(progress=[line('go'), watchdog(call='launch', busy=False, state='R')]),
                            'kernel', 'cpu')
        self.assert_verdict(evidence(progress=[line('go'), watchdog(call='load', busy=None, state='R')]), 'kernel', 'cpu')

    def test_unknown(self):
        cases = {
            'the trusted reference was running': evidence(progress=[line('go'), watchdog(target='reference')]),
            'the baseline was being timed': evidence(progress=[line('go'), watchdog(call='timing', target='baseline')]),
            'between calls, in trusted code': evidence(progress=[line('go'), watchdog(call=None, target=None)]),
            'idle stream inside a sync': evidence(progress=[line('go'), watchdog(busy=False)]),
            'launch with unknown stream': evidence(progress=[line('go'), watchdog(call='launch', busy=None)]),
            'no watchdog line': evidence(progress=[line('go'), line('sync', event='enter', target='candidate')]),
            'no phase lines': evidence(progress=[]),
            'no output tail': {k: v for k, v in evidence().items() if k != 'output_tail'},
            'kcoral phase missing': {k: v for k, v in evidence().items() if k != 'phase'},
            'unknown kcoral phase': evidence(phase='finishing'),
        }
        for name, found in cases.items():
            with self.subTest(name):
                self.assert_verdict(found, 'unknown')

    def test_malformed_or_partial_evidence_is_unknown(self):
        cases = {
            'not an object': 'timed out',
            'a list': [1, 2],
            'empty': {},
            'pids missing': {k: v for k, v in evidence().items() if k != 'pids'},
            'pids not a list': evidence(pids={'pid': 1}),
            'pid without state': evidence(pids=[{'pid': 1}]),
            'pid state not text': evidence(pids=[{'pid': 1, 'state': 4}]),
            'host missing': {k: v for k, v in evidence().items() if k != 'host'},
            'io pressure missing': evidence(host={'memory': {'full': {'avg10': 0.0}}}),
            'pressure not a number': evidence(host={'io': {'full': {'avg10': 'high'}}, 'memory': {'full': 0.0}}),
            'garbled phase lines': evidence(progress=['TIRX_PHASE {not json', 'TIRX_PHASE []', 'TIRX_PHASE {"t": 1}']),
            'output tail not text': evidence(output_tail={'progress_file': 7}),
        }
        for name, found in cases.items():
            with self.subTest(name):
                self.assert_verdict(found, 'unknown')

    def test_without_evidence_the_rule_is_unchanged(self):
        for kind, large, lease, expected in (('request', False, None, 'judge'), ('request', True, None, 'unknown'),
                                             ('measure', False, None, 'unknown'), ('measure', False, 5_000, 'judge'),
                                             ('measure', False, 121_000, 'unknown')):
            with self.subTest(kind=kind, large=large, lease=lease):
                self.assertEqual(timeout_verdict(kind, large_compile=large, lease_held_ms=lease)['attribution'], expected)
        self.assertEqual(module.timeout_attribution('measure', large_compile=False), 'unknown')

    def test_lease_rule_comes_first_and_reads_the_evidence_lease(self):
        self.assertEqual(timeout_verdict('measure', large_compile=False, evidence=evidence(lease_held_ms=4_000))
                         ['attribution'], 'judge')
        self.assertEqual(timeout_verdict('request', large_compile=False, evidence=evidence())['attribution'], 'judge')
        # A large compile's 875 s budget: the kernel needs the lease that long.
        self.assertEqual(timeout_verdict('request', large_compile=True, evidence=evidence())['attribution'], 'judge')
        self.assertEqual(timeout_verdict('request', large_compile=True, evidence=evidence(lease_held_ms=880_000))
                         ['attribution'], 'kernel')

    def test_evidence_is_found_on_results_errors_and_exceptions(self):
        found = evidence()
        self.assertIs(timeout_evidence(Evidenced('FAILED', {}, 'r', HANG, 1., 2., found)), found)
        self.assertIs(timeout_evidence(Failed('FAILED', {}, 'r', {**HANG, 'timeout_evidence': found}, 1., 2.),
                                       {**HANG, 'timeout_evidence': found}), found)
        self.assertIs(timeout_evidence(KCoralError(504, 'execution timed out', timeout_evidence=found)), found)
        self.assertIsNone(timeout_evidence(Failed('FAILED', {}, 'r', HANG, 1., 2.), HANG))
        self.assertIsNone(timeout_evidence(KCoralError(504, 'execution timed out'), None))


class TimeoutOutcomeTests(unittest.TestCase):
    """What the controller does with a timeout: the attempts, the model's view and the logs."""
    def run_harness(self, outcomes, root, **environment):
        harness = JudgeHarness(root, outcomes)
        with contextlib.redirect_stdout(io.StringIO()), patch.dict(os.environ, environment):
            try:
                return harness, harness.run(), None
            except EvaluationInfrastructureError as error:
                return harness, None, error

    def records(self, root):
        return [json.loads(p.read_text()) for p in sorted(Path(root, 'gpu').glob('*.timeout.json'))]

    def test_kernel_attribution_is_shown_at_once_with_a_definite_message(self):
        for cause, progress in (('gpu', None), ('cpu', [line('go'), watchdog(call='load', busy=False, state='R')])):
            with self.subTest(cause), tempfile.TemporaryDirectory() as root:
                harness, report, error = self.run_harness(
                    [Evidenced('FAILED', {}, 'r1', HANG, 10., 121_000., evidence(progress=progress))], root)
                self.assertIsNone(error)
                self.assertEqual(harness.client.execute.call_count, 1)
                self.assertEqual((report['failure_kind'], report['timeout_cause'], report['gpu_time_limit_seconds']),
                                 ('gpu_timeout', cause, 120))
                shown = tool_result({**report, 'evaluated_by': 'gpu'}, 2, None)
                self.assertEqual(shown, {'candidate': 2, 'status': 'not_graded', 'stage': 'gpu_run',
                                         'message': GPU_TIMEOUT_CAUSES[cause].format(limit=120), 'best': None})
                self.assertNotIn('evaluation service', shown['message'])
                [record] = self.records(root)
                self.assertEqual((record['outcome'], record['attribution'], record['timeout_cause']),
                                 ('gpu_timeout', 'kernel', cause))
                self.assertEqual(record['verdict']['attribution'], 'kernel')
                self.assertEqual(record['timeout_evidence']['phase'], 'running')

    def test_judge_attribution_is_retried_and_never_shown(self):
        with tempfile.TemporaryDirectory() as root:
            harness, report, error = self.run_harness(
                [Evidenced('FAILED', {}, 'r1', HANG, 10., 121_000., evidence(states=('D',))), 'pass'], root)
            self.assertTrue(report['correct'])
            self.assertEqual(harness.client.execute.call_count, 2)
            [record] = self.records(root)
        self.assertEqual((record['outcome'], record['attribution']), (module.JUDGE_STALLED, 'judge'))

    def test_unknown_twice_is_dropped_as_an_infrastructure_error(self):
        unclear = evidence(progress=[line('go'), watchdog(target='reference')])
        with tempfile.TemporaryDirectory() as root:
            harness, report, error = self.run_harness(
                [Evidenced('FAILED', {}, f'r{i}', HANG, 10., 121_000., unclear) for i in range(4)], root)
            outcomes = [r['outcome'] for r in self.records(root)]
        self.assertIsNone(report)
        self.assertEqual(str(error), JUDGE_TIMEOUT_UNATTRIBUTED)
        self.assertNotIn(JUDGE_TIMEOUT_UNATTRIBUTED, RETRYABLE_JUDGE_ERRORS)
        self.assertIn(JUDGE_TIMEOUT_UNCLEAR, RETRYABLE_JUDGE_ERRORS)
        self.assertEqual(harness.client.execute.call_count, 2)
        self.assertEqual(outcomes, [JUDGE_TIMEOUT_UNCLEAR, JUDGE_TIMEOUT_UNATTRIBUTED])

    def test_unknown_then_kernel_is_the_kernel(self):
        unclear = evidence(progress=[line('go'), watchdog(call=None, target=None)])
        with tempfile.TemporaryDirectory() as root:
            harness, report, error = self.run_harness(
                [Evidenced('FAILED', {}, 'r1', HANG, 10., 121_000., unclear),
                 Evidenced('FAILED', {}, 'r2', HANG, 10., 121_000., evidence())], root)
        self.assertEqual((report['failure_kind'], report['timeout_cause']), ('gpu_timeout', 'gpu'))

    def test_unknown_then_another_outcome_is_dropped(self):
        # As without evidence, a retry never turns an unattributed timeout into a verdict; with
        # evidence it is not shown either.
        unclear = evidence(progress=[])
        for second in ('pass', Failed('FAILED', {}, 'r2', HANG, None, None)):
            with self.subTest(second=repr(second)), tempfile.TemporaryDirectory() as root:
                harness, report, error = self.run_harness(
                    [Evidenced('FAILED', {}, 'r1', HANG, 10., 121_000., unclear), second, 'pass'], root)
                outcomes = [r['outcome'] for r in self.records(root)]
                self.assertEqual(str(error), JUDGE_TIMEOUT_UNATTRIBUTED)
                self.assertEqual(outcomes, [JUDGE_TIMEOUT_UNCLEAR, JUDGE_TIMEOUT_UNATTRIBUTED])

    def test_malformed_evidence_is_retried_then_dropped(self):
        with tempfile.TemporaryDirectory() as root:
            harness, report, error = self.run_harness(
                [Evidenced('FAILED', {}, 'r1', HANG, 10., 121_000., 'garbled')] * 2, root)
        self.assertEqual(str(error), JUDGE_TIMEOUT_UNATTRIBUTED)

    def test_without_evidence_behaviour_and_message_are_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            harness, report, error = self.run_harness([Failed('FAILED', {}, 'r1', HANG, 10., 121_000.)] * 2, root)
            records = self.records(root)
        self.assertEqual(report['failure_kind'], 'gpu_timeout')
        self.assertNotIn('timeout_cause', report)
        self.assertEqual(tool_result({**report, 'evaluated_by': 'gpu'}, 1, None)['message'], GPU_TIMEOUT)
        self.assertEqual([r['outcome'] for r in records], [JUDGE_TIMEOUT_UNCONFIRMED, 'gpu_timeout'])
        self.assertEqual([r['evidence_present'] for r in records], [False, False])
        self.assertTrue(all('timeout_evidence' not in r for r in records))

    def test_message_falls_back_without_a_cause_or_a_limit(self):
        base = {'correct': False, 'eligible': False, 'failure_kind': 'gpu_timeout', 'evaluated_by': 'gpu'}
        for extra in ({}, {'timeout_cause': 'gpu'}, {'timeout_cause': 'other', 'gpu_time_limit_seconds': 120}):
            self.assertEqual(tool_result({**base, **extra}, 1, None)['message'], GPU_TIMEOUT)
        self.assertEqual(tool_result({**base, 'timeout_cause': 'cpu', 'gpu_time_limit_seconds': 875}, 1, None)['message'],
                         GPU_TIMEOUT_CAUSES['cpu'].format(limit=875))

    def test_progress_file_is_requested_only_from_a_client_that_takes_it(self):
        calls = []

        class Newer:
            def execute(self, program, *, timeout_seconds, output_limit_bytes, progress_file=None):
                calls.append(progress_file)
                return 'result'

        class Older:
            def execute(self, program, *, timeout_seconds, output_limit_bytes):
                return 'result'
        self.assertTrue(accepts_progress_file(Newer()))
        self.assertFalse(accepts_progress_file(Older()))
        self.assertFalse(accepts_progress_file(MagicMock()))
        self.assertEqual(module.execute_or_busy(Newer(), None, 600, progress_file=module.PROGRESS_FILE), 'result')
        self.assertEqual(module.execute_or_busy(Older(), None, 600), 'result')
        self.assertEqual(calls, ['tirx-progress/phases.log'])


def load_executor():
    executor = types.ModuleType('remote_executor')
    exec((BASE / 'remote_executor.py').read_text(), executor.__dict__)
    return executor


class ExecutorEvidenceTests(unittest.TestCase):
    """remote_executor's own evidence for its budget kill, from a mocked /proc and NVML."""
    def fake_proc(self, root, python_state='S', python_wchan='futex_wait_queue'):
        proc = Path(root, 'proc')
        tree = {100: ('bwrap', 'S', 'do_wait', 99, [101]), 101: ('bwrap', 'S', 'do_wait', 100, [102, 103]),
                102: ('python3', python_state, python_wchan, 101, [])}
        for pid, (comm, state, wchan, ppid, children) in tree.items():
            task = proc / str(pid) / 'task' / str(pid)
            task.mkdir(parents=True)
            (task / 'children').write_text(' '.join(map(str, children)))
            (proc / str(pid) / 'stat').write_text(f'{pid} ({comm}) {state} {ppid} 1 1 0 -1 4194560 0 0')
            (proc / str(pid) / 'wchan').write_text(wchan)
            (proc / str(pid) / 'fd').mkdir()
        os.symlink('/dev/nvidia0', proc / '102' / 'fd' / '7')  # 103 vanished: listed, no directory
        os.symlink('/dev/nvidiactl', proc / '101' / 'fd' / '3')
        (proc / 'pressure').mkdir()
        (proc / 'pressure' / 'io').write_text('some avg10=1.50 avg60=0.80 avg300=0.20 total=100\n'
                                              'full avg10=0.40 avg60=0.10 avg300=0.00 total=50\n')
        (proc / 'pressure' / 'memory').write_text('some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n'
                                                  'full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n')
        (proc / 'meminfo').write_text('MemTotal:       1000 kB\nDirty:          2048 kB\nWriteback:         0 kB\n')
        progress = Path(root, 'phases.log')
        progress.write_text('\n'.join([line('go'), line('sync', event='enter', target='candidate'), watchdog()]) + '\n')
        return str(proc), str(progress)

    def collect(self, root, **kwargs):
        executor = load_executor()
        proc, progress = self.fake_proc(root, **{k: kwargs.pop(k) for k in ('python_state', 'python_wchan')
                                                  if k in kwargs})
        kwargs.setdefault('utilization', lambda: [97, 98, 99])
        return executor, executor._timeout_evidence(100, proc=proc, progress=progress, **kwargs)

    def test_schema_matches_kcoral(self):
        with tempfile.TemporaryDirectory() as root:
            executor, found = self.collect(root)
        self.assertEqual([(p['pid'], p['ppid'], p['comm'], p['state']) for p in found['pids']],
                         [(100, 99, 'bwrap', 'S'), (101, 100, 'bwrap', 'S'), (102, 101, 'python3', 'S')])
        self.assertEqual(found['gpu'], {'tree_holds_gpu': True, 'utilization': [97, 98, 99]})
        self.assertEqual(found['host']['io'], {'some': {'avg10': 1.5}, 'full': {'avg10': 0.4}})
        self.assertEqual(found['host']['meminfo'], {'Dirty': 2048, 'Writeback': 0})
        self.assertEqual((found['phase'], found['blocked']), ('running', []))
        self.assertIn('TIRX_PHASE', found['output_tail']['progress_file'])
        self.assertEqual(evidence_verdict(found)['attribution'], 'kernel')

    def test_d_state_from_the_trusted_parent_is_the_judge(self):
        with tempfile.TemporaryDirectory() as root:
            _, found = self.collect(root, python_state='D', python_wchan='folio_wait_bit_common')
        verdict = evidence_verdict(found)
        self.assertEqual(verdict['attribution'], 'judge')
        self.assertIn('folio_wait_bit_common', verdict['reasons'][0])

    def test_blocked_reads_are_null_within_the_bound(self):
        with tempfile.TemporaryDirectory() as root:
            executor = load_executor()
            proc, progress = self.fake_proc(root)
            release = threading.Event()
            executor._host = lambda proc='/proc': release.wait(30)  # a stuck /proc read
            started = time.monotonic()
            found = executor._timeout_evidence(100, proc=proc, progress=progress,
                                               utilization=lambda: release.wait(30))
            elapsed = time.monotonic() - started
            release.set()
        self.assertLess(elapsed, 2.5)
        self.assertGreaterEqual(elapsed, 1.9)
        self.assertEqual(sorted(found['blocked']), ['host', 'utilization'])
        self.assertIsNone(found['host'])
        self.assertIsNone(found['gpu']['utilization'])
        self.assertEqual(len(found['pids']), 3)
        self.assertEqual(evidence_verdict(found)['attribution'], 'unknown')  # pressure unknown: not the kernel

    def test_failed_nvml_and_vanished_tree(self):
        with tempfile.TemporaryDirectory() as root:
            executor = load_executor()
            proc, progress = self.fake_proc(root)
            found = executor._timeout_evidence(4242, proc=proc, progress=progress, utilization=lambda: 1 / 0)
        self.assertEqual(found['pids'], [])
        self.assertEqual(found['gpu'], {'tree_holds_gpu': None, 'utilization': None})

    def test_evidence_rides_on_the_timeout_failure(self):
        with tempfile.TemporaryDirectory() as root:
            executor, found = self.collect(root)
        expired = subprocess.TimeoutExpired(['/usr/bin/bwrap', '--die-with-parent'], 120)
        error = executor._with_evidence(expired, found)
        self.assertIs(type(error), subprocess.TimeoutExpired)
        message = f'{type(error).__name__}: {error}'
        self.assertTrue(module.judge_timed_out({'kind': 'engine', 'message': message}))
        self.assertTrue(message.endswith('timed out after 120 seconds'))
        self.assertEqual(module.executor_evidence({'kind': 'engine', 'message': message}), json.loads(json.dumps(found)))
        self.assertIsNone(module.executor_evidence(HANG))
        self.assertEqual(executor.EVIDENCE_TAG, module.EVIDENCE_TAG)
        truncated = module.executor_evidence({'kind': 'engine', 'message': message[:300]})
        self.assertIsInstance(truncated, str)
        self.assertEqual(evidence_verdict(truncated)['attribution'], 'unknown')

    def test_executor_evidence_attributes_the_common_hang_without_kcoral(self):
        with tempfile.TemporaryDirectory() as root:
            executor, found = self.collect(root)
        error = executor._with_evidence(subprocess.TimeoutExpired(['/usr/bin/bwrap'], 120), found)
        failure = Failed('FAILED', {}, 'r1', {'kind': 'engine', 'message': f'TimeoutExpired: {error}'}, 10., 121_000.)
        with tempfile.TemporaryDirectory() as root:
            harness = JudgeHarness(root, [failure])
            with contextlib.redirect_stdout(io.StringIO()):
                report = harness.run()
            [record] = [json.loads(p.read_text()) for p in Path(root, 'gpu').glob('*.timeout.json')]
        self.assertEqual((report['failure_kind'], report['timeout_cause']), ('gpu_timeout', 'gpu'))
        self.assertEqual(harness.client.execute.call_count, 1)
        self.assertEqual(record['timeout_evidence']['source'], 'remote_executor')


class MarkerFormatTests(unittest.TestCase):
    def test_launcher_lines_parse(self):
        launcher = load_launcher()
        executor = types.ModuleType('remote_executor')
        exec((BASE / 'remote_executor.py').read_text(), executor.__dict__)
        self.assertEqual(launcher.MARKER, module.PHASE_MARKER)
        self.assertEqual(executor.PROGRESS_FILE, module.PROGRESS_FILE)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, 'phases.log')
            progress = launcher.Progress(str(path))
            progress.mark('imports_done', failed=[])
            progress.mark('launch', event='enter', target='candidate')
            progress.handle.close()
            text = path.read_text()
        markers = parse_phase_markers('noise\n' + text + 'TIRX_PHASE {broken\n')
        self.assertEqual([(m['phase'], m.get('event')) for m in markers], [('imports_done', None), ('launch', 'enter')])
        self.assertTrue(all(isinstance(m['t'], float) and m['wall'] > 1e9 for m in markers))
        self.assertTrue(text.endswith('\n') and text.count('\n') == 2)

    def test_progress_without_a_file_writes_nothing(self):
        progress = load_launcher().Progress(None)
        progress.mark('go')
        self.assertEqual(progress.phase, 'go')
        self.assertIsNone(progress.handle)


class CountingEvent(threading.Event):
    """An Event that counts its waits and wakeups and the CPU time its waiting thread used."""
    def __init__(self):
        super().__init__()
        self.waits = self.wakeups = 0
        self.cpu = None

    def wait(self, timeout=None):
        self.waits += 1
        before = time.thread_time()
        try:
            return super().wait(timeout)
        finally:
            self.cpu = time.thread_time() - before
            self.wakeups += 1


class WatchdogTests(unittest.TestCase):
    def test_watchdog_does_no_work_during_a_measurement(self):
        launcher, event, fire = load_launcher(), CountingEvent(), MagicMock()
        watchdog = launcher.Watchdog(30, fire, event=event).start()
        deadline = time.monotonic() + 0.5
        spins = 0
        while time.monotonic() < deadline:  # a fake measurement keeping this thread busy
            spins += 1
        self.assertEqual((event.waits, event.wakeups), (1, 0))  # blocked throughout: no polling
        watchdog.cancel()
        watchdog.thread.join(2)
        self.assertFalse(watchdog.thread.is_alive())
        self.assertEqual((event.waits, event.wakeups), (1, 1))
        self.assertLess(event.cpu, 0.01)
        fire.assert_not_called()
        self.assertFalse(watchdog.fired)

    def test_watchdog_fires_near_the_budget_and_not_before(self):
        launcher, fired = load_launcher(), []
        started = time.monotonic()
        watchdog = launcher.Watchdog(launcher.watchdog_seconds(0.6), lambda: fired.append(time.monotonic() - started))
        watchdog.start()
        time.sleep(0.35)
        self.assertEqual(fired, [])
        watchdog.thread.join(3)
        self.assertEqual(len(fired), 1)
        self.assertGreaterEqual(fired[0], 0.54)
        self.assertLess(fired[0], 0.6 + 0.25)
        self.assertEqual([launcher.watchdog_seconds(b) for b in (120, 875)], [110, 865])

    def test_watchdog_record(self):
        launcher = load_launcher()
        progress = launcher.Progress(None)
        progress.call, progress.target, progress.last_launch = 'sync', 'candidate', 'candidate'
        record = launcher.watchdog_record(progress, threading.get_native_id(), query=lambda: True)
        self.assertEqual((record['call'], record['target'], record['stream_busy']), ('sync', 'candidate', True))
        self.assertEqual(record['main_state'], 'R')  # this thread, reading its own state
        hung = launcher.watchdog_record(progress, threading.get_native_id(), query=lambda: time.sleep(5))
        self.assertIsNone(hung['stream_busy'])


# Stand-ins for the runtime modules the hooks wrap, and a worker entry that loads, launches,
# syncs and times as the real workers do. Device.sync sleeps SYNC_SLEEP once armed by the entry.
FAKES = {
    'tvm_ffi/__init__.py': 'class Module:\n    def __init__(self, path): self.path = path\n'
                           'def load_module(path): return Module(path)\n',
    'tvm_tirx/__init__.py': '',
    'tvm_tirx/codegen.py': 'class Executable:\n    def __init__(self, mod): self.mod = mod\n'
                           '    def __call__(self, *args): return None\n',
    'tvm_tirx/runtime.py': 'import os, time\nclass Device:\n    def sync(self, stream=None):\n'
                           '        time.sleep(float(os.environ.get("ARMED_SLEEP", "0")))\n',
    'gpu_timing.py': 'from tvm_tirx.codegen import Executable\nORIGINAL = Executable.__call__\n'
                     'def samples_ms(function, args, *, number=50, repeat=3):\n'
                     '    for _ in range(repeat): function(*args)\n'
                     '    return [float(type(function).__call__ is ORIGINAL)]\n',
}
ENTRY = r"""
import json, os, sys, types
if __name__ == '__main__':
    import tvm_ffi
    from tvm_tirx.codegen import Executable
    from tvm_tirx.runtime import Device
    from gpu_timing import samples_ms
    pending = os.environ.get('STREAM') == 'busy'
    stream = types.SimpleNamespace(query=lambda: not pending)
    sys.modules['torch'] = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: True,
                                                                            current_stream=lambda: stream))
    reference = Executable(tvm_ffi.load_module('/opt/artifacts/reference.so'))
    candidate = Executable(tvm_ffi.load_module('/opt/artifacts/candidate.so'))
    device = Device()
    reference(); device.sync()
    candidate()
    os.environ['ARMED_SLEEP'] = os.environ.get('SYNC_SLEEP', '0')
    device.sync()
    os.environ['ARMED_SLEEP'] = '0'
    print(json.dumps({'candidate_timed_unhooked': samples_ms(candidate, ()) == [1.0],
                      'reference_timed_unhooked': samples_ms(reference, ()) == [1.0]}))
"""


class LauncherPhaseTests(unittest.TestCase):
    """The launcher, run as the judge runs it, with fake runtime modules."""
    def launch(self, budget, env=None, timeout=60):
        with tempfile.TemporaryDirectory() as trusted, tempfile.TemporaryDirectory() as scratch:
            for name, source in {**FAKES, 'b200_worker.py': ENTRY}.items():
                Path(trusted, name).parent.mkdir(parents=True, exist_ok=True)
                Path(trusted, name).write_text(source)
            progress = Path(scratch, 'phases.log')
            preload = ['tvm_ffi', 'tvm_tirx', 'tvm_tirx.codegen', 'tvm_tirx.runtime', 'gpu_timing']
            command = [sys.executable, '-c', LAUNCH, str(BASE / 'measure_launcher.py'), trusted, json.dumps(preload),
                       'b200_worker.py', '30', str(budget), str(progress)]
            out = subprocess.run(command, input='go\n', capture_output=True, text=True, timeout=timeout,
                                 env={**os.environ, **(env or {})})
            return out, parse_phase_markers(progress.read_text())

    def test_phase_lines_cover_each_step_and_timing_runs_unhooked(self):
        out, markers = self.launch(30)
        self.assertEqual(out.returncode, 0, out.stderr)
        ready, report = out.stdout.splitlines()
        self.assertTrue(ready.startswith('ready '))
        self.assertEqual(json.loads(report), {'candidate_timed_unhooked': True, 'reference_timed_unhooked': True})
        self.assertNotIn('TIRX_PHASE', out.stdout + out.stderr)
        steps = [(m['phase'], m.get('event'), m.get('target')) for m in markers]
        self.assertEqual(steps, [
            ('imports_done', None, None), ('go', None, None),
            ('load', 'enter', 'reference'), ('load', 'exit', 'reference'),
            ('load', 'enter', 'candidate'), ('load', 'exit', 'candidate'),
            ('launch', 'enter', 'reference'), ('launch', 'exit', 'reference'),
            ('sync', 'enter', 'reference'), ('sync', 'exit', 'reference'),
            ('launch', 'enter', 'candidate'), ('launch', 'exit', 'candidate'),
            ('sync', 'enter', 'candidate'), ('sync', 'exit', 'candidate'),
            # Inside each timing call only the original functions run: no lines.
            ('timing', 'enter', 'candidate'), ('timing', 'exit', 'candidate'),
            ('timing', 'enter', 'reference'), ('timing', 'exit', 'reference'),
            ('done', None, None)])
        self.assertEqual(markers[-1]['outcome'], 'returned')
        self.assertEqual(markers[1]['budget'], 30.0)
        times = [m['t'] for m in markers]
        self.assertEqual(times, sorted(times))

    def test_watchdog_line_shows_a_hung_candidate_on_the_gpu(self):
        out, markers = self.launch(1.0, env={'SYNC_SLEEP': '2', 'STREAM': 'busy'})
        self.assertEqual(out.returncode, 0, out.stderr)
        [line_] = [m for m in markers if m['phase'] == 'watchdog']
        self.assertEqual((line_['call'], line_['target'], line_['stream_busy']), ('sync', 'candidate', True))
        self.assertIn(line_['main_state'], ('S', 'R'))
        go = next(m for m in markers if m['phase'] == 'go')
        self.assertGreaterEqual(line_['t'] - go['t'], 0.85)
        self.assertLess(line_['t'] - go['t'], 1.5)
        # The same lines, returned by kcoral with clean host evidence, attribute it to the kernel.
        tail = '\n'.join('TIRX_PHASE ' + json.dumps(m) for m in markers)
        verdict = evidence_verdict(evidence(output_tail={'progress_file': tail}))
        self.assertEqual((verdict['attribution'], verdict['cause']), ('kernel', 'gpu'))

    def test_no_watchdog_line_when_the_measure_finishes_in_time(self):
        out, markers = self.launch(5.0, env={'SYNC_SLEEP': '0.2'})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertNotIn('watchdog', [m['phase'] for m in markers])


if __name__ == '__main__':
    unittest.main()
