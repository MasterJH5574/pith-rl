"""The per-launch deadline of the candidate's test runs and of the model's GPU runs: CPU-only.

python3 -m unittest examples.tirx_agent.test_launch_deadline -v

A test launch is bracketed by two CUDA events and its end polled with sleeps (staged_measure.wait_launch,
copied in run_kernel.py). The clock starts once the launch call has returned and the start event is seen
complete; a breach ends the process with a distinct exit code and a line naming it. remote_executor
accepts that as kernel_deadline only for a deadline it set, after at least that long, and checks the GPU;
the client grades two confirmed breaches (the GPU began the launch and passed the check) as
kernel_timeout, and repeats anything else, ungraded. Bytes already measured correct, and every request
with the RL config's "launch_deadline" off, get no deadline. These tests drive the waiting with a fake clock and
fake events, the executor with stub GPU modules (test_staged_measure's), and the client with a mocked
judge.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'


def module(name):
    """A fresh copy of one of setup/tirx-b200's files, as kcoral runs an uploaded module."""
    found = types.ModuleType(f'{name}_under_test')
    sys.path.insert(0, str(BASE))
    try:
        exec(compile((BASE / f'{name}.py').read_text(), str(BASE / f'{name}.py'), 'exec'), found.__dict__)
    finally:
        sys.path.remove(str(BASE))
    return found


class Clock:
    """A fake monotonic clock: sleeping advances it; ``stalls`` {n: seconds} adds a host stall to the n-th
    sleep (1-based)."""

    def __init__(self, stalls=None):
        self.now, self.sleeps, self.stalls = 100.0, [], dict(stalls or {})

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds + self.stalls.get(len(self.sleeps), 0.0)


class Event:
    """A fake CUDA event, complete from clock time ``at`` on (never when None); raises when ``error``."""

    def __init__(self, clock, at, error=None):
        self.clock, self.at, self.error, self.queries = clock, at, error, 0

    def query(self):
        self.queries += 1
        if self.error is not None and self.clock.now >= self.error:
            raise RuntimeError('CUDA error: an illegal memory access was encountered')
        return self.at is not None and self.clock.now >= self.at


class WaitLaunchTests(unittest.TestCase):
    """staged_measure.wait_launch (run_kernel.py holds the same function: CopyTests)."""

    def setUp(self):
        self.wait = module('staged_measure').wait_launch

    def run_wait(self, start_at, end_at, limit=10.0, stalls=None, error=None):
        clock = Clock(stalls)
        begin = clock.now
        start = Event(clock, None if start_at is None else begin + start_at)
        end = Event(clock, None if end_at is None else begin + end_at, None if error is None else begin + error)
        outcome = self.wait(start, end, limit, clock=clock, sleep=clock.sleep)
        return outcome, clock.now - begin, clock

    def test_a_finished_launch_returns_at_once_without_sleeping(self):
        outcome, elapsed, clock = self.run_wait(0.0, 0.0)
        self.assertEqual((outcome, elapsed, clock.sleeps), (None, 0.0, []))

    def test_a_launch_finishing_in_time_returns_soon_after(self):
        for end_at in (0.001, 0.0359, 1.0, 9.9):
            with self.subTest(end_at=end_at):
                outcome, elapsed, _ = self.run_wait(0.0, end_at)
                self.assertIsNone(outcome)
                self.assertLess(elapsed - end_at, 0.0051)  # at most one poll interval late

    def test_the_poll_interval_doubles_up_to_its_cap(self):
        _, _, clock = self.run_wait(0.0, 1.0)
        self.assertEqual(clock.sleeps[:3], [0.0002, 0.0004, 0.0008])
        self.assertEqual(max(clock.sleeps), 0.005)

    def test_a_launch_that_never_finishes_is_exceeded_just_after_the_limit(self):
        outcome, elapsed, _ = self.run_wait(0.0, None, limit=10.0)
        self.assertEqual(outcome[0], 'exceeded')
        self.assertGreater(outcome[1], 10.0)
        self.assertLess(elapsed, 10.0 + 0.0051)

    def test_the_clock_starts_when_the_gpu_begins_the_launch(self):
        # Our work ahead of it on the stream kept the GPU busy for 4 s: the limit counts from then.
        outcome, elapsed, _ = self.run_wait(4.0, None, limit=10.0)
        self.assertEqual(outcome[0], 'exceeded')
        self.assertGreater(elapsed, 14.0)
        self.assertLess(outcome[1], elapsed - 4.0 + 0.0051)

    def test_a_launch_that_finishes_just_before_the_limit_is_not_a_breach(self):
        outcome, _, _ = self.run_wait(0.0, 9.999, limit=10.0)
        self.assertIsNone(outcome)

    def test_a_host_stall_never_makes_a_finished_launch_a_breach(self):
        # The process sleeps through 60 s (descheduled, or stuck in the driver) while the launch ends at
        # 0.5 s: the next look finds it finished.
        outcome, elapsed, _ = self.run_wait(0.0, 0.5, limit=10.0, stalls={2: 60.0})
        self.assertIsNone(outcome)
        self.assertGreater(elapsed, 60.0)

    def test_time_before_the_gpu_begins_the_launch_does_not_count(self):
        # The GPU begins the launch at 8 s (our work ahead of it): a launch that then takes 9 s ends 17 s
        # after the call, and is no breach. One the GPU has not begun 10 s after the call is not_started.
        outcome, _, _ = self.run_wait(8.0, 17.0, limit=10.0)
        self.assertIsNone(outcome)
        outcome, _, _ = self.run_wait(30.0, 32.0, limit=10.0)
        self.assertEqual(outcome[0], 'not_started')

    def test_the_end_is_queried_again_before_a_breach(self):
        # The look that finds the limit passed comes after a 20 s stall during which the launch ended.
        outcome, _, _ = self.run_wait(0.0, 15.0, limit=10.0, stalls={3: 20.0})
        self.assertIsNone(outcome)

    def test_a_launch_the_gpu_never_begins_is_not_started(self):
        outcome, elapsed, _ = self.run_wait(None, None, limit=10.0)
        self.assertEqual(outcome[0], 'not_started')
        self.assertGreater(outcome[1], 10.0)
        self.assertLess(elapsed, 10.0 + 0.0051)

    def test_a_start_seen_only_at_the_not_started_check_gets_its_full_limit(self):
        outcome, elapsed, _ = self.run_wait(10.0 + 0.0001, None, limit=10.0)
        self.assertEqual(outcome[0], 'exceeded')
        self.assertGreater(elapsed, 20.0)

    def test_a_query_error_ends_the_wait_for_the_sync_to_raise(self):
        outcome, elapsed, _ = self.run_wait(0.0, None, error=0.3)
        self.assertIsNone(outcome)
        self.assertLess(elapsed, 0.31)


def source_of(path, name):
    """The source of a top-level function, class or assignment named ``name`` in a file."""
    text = Path(path).read_text()
    for node in ast.parse(text).body:
        names = ([node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                 else [t.id for t in getattr(node, 'targets', []) if isinstance(t, ast.Name)]
                 + [e.id for t in getattr(node, 'targets', []) if isinstance(t, ast.Tuple)
                    for e in t.elts if isinstance(e, ast.Name)])
        if name in names:
            return ast.get_source_segment(text, node)
    raise KeyError(name)


class CopyTests(unittest.TestCase):
    """The files that cannot import each other (each is uploaded to its own sandbox) agree."""

    def test_the_wait_is_the_same_in_the_measure_and_the_runner(self):
        for name in ('_QueryFailed', '_complete', 'wait_launch', 'POLL_FIRST', 'DEADLINE_ENV'):
            with self.subTest(name=name):
                self.assertEqual(source_of(BASE / 'staged_measure.py', name), source_of(BASE / 'run_kernel.py', name))

    def test_the_executor_reads_what_the_measure_writes(self):
        measure, executor = module('staged_measure'), module('remote_executor')
        self.assertEqual(executor.DEADLINE_ENV, measure.DEADLINE_ENV)
        self.assertEqual(executor.DEADLINE_PHASE, measure.DEADLINE_PHASE)
        self.assertEqual(executor.TIMING_ONLY_ENV, measure.TIMING_ONLY_ENV)
        self.assertEqual(executor.DEADLINE_EXITS, {measure.DEADLINE_EXCEEDED: 'exceeded',
                                                   measure.DEADLINE_NOT_STARTED: 'not_started'})

    def test_the_runner_reads_what_run_kernel_writes(self):
        kernel, runner = module('run_kernel'), module('remote_runner')
        self.assertEqual((runner.DEADLINE_ENV, runner.DEADLINE_LINE), (kernel.DEADLINE_ENV, kernel.DEADLINE_LINE))
        self.assertEqual(runner.DEADLINE_EXITS, {kernel.DEADLINE_EXCEEDED: 'exceeded',
                                                 kernel.DEADLINE_NOT_STARTED: 'not_started'})

    def test_the_exit_codes_are_no_other_status(self):
        # Not a status the launchers, run_kernel or the client already read (0-3, NOT_READY 75, TIMED_OUT
        # 124), and not a signal's (128 + N, -N).
        executor = module('remote_executor')
        for code in executor.DEADLINE_EXITS:
            self.assertTrue(3 < code < 128 and code not in (75, 124))
            self.assertIsNone(executor.crash_signal(code))


class FakeTorch:
    """sys.modules entries for a launch with fake CUDA events: the end event completes only when the
    kernel finished (``hung`` False), the start event only when the GPU began (``starts``)."""

    def __init__(self, hung, starts=True, events=True):
        import contextlib
        self.hung, self.starts, self.launched = hung, starts, 0
        fake = self
        recorded = []

        class FakeEvent:
            def __init__(self, enable_timing=False):
                if not events:
                    raise RuntimeError('CUDA initialization: Unexpected error from cudaGetDeviceCount()')

            def record(self, stream=None):
                self.role = 'start' if len(recorded) % 2 == 0 else 'end'
                recorded.append(self.role)

            def query(self):
                return fake.starts and (self.role == 'start' or not fake.hung)

            def elapsed_time(self, other):
                return 0.25

        torch = types.ModuleType('torch')
        torch.cuda = types.SimpleNamespace(current_stream=lambda: 'stream', Event=FakeEvent)
        ffi = types.ModuleType('tvm_ffi')
        ffi.use_torch_stream = lambda stream: contextlib.nullcontext()
        self.modules = {'torch': torch, 'tvm_ffi': ffi}

    def kernel(self, *args):
        self.launched += 1


class Exited(Exception):
    pass


class LaunchTests(unittest.TestCase):
    """staged_measure.launch and run_kernel.launch with fake CUDA events: the breach's line and exit."""

    def launch(self, name, fake, limit=0.05):
        import io
        found = module(name)
        stderr = io.StringIO()
        spans = []

        def exit_(code):
            raise Exited(code)
        with patch.dict(sys.modules, fake.modules), patch.object(found.os, '_exit', exit_), \
                patch.object(found.sys, 'stderr', stderr):
            try:
                if name == 'staged_measure':
                    found.launch(fake.kernel, (), limit, 3, spans)
                else:
                    found.launch(fake.kernel, (), limit)
                code = None
            except Exited as exited:
                code = exited.args[0]
        return code, stderr.getvalue(), spans

    def test_a_finished_launch_returns_and_records_its_span(self):
        code, text, spans = self.launch('staged_measure', FakeTorch(hung=False))
        self.assertEqual((code, text, spans), (None, '', [0.25]))
        self.assertEqual(self.launch('run_kernel', FakeTorch(hung=False))[:2], (None, ''))

    def test_a_hung_test_launch_ends_the_measure_with_its_phase_line(self):
        fake = FakeTorch(hung=True)
        code, text, spans = self.launch('staged_measure', fake)
        self.assertEqual((code, fake.launched, spans), (86, 1, []))
        executor = module('remote_executor')
        breach = executor.deadline_breach(code, executor._phases(text)[1], 0.05, 1.0)
        self.assertEqual((breach['case'], breach['outcome'], breach['limit_seconds']), (3, 'exceeded', 0.05))
        self.assertGreater(breach['waited_seconds'], 0.05)
        # The line leaves stderr with the other phase lines.
        self.assertEqual(executor._phases(text)[0], '')

    def test_a_launch_the_gpu_never_began_is_not_started(self):
        code, text, _ = self.launch('staged_measure', FakeTorch(hung=True, starts=False))
        executor = module('remote_executor')
        self.assertEqual((code, executor.deadline_breach(code, executor._phases(text)[1], 0.05, 1.0)['outcome']),
                         (87, 'not_started'))

    def test_a_hung_gpu_run_ends_with_the_runner_line(self):
        for starts, code, outcome in ((True, 86, 'exceeded'), (False, 87, 'not_started')):
            with self.subTest(starts=starts):
                got, text, _ = self.launch('run_kernel', FakeTorch(hung=True, starts=starts))
                runner = module('remote_runner')
                found = runner.launch_deadline({'exit_code': got, 'stderr': 'other output\n' + text}, 0.05, 1.0)
                self.assertEqual((got, found['outcome'], found['limit_seconds']), (code, outcome, 0.05))
                self.assertTrue(runner._suspect({'exit_code': got, 'stderr': text, 'launch_deadline': found}))

    def test_without_cuda_events_the_launch_runs_as_before(self):
        for name in ('staged_measure', 'run_kernel'):
            with self.subTest(name=name):
                fake = FakeTorch(hung=True, events=False)
                code, text, spans = self.launch(name, fake)
                self.assertEqual((code, text, spans, fake.launched), (None, '', [], 1))

    def test_the_deadline_comes_from_the_environment(self):
        for name in ('staged_measure', 'run_kernel'):
            found = module(name)
            with self.subTest(name=name):
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop(found.DEADLINE_ENV, None)
                    self.assertIsNone(found.deadline_seconds())
                for text, expected in (('10', 10.0), ('2.5', 2.5)):
                    with patch.dict(os.environ, {found.DEADLINE_ENV: text}):
                        self.assertEqual(found.deadline_seconds(), expected)
                for text in ('0', '-1', 'nan', 'inf'):
                    with patch.dict(os.environ, {found.DEADLINE_ENV: text}), self.assertRaises(RuntimeError):
                        found.deadline_seconds()

    def test_the_profiled_child_of_a_run_gets_no_deadline(self):
        # --profile reruns the launch under Nsight Compute in a child process: without the deadline.
        import shutil
        import subprocess
        kernel = module('run_kernel')
        seen = {}

        def run(command, **kwargs):
            seen['env'] = kwargs['env']
            return subprocess.CompletedProcess(command, 0, stdout='', stderr='')
        printer = types.SimpleNamespace(add=lambda line: None)
        with patch.dict(os.environ, {kernel.DEADLINE_ENV: '10'}), patch.object(shutil, 'which', return_value='/x/ncu'), \
                patch.object(subprocess, 'run', run), patch.object(kernel, 'launch_shim', return_value=None):
            kernel.profile(printer, None)
        self.assertNotIn(kernel.DEADLINE_ENV, seen['env'])
        self.assertEqual(os.environ.get('PATH'), seen['env'].get('PATH'))


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.executor = module('remote_executor')

    def test_a_breach_needs_its_exit_code_and_its_line(self):
        breach = lambda code, last: self.executor.deadline_breach(code, last, 10, 12.5)
        line = ('kernel_deadline', 'case=2 outcome=exceeded waited=10.004 limit=10')
        self.assertEqual(breach(86, line), {'case': 2, 'outcome': 'exceeded', 'waited_seconds': 10.004,
                                            'limit_seconds': 10.0})
        self.assertEqual(breach(87, ('kernel_deadline', 'case=1 outcome=not_started waited=10.1 limit=10'))['outcome'],
                         'not_started')
        for code, last in ((87, line),                                  # the code and the line disagree
                           (1, line), (0, line), (152, line),           # another exit
                           (86, ('candidate_run', 'case 2')),           # an exit code alone
                           (86, None),
                           (86, ('kernel_deadline', 'case=x outcome=exceeded waited=1 limit=10')),
                           (86, ('kernel_deadline', 'outcome=exceeded'))):
            with self.subTest(code=code, last=last):
                self.assertIsNone(breach(code, last))

    def test_a_breach_the_executor_cannot_vouch_for_is_none(self):
        # The exit code and the line come from the process that runs the candidate's code: they count
        # only with a deadline this executor set, the same limit, and at least that long since go.
        breach = self.executor.deadline_breach
        line = ('kernel_deadline', 'case=1 outcome=not_started waited=10.000 limit=10')
        self.assertIsNotNone(breach(87, line, 10, 10.0))
        for deadline, seconds in ((None, 30.0),     # no deadline was set: no breach can be
                                  (10, 0.28),       # an instant exit (the forged case)
                                  (10, 9.99),
                                  (5, 30.0),        # the line names another limit
                                  (20, 30.0)):
            with self.subTest(deadline=deadline, seconds=seconds):
                self.assertIsNone(breach(87, line, deadline, seconds))

    def test_the_manifest_deadline_is_checked(self):
        deadline = self.executor._launch_deadline
        self.assertIsNone(deadline({'staged': True}))
        self.assertEqual(deadline({'staged': True, 'launch_deadline_seconds': 10}), 10)
        self.assertEqual(deadline({'staged': True, 'launch_deadline_seconds': 2.5}), 2.5)
        for manifest in ({'launch_deadline_seconds': 10}, {'staged': False, 'launch_deadline_seconds': 10},
                         {'staged': True, 'launch_deadline_seconds': 0.5},
                         {'staged': True, 'launch_deadline_seconds': 61},
                         {'staged': True, 'launch_deadline_seconds': True},
                         {'staged': True, 'launch_deadline_seconds': '10'}):
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                deadline(manifest)

    def test_the_envelope_names_only_the_breach_measure_prepared_accepted(self):
        breach = {'case': 1, 'outcome': 'exceeded', 'waited_seconds': 10.002, 'limit_seconds': 10.0}
        result = {'exit_code': 86, 'stdout': '', 'trusted_paths': [], 'worker_cpu_seconds': {'user': 1., 'system': 1.},
                  'wall_seconds': 12., 'canary': {'ok': True}, 'deadline_breach': breach,
                  'stderr': 'tirx-measure-phase candidate_run case 1\nnoise\n'
                            'tirx-measure-phase kernel_deadline case=1 outcome=exceeded waited=10.002 limit=10\n'}
        envelope = self.executor._measure_envelope({}, {}, result, 'gpu', {})
        self.assertEqual((envelope['failure_kind'], envelope['deadline'], envelope['canary']),
                         ('kernel_deadline', breach, {'ok': True}))
        self.assertEqual(envelope['stderr'], 'noise\n')
        # The same exit code and line without measure_prepared's acceptance (measure_isolated, a forged
        # exit) are what they were before the deadline: no failure_kind, an infrastructure error.
        unaccepted = {k: v for k, v in result.items() if k not in ('deadline_breach', 'canary')}
        self.assertNotIn('failure_kind', self.executor._measure_envelope({}, {}, unaccepted, 'gpu', {}))

    def test_a_failed_canary_marks_the_gpu_unhealthy_for_gpu_runs(self):
        import tempfile
        runner = module('remote_runner')
        self.assertEqual(self.executor.UNHEALTHY, runner.UNHEALTHY)
        with tempfile.TemporaryDirectory() as directory, patch.object(tempfile, 'tempdir', directory):
            self.executor._mark_unhealthy({'ok': False})
            self.assertTrue(runner._unhealthy_path().exists())

    def test_the_canary_reports_a_failure_to_run_as_failed(self):
        def broken(*args, **kwargs):
            raise OSError('no sandbox')
        self.executor._sandbox_launch = broken
        self.assertEqual(self.executor._gpu_canary()['ok'], False)


# ---- the staged measure with the deadline, end to end on stub GPU modules -------------------------------

STUB_GPU = r'''
"""Fake CUDA events for the stub measure: a start event completes unless the GPU never begins
(NEVER_STARTS); an end event completes unless the kernel hangs (HUNG)."""
HUNG = NEVER_STARTS = False
_recorded = [0]
class Event:
    def __init__(self, enable_timing=False): self.role = None
    def record(self, stream=None):
        self.role = 'start' if _recorded[0] % 2 == 0 else 'end'
        _recorded[0] += 1
    def query(self):
        if NEVER_STARTS: return False
        return self.role == 'start' or not HUNG
    def elapsed_time(self, other): return 0.125
'''
STUB_STREAMS = r'''
import contextlib
import stub_gpu
@contextlib.contextmanager
def use_torch_stream(stream):
    yield
torch.cuda.current_stream = lambda: 'stream'
torch.cuda.Event = stub_gpu.Event
'''
# Behaviours at the n-th call on top of test_staged_measure.KERNEL's: the launch returns at once, but
# the GPU never finishes it, or never begins it.
DEADLINE_KERNEL = r'''
import stub_gpu
_main = main
def main(*arrays):
    action = BEHAVIOUR.get(str(calls + 1))
    if action == 'gpu_hang':
        stub_gpu.HUNG = True
    if action == 'gpu_never_starts':
        stub_gpu.NEVER_STARTS = True
    if action == 'forge_breach':  # the candidate's host code imitating a breach at once
        import os, sys
        sys.stderr.write('tirx-measure-phase kernel_deadline case=1 outcome=exceeded waited=10.000 limit=10\n')
        sys.stderr.flush()
        os._exit(86)
    return _main(*arrays)
'''


def staged(behaviour, deadline, task='silu_and_mul', canary_ok=True, unhealthy=None, parallel_check=False):
    """(envelope, canary calls) of one staged stub measure with the launch deadline ``deadline``; the GPU
    check returns ``canary_ok``, and a list ``unhealthy`` receives each marking of the GPU unhealthy."""
    from . import test_staged_measure as stub
    worker, oracle, files = stub.judge_files(task)
    sys.path.insert(0, str(BASE))
    try:
        oracle_module = __import__(oracle)
    finally:
        sys.path.remove(str(BASE))
    kernel = stub.KERNEL % {'oracle': oracle, 'behaviour': behaviour} + DEADLINE_KERNEL
    prepare = stub.prepared_identity(kernel)
    prepare['candidate_parameter_ranks'] = [len(shape) for _, shape, _, _ in oracle_module.BUFFERS]
    artifacts = {'prepare.json': json.dumps(prepare).encode(), 'candidate.so': kernel.encode()}
    executor = stub.executor()
    canaries = []
    with tempfile.TemporaryDirectory() as request, tempfile.TemporaryDirectory() as directory:
        root = stub.stub_environment(directory)
        (root / 'stub_gpu.py').write_text(STUB_GPU)
        with open(root / 'tvm_ffi.py', 'a') as ffi:
            ffi.write(STUB_STREAMS)
        executor._sandbox_launch = stub.stub_launch(root, 1234, 60)
        executor._device_uuid = lambda: 'uuid'
        executor._budget = lambda large: 30
        executor._gpu_canary = lambda: canaries.append(1) or {'ok': canary_ok, 'stub': True}
        executor._mark_unhealthy = (unhealthy if unhealthy is not None else []).append
        executor.READY_TIMEOUT, executor.PLAN_TIMEOUT = 20, 30
        (Path(request) / 'prepared').mkdir()
        for name, data in artifacts.items():
            (Path(request) / 'prepared' / name).write_bytes(data)
        manifest = {'artifact_sha256': {k: hashlib.sha256(v).hexdigest() for k, v in artifacts.items()},
                    'large_compile': False, 'staged': True, 'parallel_check': parallel_check,
                    **({'launch_deadline_seconds': deadline} if deadline is not None else {})}
        cwd = os.getcwd()
        os.chdir(request)
        try:
            prepared = executor.prepare_measure({**files, 'kernel.py': kernel}, worker, manifest)
            return executor.measure_prepared(prepared), len(canaries)
        finally:
            os.chdir(cwd)


class StagedDeadlineTests(unittest.TestCase):
    def test_a_correct_kernel_has_the_verdict_it_has_without_the_deadline(self):
        without, _ = staged({}, None)
        envelope, canaries = staged({}, 1)
        report, plain = json.loads(envelope['stdout']), json.loads(without['stdout'])
        self.assertEqual((envelope['exit_code'], canaries, report['correct']), (0, 0, True))
        self.assertEqual(report.pop('launch_deadline_seconds'), 1)
        self.assertEqual(report.pop('launch_span_ms'), [0.125] * len(report['correctness_cases']))
        self.assertEqual(report, plain)
        self.assertNotIn('launch_deadline_seconds', plain)

    def test_a_wrong_kernel_keeps_its_verdict(self):
        envelope, canaries = staged({'2': 'wrong'}, 1)
        report = json.loads(envelope['stdout'])
        self.assertEqual((report['failure_kind'], len(report['correctness_cases']), canaries), ('correctness', 2, 0))
        self.assertEqual(report['launch_span_ms'], [0.125, 0.125])

    def test_a_kernel_the_gpu_never_finishes_ends_the_measure_at_the_deadline(self):
        envelope, canaries = staged({'2': 'gpu_hang'}, 1)
        self.assertEqual((envelope['exit_code'], envelope['failure_kind'], canaries), (86, 'kernel_deadline', 1))
        self.assertEqual((envelope['deadline']['case'], envelope['deadline']['outcome']), (2, 'exceeded'))
        self.assertEqual(envelope['canary'], {'ok': True, 'stub': True})
        self.assertLess(envelope['marks']['measure'][1] - envelope['marks']['go'], 20)
        self.assertNotIn('tirx-measure-phase', envelope['stderr'])

    def test_a_launch_the_gpu_never_begins_is_named_not_started(self):
        envelope, canaries = staged({'1': 'gpu_never_starts'}, 1)
        self.assertEqual((envelope['exit_code'], envelope['deadline']['outcome'], canaries), (87, 'not_started', 1))

    def test_a_failed_gpu_check_marks_the_gpu_unhealthy(self):
        unhealthy = []
        envelope, canaries = staged({'1': 'gpu_hang'}, 1, canary_ok=False, unhealthy=unhealthy)
        self.assertEqual((envelope['failure_kind'], envelope['canary']['ok'], canaries), ('kernel_deadline', False, 1))
        self.assertEqual(unhealthy, [{'ok': False, 'stub': True}])
        unhealthy = []
        staged({'1': 'gpu_hang'}, 1, unhealthy=unhealthy)
        self.assertEqual(unhealthy, [])

    def test_a_breach_the_candidate_forges_is_not_one(self):
        # Exit 86 and the deadline's line from the candidate's own code, at once: the executor sees less
        # than the limit since go (or no deadline at all), so the result is what it was before the deadline,
        # an exit the client treats as an infrastructure error, and no GPU check runs.
        for deadline in (10, None):
            with self.subTest(deadline=deadline):
                envelope, canaries = staged({'1': 'forge_breach'}, deadline)
                self.assertEqual((envelope['exit_code'], canaries), (86, 0))
                self.assertNotIn('failure_kind', envelope)
                self.assertNotIn('deadline', envelope)

    def test_without_a_deadline_nothing_changes(self):
        # No manifest deadline (an older client, or proven bytes): the sync waits as before, and the stub
        # GPU's hang is invisible to it (the stub sync returns), so the kernel's own verdict stands.
        envelope, canaries = staged({'2': 'gpu_hang'}, None)
        self.assertEqual((envelope['exit_code'], canaries), (0, 0))
        self.assertNotIn('failure_kind', envelope)


# ---- the client --------------------------------------------------------------------------------------

TASK = 'silu_and_mul'
REGISTRY_ARTIFACTS = {'prepare.json': b'{"identity": {}}', 'candidate.so': b'candidate'}


class Judge:
    """A mocked judge for a registry task's staged measure, answering each request with the next outcome:
    ('deadline', canary_ok), ('not_started', canary_ok), ('kill', phase), ('pass', seconds), ('execution',
    error): a CUDA error the client cannot attribute without a rerun."""

    def __init__(self, evaluator, source, outcomes):
        from dataclasses import make_dataclass
        from .performance_reward import COMPILER
        Result = make_dataclass('Result', ['status', 'results', 'request_id'])
        self.manifests = []
        hashes = {**evaluator.hashes, 'kernel.py': hashlib.sha256(source.encode()).hexdigest(),
                  'measure_launcher.py': hashlib.sha256(evaluator.launcher.encode()).hexdigest(),
                  'staged_measure.py': hashlib.sha256(evaluator.staged.encode()).hexdigest()}
        digests = {k: hashlib.sha256(v).hexdigest() for k, v in REGISTRY_ARTIFACTS.items()}
        passed = {'sha256': hashes['kernel.py'], 'task_id': evaluator.task_id,
                  'reference_sha256': evaluator.hashes[evaluator.reference_name], 'compiler_version': COMPILER,
                  'numerically_correct': True, 'correct': True, 'eligible': True, 'latency_ms': 0.1,
                  'failure_kind': None, 'candidate_samples_ms': [0.1],
                  'baseline_ms': 1.0}

        def response(i, outcome):
            what, value = outcome
            envelope = {'stdout': '', 'stderr': '', 'source_hashes': hashes, 'isolation': 'test',
                        'device_uuid': evaluator.expected_device_uuid, 'artifact_sha256': digests,
                        'worker_step': 'measure', 'worker_cpu_seconds': {'user': 2.0, 'system': 1.0}}
            if what in ('deadline', 'not_started'):
                outcome_name = 'exceeded' if what == 'deadline' else 'not_started'
                envelope.update(exit_code=86 if what == 'deadline' else 87, failure_kind='kernel_deadline',
                                phase=f'kernel_deadline case=1 outcome={outcome_name} waited=10.003 limit=10',
                                deadline={'case': 1, 'outcome': outcome_name, 'waited_seconds': 10.003,
                                          'limit_seconds': 10.0},
                                canary={'ok': value, 'exit_code': 0 if value else 1})
            elif what == 'kill':
                envelope.update(exit_code=152, worker_cpu_seconds={'user': 87.0, 'system': 3.0}, phase=value)
            elif what == 'execution':
                failed = {**passed, 'numerically_correct': False, 'correct': False, 'eligible': False,
                          'failure_kind': 'execution', 'error': value}
                envelope.update(exit_code=0, stdout=json.dumps(failed))
            else:
                envelope.update(exit_code=0, stdout=json.dumps(passed), marks={'go': 100.0, 'measure': [100.0, 100.0 + value]})
            return Result('COMPLETED', {'evaluation': envelope}, f'r{i}')

        responses = iter([response(i, o) for i, o in enumerate(outcomes)])

        def execute(program, **kwargs):
            measure = next(item for item in program.instructions if item.get('op') == 'run'
                           and isinstance(item.get('args'), list) and len(item['args']) == 3)
            self.manifests.append(measure['args'][2])
            return next(responses)

        self.client = MagicMock()
        self.client.__enter__.return_value = self.client
        self.client.health.return_value = {'versions': {'tvm_tirx': COMPILER}, 'target': {'arch': 'sm_100a'},
                                           'instance_id': 'test'}
        self.client.execute.side_effect = execute

    @property
    def calls(self):
        return self.client.execute.call_count


def judged(outcomes, earlier=(), clock=None, **options):
    """(report, judge requests, the judge) of one evaluation of 'candidate' after ``earlier`` ones, with
    the episode clock ``clock`` and these KcoralEvaluator ``options``."""
    from . import episode_clock
    from .test_b200 import evaluate, make_evaluator, ready_build
    root = tempfile.mkdtemp()
    evaluator = make_evaluator(root, task=TASK, **options)
    judge = Judge(evaluator, 'candidate', [*earlier, *outcomes])
    build = lambda files: ready_build(files, REGISTRY_ARTIFACTS)
    with patch.dict('os.environ', {'TIRX_RL_RUNTIME': root}), \
            patch('examples.tirx_agent.kcoral_evaluator.Client', return_value=judge.client):
        for i, _ in enumerate(earlier):
            evaluate(evaluator, 'candidate', Path(root) / f'evaluation-{i:03d}', build=build)
        token = episode_clock.CLOCK.set(clock)
        try:
            report = evaluate(evaluator, 'candidate', Path(root) / 'evaluation', build=build)
        finally:
            episode_clock.CLOCK.reset(token)
    judge.root = Path(root)
    return report, judge.calls - len(earlier), judge


class ClientTests(unittest.TestCase):
    def test_two_confirmed_breaches_are_a_kernel_timeout(self):
        from .core import tool_result
        from .performance_reward import failure_credit
        report, calls, judge = judged([('deadline', True)] * 2 + [('pass', 5.0)])
        self.assertEqual((report['failure_kind'], report['limit_kind'], report['phase'], calls),
                         ('kernel_timeout', 'kernel_deadline', 'candidate_run case 1', 2))
        self.assertEqual((failure_credit(report), report['numerically_correct']), (-1., None))
        self.assertEqual([a['deadline']['outcome'] for a in report['kernel_timeout_attempts']], ['exceeded'] * 2)
        self.assertEqual([a['canary']['ok'] for a in report['kernel_timeout_attempts']], [True, True])
        self.assertEqual(len(report['kernel_timeout_retries']), 1)
        shown = tool_result(report, 1, None)
        self.assertEqual((shown['status'], shown['stage']), ('failed', 'gpu_run'))
        # The kernel_timeout text as before the deadline.
        self.assertEqual(shown['message'], 'The kernel did not finish within the time limit while running test '
                                           'case 1, in 2 separate runs. No result was produced.')
        self.assertEqual([m['launch_deadline_seconds'] for m in judge.manifests], [10, 10])
        self.assertEqual(json.loads((judge.root / 'evaluation.json').read_text())['failure_kind'], 'kernel_timeout')

    def test_one_confirmed_breach_then_a_verdict_keeps_the_verdict_and_records_both(self):
        report, calls, _ = judged([('deadline', True), ('pass', 5.0)])
        self.assertEqual((report['correct'], calls), (True, 2))
        self.assertEqual(report['kernel_phase_limits'][0]['deadline']['outcome'], 'exceeded')
        report, calls, _ = judged([('deadline', True), ('not_started', True), ('deadline', False)])
        self.assertEqual((report['failure_kind'], calls, report['numerically_correct']), ('kernel_deadline', 3, None))
        self.assertEqual(len(report['kernel_phase_limits']), 1)

    def test_a_confirmed_breach_and_a_cpu_limit_hang_agree(self):
        report, calls, _ = judged([('kill', 'candidate_run case 1'), ('deadline', True)])
        self.assertEqual((report['failure_kind'], report['limit_kind'], calls), ('kernel_timeout', 'kernel_deadline', 2))

    def test_a_breach_on_a_gpu_that_fails_its_check_is_ungraded_and_repeated(self):
        from .core import tool_result
        from .performance_reward import failure_credit
        report, calls, _ = judged([('deadline', False)] * 3)
        self.assertEqual((report['failure_kind'], calls, failure_credit(report)), ('kernel_deadline', 3, None))
        self.assertEqual(len(report['kernel_deadline_retries']), 2)
        shown = tool_result(report, 1, None)
        self.assertEqual((shown['status'], shown['stage']), ('not_graded', 'gpu_run'))
        self.assertTrue(shown['message'].startswith('The GPU did not start the kernel, or failed a health check '
                                                    'after the run.'))

    def test_a_launch_the_gpu_never_began_is_never_graded(self):
        from .performance_reward import failure_credit
        for canary in (True, False):
            with self.subTest(canary=canary):
                report, calls, _ = judged([('not_started', canary)] * 3)
                self.assertEqual((report['failure_kind'], calls, failure_credit(report)), ('kernel_deadline', 3, None))

    def test_an_unconfirmed_breach_is_ours_on_the_episode_clock(self):
        from .deferred_remeasure import infra_failure
        for outcome, excluded in ((('not_started', True), 3), (('deadline', False), 3), (('deadline', True), 0)):
            with self.subTest(outcome=outcome):
                clock = MagicMock()
                clock.mark.return_value = 'mark'
                judged([outcome] * 3, clock=clock)
                calls = [c for c in clock.exclude_since.call_args_list if c.args == ('judge_infra_failure', 'mark')]
                self.assertEqual(len(calls), excluded)
        self.assertTrue(infra_failure({'failure_kind': 'kernel_deadline', 'deadline': {'outcome': 'not_started'},
                                       'canary': {'ok': True}}))
        self.assertTrue(infra_failure({'failure_kind': 'kernel_deadline', 'deadline': {'outcome': 'exceeded'},
                                       'canary': {'ok': False}}))
        self.assertFalse(infra_failure({'failure_kind': 'kernel_deadline', 'deadline': {'outcome': 'exceeded'},
                                        'canary': {'ok': True}}))

    def test_the_cpu_limit_backstop_still_needs_two_attempts(self):
        report, calls, judge = judged([('kill', 'candidate_run case 1')] * 2)
        self.assertEqual((report['failure_kind'], report['limit_kind'], calls),
                         ('kernel_timeout', 'gpu_worker_cpu_limit', 2))
        self.assertEqual(report['error'], 'The kernel did not finish within the time limit while running test case 1, '
                                          'in 2 separate runs. No result was produced.')
        self.assertTrue(all(m['launch_deadline_seconds'] == 10 for m in judge.manifests))

    def test_proven_bytes_get_no_deadline_and_are_never_graded_by_one(self):
        # Bytes measured correct earlier in the episode: no deadline in the request; a deadline envelope
        # (which the judge cannot send without one) is repeated like any proven outcome without a verdict.
        report, calls, judge = judged([('pass', 5.0)], earlier=[('pass', 5.0)])
        self.assertEqual((report['correct'], calls), (True, 1))
        self.assertEqual(judge.manifests[0]['launch_deadline_seconds'], 10)
        self.assertNotIn('launch_deadline_seconds', judge.manifests[1])
        report, calls, _ = judged([('deadline', True), ('pass', 5.0)], earlier=[('pass', 5.0)])
        self.assertEqual((report['correct'], calls), (True, 2))

    def test_a_deadline_in_the_execution_rerun_is_no_verdict(self):
        # An execution error only a rerun can attribute; the rerun ends at the deadline. Same as any other
        # outcome of the rerun: not the same error, so gpu_execution_unconfirmed, ungraded. The rerun has
        # the deadline (unproven bytes).
        from .performance_reward import failure_credit
        error = 'CUDA error: cudaErrorUnknown: unknown error'
        report, calls, judge = judged([('execution', error), ('deadline', True)])
        self.assertEqual((report['failure_kind'], calls, failure_credit(report)), ('gpu_execution_unconfirmed', 2, None))
        self.assertEqual(report['execution_rerun']['failure_kind'], 'kernel_deadline')
        self.assertEqual([m.get('launch_deadline_seconds') for m in judge.manifests], [10, 10])

    def test_the_deadline_is_a_fixed_floor_within_the_executor_bounds(self):
        from . import kcoral_evaluator as evaluator
        executor = module('remote_executor')
        self.assertEqual(evaluator.LAUNCH_DEADLINE_SECONDS, 10)
        self.assertTrue(executor.DEADLINE_MIN_SECONDS <= evaluator.LAUNCH_DEADLINE_SECONDS
                        <= executor.DEADLINE_MAX_SECONDS)
        # Every calibrated reference kernel takes under 1/1000 of it (ms against s): a task slow enough to
        # break that needs the deadline revisited.
        data = json.loads((BASE / 'harness-calibration.json').read_text())
        self.assertLess(max(t['reference_ms'] for t in data['tasks'].values()), evaluator.LAUNCH_DEADLINE_SECONDS)

    def test_with_the_switch_off_the_request_is_the_base_one(self):
        report, calls, judge = judged([('kill', 'candidate_run case 1')] * 2, launch_deadline=False)
        self.assertEqual((report['failure_kind'], calls), ('kernel_timeout', 2))
        self.assertTrue(all('launch_deadline_seconds' not in m for m in judge.manifests))


class RunnerTests(unittest.TestCase):
    def compile_command(self, manifest):
        """compile_user's run-sandbox command arguments for ``manifest``, with the compile stubbed."""
        runner = module('remote_runner')
        seen = {}

        class Stop(Exception):
            pass

        with tempfile.TemporaryDirectory() as workspace:
            (Path(workspace) / '.compiled').mkdir()
            for name in ('kernel.so', 'kernel.json'):
                (Path(workspace) / '.compiled' / name).write_bytes(b'x')
            box = types.SimpleNamespace(workspace=Path(workspace), close=lambda: None)

            def command(trusted, files, args, **kwargs):
                seen.update(kwargs)
                raise Stop()
            with patch.object(runner, '_user_files', return_value={}), \
                    patch.object(runner, '_tirx_files', return_value=({}, None)), \
                    patch.object(runner, '_launch', return_value=({'exit_code': 0}, box)), \
                    patch.object(runner, '_command', command), self.assertRaises(Stop):
                runner.compile_user({}, manifest, [])
        return seen

    def test_the_run_sandbox_gets_the_deadline_only_when_asked(self):
        runner = module('remote_runner')
        self.assertEqual(self.compile_command({'files': {}, 'launch_deadline': True})['env_extra'],
                         {runner.DEADLINE_ENV: '10'})
        self.assertIsNone(self.compile_command({'files': {}})['env_extra'])
        with self.assertRaises(ValueError):
            runner.compile_user({}, {'files': {}, 'launch_deadline': 10}, [])

    def test_the_client_asks_for_the_deadline_unless_the_switch_is_off(self):
        from .gpu_run import GpuRunner
        for enabled in (True, False):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as directory:
                runner = GpuRunner('http://judge', directory, launch_deadline=enabled)
                seen = {}
                with patch.object(runner, 'execute', lambda p, *a, **k: seen.update(p=p) or ({}, {})):
                    runner.request({'k.py': b''}, [], Path(directory) / 'stem')
                manifest = next(i['args'][1] for i in seen['p'].instructions
                                if i.get('op') == 'run' and len(i.get('args') or []) == 3)
                self.assertEqual(manifest.get('launch_deadline'), True if enabled else None)

    def test_a_hung_launch_reads_as_the_time_limit(self):
        from .gpu_run import GpuRunner
        stub = types.SimpleNamespace(limit=40)
        service = {'status': 'COMPLETED'}
        deadline = {'exit_code': 86, 'stdout': '', 'stderr': 'tirx-run-launch-deadline outcome=exceeded waited=10.0 limit=10\n',
                    'step': 'run', 'launch_deadline': {'outcome': 'exceeded'}}
        timed_out = {'exit_code': None, 'stdout': '', 'stderr': '', 'step': 'run', 'timed_out': True}
        killed = {'exit_code': 152, 'stdout': '', 'stderr': '', 'step': 'run'}
        expected = ('[GPU runs used: 1 of 40; 39 left]\n'
                    'run_kernel: the GPU launch was stopped at its time limit; the kernel may not terminate.', 1)
        for envelope in (deadline, timed_out, killed):
            with self.subTest(envelope=envelope):
                self.assertEqual(GpuRunner.describe(stub, envelope, service, 1), expected)

    def test_a_launch_the_gpu_never_began_is_not_counted(self):
        import asyncio
        from .gpu_run import GpuRunner
        envelope = {'exit_code': 87, 'stdout': '', 'stderr': '', 'step': 'run',
                    'launch_deadline': {'outcome': 'not_started', 'waited_seconds': 10.0, 'limit_seconds': 10.0}}
        with tempfile.TemporaryDirectory() as directory:
            runner = GpuRunner('http://judge', directory)
            with patch.object(runner, 'request', return_value=(envelope, {'status': 'COMPLETED'})):
                result, writes = asyncio.run(runner._run(['/workspace/k.py'], {'/workspace/k.py': b''},
                                                         '/workspace/k.py', None, '/workspace/run-output.npz'))
        self.assertEqual((result['exit_code'], runner.used, writes), (1, 0, []))
        self.assertEqual(result['output'], 'run_kernel: the GPU service was unavailable (the GPU did not start the '
                                           'launch); nothing ran and the run was not counted. Try again later.')

    def test_a_breach_the_runner_cannot_vouch_for_is_none(self):
        runner = module('remote_runner')
        line = 'tirx-run-launch-deadline outcome=exceeded waited=10.0 limit=10\n'
        self.assertIsNotNone(runner.launch_deadline({'exit_code': 86, 'stderr': line}, 10, 10.5))
        for result, deadline, seconds in (({'exit_code': 1, 'stderr': line}, 10, 30),
                                          ({'exit_code': 86, 'stderr': 'no line\n'}, 10, 30),
                                          ({'exit_code': 87, 'stderr': line}, 10, 30),
                                          ({'exit_code': 86, 'stderr': line}, None, 30),    # no deadline set
                                          ({'exit_code': 86, 'stderr': line}, 10, 0.3),     # at once: forged
                                          ({'exit_code': 86, 'stderr': line}, 20, 30)):     # another limit
            with self.subTest(result=result, deadline=deadline, seconds=seconds):
                self.assertIsNone(runner.launch_deadline(result, deadline, seconds))
        self.assertFalse(runner._suspect({'exit_code': 0, 'stdout': 'ok', 'stderr': ''}))

    def test_the_help_is_true_with_the_switch_on_or_off(self):
        import gzip
        import io
        import tarfile
        from . import run_tool

        def seeded_help(launch_deadline):
            with tarfile.open(fileobj=io.BytesIO(gzip.decompress(run_tool.archive(launch_deadline)))) as tar:
                return ' '.join(tar.extractfile('run_kernel.py').read().decode().split('"""')[1].split())
        on, off = seeded_help(True), seeded_help(False)
        self.assertIn('each GPU run has a time limit of 90 s on the GPU and its compile has its own; the '
                      'checked launch may run for up to 10 s on the GPU, the --bench and --profile launches only to '
                      "the run's limit; an episode has a limited number of GPU runs", on)
        self.assertIn('each GPU run has a time limit of 90 s on the GPU and its compile has its own; an '
                      'episode has a limited number of GPU runs', off)
        self.assertNotIn('10 s', off)
        self.assertEqual(run_tool.archive(), run_tool.archive(True))

    def test_a_refunded_run_is_ours_on_the_episode_clock(self):
        import asyncio
        from . import episode_clock
        from .gpu_run import GpuRunner
        envelopes = {'not_started': {'exit_code': 87, 'stdout': '', 'stderr': '', 'step': 'run',
                                     'launch_deadline': {'outcome': 'not_started'}},
                     'unavailable': {'step': 'unavailable', 'error': 'the GPU failed its check after an earlier run'},
                     'ran': {'exit_code': 0, 'stdout': 'ran k once', 'stderr': '', 'step': 'run'}}
        for name, envelope in envelopes.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                runner = GpuRunner('http://judge', directory)
                clock = MagicMock()
                clock.mark.return_value = 'mark'
                token = episode_clock.CLOCK.set(clock)
                try:
                    with patch.object(runner, 'request', return_value=(envelope, {'status': 'COMPLETED'})):
                        asyncio.run(runner._run(['/workspace/k.py'], {'/workspace/k.py': b''}, '/workspace/k.py',
                                                None, '/workspace/run-output.npz'))
                finally:
                    episode_clock.CLOCK.reset(token)
                excluded = [c for c in clock.exclude_since.call_args_list if c.args == ('judge_infra_failure', 'mark')]
                self.assertEqual((len(excluded), runner.used), (0, 1) if name == 'ran' else (1, 0))

if __name__ == '__main__':
    unittest.main()
