"""The staged measure gives the unstaged measure's verdict and report: CPU-only, with a stub GPU.

python3 -m unittest examples.tirx_agent.test_staged_measure -v

remote_executor's prepare_measure / measure_prepared run the real measure_launcher.py, task_worker.py
and staged_measure.py, unstaged (the launcher runs the entry's measure step after go) and staged (the
launcher derives the cases before ready), in a plain subprocess instead of bubblewrap. A stub
tvm_ffi / tvm_tirx / gpu_timing runs the "kernel" (a Python stand-in) on NumPy buffers and Torch on
the CPU, and the seed is forced, so both paths see the same cases: their envelopes must agree on
everything the client reads (exit code, report, crash phase and signal, timeout).

STAGED_PARITY_TASKS (comma-separated registry tasks, default silu_and_mul) widens the sweep.
"""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
FAKE_VERSION = '0.0.0-stub'

# Stub GPU modules: on the path of every launcher and worker process of these tests.
STUB_SITE = r'''
import os
if os.environ.get('TIRX_STUB_GPU'):
    os.getuid = lambda: 65534  # the sandbox's unprivileged user
    seed = os.environ.get('TIRX_STUB_SEED')
    if seed:
        import secrets
        secrets.randbits = lambda bits: int(seed)
'''
STUB_TVM_FFI = r'''
import torch
_to = torch.Tensor.to
def _cpu(self, *args, **kwargs):  # the measure puts Torch tensors on 'cuda'; the stub runs them on the CPU
    return _to(self, *['cpu' if a == 'cuda' else a for a in args], **kwargs)
torch.Tensor.to = _cpu
class Module:
    def __init__(self, namespace): self.namespace = namespace
def load_module(path):
    namespace = {'__name__': 'stub_candidate'}
    exec(compile(open(path).read(), path, 'exec'), namespace)
    return Module(namespace)
'''
STUB_TVM = r'''
import numpy as np
__version__ = %r
class _Array:
    def __init__(self, data): self.data = data
    def copyfrom(self, source):
        if source.shape != self.data.shape or source.dtype != self.data.dtype:
            raise ValueError('copyfrom: shape or dtype differs')
        self.data[...] = source
    def numpy(self): return self.data.copy()
    def _create_view(self, shape): return _Array(self.data.reshape(shape))
class _Device:
    exist, device_name, compute_version = True, 'stub', '10.0'
    def sync(self): pass
def cuda(index=0): return _Device()
class runtime:
    @staticmethod
    def empty(shape, dtype, device):
        import ml_dtypes
        return _Array(np.zeros(shape, dtype=ml_dtypes.bfloat16 if dtype == 'bfloat16' else dtype))
class target:
    class Target:
        def __init__(self, spec): self.spec = spec
        def export(self): return dict(self.spec)
''' % FAKE_VERSION
STUB_CODEGEN = r'''
class Executable:
    def __init__(self, module): self.module = module
    def __call__(self, *args): return self.module.namespace['main'](*args)
'''
STUB_TIMING = r'''
"""Stub of gpu_timing: three repeats of three warmup calls; fixed samples."""
TIMER_ID = 'tirx-harness-0.1.3-time-fn-v1'
BACKENDS = []
def samples_ms(function, args, *, number=50, repeat=3):
    samples = []
    for index in range(repeat):
        for _ in range(3):
            function(*args)
        samples.append(1.0 + index)
        BACKENDS.append('stub')
    return samples
'''
# The digest of the timed function's arguments in place of a backend name.
DIGEST_TIMING = r'''
def samples_ms(function, args, *, number=50, repeat=3):
    import hashlib, torch
    data = [a.contiguous().view(torch.uint8).numpy() if isinstance(a, torch.Tensor) else a.data for a in args]
    BACKENDS.append(hashlib.sha256(b''.join(a.tobytes() for a in data)).hexdigest())
    return [1.0]
'''
# The stand-in candidate: Torch's answer written into the output buffers, with a behaviour at its
# n-th call (a case is one call; timing calls follow the last case).
KERNEL = r'''
import importlib, os, signal, time
import numpy as np
from task_worker import from_torch, to_torch
ORACLE = importlib.import_module(%(oracle)r)
BEHAVIOUR = %(behaviour)r
calls = 0
if BEHAVIOUR.get('exit') == 'crash':
    import atexit
    atexit.register(os.kill, os.getpid(), signal.SIGSEGV)
def main(*arrays):
    global calls
    calls += 1
    action = BEHAVIOUR.get(str(calls))
    if action == 'error':
        raise RuntimeError('CUDA error: cudaErrorIllegalAddress: an illegal memory access was encountered')
    if action == 'crash':
        os.kill(os.getpid(), signal.SIGSEGV)
    if action == 'hang':
        time.sleep(60)
    names = [name for name, *_ in ORACLE.BUFFERS]
    state = {name: array.data.reshape(shape) for array, (name, shape, *_) in zip(arrays, ORACLE.BUFFERS)}
    tensors = [to_torch(state[name], 'cpu') for name in names]
    dtypes = {name: dtype for name, _, dtype, _ in ORACLE.BUFFERS}
    for name, value in ORACLE.torch_reference(*tensors).items():
        state[name][...] = from_torch(value, dtypes[name])
        if action == 'wrong':
            state[name].view(np.uint8)[...] = 0x7f  # a large wrong value everywhere
'''


def stub_environment(directory):
    """Write the stub modules under directory; return it (for PYTHONPATH)."""
    root = Path(directory)
    (root / 'tvm_tirx').mkdir(parents=True)
    (root / 'sitecustomize.py').write_text(STUB_SITE)
    (root / 'tvm_ffi.py').write_text(STUB_TVM_FFI)
    (root / 'tvm_tirx' / '__init__.py').write_text(STUB_TVM)
    (root / 'tvm_tirx' / 'tirx.py').write_text('')
    (root / 'tvm_tirx' / 'codegen.py').write_text(STUB_CODEGEN)
    return root


def executor():
    module = types.ModuleType('remote_executor_under_test')
    exec((BASE / 'remote_executor.py').read_text(), module.__dict__)
    return module


class Box:
    def __init__(self, root): self.root, self.workspace = root, root / 'work'
    def close(self): shutil.rmtree(self.root, ignore_errors=True)


def stub_launch(stub, seed, budget):
    """A remote_executor._sandbox_launch without bubblewrap: the trusted files in a directory, the
    /opt paths pointed at it, the stub modules on the path and the seed forced."""
    def launch(files, program, *, gpu, large_compile, artifacts=None, seconds=None, wall=None, env_extra=None):
        root = Path(tempfile.mkdtemp(prefix='stub-sandbox-'))
        trusted = root / 'trusted'
        trusted.mkdir()
        (root / 'work' / '.kcoral').mkdir(parents=True)
        for name, source in files.items():
            source = source.replace("'/work/.kcoral/", f"'{root}/work/.kcoral/")
            source = source.replace("'/opt/trusted'", repr(str(trusted))).replace("'/opt/artifacts'", repr(str(artifacts)))
            (trusted / name).write_text(source)
        (trusted / 'gpu_timing.py').write_text(STUB_TIMING)
        command = [sys.executable, str(trusted / Path(program[0]).name), *program[1:]]
        prlimit = shutil.which('prlimit')
        if prlimit:
            command = [prlimit, f'--cpu={budget}:{budget + 5}', '--', *command]
        env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'PYTHONPATH': str(stub), 'TIRX_STUB_GPU': '1',
               'TIRX_STUB_SEED': str(seed), 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', **(env_extra or {})}
        return Box(root), command, env, [str(trusted)]
    return launch


def judge_files(task, size=None):
    from .task_registry import trusted_files
    task_id, worker, reference, files = trusted_files(task, size)
    return worker, reference[:-3], {**files, 'measure_launcher.py': (BASE / 'measure_launcher.py').read_text(),
                                    'staged_measure.py': (BASE / 'staged_measure.py').read_text()}


def prepared_identity(kernel):
    """prepare.json as the worker's prepare step writes it, without the fields the measure ignores."""
    import hashlib
    return {'identity': {'task_id': None, 'sha256': hashlib.sha256(kernel.encode()).hexdigest(),
                         'compiled': True, 'numerically_correct': None, 'correct': False, 'eligible': False,
                         'timer_id': 'tirx-harness-0.1.3-time-fn-v1', 'compiler_version': FAKE_VERSION,
                         'arch': 'sm_100a'},
            'target': {'kind': 'cuda', 'arch': 'sm_100a'}}


# Appended to the oracle module for slow_plan: every reference takes longer than any budget here.
SLOW_REFERENCE = """
import time as _time
_reference = reference
def reference(inputs):
    _time.sleep(60)
    return _reference(inputs)
"""


def measure(task, behaviour, staged, *, seed=1234, size=None, budget=8, slow_plan=False,
            timing_only=False, time_baseline=False):
    """The envelope (or the raised error's text) of one stub measure of the stand-in kernel."""
    import hashlib
    worker, oracle, files = judge_files(task, size)
    if slow_plan:
        files[oracle + '.py'] += SLOW_REFERENCE
    sys.path.insert(0, str(BASE))
    try:
        oracle_module = __import__(oracle)
    finally:
        sys.path.remove(str(BASE))
    ranks = [len(shape) for _, shape, _, _ in oracle_module.BUFFERS]
    kernel = KERNEL % {'oracle': oracle, 'behaviour': behaviour}
    files = {**files, 'kernel.py': kernel}
    prepare = prepared_identity(kernel)
    prepare['candidate_parameter_ranks'] = ranks
    artifacts = {'prepare.json': json.dumps(prepare).encode(), 'candidate.so': kernel.encode()}
    module = executor()
    with tempfile.TemporaryDirectory() as request, tempfile.TemporaryDirectory() as stub:
        module._sandbox_launch = stub_launch(stub_environment(stub), seed, 60)
        module._device_uuid = lambda: 'uuid'
        module._budget = lambda large: budget
        module.READY_TIMEOUT, module.PLAN_TIMEOUT = 20, budget
        (Path(request) / 'prepared').mkdir()
        for name, data in artifacts.items():
            (Path(request) / 'prepared' / name).write_bytes(data)
        manifest = {'artifact_sha256': {k: hashlib.sha256(v).hexdigest() for k, v in artifacts.items()},
                    'large_compile': False, **({'staged': True} if staged else {}),
                    **({'timing_only': True} if timing_only else {}),
                    **({'time_baseline': True} if time_baseline else {})}
        cwd = os.getcwd()
        os.chdir(request)
        try:
            prepared = module.prepare_measure(files, worker, manifest)
            return module.measure_prepared(prepared)
        except Exception as error:
            return {'raised': f'{type(error).__name__}: {error}'}
        finally:
            os.chdir(cwd)


def verdict(envelope):
    """What the client reads from an envelope (kcoral_evaluator._measure): the exit code, the report,
    and for a crash its signal and phase; for a raised measure the error text up to the CPU figures."""
    if 'raised' in envelope:
        return {'raised': envelope['raised'].split('; sandbox cpu')[0]}
    report = None
    if envelope['exit_code'] == 0:
        report = json.loads(envelope['stdout'])
    return {'exit_code': envelope['exit_code'], 'report': report, 'failure_kind': envelope.get('failure_kind'),
            'signal': envelope.get('signal'), 'phase': envelope.get('phase')}


# Stand-in kernels: a behaviour at the n-th call (cases first, then the timing calls).
KERNELS = {
    'correct': {},
    'wrong_first_case': {'1': 'wrong'},
    'wrong_third_case': {'3': 'wrong'},
    'execution_error_second_case': {'2': 'error'},
    'crash_second_case': {'2': 'crash'},
    'wrong_then_crash': {'2': 'wrong', '4': 'crash'},
    'crash_in_timing': {'12': 'crash'},  # every oracle has at most 10 cases
    'hang_first_case': {'1': 'hang'},
}


class StagedMeasureParityTests(unittest.TestCase):
    TASKS = os.environ.get('STAGED_PARITY_TASKS', 'silu_and_mul').split(',')

    def test_verdicts_match_the_unstaged_measure(self):
        outcomes = {}
        for task in self.TASKS:
            for name, behaviour in KERNELS.items():
                with self.subTest(task=task, kernel=name):
                    old, new = (measure(task, behaviour, staged) for staged in (False, True))
                    self.assertEqual(verdict(old), verdict(new))
                    outcomes.setdefault(task, {})[name] = summary(verdict(new))
                    # The GPU run's wall time (the lease hold on the judge) of each path.
                    print(json.dumps({'task': task, 'kernel': name, 'verdict': outcomes[task][name],
                                      'measure_run_seconds': [run_seconds(old), run_seconds(new)]}), flush=True)
        outcomes = outcomes[self.TASKS[0]]
        self.assertEqual(outcomes['correct'], 'correct')
        self.assertEqual(outcomes['wrong_first_case'], 'correctness@1')
        self.assertEqual(outcomes['wrong_third_case'], 'correctness@3')
        self.assertEqual(outcomes['execution_error_second_case'], 'execution')
        self.assertEqual(outcomes['crash_second_case'], 'runtime_crash@candidate_run case 2')
        self.assertEqual(outcomes['wrong_then_crash'], 'correctness@2')  # fail-fast: case 4 never runs
        self.assertEqual(outcomes['crash_in_timing'], 'runtime_crash@candidate_timing')
        self.assertTrue(outcomes['hang_first_case'].startswith('raised TimeoutExpired'), outcomes['hang_first_case'])

    def test_a_plan_past_its_budget_is_the_measure_timeout(self):
        # Unstaged, deriving the cases ran out of the measure's budget; staged, the ready wait's.
        # The client reads both as the measure's timeout (gpu_timeout), never an outage.
        for staged, phase in ((False, 'trusted_setup'), (True, 'trusted_plan')):
            with self.subTest(staged=staged):
                raised = measure(self.TASKS[0], {}, staged, slow_plan=True)['raised']
                self.assertTrue(raised.startswith(f"TimeoutExpired: Command 'measure: last phase {phase}; "), raised)

    def test_a_different_seed_is_a_different_case_set(self):
        old = verdict(measure(self.TASKS[0], {}, True, seed=1))
        new = verdict(measure(self.TASKS[0], {}, True, seed=2))
        self.assertEqual((old['report']['input_seed'], new['report']['input_seed']), (1, 2))

    def test_the_plan_is_ready_before_go_and_named_in_the_marks(self):
        envelope = measure(self.TASKS[0], {}, True)
        launcher = envelope['marks']['launcher']
        self.assertGreater(launcher['staged']['cases'], 0)
        self.assertGreaterEqual(launcher['staged']['plan_seconds'], 0)
        self.assertNotIn('staged', measure(self.TASKS[0], {}, False)['marks']['launcher'])


class TimingOnlyTests(unittest.TestCase):
    """A request that only times a kernel (manifest timing_only; start_grade.py)."""

    def test_it_times_as_a_full_measure_and_gives_no_verdict(self):
        full, only = (measure('silu_and_mul', {}, True, timing_only=flag) for flag in (False, True))
        cases = len(json.loads(full['stdout'])['correctness_cases'])
        full, report = json.loads(full['stdout']), json.loads(only['stdout'])
        self.assertTrue(report['timing_only'])
        self.assertEqual((report['correct'], report['eligible'], report['numerically_correct'], report['failure_kind']),
                         (False, False, None, None))
        self.assertNotIn('correctness_cases', report)
        for field in ('sha256', 'timer_id', 'compiler_version', 'timing_backends'):
            self.assertEqual(report[field], full[field])
        for field in ('latency_ms', 'candidate_samples_ms'):
            self.assertEqual(type(report[field]), type(full[field]))
        self.assertGreater(cases, 1)
        self.assertEqual(only['marks']['launcher']['staged']['cases'], 1)
        self.assertEqual([name for name, _ in only['marks']['phases']],
                         ['go', 'bridge_ready', 'loaded', 'buffers_ready', 'copied_in', 'launched', 'copied_out',
                          'timing', 'candidate_timed', 'printed'])

    def test_it_is_timed_on_the_buffers_a_full_measure_ends_with(self):
        # The kernel's inputs at its last call, the same call in both kinds of measure: the last case's.
        with mock.patch.object(sys.modules[__name__], 'STUB_TIMING', STUB_TIMING + DIGEST_TIMING):
            full, only = (json.loads(measure('silu_and_mul', {}, True, timing_only=flag, time_baseline=True)['stdout'])
                          ['timing_backends'] for flag in (False, True))
        self.assertEqual([len(digest) for digest in only], [64, 64])
        self.assertEqual(only, full)

    def test_a_failing_kernel_is_a_failure_and_a_wrong_output_goes_unjudged(self):
        self.assertEqual(json.loads(measure('silu_and_mul', {'1': 'error'}, True, timing_only=True)['stdout'])
                         ['failure_kind'], 'execution')
        wrong = json.loads(measure('silu_and_mul', {'1': 'wrong'}, True, timing_only=True)['stdout'])
        self.assertEqual((wrong['failure_kind'], wrong['correct']), (None, False))

    def test_it_needs_the_staged_measure(self):
        only = executor()._timing_only
        self.assertFalse(only({'staged': True}))
        self.assertTrue(only({'staged': True, 'timing_only': True}))
        for manifest in ({'timing_only': True}, {'staged': True, 'timing_only': 'yes'}):
            with self.assertRaises(ValueError):
                only(manifest)


class BaselineTests(unittest.TestCase):
    """The task's reference is timed only for a request that asks for it (manifest time_baseline)."""

    def test_only_a_request_that_asks_times_it_and_nothing_else_differs(self):
        for staged in (False, True):
            with self.subTest(staged=staged):
                plain, asked = (measure('silu_and_mul', {}, staged, budget=60, time_baseline=flag) for flag in (False, True))
                reports = [json.loads(envelope['stdout']) for envelope in (plain, asked)]
                self.assertEqual(reports[1].pop('baseline_samples_ms'), [1., 2., 3.])
                self.assertEqual(reports[1].pop('baseline_ms'), 2.)
                self.assertEqual([r.pop('timing_backends') for r in reports], [['stub'] * 3, ['stub'] * 6])
                self.assertEqual(*reports)
        self.assertNotIn('baseline_timed', [name for name, _ in plain['marks']['phases']])
        self.assertIn('baseline_timed', [name for name, _ in asked['marks']['phases']])

    def test_what_follows_the_kernels_timing_is_ours_without_a_baseline_too(self):
        for staged in (False, True):
            for asked in (False, True):
                with self.subTest(staged=staged, asked=asked):
                    crashed = measure('silu_and_mul', {'exit': 'crash'}, staged, budget=60, time_baseline=asked)
                    self.assertEqual((crashed['exit_code'], crashed.get('failure_kind')), (-signal.SIGSEGV, None))
                    self.assertEqual(crashed['phase'], 'trusted_timing')

    def test_the_fallback_run_keeps_the_request(self):
        module, seen = executor(), []
        module._device_uuid = lambda: 'uuid'
        module.measure_isolated = lambda files, entry, manifest: seen.append(manifest) or {'marks': {}}
        for asked in (False, True):
            prepared = module._PreparedMeasure({}, 'entry', {})
            prepared.time_baseline, prepared.closed = asked, True
            prepared.proc = mock.Mock(returncode=1)
            module.measure_prepared(prepared)
        self.assertEqual([m.get('time_baseline', False) for m in seen], [False, True])

    def test_the_manifest_value_is_a_boolean(self):
        environment = executor()._baseline_env
        self.assertEqual((environment({}), environment({'time_baseline': False})), ({}, {}))
        self.assertEqual(list(environment({'time_baseline': True}).values()), ['1'])
        with self.assertRaises(ValueError):
            environment({'time_baseline': 'yes'})
        module = executor()
        for name in ('b200_worker', 'attention_worker', 'task_worker'):
            self.assertIn(f"TIME_BASELINE_ENV = '{module.TIME_BASELINE_ENV}'", (BASE / f'{name}.py').read_text())

    def test_gemm_and_attention_time_theirs_only_when_asked(self):
        # Their own workers, measured with a stand-in that computes the answer on the CPU.
        for task in ('gemm', 'attention'):
            with self.subTest(task=task):
                plain, asked = (legacy_measure(task, flag) for flag in (False, True))
                self.assertTrue(plain['correct'] and asked['correct'])
                self.assertEqual((asked.pop('baseline_ms'), asked.pop('baseline_samples_ms')), (2., [1., 2., 3.]))
                self.assertEqual([r.pop('timing_backends') for r in (plain, asked)], [['stub'] * 3, ['stub'] * 6])
                self.assertEqual(plain, asked)


# The answers of the two tasks whose workers are their own, in NumPy.
LEGACY_KERNEL = {
    'gemm': '''
import ml_dtypes
def main(a, b, c):
    a, b = (x.data.reshape(128, 128).astype('float32') for x in (a, b))
    c.data.reshape(128, 128)[...] = (a @ b.T).astype(ml_dtypes.bfloat16)
''',
    'attention': '''
import ml_dtypes
from attention_reference import reference
def main(q, k, v, o):
    o.data[...] = reference(*(x.data.astype('float32') for x in (q, k, v))).astype(ml_dtypes.bfloat16)
'''}


def legacy_measure(task, time_baseline):
    """The report of b200_worker's or attention_worker's measure step on the stub GPU."""
    import hashlib
    worker, _, files = judge_files(task)
    kernel = LEGACY_KERNEL[task]
    files = {**files, 'kernel.py': kernel, worker: files[worker].replace("device='cuda'", "device='cpu'")}
    prepare = {**prepared_identity(kernel), 'size': 128, 'generated_code': {}, 'candidate_mma': [],
               'candidate_parameter_ranks': [2] * (3 if task == 'gemm' else 4)}
    module = executor()
    with tempfile.TemporaryDirectory() as stub, tempfile.TemporaryDirectory() as artifacts:
        (Path(artifacts) / 'prepare.json').write_text(json.dumps(prepare))
        for name in ('candidate.so', 'reference.so'):
            (Path(artifacts) / name).write_text(kernel)
        launch = stub_launch(stub_environment(stub), 1234, 60)
        box, command, env, _ = launch(files, ('/opt/trusted/' + worker, 'measure'), gpu=True, large_compile=False,
                                      artifacts=artifacts, env_extra=module._baseline_env({'time_baseline': time_baseline}))
        for path in (box.root / 'trusted').iterdir():  # these two also name files below the directories
            path.write_text(path.read_text().replace('/opt/trusted', str(box.root / 'trusted'))
                            .replace('/opt/artifacts', artifacts))
        try:
            done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
        finally:
            box.close()
    if done.returncode:
        raise RuntimeError(done.stderr[-3000:])
    return json.loads(done.stdout)


class PhaseMarksTest(unittest.TestCase):
    """The phase times of a staged measure: in the envelope's marks, and nothing else reads them."""

    def test_a_correct_measure_marks_every_phase_in_order(self):
        envelope = measure('silu_and_mul', {}, True)
        marks, cases = envelope['marks'], len(json.loads(envelope['stdout'])['correctness_cases'])
        each = ['copied_in', 'launched', 'copied_out', 'assessed']
        self.assertEqual([name for name, _ in marks['phases']],
                         ['go', 'bridge_ready', 'loaded', 'buffers_ready',
                          *(name for i in range(cases) for name in (f'case {i + 1}', *each)),
                          'timing', 'candidate_timed', 'printed'])
        times = [at for _, at in marks['phases']]
        self.assertEqual(times, sorted(times))
        self.assertLessEqual(marks['go'] - 0.001, times[0])
        self.assertLessEqual(times[-1], marks['exit'] + 0.001)
        self.assertLessEqual(marks['exit'], marks['reaped'])

    def test_a_crash_keeps_the_marks_up_to_it(self):
        envelope = measure('silu_and_mul', {'2': 'crash'}, True)
        self.assertEqual(envelope['marks']['phases'][-1][0], 'copied_in')
        self.assertEqual(envelope['failure_kind'], 'runtime_crash')

    def test_missing_or_garbage_marks_change_nothing_else(self):
        import copy
        plain = measure('silu_and_mul', {'2': 'wrong'}, True)
        real = executor
        for found in (lambda box, since: [], lambda box, since: [['go', 1.0]]):
            def patched(found=found):
                module = real()
                module._sandbox_marks = found
                return module
            with mock.patch.object(sys.modules[__name__], 'executor', patched):
                other = measure('silu_and_mul', {'2': 'wrong'}, True)
            self.assertEqual(verdict(copy.deepcopy(plain)), verdict(other))


def run_seconds(envelope):
    """Seconds of the measure_prepared run (marks['measure']), or None for a raised measure."""
    span = (envelope.get('marks') or {}).get('measure')
    return round(span[1] - span[0], 3) if span else None


def summary(result):
    """A short name for a verdict: correct, <failure_kind>@<case>, runtime_crash@<phase>, raised ..."""
    if 'raised' in result:
        return 'raised ' + result['raised'][:60]
    if result['failure_kind'] == 'runtime_crash':
        return f"runtime_crash@{result['phase']}"
    report = result['report']
    if report is None:
        return f"exit {result['exit_code']}"
    if report.get('correct'):
        return 'correct'
    cases = report.get('correctness_cases') or []
    return f"{report['failure_kind']}@{len(cases)}" if report['failure_kind'] == 'correctness' else report['failure_kind']


class RunCasesTests(unittest.TestCase):
    """staged_measure.run_cases over a Plan is task_worker.check_cases, case for case."""

    def test_same_reports_failures_and_tensors(self):
        sys.path.insert(0, str(BASE))
        try:
            import importlib
            import numpy as np
            import staged_measure
            import task_worker
            for oracle_name in ('silu_mul_reference', 'add_rmsnorm_reference', 'mxfp8_reference'):
                oracle = importlib.import_module(oracle_name)
                cases = [(name, *staged_measure.derive_case(oracle, inputs)) for name, inputs in oracle.cases(7)]
                for wrong_at in (None, 1, 3):
                    with self.subTest(oracle=oracle_name, wrong_at=wrong_at):
                        calls = [0]

                        def run(state, calls=calls, wrong_at=wrong_at, oracle=oracle):
                            calls[0] += 1
                            tensors = [task_worker.to_torch(state[n], 'cpu') for n in task_worker.parameter_names(oracle)]
                            dtypes = {n: d for n, _, d, _ in oracle.BUFFERS}
                            out = {**state, **{n: task_worker.from_torch(v, dtypes[n])
                                               for n, v in oracle.torch_reference(*tensors).items()}}
                            if calls[0] == wrong_at:
                                for n, _, _, role in oracle.BUFFERS:
                                    if role != 'input':
                                        out[n] = np.zeros_like(out[n])
                            return out
                        calls[0] = 0
                        old = task_worker.check_cases(oracle, 7, run, 'cpu')
                        calls[0] = 0
                        new = staged_measure.run_cases(oracle, cases, run, 'cpu')
                        self.assertEqual(json.dumps(old[:2], sort_keys=True, default=str),
                                         json.dumps(new[:2], sort_keys=True, default=str))
                        self.assertEqual(bool(new[1] and new[1]['where']), wrong_at is not None)
                        self.assertEqual(len(old[2]), len(new[2]))
                        for a, b in zip(old[2], new[2]):
                            self.assertTrue(bool((a == b).all()) or bool((a.isnan() & b.isnan()).any()))
        finally:
            sys.path.remove(str(BASE))

    def test_a_reference_disagreement_never_fails_a_kernel(self):
        # The Torch cross-check runs on the failing case only: with a wrong CPU reference the kernel that
        # disagrees with it is not graded, and Torch is not run for the cases that pass.
        sys.path.insert(0, str(BASE))
        try:
            import importlib
            import numpy as np
            import staged_measure
            oracle = importlib.import_module('silu_mul_reference')
            cases = [(name, *staged_measure.derive_case(oracle, inputs)) for name, inputs in oracle.cases(7)]
            outputs = [n for n, _, _, role in oracle.BUFFERS if role != 'input']
            torch_reference, used = oracle.torch_reference, []

            def counted(*tensors):
                used.append(1)
                return torch_reference(*tensors)

            def zeros(state):
                return {**state, **{n: np.zeros_like(state[n]) for n in outputs}}

            with mock.patch.object(oracle, 'torch_reference', counted):
                reports, failure, _ = staged_measure.run_cases(oracle, cases, zeros, 'cpu')
                self.assertFalse(failure['ok'])
                self.assertEqual(len(used), 1)
            with mock.patch.object(oracle, 'torch_reference',
                                   lambda *t: {n: v * 0 + 7 for n, v in torch_reference(*t).items()}):
                with self.assertRaisesRegex(RuntimeError, 'oracle disagreement'):
                    staged_measure.run_cases(oracle, cases, zeros, 'cpu')

            # The references disagree on the first case only. The kernel agrees with the CPU reference
            # there, so that case passes; a later failure, where they agree, is the kernel's.
            def right(state):
                tensors = [staged_measure.to_torch(state[n], 'cpu') for n in staged_measure.parameter_names(oracle)]
                dtypes = {n: d for n, _, d, _ in oracle.BUFFERS}
                return {**state, **{n: staged_measure.from_torch(v, dtypes[n])
                                    for n, v in torch_reference(*tensors).items()}}

            first = cases[0][1]

            def wrong_on_first(*tensors):
                out = torch_reference(*tensors)
                names = staged_measure.parameter_names(oracle)
                same = all(staged_measure.from_torch(t, str(first[n].dtype)).tobytes() == first[n].tobytes()
                           for t, n in zip(tensors, names) if n not in outputs)
                return {n: v * 0 + 7 for n, v in out.items()} if same else out

            for wrong_at in (None, 3):
                calls = [0]

                def run(state, calls=calls, wrong_at=wrong_at):
                    calls[0] += 1
                    return zeros(state) if calls[0] == wrong_at else right(state)

                with mock.patch.object(oracle, 'torch_reference', wrong_on_first):
                    reports, failure, _ = staged_measure.run_cases(oracle, cases, run, 'cpu')
                self.assertEqual((failure is None, len(reports)), (wrong_at is None, wrong_at or len(cases)))
        finally:
            sys.path.remove(str(BASE))


if __name__ == '__main__':
    unittest.main()
