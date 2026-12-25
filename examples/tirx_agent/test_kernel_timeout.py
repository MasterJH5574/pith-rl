"""A measure limit reached while the candidate's kernel runs or is timed (kernel_timeout): CPU-only.

python3 -m unittest examples.tirx_agent.test_kernel_timeout -v

The measure's CPU-time limit (the host thread spinning on a kernel that never finishes) or its wall
limit, reached in a candidate_run or candidate_timing phase in two attempts, is the kernel's failure
(-1). The same limits reached in our own phases (test cases, reference, copies, checks, Torch timing)
or in no known phase stay ungraded and are retried as before.
"""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from .test_b200 import DIGESTS, evaluate, judge_hashes, make_evaluator

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'


def executor():
    module = types.ModuleType('remote_executor_under_test')
    exec((BASE / 'remote_executor.py').read_text(), module.__dict__)
    return module


def timeout_message(phase):
    """kcoral's error text for a measure past its wall budget, as remote_executor writes it."""
    detail = executor()._timeout_summary(tuple(phase.split(' ', 1)) if phase else None,
                                         {'user': 3.0, 'system': 1.0})
    return f"TimeoutExpired: Command '{detail}' timed out after 240 seconds"


# remote_executor's memory_pressure of a measure sandbox (the shape it records; the values are
# illustrative): its rusage faults, and the host's vmstat and PSI deltas over its working time.
STALLED = {'minflt': 300000, 'majflt': 0, 'window_seconds': 100.0, 'system_us_per_fault': 233.333,
           'vmstat': {'allocstall': 412, 'compact_fail': 9400, 'compact_stall': 10000, 'pgscan_direct': 2100000},
           'psi_us': {'full': 40000000, 'some': 65000000},
           'cgroup_psi_us': {'full': 80000000, 'some': 81000000},
           'cgroup_events': {'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0},
           'cgroup_memory': {'current': 22915743744, 'max': 1099511627776}}


class Judge:
    """A mocked judge answering each request with the next scripted outcome:
    ('kill', phase), ('pressure', phase) (a kill with mostly system time), ('signal', phase) (a SIGXCPU
    at 30 s of CPU under a 90 s soft limit, from a current executor), ('timeout', phase), ('old_timeout',
    None) or ('pass', seconds)."""

    def __init__(self, evaluator, source, outcomes):
        from dataclasses import make_dataclass
        from .performance_reward import COMPILER
        Result = make_dataclass('Result', ['status', 'results', 'request_id'])
        Failed = make_dataclass('Failed', ['status', 'results', 'request_id', 'error'])
        hashes = judge_hashes(evaluator, source)
        passed = {'sha256': hashes['kernel.py'], 'task_id': evaluator.task_id,
                  'reference_sha256': evaluator.hashes[evaluator.reference_name], 'compiler_version': COMPILER,
                  'numerically_correct': True, 'correct': True, 'eligible': True, 'latency_ms': 0.1,
                  'failure_kind': None, 'candidate_samples_ms': [0.1],
                  'baseline_ms': 1.0}

        def response(i, outcome):
            what, value = outcome
            if what == 'timeout':
                return Failed('FAILED', {}, f'r{i}', {'kind': 'engine', 'message': timeout_message(value)})
            if what == 'old_timeout':
                return Failed('FAILED', {}, f'r{i}', {'kind': 'engine', 'message':
                              "TimeoutExpired: Command '['/usr/bin/bwrap']' timed out after 240 seconds"})
            envelope = {'stdout': '', 'stderr': '', 'source_hashes': hashes, 'device_uuid': evaluator.expected_device_uuid,
                        'isolation': 'test', 'artifact_sha256': DIGESTS, 'worker_step': 'measure'}
            if what == 'signal':
                envelope.update(exit_code=152, worker_cpu_seconds={'user': 29.0, 'system': 1.0},
                                cpu_limits=[90, 215], memory_pressure=STALLED, phase=value)
            elif what in ('kill', 'pressure'):
                envelope.update(exit_code=152, worker_cpu_seconds={'user': 87.0, 'system': 3.0} if what == 'kill'
                                else {'user': 20.0, 'system': 70.0})
                if value is not None:
                    envelope['phase'] = value
            else:
                envelope.update(exit_code=0, stdout=json.dumps(passed), marks={'go': 100.0, 'measure': [100.0, 100.0 + value]})
            return Result('COMPLETED', {'evaluation': envelope}, f'r{i}')

        self.client = MagicMock()
        self.client.__enter__.return_value = self.client
        self.client.health.return_value = {'versions': {'tvm_tirx': COMPILER}, 'target': {'arch': 'sm_100a'},
                                           'instance_id': 'test'}
        self.client.execute.side_effect = [response(i, o) for i, o in enumerate(outcomes)]

    @property
    def calls(self):
        return self.client.execute.call_count


def run(outcomes, earlier=()):
    """The report of one evaluation of 'candidate' (after `earlier` evaluations of it) and the judge."""
    root = tempfile.mkdtemp()
    evaluator = make_evaluator(root)
    judge = Judge(evaluator, 'candidate', [*earlier, *outcomes])
    # kcoral_slot() takes its request slots under TIRX_RL_RUNTIME.
    with patch.dict('os.environ', {'TIRX_RL_RUNTIME': root}), \
            patch('examples.tirx_agent.kcoral_evaluator.Client', return_value=judge.client):
        for i, _ in enumerate(earlier):
            evaluate(evaluator, 'candidate', Path(root) / f'evaluation-{i:03d}')
        report = evaluate(evaluator, 'candidate', Path(root) / 'evaluation')
    return report, judge.calls - len(earlier), Path(root)


class HangPhaseTests(unittest.TestCase):
    def test_kernel_phases_are_read_from_kills_and_timeouts(self):
        from .kcoral_evaluator import hang_phase, timeout_detail
        detail = lambda phase: timeout_detail({'kind': 'engine', 'message': timeout_message(phase)})
        cases = [({'failure_kind': 'gpu_worker_cpu_limit', 'worker_step': 'measure', 'phase': 'candidate_run case 2'},
                  'candidate_run case 2'),
                 ({'failure_kind': 'gpu_worker_cpu_limit', 'worker_step': 'measure', 'phase': 'candidate_timing'},
                  'candidate_timing'),
                 ({'failure_kind': 'gpu_timeout', 'timeout_detail': detail('candidate_run case 1')}, 'candidate_run case 1'),
                 ({'failure_kind': 'gpu_timeout', 'timeout_detail': detail('candidate_timing')}, 'candidate_timing'),
                 # Our own work: the staged test cases and reference, setup, checks and Torch timing.
                 ({'failure_kind': 'gpu_worker_cpu_limit', 'worker_step': 'measure', 'phase': 'trusted_plan'}, None),
                 ({'failure_kind': 'gpu_worker_cpu_limit', 'worker_step': 'measure', 'phase': 'trusted_setup'}, None),
                 ({'failure_kind': 'gpu_worker_cpu_limit', 'worker_step': 'measure', 'phase': 'trusted_check case 1'}, None),
                 ({'failure_kind': 'gpu_timeout', 'timeout_detail': detail('trusted_timing')}, None),
                 # Loading the library is not the kernel running.
                 ({'failure_kind': 'gpu_worker_cpu_limit', 'worker_step': 'measure', 'phase': 'candidate_load'}, None),
                 # Unknown: no phase line, an older executor's text, our CPU build, another limit.
                 ({'failure_kind': 'gpu_worker_cpu_limit', 'worker_step': 'measure', 'phase': None}, None),
                 ({'failure_kind': 'gpu_timeout', 'timeout_detail': detail(None)}, None),
                 ({'failure_kind': 'gpu_timeout', 'timeout_detail': None}, None),
                 ({'failure_kind': 'gpu_worker_cpu_limit', 'worker_step': 'prepare', 'phase': 'candidate_run case 1'}, None),
                 ({'failure_kind': 'gpu_worker_killed', 'worker_step': 'measure', 'phase': 'candidate_run case 1'}, None),
                 # Mostly system time is the judge's (the GPU driver), in whatever phase it ends.
                 ({'failure_kind': 'gpu_worker_cpu_limit', 'worker_step': 'measure', 'phase': 'candidate_timing',
                   'worker_cpu_seconds': {'user': 20.663, 'system': 69.67}}, None),
                 ({'failure_kind': 'gpu_worker_cpu_limit', 'worker_step': 'measure', 'phase': 'candidate_run case 1',
                   'worker_cpu_seconds': {'user': 87.344, 'system': 3.079}}, 'candidate_run case 1'),
                 ({'failure_kind': 'gpu_timeout', 'timeout_detail':
                   "measure: last phase candidate_run case 1; sandbox cpu user 10.0 s system 60.0 s"}, None)]
        for report, expected in cases:
            with self.subTest(report=report):
                self.assertEqual(hang_phase(report), expected)

    def test_the_executor_keeps_the_phase_of_a_cpu_limit_kill(self):
        module = executor()
        result = {'exit_code': 152, 'stdout': '', 'stderr': 'tirx-measure-phase candidate_run case 1\n',
                  'worker_cpu_seconds': {'user': 87., 'system': 3.}, 'wall_seconds': 90., 'trusted_paths': []}
        envelope = module._measure_envelope({}, {}, result, 'gpu', {})
        self.assertEqual(envelope['phase'], 'candidate_run case 1')
        self.assertNotIn('failure_kind', envelope)


class KernelTimeoutTests(unittest.TestCase):
    def assert_kernel_timeout(self, report, calls, phase, limit_kind):
        from .core import tool_result
        from .performance_reward import failure_credit
        self.assertEqual((report['failure_kind'], report['limit_kind'], report['phase'], calls),
                         ('kernel_timeout', limit_kind, phase, 2))
        self.assertEqual((report['correct'], report['numerically_correct'], failure_credit(report)), (False, None, -1.))
        self.assertEqual(len(report['kernel_timeout_attempts']), 2)
        self.assertEqual(len(report['kernel_timeout_retries']), 1)
        return tool_result(report, 1, None)

    def test_a_cpu_limit_kill_while_the_kernel_runs_twice_is_a_failure(self):
        report, calls, root = run([('kill', 'candidate_run case 1')] * 3)
        shown = self.assert_kernel_timeout(report, calls, 'candidate_run case 1', 'gpu_worker_cpu_limit')
        self.assertEqual((shown['status'], shown['stage']), ('failed', 'gpu_run'))
        self.assertEqual(shown['message'], 'The kernel did not finish within the time limit while running test case 1, '
                                           'in 2 separate runs. No result was produced.')
        self.assertEqual(json.loads((root / 'evaluation.json').read_text())['failure_kind'], 'kernel_timeout')
        # The gpu_run next step is about crashes; a kernel that did not finish gets none.
        from .core import next_step
        self.assertIsNone(next_step(shown, 'kernel_timeout', 'v2'))

    def test_a_wall_timeout_while_the_kernel_is_timed_twice_is_a_failure(self):
        report, calls, _ = run([('timeout', 'candidate_timing')] * 3)
        shown = self.assert_kernel_timeout(report, calls, 'candidate_timing', 'gpu_timeout')
        self.assertEqual(shown['message'], 'The kernel did not finish within the time limit while it was being timed, '
                                           'in 2 separate runs. No result was produced.')

    def test_a_kill_and_a_timeout_in_kernel_phases_agree(self):
        report, calls, _ = run([('timeout', 'candidate_run case 3'), ('kill', 'candidate_timing')])
        self.assert_kernel_timeout(report, calls, 'candidate_timing', 'gpu_worker_cpu_limit')

    def test_a_kill_in_our_own_phase_between_two_kernel_hangs_does_not_reset_them(self):
        report, calls, _ = run([('kill', 'candidate_run case 1'), ('kill', 'trusted_setup'),
                                ('kill', 'candidate_run case 1')])
        self.assertEqual((report['failure_kind'], calls), ('kernel_timeout', 3))

    def test_a_host_pressure_kill_in_a_kernel_phase_is_not_a_hang(self):
        from .performance_reward import failure_credit
        report, calls, _ = run([('pressure', 'candidate_timing')] * 3)
        self.assertEqual((report['failure_kind'], calls, failure_credit(report)), ('gpu_worker_cpu_limit', 3, None))
        self.assertTrue(report['host_pressure_suspected'])

    def test_a_cpu_limit_kill_in_the_reference_phase_stays_infrastructure(self):
        from .core import tool_result
        from .performance_reward import failure_credit
        for phase in ('trusted_plan', 'trusted_setup', 'trusted_check case 2', 'trusted_timing', None):
            with self.subTest(phase=phase):
                report, calls, _ = run([('kill', phase)] * 3)
                self.assertEqual((report['failure_kind'], calls, failure_credit(report)), ('gpu_worker_cpu_limit', 3, None))
                self.assertEqual(report['phase'], phase)
                self.assertEqual(len(report['worker_kill_retries']), 2)
                self.assertEqual(tool_result(report, 1, None)['status'], 'not_graded')

    def test_a_timeout_in_an_unknown_phase_stays_ungraded_without_a_retry(self):
        from .performance_reward import failure_credit
        for outcome in (('timeout', None), ('old_timeout', None)):
            with self.subTest(outcome=outcome):
                report, calls, _ = run([outcome] * 2)
                self.assertEqual((report['failure_kind'], calls, failure_credit(report)), ('gpu_timeout', 1, None))

    def test_a_timeout_in_our_own_phase_is_repeated_as_a_worker_kill(self):
        # Our own phases are bounded by the wall budget, not the kernel's CPU budget, so a judge GPU
        # stall there ends as a timeout: repeated as the CPU-limit kill it used to be, never graded.
        from .performance_reward import failure_credit
        for phase in ('trusted_setup', 'trusted_check case 1', 'trusted_timing'):
            with self.subTest(phase=phase):
                report, calls, _ = run([('timeout', phase)] * 3)
                self.assertEqual((report['failure_kind'], calls, failure_credit(report)), ('gpu_timeout', 3, None))
                self.assertEqual(len(report['own_phase_timeout_retries']), 2)
                self.assertNotIn('kernel_phase_limits', report)
        report, calls, _ = run([('timeout', 'trusted_setup'), ('kill', 'trusted_setup'), ('pass', 5.0)])
        self.assertEqual((report['correct'], calls), (True, 3))
        self.assertEqual(len(report['own_phase_timeout_retries']), 1)
        self.assertEqual(len(report['worker_kill_retries']), 1)

    def test_one_kernel_phase_hang_then_a_verdict_keeps_the_verdict(self):
        report, calls, _ = run([('kill', 'candidate_run case 1'), ('pass', 5.0)])
        self.assertEqual((report['correct'], calls), (True, 2))
        self.assertEqual(report['kernel_phase_limits'][0]['phase'], 'candidate_run case 1')

    def test_one_kernel_phase_hang_then_only_our_limits_stays_ungraded(self):
        from .performance_reward import failure_credit
        report, calls, _ = run([('timeout', 'candidate_run case 1'), ('kill', 'trusted_setup'), ('kill', 'trusted_setup')])
        self.assertEqual((report['failure_kind'], calls, failure_credit(report)), ('gpu_worker_cpu_limit', 3, None))
        self.assertEqual(len(report['kernel_phase_limits']), 1)

    def test_proven_bytes_are_never_a_kernel_timeout(self):
        # Bytes this episode measured correct finished on the GPU: a later limit is the host's.
        report, calls, _ = run([('timeout', 'candidate_run case 1')] * 2 + [('pass', 40.0)], earlier=[('pass', 50.0)])
        self.assertEqual((report['correct'], calls), (True, 3))
        self.assertNotIn('kernel_phase_limits', report)

    def test_an_episode_with_a_kernel_timeout_is_graded(self):
        from .performance_reward import no_incumbent_score
        report, _, _ = run([('kill', 'candidate_run case 1')] * 2)
        ungraded, _, _ = run([('kill', 'trusted_setup')] * 3)
        task = 'gemm_bf16_b200_open_nt_128_v4'
        hung = {'sha256': 'b', 'report': report}
        score = no_incumbent_score(task, [hung], 'b')
        self.assertEqual((score['reward'], score['failure_kind']), (-1., 'no_verified_kernel'))
        self.assertIsNone(no_incumbent_score(task, [{'sha256': 'a', 'report': ungraded}, hung], 'b')['reward'])


# A measure under RLIMIT_CPU (soft, hard) as prlimit starts it, running task_worker's phase lines:
# CPU-bound spins stand in for our own work and for a kernel the host thread waits on.
BUDGET_SCRIPT = r'''
import resource, sys, time
resource.setrlimit(resource.RLIMIT_CPU, (int(sys.argv[1]), int(sys.argv[2])))
sys.path.insert(0, sys.argv[3])
import task_worker

def spin(seconds):
    end = time.process_time() + seconds
    while time.process_time() < end:
        pass

for name, detail, seconds in [('trusted_setup', '', 2.5), ('candidate_run', 'case 1', 0.3),
                              ('trusted_check', 'case 1', 1.0), ('candidate_run', 'case 2', 30.0)]:
    task_worker.phase(name, detail)
    spin(seconds)
print('finished')
'''


class CpuBudgetTests(unittest.TestCase):
    def measure(self, soft, hard):
        import subprocess
        import sys
        proc = subprocess.run([sys.executable, '-c', BUDGET_SCRIPT, str(soft), str(hard), str(BASE)],
                              capture_output=True, text=True, timeout=120)
        return proc, executor()._phases(proc.stderr)[1]

    def test_our_phases_are_not_held_to_the_kernel_budget(self):
        # The kernel has 2 s of CPU over its phases; ours run past it (3.5 s and more) up to the cap.
        proc, last = self.measure(2, 12)
        self.assertEqual((proc.returncode, last), (-24, ('candidate_run', 'case 2')), proc.stderr)

    def test_an_older_sandbox_keeps_its_single_limit(self):
        # Without room above the soft limit, the limit is untouched: our own phase reaches it.
        proc, last = self.measure(2, 3)
        self.assertEqual((proc.returncode, last), (-24, ('trusted_setup', '')), proc.stderr)

    def test_the_kernel_budget_counts_every_kernel_phase(self):
        import importlib.util
        from unittest import mock
        spec = importlib.util.spec_from_file_location('task_worker_budget', BASE / 'task_worker.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        clock = [0.0]
        limits = []
        with mock.patch('resource.getrlimit', return_value=(90, 215)), \
                mock.patch.object(module.CpuBudget, 'used', staticmethod(lambda: clock[0])), \
                mock.patch('resource.setrlimit', side_effect=lambda kind, value: limits.append(value)):
            budget = module.CpuBudget()
            for name, cpu in (('trusted_plan', 3.0), ('candidate_load', 40.0), ('trusted_setup', 45.0),
                              ('candidate_run', 100.0), ('trusted_check', 130.0), ('candidate_run', 150.0)):
                clock[0] = cpu
                budget.enter(name)
        # candidate_load used 5 s and the first run 30 s, so the second run may use 55 s.
        self.assertEqual(limits, [(210, 215), (130, 215), (210, 215), (185, 215), (210, 215), (205, 215)])
        with mock.patch('resource.getrlimit', return_value=(90, 95)):
            self.assertFalse(module.CpuBudget().enabled)
        with mock.patch('resource.getrlimit', return_value=(570, 575)):
            self.assertFalse(module.CpuBudget().enabled)

    def test_a_measure_sandbox_raises_only_the_hard_limit(self):
        limits = executor()._cpu_limits
        self.assertEqual(limits(False, wall=240), (90, 215))
        self.assertEqual(limits(False), (90, 95))  # probes and the prepare step
        self.assertEqual(limits(True, wall=875), (850, 855))
        self.assertEqual(limits(False, 600, wall=600), (570, 575))


class SandboxEnvironmentTests(unittest.TestCase):
    """Every judge-host sandbox runs with numpy's huge pages off (remote_executor.SANDBOX_ENV)."""

    def launch_modules(self, root):
        """Stand-ins for kcoral's Sandbox and the TIRx runtime paths, so the launchers build their real
        command and environment here: the command ends in the program it was given."""
        import sys

        class Sandbox:
            def __init__(self, readonly):
                self.root = Path(tempfile.mkdtemp(dir=root))
                self.workspace = self.root / 'work'
                self.workspace.mkdir()

            def command(self, gpu, program):
                return ['bwrap', '--remount-ro', '/', '--', *program]

            def close(self):
                pass

        sandbox = types.ModuleType('kcoral.support.sandbox')
        sandbox.Sandbox = Sandbox
        tvm = types.ModuleType('tvm_tirx')
        tvm.__file__ = str(Path(root) / 'tvm_tirx' / '__init__.py')
        tvm.base = types.ModuleType('tvm_tirx.base')
        tvm.base._LOADED_LIBS = {'tvm_tirx_compiler': types.SimpleNamespace(_name=str(Path(root) / 'libtvm.so'))}
        return patch.dict(sys.modules, {'kcoral': types.ModuleType('kcoral'),
                                        'kcoral.support': types.ModuleType('kcoral.support'),
                                        'kcoral.support.sandbox': sandbox, 'tvm_tirx': tvm, 'tvm_tirx.base': tvm.base})

    def seen_by_the_program(self, env):
        """NUMPY_MADVISE_HUGEPAGE as a process started with ``env`` sees it."""
        import subprocess
        import sys
        probe = 'import os; print(os.environ.get("NUMPY_MADVISE_HUGEPAGE"))'
        return subprocess.run([sys.executable, '-I', '-c', probe], env=env, capture_output=True, text=True,
                              check=True).stdout.strip()

    def test_the_judge_sandbox_turns_off_numpy_huge_pages(self):
        module = executor()
        with tempfile.TemporaryDirectory() as root, self.launch_modules(root), \
                patch.dict('os.environ', {'NUMPY_MADVISE_HUGEPAGE': '1'}):
            module._runtime_paths = lambda: (Path(root), Path(root))
            for gpu in (True, False):
                box, cmd, env, _ = module._sandbox_launch({'probe_worker.py': ''}, ('/opt/trusted/probe_worker.py',),
                                                          gpu=gpu, large_compile=False)
                box.close()
                self.assertEqual(self.seen_by_the_program(env), '0')
                self.assertEqual((env['OMP_NUM_THREADS'], env['OPENBLAS_NUM_THREADS']), ('2', '2'))

    def test_the_kernel_runner_sandbox_turns_off_numpy_huge_pages(self):
        module = types.ModuleType('remote_runner_under_test')
        exec((BASE / 'remote_runner.py').read_text(), module.__dict__)
        trusted = {name: '' for name in module.TRUSTED}
        module._tirx_files = lambda trusted: ({}, None)
        with tempfile.TemporaryDirectory() as root, self.launch_modules(root), \
                patch.dict('os.environ', {'NUMPY_MADVISE_HUGEPAGE': '1'}):
            box, cmd, env = module._command(trusted, {}, ['--stage', 'compile'], gpu=False)
            box.close()
            self.assertEqual(self.seen_by_the_program(env), '0')


    def test_the_profiler_sandbox_turns_off_numpy_huge_pages(self):
        import inspect
        import sys
        import subprocess
        from . import profiling
        namespace = {}
        exec(inspect.getsource(profiling.execute_profile), namespace)  # as kcoral runs the uploaded module
        seen = {}

        def run(command, env, **kwargs):
            seen['env'] = env
            return types.SimpleNamespace(returncode=0, stdout='', stderr='')
        torch = types.ModuleType('torch')
        torch.cuda = types.SimpleNamespace(get_device_properties=lambda index: types.SimpleNamespace(uuid='gpu'))
        files = {name: '' for name in ('profile_worker.py', 'kernel.py', 'factory_contract.py',
                                       'exploration_contract.py', 'zoo_reference.py')}
        with tempfile.TemporaryDirectory() as root, self.launch_modules(root), \
                patch.dict(sys.modules, {'torch': torch}), patch.dict('os.environ', {'NUMPY_MADVISE_HUGEPAGE': '1'}), \
                patch('shutil.which', return_value='/usr/bin/ncu'), patch.object(subprocess, 'run', run):
            namespace['execute_profile'](files, ['gpu__time_duration.sum'])
        self.assertEqual(self.seen_by_the_program(seen['env']), '0')


class HostMemoryEvidenceTests(unittest.TestCase):
    """remote_executor's memory-pressure evidence: host counters read without root, and their deltas."""

    VMSTAT = ('nr_free_pages 100\ncompact_stall {stall}\ncompact_fail {fail}\npgscan_direct {scan}\n'
              'allocstall_dma 0\nallocstall_normal {normal}\nallocstall_movable {movable}\nthp_fault_alloc 7\n')
    PSI = 'some avg10=40.00 avg60=30.00 avg300=10.00 total={some}\nfull avg10=30.00 avg60=20.00 avg300=5.00 total={full}\n'

    EVENTS = 'low 0\nhigh {high}\nmax {max}\noom {oom}\noom_kill {oom_kill}\noom_group_kill 0\n'

    def host(self, module, readings):
        """Make the module read ``readings`` in turn: each (seconds, vmstat dict or None, psi dict or None);
        None is a file that cannot be read."""
        import io
        from types import SimpleNamespace
        queue = list(readings)
        current = {}

        def monotonic():
            current['reading'] = queue.pop(0)
            return current['reading'][0]

        def fake_open(path, *args, **kwargs):
            _, vmstat, psi, *cgroup = current['reading']
            files = {'/proc/vmstat': vmstat and self.VMSTAT.format(**vmstat),
                     '/proc/pressure/memory': psi and self.PSI.format(**psi)}
            if cgroup:  # (psi, events, current, max) of the cgroup /proc/self/cgroup names
                files.update({'/proc/self/cgroup': '0::/judge\n',
                              '/sys/fs/cgroup/judge/memory.pressure': self.PSI.format(**cgroup[0]),
                              '/sys/fs/cgroup/judge/memory.events': self.EVENTS.format(**cgroup[1]),
                              '/sys/fs/cgroup/judge/memory.current': f'{cgroup[2]}\n',
                              '/sys/fs/cgroup/judge/memory.max': f'{cgroup[3]}\n'})
            text = files.get(path)
            if text is None:
                raise PermissionError(path)
            return io.StringIO(text)

        module._time = SimpleNamespace(monotonic=monotonic)
        module.open = fake_open

    def test_a_reading_sums_the_reclaim_stalls_and_keeps_the_psi_totals(self):
        module = executor()
        self.host(module, [(5.0, {'stall': 3, 'fail': 2, 'scan': 10, 'normal': 4, 'movable': 1},
                            {'some': 900, 'full': 400})])
        self.assertEqual(module._host_memory(),
                         {'at': 5.0, 'vmstat': {'compact_stall': 3, 'compact_fail': 2, 'pgscan_direct': 10, 'allocstall': 5},
                          'psi_us': {'some': 900, 'full': 400}})
        self.host(module, [(6.0, None, None)])  # neither file readable: only the time
        self.assertEqual(module._host_memory(), {'at': 6.0})

    def test_the_window_adds_its_stretches_and_drops_a_source_missing_from_any(self):
        module = executor()
        base = {'stall': 10, 'fail': 9, 'scan': 100, 'normal': 1, 'movable': 0}
        later = {'stall': 60, 'fail': 50, 'scan': 900, 'normal': 3, 'movable': 1}
        last = {'stall': 70, 'fail': 59, 'scan': 1000, 'normal': 3, 'movable': 2}
        # Launch to ready (10 s), then go to exit (20 s); the lease wait between them is left out.
        self.host(module, [(0.0, base, {'some': 0, 'full': 0}), (10.0, later, {'some': 5000000, 'full': 4000000}),
                           (500.0, later, {'some': 9000000000, 'full': 9000000000}),
                           (520.0, last, {'some': 9001000000, 'full': 9002000000})])
        window = module._MemoryWindow()
        window.start(); window.stop(); window.start(); window.stop()
        evidence = window.evidence({'minflt': 400000, 'majflt': 1, 'system': 86.0})
        self.assertEqual(evidence, {'minflt': 400000, 'majflt': 1, 'window_seconds': 30.0, 'system_us_per_fault': 215.0,
                                    'vmstat': {'allocstall': 4, 'compact_fail': 50, 'compact_stall': 60,
                                               'pgscan_direct': 900},
                                    'psi_us': {'full': 6000000, 'some': 6000000}})
        # PSI unreadable at one reading: no psi_us at all, rather than a partial total.
        self.host(module, [(0.0, base, {'some': 0, 'full': 0}), (10.0, later, None),
                           (20.0, later, {'some': 0, 'full': 0}), (30.0, last, {'some': 1, 'full': 1})])
        window = module._MemoryWindow()
        window.start(); window.stop(); window.start(); window.stop()
        evidence = window.evidence({'minflt': 0, 'majflt': 0, 'system': 1.0})
        self.assertNotIn('psi_us', evidence)
        self.assertNotIn('system_us_per_fault', evidence)  # no faults: no per-fault time
        self.assertEqual(evidence['vmstat']['compact_stall'], 60)

    def test_the_envelope_carries_the_evidence_only_when_measured(self):
        module = executor()
        result = {'exit_code': 152, 'stdout': '', 'stderr': 'tirx-measure-phase candidate_run case 1\n',
                  'worker_cpu_seconds': {'user': 20., 'system': 70.}, 'wall_seconds': 90., 'trusted_paths': []}
        self.assertNotIn('memory_pressure', module._measure_envelope({}, {}, result, 'gpu', {}))
        envelope = module._measure_envelope({}, {}, {**result, 'memory_pressure': STALLED}, 'gpu', {})
        self.assertEqual(envelope['memory_pressure'], STALLED)

    def test_a_timeout_text_carries_the_evidence_and_still_parses(self):
        from .kcoral_evaluator import hang_phase, timeout_evidence, timeout_phase
        module = executor()
        evidence = {k: v for k, v in STALLED.items() if k != 'system_us_per_fault'}
        detail = module._timeout_summary(('candidate_run', 'case 2'), {'user': 3.5, 'system': 70.0}, evidence)
        self.assertNotIn("'", detail)  # it sits inside the quoted command of kcoral's TimeoutExpired text
        self.assertEqual(timeout_phase(detail), 'candidate_run case 2')
        self.assertEqual(timeout_evidence(detail), STALLED)
        self.assertIsNone(hang_phase({'failure_kind': 'gpu_timeout', 'timeout_detail': detail}))  # system time
        plain = module._timeout_summary(('candidate_run', 'case 2'), {'user': 70.0, 'system': 3.0})
        self.assertIsNone(timeout_evidence(plain))
        self.assertEqual(hang_phase({'failure_kind': 'gpu_timeout', 'timeout_detail': plain}), 'candidate_run case 2')

    def test_the_executor_reads_its_own_cgroup(self):
        module = executor()
        vmstat = {'stall': 0, 'fail': 0, 'scan': 0, 'normal': 0, 'movable': 0}
        quiet = {'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0}
        self.host(module, [(0.0, vmstat, {'some': 0, 'full': 0}, {'some': 1000, 'full': 900}, quiet, 10, 'max'),
                           (50.0, vmstat, {'some': 0, 'full': 0}, {'some': 41001000, 'full': 40000900},
                            {**quiet, 'high': 3}, 20, 1099511627776)])
        window = module._MemoryWindow()
        window.start(); window.stop()
        evidence = window.evidence({'minflt': 3800, 'majflt': 0, 'system': 0.017})
        self.assertEqual((evidence['cgroup_psi_us'], evidence['cgroup_events'], evidence['cgroup_memory']),
                         ({'full': 40000000, 'some': 41000000}, {'high': 3, 'max': 0, 'oom': 0, 'oom_kill': 0},
                          {'current': 20, 'max': 1099511627776}))
        self.host(module, [(0.0, vmstat, None, {'some': 0, 'full': 0}, quiet, 10, 'max')])
        self.assertEqual(module._host_memory()['cgroup_memory'], {'current': 10, 'max': None})  # unlimited

    def test_the_envelope_records_the_launched_cpu_limits(self):
        module = executor()
        result = {'exit_code': 152, 'stdout': '', 'stderr': '', 'worker_cpu_seconds': {'user': 1., 'system': 89.},
                  'wall_seconds': 90., 'trusted_paths': [], 'cpu_limits': [90, 215]}
        self.assertEqual(module._measure_envelope({}, {}, result, 'gpu', {})['cpu_limits'], [90, 215])


class ForgedPhaseTextTests(unittest.TestCase):
    """A timeout's phase line is the sandbox's output; only the executor's text after it is read as CPU
    split and evidence (kcoral_evaluator.timeout_parts)."""

    def message(self, phase, user, system, suffix=''):
        """kcoral's text of a timed-out split measure whose last phase line was ``phase`` verbatim."""
        return {'kind': 'engine', 'message': f"TimeoutExpired: Command 'measure: last phase {phase}; sandbox cpu "
                                             f"user {user} s system {system} s{suffix}' timed out after 240 seconds"}

    def report(self, message):
        from .kcoral_evaluator import timeout_detail, timeout_evidence, timeout_phase
        detail = timeout_detail(message)
        return {'failure_kind': 'gpu_timeout', 'timeout_detail': detail, 'phase': timeout_phase(detail),
                'evidence': timeout_evidence(detail)}

    def test_a_forged_cpu_split_or_evidence_in_the_phase_is_ignored(self):
        from .kcoral_evaluator import hang_phase
        forged = 'candidate_run case 1; sandbox cpu user 1.0 s system 99.0 s; minflt 5; psi_full_us 9'
        report = self.report(self.message(forged, 70.0, 3.0))
        self.assertEqual(hang_phase(report), report['phase'])  # the real split: mostly user time, a hang
        self.assertTrue(report['phase'].startswith('candidate_run case 1'))
        self.assertIsNone(report['evidence'])  # the executor appended none
        report = self.report(self.message(forged, 70.0, 3.0, '; minflt 10; window_seconds 2.0'))
        self.assertEqual(report['evidence'], {'minflt': 10, 'window_seconds': 2.0, 'system_us_per_fault': 300000.0})

    def test_a_quote_in_the_phase_cannot_end_the_detail(self):
        from .kcoral_evaluator import hang_phase
        forged = "candidate_run case 1' timed out after 1 seconds; trusted_check"
        report = self.report(self.message(forged, 70.0, 3.0))
        self.assertIsNotNone(report['timeout_detail'])
        self.assertTrue(report['phase'].startswith('candidate_run'))
        self.assertIsNotNone(hang_phase(report))

    def test_a_malformed_suffix_is_no_evidence(self):
        report = self.report(self.message('candidate_run case 1', 70.0, 3.0, '; minflt 10; note forged text'))
        self.assertIsNone(report['evidence'])

    def test_the_executor_strips_quotes_and_semicolons_from_the_phase(self):
        detail = executor()._timeout_summary(('candidate_run', "case 1'; sandbox cpu user 1 s system 99 s"),
                                             {'user': 70.0, 'system': 3.0}, {'minflt': 4, 'majflt': 0})
        self.assertEqual(detail, 'measure: last phase candidate_run case 1, sandbox cpu user 1 s system 99 s; '
                                 'sandbox cpu user 70.0 s system 3.0 s; minflt 4; majflt 0')


class CpuLimitCheckTests(unittest.TestCase):
    """A CPU-limit kill counts as one only when the sandbox's CPU time reached its soft limit."""

    def kill(self, phase, user, system, limits=(90, 215)):
        report = {'failure_kind': 'gpu_worker_cpu_limit', 'worker_step': 'measure', 'phase': phase,
                  'worker_cpu_seconds': {'user': user, 'system': system}}
        return {**report, 'cpu_limits': list(limits)} if limits else report

    def test_the_line(self):
        from .deferred_remeasure import cpu_limit_unconfirmed
        reached = [self.kill('candidate_run case 1', 87.0, 3.0), self.kill('candidate_run case 1', 89.0, 0.0),
                   self.kill('candidate_timing', 20.663, 69.67), self.kill('candidate_load', 40.0, 50.0),
                   self.kill('candidate_run case 1', 540.0, 30.0, (570, 575)),
                   # Our own phases and no known phase keep their outcome, however little CPU was used.
                   self.kill('trusted_plan', 3.836, 217.725), self.kill('trusted_check case 1', 10.0, 5.0),
                   self.kill(None, 10.0, 5.0, (90, 95)),
                   self.kill('candidate_run case 1', 1.0, 2.0, None),  # an older executor: no limits recorded
                   {**self.kill('candidate_run case 1', 1.0, 2.0), 'worker_step': 'prepare'},
                   {**self.kill('candidate_run case 1', 1.0, 2.0), 'failure_kind': 'gpu_worker_killed'}]
        unconfirmed = [self.kill('candidate_run case 1', 29.0, 1.0), self.kill('candidate_run case 1', 88.0, 0.9),
                       self.kill('candidate_timing', 5.0, 2.0), self.kill('candidate_load', 1.0, 1.0),
                       self.kill('candidate_run case 1', 400.0, 30.0, (570, 575)),
                       {**self.kill('candidate_run case 1', 0, 0), 'worker_cpu_seconds': None}]
        for report in reached:
            with self.subTest(report=report):
                self.assertFalse(cpu_limit_unconfirmed(report))
        for report in unconfirmed:
            with self.subTest(report=report):
                self.assertTrue(cpu_limit_unconfirmed(report))

    def test_an_unconfirmed_kill_is_ungraded_counted_and_never_a_hang(self):
        from .deferred_remeasure import deferrable, infra_failure
        from .kcoral_evaluator import hang_phase
        from .performance_reward import failure_credit
        report = {**self.kill('candidate_run case 1', 29.0, 1.0), 'numerically_correct': None}
        self.assertIsNone(hang_phase(report))
        self.assertIsNone(failure_credit(report))
        self.assertFalse(deferrable(report) or infra_failure(report))
        # The same kill at the limit is still the kernel's hang.
        self.assertEqual(hang_phase(self.kill('candidate_run case 1', 87.0, 3.0)), 'candidate_run case 1')
        # In our own phase it stays ours (deferred, not the model's time) at any CPU time, as before.
        for cpu in ((2.0, 208.0), (29.0, 1.0)):
            with self.subTest(cpu=cpu):
                self.assertTrue(infra_failure({**self.kill('trusted_setup', *cpu), 'numerically_correct': None}))

    def test_a_self_sent_sigxcpu_in_a_kernel_phase_is_not_a_kernel_timeout(self):
        from .performance_reward import failure_credit
        report, calls, _ = run([('signal', 'candidate_run case 1')] * 3)
        self.assertEqual((report['failure_kind'], calls, failure_credit(report)), ('gpu_worker_cpu_limit', 3, None))
        self.assertTrue(report['cpu_limit_unconfirmed'])
        self.assertEqual((report['cpu_limits'], report['memory_pressure']), ([90, 215], STALLED))
        self.assertEqual(report['worker_steps']['measure']['cpu_limits'], [90, 215])
        self.assertNotIn('kernel_phase_limits', report)
        # A kill at the limit (an older executor: no limits recorded) is still confirmed by two attempts.
        report, calls, _ = run([('kill', 'candidate_run case 1')] * 2)
        self.assertEqual((report['failure_kind'], calls), ('kernel_timeout', 2))
        self.assertNotIn('cpu_limit_unconfirmed', report)


if __name__ == '__main__':
    unittest.main()
