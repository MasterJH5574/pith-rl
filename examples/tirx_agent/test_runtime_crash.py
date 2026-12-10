"""A measure that crashes by a signal while the candidate's code runs (runtime_crash): CPU-only.

python3 -m unittest examples.tirx_agent.test_runtime_crash -v

2026-12-10 judge diagnosis: candidates' host code wrote through a GPU pointer from the CPU, so the
measure sandbox died with SIGSEGV (exit 139) before any kernel launch, and the client stopped the
run on an "Isolated worker exit 139" infrastructure error.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'


def executor():
    module = types.ModuleType('remote_executor_under_test')
    exec((BASE / 'remote_executor.py').read_text(), module.__dict__)
    return module


# A stand-in for the measure step: task_worker's phase lines around a "candidate" whose host code
# writes through a bad pointer (ctypes.memset at address 16), as the crashing candidates' did.
CRASHING_MEASURE = r'''
import ctypes, sys
sys.path.insert(0, sys.argv[1])
import task_worker
task_worker.phase('candidate_load')
task_worker.phase('trusted_setup')
print('trusted output', file=sys.stderr, flush=True)
task_worker.phase(sys.argv[2], 'case 1' if sys.argv[2] == 'candidate_run' else '')
ctypes.memset(16, 0, 4)
'''


def crashed_measure(phase):
    """(exit code, stderr) of the stand-in measure crashing in `phase`."""
    with tempfile.TemporaryDirectory() as directory:
        # task_worker imports numpy at module level; the phase helper does not need it.
        (Path(directory) / 'numpy.py').write_text('')
        stub = Path(directory) / 'task_worker.py'
        source = (BASE / 'task_worker.py').read_text()
        stub.write_text(source)
        proc = subprocess.run([sys.executable, '-c', CRASHING_MEASURE, directory, phase],
                              capture_output=True, text=True, timeout=60)
    return proc.returncode, proc.stderr


def envelope(module, exit_code, stderr):
    result = {'exit_code': exit_code, 'stdout': '', 'stderr': stderr, 'worker_cpu_seconds': {'user': 1., 'system': 0.},
              'wall_seconds': 1., 'trusted_paths': []}
    return module._measure_envelope({}, {}, result, 'gpu', {})


class EnvelopeTests(unittest.TestCase):
    def test_a_host_side_bad_write_in_the_candidates_code_is_a_runtime_crash(self):
        module = executor()
        code, stderr = crashed_measure('candidate_run')
        self.assertEqual(code, -11)  # SIGSEGV; through the sandbox's shell it is 139
        for exit_code in (code, 139):
            with self.subTest(exit_code=exit_code):
                result = envelope(module, exit_code, stderr)
                self.assertEqual((result['failure_kind'], result['signal'], result['phase']),
                                 ('runtime_crash', 'SIGSEGV', 'candidate_run case 1'))
                # The phase lines are removed; the rest of stderr is as it was.
                self.assertEqual(result['stderr'], 'trusted output\n')

    def test_a_crash_in_our_own_code_or_without_phases_stays_an_infrastructure_error(self):
        module = executor()
        code, stderr = crashed_measure('trusted_check')
        result = envelope(module, code, stderr)
        self.assertNotIn('failure_kind', result)
        self.assertEqual(result['phase'], 'trusted_check')
        result = envelope(module, 139, 'Segmentation fault\n')
        self.assertNotIn('failure_kind', result)
        self.assertNotIn('phase', result)
        self.assertEqual(result['stderr'], 'Segmentation fault\n')

    def test_limits_and_clean_exits_are_never_attributed(self):
        module = executor()
        lines = 'tirx-measure-phase candidate_timing\nlast words\n'
        for exit_code in (0, 1, 137, -9, 152, -24):
            with self.subTest(exit_code=exit_code):
                result = envelope(module, exit_code, lines)
                self.assertNotIn('failure_kind', result)
                self.assertEqual(result['stderr'], 'last words\n')
        self.assertEqual(module.crash_signal(134), 'SIGABRT')
        self.assertEqual(module.crash_signal(-7), 'SIGBUS')
        self.assertIsNone(module.crash_signal(137))

    def test_the_executor_reads_the_workers_phase_prefix(self):
        source = (BASE / 'task_worker.py').read_text()
        self.assertIn(f"PHASE = '{executor().PHASE}'", source)


class ClientTests(unittest.TestCase):
    def evaluate(self, envelope_fields):
        from .performance_reward import COMPILER
        from .test_b200 import DIGESTS, evaluate, judge_hashes, make_evaluator
        from dataclasses import make_dataclass
        Result = make_dataclass('Result', ['status', 'results', 'request_id'])
        with tempfile.TemporaryDirectory() as root, patch.dict('os.environ', {'TIRX_RL_RUNTIME': root}):
            evaluator = make_evaluator(root)
            client = MagicMock()
            client.__enter__.return_value = client
            client.health.return_value = {'versions': {'tvm_tirx': COMPILER}, 'target': {'arch': 'sm_100a'},
                                          'load': {'requests_in_progress': 0, 'requests_waiting': 0},
                                          'instance_id': 'test'}
            client.execute.return_value = Result('COMPLETED', {'evaluation': {
                'stdout': '', 'source_hashes': judge_hashes(evaluator, 'candidate'),
                'device_uuid': evaluator.expected_device_uuid, 'isolation': 'test', 'artifact_sha256': DIGESTS,
                **envelope_fields}}, 'r')
            with patch('examples.tirx_agent.kcoral_evaluator.Client', return_value=client):
                return evaluate(evaluator, 'candidate', Path(root) / 'evaluation')

    def test_a_runtime_crash_is_a_failed_candidate_and_the_run_goes_on(self):
        from .core import tool_result
        from .performance_reward import failure_credit
        report = self.evaluate({'exit_code': 139, 'stderr': 'Segmentation fault\n', 'failure_kind': 'runtime_crash',
                                'signal': 'SIGSEGV', 'phase': 'candidate_run case 1'})
        self.assertEqual((report['failure_kind'], report['correct'], report['stage']),
                         ('runtime_crash', False, 'gpu_execution'))
        self.assertEqual(failure_credit(report), -1.)
        shown = tool_result(report, 1, None)
        self.assertEqual((shown['status'], shown['stage']), ('failed', 'gpu_run'))
        self.assertEqual(shown['message'], 'The kernel crashed the evaluation process with SIGSEGV while running '
                                           'test case 1, before it returned. No result was produced.')

    def test_other_worker_exits_keep_their_verdicts(self):
        from .kcoral_evaluator import EvaluationInfrastructureError
        # A signal exit with no candidate phase stops the run, as before.
        with self.assertRaisesRegex(EvaluationInfrastructureError, 'Isolated worker exit 139'):
            self.evaluate({'exit_code': 139, 'stderr': 'Segmentation fault\n', 'phase': 'trusted_check'})
        # A CUDA error the kernel causes keeps its kind and error text, phase or not.
        error = 'CUDA error: an illegal memory access was encountered (cudaErrorIllegalAddress)\n'
        for extra in ({}, {'failure_kind': 'runtime_crash', 'signal': 'SIGABRT', 'phase': 'candidate_run case 2'}):
            with self.subTest(extra=extra):
                report = self.evaluate({'exit_code': 134, 'stderr': error, **extra})
                self.assertEqual((report['failure_kind'], report['error']), ('gpu_runtime_error', error))


if __name__ == '__main__':
    unittest.main()
