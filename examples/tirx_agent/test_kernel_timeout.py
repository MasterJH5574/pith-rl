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


class Judge:
    """A mocked judge answering each request with the next scripted outcome:
    ('kill', phase), ('pressure', phase) (a kill with mostly system time), ('timeout', phase),
    ('old_timeout', None) or ('pass', seconds)."""

    def __init__(self, evaluator, source, outcomes):
        from dataclasses import make_dataclass
        from .performance_reward import COMPILER
        Result = make_dataclass('Result', ['status', 'results', 'request_id'])
        Failed = make_dataclass('Failed', ['status', 'results', 'request_id', 'error'])
        hashes = judge_hashes(evaluator, source)
        passed = {'sha256': hashes['kernel.py'], 'task_id': evaluator.task_id,
                  'reference_sha256': evaluator.hashes[evaluator.reference_name], 'compiler_version': COMPILER,
                  'numerically_correct': True, 'correct': True, 'eligible': True, 'latency_ms': 0.1,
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
            if what in ('kill', 'pressure'):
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
                 # Mostly system time is host pressure (direct reclaim), in whatever phase it ends.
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
        # The gpu_run next step is about memory faults; a kernel that did not finish gets the generic one.
        from .core import NEXT_STEP_DEFAULT, next_step
        self.assertEqual(next_step(shown, 'kernel_timeout', 'v2'), NEXT_STEP_DEFAULT)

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

    def test_a_timeout_in_our_own_or_an_unknown_phase_stays_ungraded_without_a_retry(self):
        from .performance_reward import failure_credit
        for outcome in (('timeout', 'trusted_timing'), ('timeout', 'trusted_check case 1'), ('timeout', None),
                        ('old_timeout', None)):
            with self.subTest(outcome=outcome):
                report, calls, _ = run([outcome] * 2)
                self.assertEqual((report['failure_kind'], calls, failure_credit(report)), ('gpu_timeout', 1, None))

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
        score = no_incumbent_score('gemm_bf16_b200_open_nt_128_v4', [{'report': ungraded}, {'report': report}])
        self.assertEqual((score['reward'], score['failure_kind'], score['ungraded_candidates']),
                         (-1., 'no_verified_kernel', 1))


if __name__ == '__main__':
    unittest.main()
