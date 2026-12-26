"""The GPU tests between the two runs of the CPU gate ("gpu_before_cpu_retry"): every outcome of either, CPU-only.

python3 -m unittest examples.tirx_agent.test_gpu_before_retry -v
"""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from . import episode_clock
from .checked_evaluator import CheckedEvaluator
from .core import tool_result
from .environment import SandboxInfrastructureError
from .kcoral_evaluator import JUDGE_BUSY, EvaluationInfrastructureError, KcoralEvaluator
from .performance_reward import failure_credit
from .test_cpu_gate import check_out_of_memory, killed_gate

PASS = {'correct': True, 'eligible': True, 'numerically_correct': True, 'baseline_ms': 2.0, 'latency_ms': 1.0}
FAIL = {'correct': False, 'eligible': False, 'numerically_correct': None}
WRONG = {**FAIL, 'numerically_correct': False, 'failure_kind': 'correctness',
         'correctness_cases': [{'case': 'a', 'ok': True}, {'case': 'b', 'ok': False, 'max_abs_error': 2.0}]}
CRASH = {**FAIL, 'failure_kind': 'gpu_execution_error', 'error': 'CUDA error: an illegal memory access was encountered'}
HANG = {**FAIL, 'failure_kind': 'kernel_timeout', 'limit_kind': 'kernel_deadline',
        'error': 'The kernel did not finish within the time limit'}
SLOW_BUILD = {**FAIL, 'failure_kind': 'compile_error', 'limit_kind': 'gpu_worker_cpu_limit', 'error': 'build limit'}
OURS = {**FAIL, 'failure_kind': 'gpu_worker_cpu_limit', 'phase': 'trusted_setup', 'error': 'worker CPU limit'}


def refused_gate():
    """A gate whose racecheck proves a data race."""
    gate = killed_gate(clean=True)
    clean = gate.request

    async def request(method, **kwargs):
        checked = await clean(method, **kwargs)
        race = json.loads(checked['stdout'])['racecheck']
        race.update(status='failed', failure_kind='checker_findings',
                    report={'verdict': 'error', 'findings': [{'kind': 'data_race', 'proven': True}]})
        return {**checked, 'stdout': json.dumps({'racecheck': race}).encode()}
    gate.request = request
    return gate


class GpuBeforeRetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.new_directory()

    def new_directory(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def evaluator(self, gates, gpu, on=True, gpu_seconds=20):
        """An evaluator whose CPU gate runs and GPU runs end as given, in order; self.order has their order. Every GPU
        run takes gpu_seconds of the episode's clock."""
        self.new_directory()
        self.order, self.now = [], 0.0
        gates, gpu = iter(gates), iter(gpu)

        def gate(*args, **kwargs):
            self.order.append(f'cpu {kwargs["command_timeout"]}')
            result = next(gates)
            if isinstance(result, Exception):
                raise result
            return result

        async def measure(source, metadata, **kwargs):
            self.order.append('gpu')
            self.now += gpu_seconds
            result = next(gpu)
            if isinstance(result, Exception):
                raise result
            return deepcopy(result)
        evaluator = CheckedEvaluator(self.directory, 'img', 'http://unused', execution_runtime={'backend': 'enroot'},
                                     gpu_before_retry=on)
        evaluator.gpu = AsyncMock(side_effect=measure)
        evaluator.gpu.prove = Mock()
        patcher = patch('examples.tirx_agent.checked_evaluator.make_environment', side_effect=gate)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.clock = episode_clock.EpisodeClock(5400, cap_seconds=16200, now=lambda: self.now)
        token = episode_clock.CLOCK.set(self.clock)
        self.addCleanup(episode_clock.CLOCK.reset, token)
        return evaluator

    def waits(self):
        return {kind: round(seconds, 1) for kind, seconds in self.clock.waits.items()}

    def steps(self, report):
        record = report['cpu_check_cut_off']
        self.assertTrue(all(part['seconds'] >= 0 for part in record['parts']))
        return record['gpu_first'], record['retry_avoided'], [(p['part'], p.get('result', p.get('exit_code')))
                                                              for p in record['parts']]

    async def test_a_kernel_that_fails_on_the_gpu_needs_no_retry(self):
        for failure in (WRONG, CRASH, {**HANG, 'kernel_timeout_attempts': [{'failure_kind': 'kernel_deadline'}] * 2}):
            with self.subTest(failure['failure_kind']):
                evaluator = self.evaluator([killed_gate()], [failure])
                report = await evaluator('source', {})
                self.assertEqual(self.order, ['cpu 600', 'gpu'])
                self.assertEqual((report['evaluated_by'], report['failure_kind'], failure_credit(report)),
                                 ('gpu', failure['failure_kind'], -1.))
                self.assertEqual(self.steps(report), (True, True, [('cpu_check', 124), ('gpu', 'failed')]))
                self.assertEqual(json.loads((self.directory / 'preflight-001.json').read_text())['failure_kind'],
                                 failure['failure_kind'])
                # Shown as in the usual order when the retry does not finish either, but for the limit it names.
                shown = tool_result(report, 1, None, messages='v11', next_steps='v2')
                usual = await self.evaluator([killed_gate(), killed_gate(checks_seconds=1799.)], [failure], on=False)('source', {})
                self.assertEqual(failure_credit(usual), -1.)
                expected = tool_result(usual, 1, None, messages='v11', next_steps='v2')
                self.assertEqual(expected['details'].pop('cpu_check'),
                                 'The CPU safety checks did not finish within their 1800 s limit.')
                self.assertEqual(shown['details'].pop('cpu_check'),
                                 'The CPU safety checks did not finish within their 600 s limit.')
                self.assertEqual(shown, expected)

    async def test_the_shown_check_time_names_no_second_run_that_did_not_happen(self):
        report = await self.evaluator([killed_gate()], [WRONG])('source', {})
        self.assertEqual(tool_result(report, 1, None, cpu_time=True)['cpu_check_time'], '600 s of 600 s limit')

    async def test_a_pass_counts_only_after_the_retry_is_clean(self):
        evaluator = self.evaluator([killed_gate(), killed_gate(clean=True)], [PASS])
        report = await evaluator('source', {})
        self.assertEqual(self.order, ['cpu 600', 'gpu', 'cpu 1800'])  # one GPU run, not two
        self.assertEqual((report['correct'], report['evaluated_by'], report['cpu_gate_time']),
                         (True, 'gpu', {'seconds': 300.0, 'limit_seconds': 1800}))
        self.assertEqual(self.steps(report), (True, False, [('cpu_check', 124), ('gpu', 'passed'), ('cpu_retry', 0)]))
        self.assertFalse(evaluator.gpu.await_args.kwargs['record_proof'])  # proven only once the checks are clean
        evaluator.gpu.prove.assert_called_once()

    async def test_a_pass_that_the_retry_refuses_is_the_checks_failure(self):
        evaluator = self.evaluator([killed_gate(), refused_gate()], [PASS])
        report = await evaluator('source', {})
        self.assertEqual((report['correct'], report['failure_kind'], report['evaluated_by'], failure_credit(report)),
                         (False, 'checker_findings', 'cpu_gate', -1.))
        evaluator.gpu.prove.assert_not_called()
        usual = await self.evaluator([killed_gate(), refused_gate()], [], on=False)('source', {})
        self.assertEqual(tool_result(report, 1, None), tool_result(usual, 1, None))

    async def test_a_pass_whose_retry_does_not_finish_is_not_graded(self):
        for gate, kind in ((killed_gate(checks_seconds=1799.), 'cpu_check_budget_exceeded'),
                           (check_out_of_memory(), 'cpu_check_memory_exceeded')):
            with self.subTest(kind):
                evaluator = self.evaluator([killed_gate(), gate], [PASS])
                report = await evaluator('source', {})
                self.assertEqual(self.order, ['cpu 600', 'gpu', 'cpu 1800'])
                self.assertEqual((report['correct'], report['failure_kind'], failure_credit(report)), (False, kind, None))
                self.assertTrue(report['gpu_unchecked_pass']['correct'])
                self.assertEqual(tool_result(report, 1, None)['status'], 'not_graded')
                evaluator.gpu.prove.assert_not_called()

    async def test_a_gpu_run_without_a_verdict_leaves_the_usual_order(self):
        for outcome in (OURS, EvaluationInfrastructureError(JUDGE_BUSY), SandboxInfrastructureError('no sandbox')):
            with self.subTest(str(outcome)[:40]):
                evaluator = self.evaluator([killed_gate(), killed_gate(clean=True)], [outcome, PASS])
                report = await evaluator('source', {})
                self.assertEqual(self.order, ['cpu 600', 'gpu', 'cpu 1800', 'gpu'])
                self.assertTrue(report['correct'])
                self.assertEqual(self.steps(report), (True, False, [
                    ('cpu_check', 124), ('gpu', 'no_verdict'), ('cpu_retry', 0), ('gpu', 'passed')]))
        # Nor does the GPU run again when the retry then refuses the kernel.
        report = await self.evaluator([killed_gate(), refused_gate()], [OURS])('source', {})
        self.assertEqual((self.order, report['failure_kind']), (['cpu 600', 'gpu', 'cpu 1800'], 'checker_findings'))

    async def test_a_failure_at_a_limit_the_checks_may_raise_waits_for_them(self):
        # Clean checks that find refolded loops give the build and the measure the larger limits.
        # So does a hang that only one of its two runs showed by the launch deadline.
        mixed = {**HANG, 'kernel_timeout_attempts': [{'failure_kind': 'gpu_worker_cpu_limit'}, {'failure_kind': 'kernel_deadline'}]}
        for failure in (SLOW_BUILD, {**HANG, 'limit_kind': 'gpu_worker_cpu_limit'}, mixed):
            evaluator = self.evaluator([killed_gate(), killed_gate(clean=True)], [failure, PASS])
            report = await evaluator('source', {})
            self.assertEqual((self.order, report['correct']), (['cpu 600', 'gpu', 'cpu 1800', 'gpu'], True))

    async def test_a_kernel_a_finished_check_refused_never_reaches_the_gpu(self):
        evaluator = self.evaluator([refused_gate()], [])
        self.assertEqual((await evaluator('source', {}))['failure_kind'], 'checker_findings')
        self.assertEqual(self.order, ['cpu 600'])
        # Nor when the check that refused it was the retry, and the same bytes come again.
        evaluator = self.evaluator([killed_gate(), refused_gate(), killed_gate(), refused_gate()], [PASS])
        for _ in range(2):
            self.assertEqual((await evaluator('source', {}))['failure_kind'], 'checker_findings')
        self.assertEqual(self.order, ['cpu 600', 'gpu', 'cpu 1800', 'cpu 600', 'cpu 1800'])
        # Nor when the first run refused it and the check of the same bytes is cut off later.
        evaluator = self.evaluator([refused_gate(), killed_gate(), refused_gate()], [PASS])
        for _ in range(2):
            self.assertEqual((await evaluator('source', {}))['failure_kind'], 'checker_findings')
        self.assertEqual(self.order, ['cpu 600', 'cpu 600', 'cpu 1800'])

    async def test_the_steps_of_an_evaluation_that_raised(self):
        for on in (False, True):
            gates = [killed_gate(), SandboxInfrastructureError('no CPUs'), killed_gate(clean=True)]
            evaluator = self.evaluator(gates, [PASS, PASS], on=on)
            with self.assertRaises(SandboxInfrastructureError):
                await evaluator('source', {})
            self.assertNotIn('cpu_check_cut_off', await evaluator('another', {}))  # they are not another kernel's
        # The same bytes again after the judge was busy: their checks ran in the evaluation that raised.
        evaluator = self.evaluator([killed_gate(), killed_gate(clean=True)], [EvaluationInfrastructureError(JUDGE_BUSY), PASS], on=False)
        with self.assertRaises(EvaluationInfrastructureError):
            await evaluator('source', {})
        report = await evaluator('source', {})
        self.assertEqual(self.steps(report), (False, False, [('gpu', 'passed')]))
        self.assertEqual([(p['part'], p.get('exit_code')) for p in report['cpu_check_cut_off']['raised_parts']],
                         [('cpu_check', 124), ('cpu_retry', 0), ('gpu', None)])
        self.assertNotIn('cpu_check_cut_off', await self.evaluator([killed_gate(clean=True)], [PASS])('source', {}))

    async def test_a_retry_without_a_sandbox_keeps_the_pass_for_the_repeat(self):
        evaluator = self.evaluator([killed_gate(), SandboxInfrastructureError('no CPUs'), killed_gate(),
                                    killed_gate(clean=True)], [PASS])
        with self.assertRaises(SandboxInfrastructureError):
            await evaluator('source', {})
        self.assertTrue((await evaluator('source', {}))['correct'])
        self.assertEqual(self.order, ['cpu 600', 'gpu', 'cpu 1800', 'cpu 600', 'cpu 1800'])

    async def test_the_real_time_cap_ends_the_episode_from_the_gpu_run_too(self):
        evaluator = self.evaluator([killed_gate()], [episode_clock.WaitCapExceeded('cap')])
        with self.assertRaises(episode_clock.WaitCapExceeded):
            await evaluator('source', {})

    async def test_the_models_clock(self):
        long = killed_gate(checks_seconds=1799.)
        for name, on, gates, gpu, expected in (
                # Not retried: the one run is charged, the budget at most, and the GPU run as always.
                ('failed', True, [killed_gate(checks_seconds=601.)], [WRONG], {'cpu_gate_overrun': 1.0}),
                # A pass that is used costs what it costs in the usual order.
                ('clean', True, [killed_gate(), killed_gate(clean=True)], [PASS], {'cpu_gate_overrun': 599.8}),
                ('clean, usual', False, [killed_gate(), killed_gate(clean=True)], [PASS], {'cpu_gate_overrun': 599.8}),
                ('unfinished', True, [killed_gate(), long], [PASS], {'cpu_gate_overrun': 1798.8}),
                # A GPU run the usual order does not have is not the model's.
                ('refused', True, [killed_gate(), refused_gate()], [PASS],
                 {'cpu_gate_overrun': 599.8, 'gpu_before_cpu_retry': 20.0}),
                ('refused, usual', False, [killed_gate(), refused_gate()], [], {'cpu_gate_overrun': 599.8}),
                ('no verdict', True, [killed_gate(), killed_gate(clean=True)], [OURS, PASS],
                 {'cpu_gate_overrun': 599.8, 'gpu_before_cpu_retry': 20.0}),
                ('busy', True, [killed_gate(), killed_gate(clean=True)], [EvaluationInfrastructureError(JUDGE_BUSY), PASS],
                 {'cpu_gate_overrun': 599.8, 'gpu_before_cpu_retry': 20.0})):
            with self.subTest(name):
                await self.evaluator(gates, gpu, on=on)('source', {})
                self.assertEqual(self.waits(), expected)

    async def test_waits_already_left_out_of_the_gpu_run_are_not_left_out_twice(self):
        evaluator = self.evaluator([killed_gate(), refused_gate()], [])

        async def measure(*args, **kwargs):
            self.now += 50
            episode_clock.exclude('judge_queue', 30)
            return deepcopy(PASS)
        evaluator.gpu.side_effect = measure
        await evaluator('source', {})
        self.assertEqual(self.waits(), {'judge_queue': 30, 'cpu_gate_overrun': 599.8, 'gpu_before_cpu_retry': 20})

    async def test_off_the_order_is_the_usual_one_and_is_recorded_too(self):
        report = await self.evaluator([killed_gate(), killed_gate(clean=True)], [WRONG], on=False)('source', {})
        self.assertEqual(self.order, ['cpu 600', 'cpu 1800', 'gpu'])
        self.assertEqual(self.steps(report), (False, False, [('cpu_check', 124), ('cpu_retry', 0), ('gpu', 'failed')]))
        for on in (False, True):  # a check that finishes in its first run has no such record
            report = await self.evaluator([killed_gate(clean=True)], [PASS], on=on)('source', {})
            self.assertEqual((self.order, report['correct'], 'cpu_check_cut_off' in report), (['cpu 600', 'gpu'], True, False))

    def test_the_switch_needs_the_launch_deadline(self):
        with self.assertRaisesRegex(ValueError, 'requires launch_deadline'):
            CheckedEvaluator(self.directory, 'img', 'http://unused', execution_runtime={'backend': 'enroot'},
                             launch_deadline=False, gpu_before_retry=True)
        self.new_directory()
        self.assertFalse(CheckedEvaluator(self.directory, 'img', 'http://unused',
                                          execution_runtime={'backend': 'enroot'}).gpu_before_retry)

    def test_a_later_proof_is_the_one_of_the_evaluation(self):
        evaluator = KcoralEvaluator(self.directory / 'gpu', url='http://unused', image='img',
                                    execution_runtime={'backend': 'enroot'})
        evaluator.count = 3
        with patch('examples.tirx_agent.kcoral_evaluator.measured_seconds', return_value=4.5):
            evaluator.prove('source', WRONG)
            self.assertEqual(evaluator.proven, {})
            evaluator.prove('source', PASS)
        self.assertEqual(list(evaluator.proven.values()), [{'slowest_seconds': 4.5, 'measured_in': 'evaluation-003'}])

    def test_the_timeline_counts_a_retry_after_the_gpu_run_as_cpu_time(self):
        from .test_start_grade import load_script
        for name, start in (('preflight-001-escalated', 200), ('preflight-001-escalated-retry1', 900), ('preflight-002-escalated', 200)):
            (self.directory / f'{name}.timing.json').write_text(json.dumps({'call_start': start, 'exit_done': start + 500}))
        after = load_script('rollout_timeline').retry_after
        self.assertEqual([after(self.directory / 'preflight-001', called) for called in (100, 800, 2000)], [1000, 500, 0])


if __name__ == '__main__':
    unittest.main()
