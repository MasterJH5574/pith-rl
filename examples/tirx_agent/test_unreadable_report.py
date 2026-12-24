"""An evaluation whose worker ended well and printed no readable report (gpu_worker_unreadable): CPU-only.

python3 -m unittest examples.tirx_agent.test_unreadable_report -v

It costs that evaluation alone: one repeat, then the candidate stays ungraded. Three different kernels left so, with no
report read in between, stop the run.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import kcoral_evaluator as module
from .core import tool_result
from .deferred_remeasure import DEFERRED, deferrable
from .performance_reward import failure_credit
from .test_b200 import evaluate, make_evaluator, ready_build
from .test_kernel_timeout import Judge

CUDNN = 'cudnn_handle created for device_id = 0\n'
SAID = 'The GPU machine returned no readable result; this is not a finding about your kernel. The kernel was not graded.'


class UnreadableReportTests(unittest.TestCase):
    def setUp(self):
        module._unreadable_kernels.clear()
        self.addCleanup(module._unreadable_kernels.clear)
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.evaluator, self.count = make_evaluator(self.root), 0
        environment = patch.dict('os.environ', {'TIRX_RL_RUNTIME': scratch.name})
        environment.start()
        self.addCleanup(environment.stop)

    def evaluate(self, outcomes, source='candidate', phase='trusted_timing', **options):
        """(report, requests, log) of one evaluation; each outcome changes the printed report of a pass."""
        judge = Judge(self.evaluator, source, [('pass', 1.0)] * len(outcomes))
        results = list(judge.client.execute.side_effect)
        for result, change in zip(results, outcomes):
            envelope = result.results['evaluation']
            envelope.update(stdout=change(envelope['stdout']), phase=phase)
        judge.client.execute.side_effect = results
        self.count += 1
        log = io.StringIO()
        with patch.object(module, 'Client', return_value=judge.client), contextlib.redirect_stdout(log):
            report = evaluate(self.evaluator, source, self.root / f'evaluation-{self.count:03d}', **options)
        return report, judge.calls, log.getvalue()

    def test_unreadable_once_then_fine(self):
        report, calls, log = self.evaluate([lambda text: CUDNN + text, lambda text: text])
        self.assertEqual((report['correct'], report['latency_ms'], calls), (True, .1, 2))
        [lost] = report['worker_unreadable_retries']
        self.assertEqual((lost['failure_kind'], lost['phase'], lost['service_request_id']),
                         ('gpu_worker_unreadable', 'trusted_timing', 'r0'))
        self.assertTrue(lost['printed'].startswith(CUDNN))
        self.assertIn('UNREADABLE REPORT', log)
        self.assertEqual(module._unreadable_kernels, set())

    def test_twice_stays_ungraded(self):
        report, calls, log = self.evaluate([lambda text: CUDNN + text] * 3)
        self.assertEqual((report['failure_kind'], report['numerically_correct'], calls), ('gpu_worker_unreadable', None, 2))
        self.assertEqual((failure_credit(report), report['correct'], 'latency_ms' in report), (None, False, False))
        self.assertEqual((report['phase'], len(report['worker_unreadable_retries']), log.count('UNREADABLE REPORT')),
                         ('trusted_timing', 1, 2))
        self.assertTrue(deferrable(report))
        shown = tool_result(report, 1, None)
        self.assertEqual((shown['status'], shown['stage'], shown['message']), ('not_graded', 'gpu_run', SAID))
        self.assertNotIn('cudnn', json.dumps(shown))

    def test_one_repeat_also_for_bytes_measured_correct_before(self):
        self.evaluate([lambda text: text])
        report, calls, _ = self.evaluate([lambda text: ''] * 4)
        self.assertEqual((report['failure_kind'], calls), ('gpu_worker_unreadable', 2))

    def test_a_kernel_phase_is_kept_and_not_measured_again_at_the_end(self):
        report, _, log = self.evaluate([lambda text: ''] * 2, phase='candidate_run case 2')
        self.assertEqual((failure_credit(report), report['phase'], deferrable(report)), (None, 'candidate_run case 2', False))
        self.assertIn('phase candidate_run case 2', log)

    def test_three_different_kernels_stop_the_run(self):
        self.assertEqual(module.UNREADABLE_KERNELS, 3)
        lost = [lambda text: ''] * 2
        for source in ('a', 'b', 'b', 'a'):  # the same kernels again do not count
            self.assertEqual(self.evaluate(lost, source)[0]['failure_kind'], 'gpu_worker_unreadable')
        self.evaluate([lambda text: text], 'fine')  # a report was read: the worker works
        for source in ('c', 'd'):
            self.evaluate(lost, source)
        token = DEFERRED.set(True)
        try:
            self.assertEqual(self.evaluate(lost, 'deferred')[1], 1)  # not repeated, so not counted
        finally:
            DEFERRED.reset(token)
        with self.assertRaisesRegex(module.EvaluationInfrastructureError, '3 different kernels in a row') as caught:
            self.evaluate(lost, 'e')
        self.assertNotIn(str(caught.exception), module.RETRYABLE_JUDGE_ERRORS)

    def test_only_a_whole_report_is_read(self):
        def without(*names, **changed):
            return lambda text: json.dumps({**{k: v for k, v in json.loads(text).items() if k not in names}, **changed})
        cases = {'cut': lambda text: text[:-20], 'two': lambda text: text + text, 'list': lambda text: f'[{text}]', 'empty object': lambda text: '{}',
                 'cut and closed': lambda text: text[:text.index('"latency_ms"')].rstrip(', ') + '}',
                 'a verdict alone': lambda text: '{"correct": true}', 'no samples': without('candidate_samples_ms'),
                 'no latency': without('latency_ms'), 'latency not a number': without(latency_ms=float('nan')),
                 'no failure kind': without('failure_kind'), 'no source': without('sha256'),
                 'neither passed nor failed': without(correct=False), 'a pass that failed': without(failure_kind='correctness'),
                 'a pass without a verdict': without(numerically_correct=None)}
        for name, change in cases.items():
            with self.subTest(name):
                module._unreadable_kernels.clear()
                report, calls, _ = self.evaluate([change] * 2, name)
                self.assertEqual((report['failure_kind'], report['correct'], calls), ('gpu_worker_unreadable', False, 2))
        # A whole report of something else is no unreadable one: it stops the run as before.
        for changed in ({'sha256': 'other'}, {'task_id': 'other'}, {'compiler_version': 'other'}):
            with self.subTest(changed), self.assertRaises(module.EvaluationInfrastructureError):
                self.evaluate([without(**changed)], str(changed))

    def test_an_unreadable_build_report_is_built_once_more(self):
        prints = iter([CUDNN + '{"prepared": true}', '{"prepared": true}'])
        report, calls, _ = self.evaluate([lambda text: text], build=lambda files: {**ready_build(files), 'stdout': next(prints)})
        self.assertEqual((report['correct'], calls, evaluate.builds), (True, 1, 2))
        self.assertTrue(report['worker_steps']['prepare']['unreadable_before'].startswith(CUDNN))
        again = self.evaluate([lambda text: text])[0]['worker_steps']['prepare']  # reuses the build that was read
        self.assertEqual((again['reused_from'], 'unreadable_before' in again), ('evaluation-001', False))
        report, calls, _ = self.evaluate([lambda text: text], 'other', build=lambda files: {**ready_build(files), 'stdout': ''})
        self.assertEqual((report['failure_kind'], report['worker_step'], report['phase'], calls, evaluate.builds),
                         ('gpu_worker_unreadable', 'prepare', 'candidate_build', 0, 2))
        self.assertEqual((failure_credit(report), deferrable(report)), (None, False))
        self.assertNotIn('worker_unreadable_retries', report)
        shown = tool_result(report, 1, None)
        self.assertEqual((shown['stage'], shown['message']), ('compile', SAID.replace('The GPU machine', 'The build step of the evaluation')))
        # Nor is it kept for the next evaluation of the same bytes.
        self.assertTrue(self.evaluate([lambda text: text], 'other')[0]['correct'])


if __name__ == '__main__':
    unittest.main()
