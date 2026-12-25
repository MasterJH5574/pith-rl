"""An evaluation whose worker ended well and printed no readable report (gpu_worker_unreadable): CPU-only.

python3 -m unittest examples.tirx_agent.test_unreadable_report -v

It costs that evaluation alone: one repeat, then the candidate stays ungraded. Three different kernels left so, with no
later report of the same step read, stop the run; one episode adds at most one kernel of a candidate_* phase.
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
        self.assertEqual(module._unreadable_kernels, [])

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
        with self.assertRaisesRegex(module.EvaluationInfrastructureError, '3 different kernels got no readable report') as caught:
            self.evaluate(lost, 'e')
        self.assertNotIn(str(caught.exception), module.RETRYABLE_JUDGE_ERRORS)
        self.assertEqual(str(caught.exception).count('(measure step, also when repeated)'), 3)

    def episode(self, name):
        """The next evaluations are of another episode: its own evaluator and directory, in the same process."""
        (self.root / name).mkdir()
        self.evaluator = make_evaluator(self.root / name)

    def test_one_episode_adds_one_kernel_of_a_candidate_phase(self):
        lost, unread = [lambda text: ''] * 2, lambda files: {**ready_build(files), 'stdout': ''}
        for number, source in enumerate('abcd'):  # variants of one kernel that spoils its own report
            self.evaluate(lost, source, phase=f'candidate_run case {number}')
        self.evaluate(lost, 'e', build=unread)  # candidate_build is such a phase too
        self.assertEqual(len(module._unreadable_kernels), 1)
        self.evaluate(lost, 'f')  # trusted_timing: counted beside it, as before
        self.assertEqual(len(module._unreadable_kernels), 2)
        self.episode('second')
        with self.assertRaises(module.EvaluationInfrastructureError):
            self.evaluate(lost, 'g', phase='candidate_run case 1')

    def test_a_broken_build_step_stops_the_run_through_three_episodes(self):
        unread = lambda files: {**ready_build(files), 'stdout': ''}
        for number in range(2):
            self.episode(f'episode-{number}')
            for source in 'ab':
                self.evaluate([lambda text: text], f'{source}{number}', build=unread)
        self.episode('episode-2')
        with self.assertRaisesRegex(module.EvaluationInfrastructureError, r'(\(prepare step, also when repeated\).*){3}'):
            self.evaluate([lambda text: text], 'a2', build=unread)

    def test_what_a_readable_report_clears(self):
        lost, unread = [lambda text: ''] * 2, lambda files: {**ready_build(files), 'stdout': ''}
        failed = json.dumps({**dict.fromkeys(module.REPORT_FIELDS), 'correct': False, 'eligible': False,
                             'failure_kind': 'compilation'})
        self.assertEqual(module.build_report(failed)['failure_kind'], 'compilation')

        def steps():
            return [kernel['step'] for kernel in module._unreadable_kernels]
        self.evaluate(lost, 'a')
        self.evaluate(lost, 'b', build=unread)
        self.assertEqual(steps(), ['measure', 'prepare'])
        with contextlib.suppress(module.EvaluationInfrastructureError):  # the made-up report names no source
            self.evaluate(lost, 'c', build=lambda files: {**ready_build(files), 'stdout': failed})
        self.assertEqual(steps(), ['measure'])  # the build step works; that says nothing of the measure
        self.evaluate(lost, 'd', build=unread)
        self.evaluate([lambda text: text], 'e')
        self.assertEqual(steps(), [])

    def test_the_stop_names_a_kernel_counted_without_a_repeat(self):
        lost = [lambda text: ''] * 2
        self.evaluate(lost, 'a')
        self.evaluate(lost, 'b')
        kill, judge = module.WORKER_KILL_RETRIES, Judge(self.evaluator, 'c', [('pass', 1.0)])
        [last] = judge.client.execute.side_effect
        last.results['evaluation'].update(stdout='', phase='trusted_timing')
        killed = Judge(self.evaluator, 'c', [('kill', 1.0)] * kill)
        judge.client.execute.side_effect = [*killed.client.execute.side_effect, last]
        with patch.object(module, 'Client', return_value=judge.client), contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaisesRegex(module.EvaluationInfrastructureError,
                                       r'(\(measure step, also when repeated\).*){2}\(measure step, not repeated\)'):
            evaluate(self.evaluator, 'c', self.root / 'evaluation-900')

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
