"""A CPU check that gives no verdict because of a barrier says what the checker saw there (barrier_stop), with
the verdict, failure_kind and grade unchanged. testdata/barrier_reports.json holds error-level findings of
stored rollout reports."""
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

from . import finding_feedback as ff
from .core import tool_result
from .performance_reward import failure_credit
from .test_harness_messages import BASE, HarnessTool

REPORTS = json.loads((Path(__file__).parent / 'testdata/barrier_reports.json').read_text())
SOURCE = '\n'.join(f'line_{n} = {n}' for n in range(1, 700)) + '\n'
SEEN = {
    'late completion': 'racecheck gives no verdict because of a barrier in the simulated kernel. Warp 11 issued an '
                       'asynchronous operation for phase 0 of the mbarrier at shared-memory byte 227456 of CTA 0, and it '
                       'completed when that phase was already complete: the phase had received every arrival and '
                       'transaction byte it was set to expect without this operation. Where: no kernel.py line recorded '
                       'for the operation. ',
    'overtaken wait': 'synccheck gives no verdict because of a barrier in the simulated kernel. Warp 5 at kernel.py:524 '
                      '`line_524 = 524` (called from kernel.py:583) waits for phase 0 of the mbarrier at shared-memory '
                      'byte 211112 of CTA 0. The checker found nothing that keeps phase 1, which warp 0 at kernel.py:477 '
                      '`line_477 = 477` signals, from completing before this wait returns. ',
    'phase value': 'synccheck gives no verdict because of a barrier in the simulated kernel. Warp 32 at kernel.py:114 '
                   '`line_114 = 114` waits on the mbarrier at shared-memory byte 8192 of CTA 4 with phase value 2. The '
                   'checker accepts only 0 or 1. ',
    'deadlock': 'synccheck gives no verdict because of a barrier in the simulated kernel. The simulation stopped because '
                'no warp could continue: 1024 warps were blocked. For example, warp 0 at kernel.py:76 `line_76 = 76` waits '
                'for phase value 0 on the mbarrier at shared-memory byte 72 of CTA 0 (recorded: 0 of 1 arrivals, 0 of 0 '
                'transaction bytes). ',
    'initialization order': 'synccheck gives no verdict because of a barrier in the simulated kernel. Warp 39 at '
                            'kernel.py:168 `line_168 = 168` uses the mbarrier at shared-memory byte 8 of CTA 4 (issue of '
                            'an asynchronous operation that signals it, phase 0). The checker found no synchronization '
                            'that orders the initialization of the barrier before this use. ',
}


def differing(old, new, path=''):
    """The paths at which two JSON values differ."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [p for k in {**old, **new} for p in (
            differing(old[k], new[k], f'{path}/{k}') if k in old and k in new else [f'{path}/{k}'])]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [p for i, (a, b) in enumerate(zip(old, new)) for p in differing(a, b, f'{path}/{i}')]
    return [] if old == new else [path]


class BarrierMessageTests(HarnessTool):
    def result(self, tool, case, probe=False):
        """The gate's result of a stored report; probe: as the failed step of a probe."""
        report = copy.deepcopy(REPORTS[case]['report'])
        name, sha = REPORTS[case]['tool'], hashlib.sha256(SOURCE.encode()).hexdigest()
        result = {'source_sha256': sha, 'tool': name, 'report': report}
        result.update(tool.diagnostic(result))
        if not probe:
            return result
        return {**{k: result[k] for k in ('failure_kind', 'status', 'stage', 'source_sha256')}, 'tool': 'probe',
                'report': {'ok': False, 'steps': {name: result}}}

    def printed(self, tool, mode, result):
        """(exit code, printed result, saved report) of the model's own check of SOURCE that returned result."""
        with tempfile.TemporaryDirectory() as directory:
            kernel, out = Path(directory) / 'kernel.py', io.StringIO()
            kernel.write_text(SOURCE)
            with mock.patch.object(tool, 'check', lambda *args: copy.deepcopy(result)):
                code = tool.main([mode, str(kernel)], workspace=Path(directory), stdout=out)
            saved = json.loads((Path(directory) / f'{mode}-report.json').read_text())
            return code, json.loads(out.getvalue().replace(directory, '')), saved

    def test_each_stored_report_says_what_the_checker_saw(self):
        self.assertEqual(set(SEEN), set(REPORTS))
        with self.tool() as tool:
            for case, seen in SEEN.items():
                with self.subTest(case=case):
                    result = self.result(tool, case)
                    self.assertEqual(result['failure_kind'], 'checker_execution')
                    self.assertEqual(tool.barrier_stop(result, SOURCE), seen + tool.UNDECIDED)
                    # evaluate's text of the same report.
                    self.assertEqual(ff.barrier_stop({REPORTS[case]['tool']: result}, SOURCE), seen + ff.UNDECIDED)

    def test_only_the_text_of_the_models_own_check_differs(self):
        with self.tool() as tool:
            for case in REPORTS:
                for probe in (False, True):
                    with self.subTest(case=case, probe=probe):
                        name = 'probe' if probe else REPORTS[case]['tool']
                        result = self.result(tool, case, probe)
                        new = self.printed(tool, name, result)
                        with mock.patch.object(tool, 'barrier_stop', lambda *args: None):
                            old = self.printed(tool, name, result)
                        self.assertEqual((old[0], new[0]), (1, 1))
                        for before, after in zip(old[1:], new[1:]):
                            changed = differing(before, after)
                            self.assertTrue(changed)
                            self.assertLessEqual({p.rsplit('/', 1)[1] for p in changed}, {'next_step', 'summary'})
                            self.assertIn(tool.UNDECIDED, after['next_step'])
                            self.assertNotIn(tool.INCOMPLETE, json.dumps(after))

    def test_the_text_displaces_no_finding_of_a_full_result(self):
        with self.tool() as tool:
            for size in range(9_000, 12_000, 100):
                result = self.result(tool, 'overtaken wait')
                result['report']['findings'].append({'status': 'review', 'kind': 'uninitialized_read', 'message': 'm',
                                                     'details': {str(n): 'x' * 90 for n in range((size - 4_500) // 100)}})
                new = self.printed(tool, 'synccheck', result)[1]
                with mock.patch.object(tool, 'barrier_stop', lambda *args: None):
                    old = self.printed(tool, 'synccheck', result)[1]
                self.assertLessEqual({p.rsplit('/', 1)[1] for p in differing(old, new)}, {'next_step', 'summary'}, size)

    def test_evaluate_adds_only_the_cpu_check_text(self):
        with self.tool() as tool:
            for case in REPORTS:
                with self.subTest(case=case):
                    result = self.result(tool, case)
                    report = {'correct': False, 'failure_kind': 'kernel_timeout', 'evaluated_by': 'gpu', 'error': 'x',
                              'cpu_gate_unfinished': {'cpu_checks': {result['tool']: result}}}
                    before = copy.deepcopy(report)
                    new = tool_result(report, 1, None, messages='v11', next_steps='v2', source=SOURCE)
                    with mock.patch.object(ff, 'barrier_stop', lambda *args: None):
                        old = tool_result(report, 1, None, messages='v11', next_steps='v2', source=SOURCE)
                    self.assertEqual(new['details'].pop('cpu_check'), SEEN[case] + ff.UNDECIDED)
                    self.assertEqual({'details': {}, **old}, new)
                    self.assertEqual((report, failure_credit(report)), (before, -1))

    def test_other_reports_keep_their_text(self):
        with self.tool() as tool:
            result = self.result(tool, 'late completion')
            finding = result['report']['findings'][0]
            for kind in ('engine_error', 'data_race', 'uninitialized_read', 'register_oversubscription',
                         'mbarrier_unknown_completion_token', 'completion_source_operation_failed', 'invented_kind'):
                finding['kind'] = kind
                self.assertIsNone(tool.barrier_stop(result, SOURCE), kind)
                self.assertIsNone(ff.barrier_stop({'racecheck': result}, SOURCE), kind)
            finding['kind'] = 'deadlock'
            for failure_kind in ('checker_findings', 'checker_unsupported', None):
                result['failure_kind'] = failure_kind
                self.assertIsNone(tool.barrier_stop(result, SOURCE))
                self.assertIsNone(ff.barrier_stop({'racecheck': result}, SOURCE))

    def test_a_message_in_no_known_form_is_quoted(self):
        with self.tool() as tool:
            for kind in sorted(k for k in tool.ENGINE_INTERNAL_KINDS if tool.BARRIER_KIND.fullmatch(k) and k != 'deadlock'):
                result = self.result(tool, 'late completion')
                result['report']['findings'] = [{'status': 'error', 'kind': kind, 'message': 'some new text'}]
                stop = tool.barrier_stop(result, SOURCE)
                self.assertIn('The checker reported: some new text. Where: no kernel.py line recorded', stop, kind)
                self.assertEqual(stop, ff.barrier_stop({'racecheck': result}, SOURCE), kind)

    def test_the_two_copies_agree_and_give_no_advice(self):
        def block(path):
            text = path.read_text()
            start = text.index('# ---- A check that ended at a barrier')
            return text[start:text.index('\n\n\n', text.index('def barrier_seen(', start))]
        self.assertEqual(block(BASE / 'harness_check.py'), block(Path(ff.__file__)))
        text = ' '.join([ff.BARRIER_STOP, ff.UNDECIDED, *(t for _, t in ff.BARRIER_SEEN)]).lower()
        for word in ('reward', 'score', 'grade', 'expensive', 'slow', 'minutes', 'should', 'try', 'fix', 'instead'):
            self.assertIsNone(re.search(rf'\b{word}\b', text), word)


if __name__ == '__main__':
    unittest.main()
