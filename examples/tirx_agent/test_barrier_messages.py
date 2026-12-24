"""A CPU check that gives no verdict because of a barrier says what the checker saw there (no_verdict_stop), with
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
from .test_harness_messages import HarnessTool

cr = ff.check_record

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
                      '`line_477 = 477` signals, from completing before this wait returns. If phase 1 completes first, this wait returns only after '
                      'phase 2 has completed too. ',
    'phase value': 'synccheck gives no verdict because of a barrier in the simulated kernel. Warp 32 at kernel.py:114 '
                   '`line_114 = 114` waits on the mbarrier at shared-memory byte 8192 of CTA 4 with phase value 2. The '
                   'checker accepts only 0 or 1. ',
    'deadlock': 'No thread can continue in the simulation: 1024 warps were blocked in the kernel\'s own waits. For example, warp 0 at kernel.py:76 `line_76 = 76` waits '
                'for phase value 0 on the mbarrier at shared-memory byte 72 of CTA 0 (recorded: 0 of 1 arrivals, 0 of 0 '
                'transaction bytes). synccheck gives no verdict on it. ',
    'initialization order': 'synccheck gives no verdict because of a barrier in the simulated kernel. Warp 39 at '
                            'kernel.py:168 `line_168 = 168` uses the mbarrier at shared-memory byte 8 of CTA 4 (issue of '
                            'an asynchronous operation that signals it, phase 0). The checker found no synchronization '
                            'that orders the initialization of the barrier before this use. ',
    'too many arrivals': 'synccheck gives no verdict because of a barrier in the simulated kernel. Warp 15 at '
                         'kernel.py:91 `line_91 = 91` (called from kernel.py:101) signaled the mbarrier at shared-memory '
                         'byte 43016 of CTA 3, which then had at least 160 arrivals in phase 0; '
                         'the checker expected 129. The check stopped at the first arrive past that count, so more may '
                         'follow. An arrive executed by several threads of a warp counts for each of them. ',
}


def undecided(case):
    """The last sentences of the text of this case."""
    return cr.DEADLOCK_UNDECIDED if case == 'deadlock' else cr.UNDECIDED


def differing(old, new, path=''):
    """The paths at which two JSON values differ."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [p for k in {**old, **new} for p in (
            differing(old[k], new[k], f'{path}/{k}') if k in old and k in new else [f'{path}/{k}'])]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [p for i, (a, b) in enumerate(zip(old, new)) for p in differing(a, b, f'{path}/{i}')]
    return [] if old == new else [path]


class BarrierMessageTests(HarnessTool):
    def own(self, tool, result):
        """Why this check has no verdict, as the model's own check says it."""
        return tool.say(tool.stop_record(result, SOURCE), 'stop')

    def generic(self, tool):
        """The model's own check without the text of what stopped it."""
        nothing = cr.check_record({}, cr.Kernel())
        return mock.patch.object(tool, 'stop_record', lambda *args: nothing)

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
            saved.pop('checked')  # the file's place and the time
            return code, json.loads(out.getvalue().replace(directory, '')), saved

    def test_each_stored_report_says_what_the_checker_saw(self):
        self.assertEqual(set(SEEN), set(REPORTS))
        with self.tool() as tool:
            for case, seen in SEEN.items():
                with self.subTest(case=case):
                    result = self.result(tool, case)
                    self.assertEqual(result['failure_kind'], 'checker_execution')
                    self.assertEqual(self.own(tool, result), seen + undecided(case))
                    # evaluate's text of the same report.
                    self.assertEqual(ff.no_verdict_stop({REPORTS[case]['tool']: result}, SOURCE), seen + undecided(case))

    def test_only_the_text_of_the_models_own_check_differs(self):
        with self.tool() as tool:
            for case in REPORTS:
                for probe in (False, True):
                    with self.subTest(case=case, probe=probe):
                        name = 'probe' if probe else REPORTS[case]['tool']
                        result = self.result(tool, case, probe)
                        new = self.printed(tool, name, result)
                        with self.generic(tool):
                            old = self.printed(tool, name, result)
                        self.assertEqual((old[0], new[0]), (1, 1))
                        for before, after in zip(old[1:], new[1:]):
                            changed = differing(before, after)
                            self.assertTrue(changed)
                            self.assertLessEqual({p.rsplit('/', 1)[1] for p in changed}, {'next_step', 'reason', 'summary'})
                            self.assertIn(undecided(case), after['next_step'])
                            self.assertNotIn(tool.INCOMPLETE, json.dumps(after))

    def test_the_reason_alone_says_what_the_checker_saw(self):
        # A SwiGLU episode printed only the reason of each step and read "kept the checker from a verdict (see next_step)".
        with self.tool() as tool:
            for case in REPORTS:
                for probe in (False, True):
                    with self.subTest(case=case, probe=probe):
                        tool_name = REPORTS[case]['tool']
                        printed = self.printed(tool, 'probe' if probe else tool_name, self.result(tool, case, probe))[1]
                        seen = SEEN[case].split('simulated kernel. ')[-1].split(f' {tool_name} gives no verdict')[0].strip()
                        self.assertEqual(printed['reason'], (f'{tool_name}: ' if probe else '') + 'no verdict: ' + seen)
                        self.assertNotIn('see next_step', printed['reason'])

    def test_the_text_displaces_no_finding_of_a_full_result(self):
        with self.tool() as tool:
            for size in range(9_000, 12_000, 100):
                result = self.result(tool, 'overtaken wait')
                result['report']['findings'].append({'status': 'review', 'kind': 'uninitialized_read', 'message': 'm',
                                                     'details': {str(n): 'x' * 90 for n in range((size - 4_500) // 100)}})
                new = self.printed(tool, 'synccheck', result)[1]
                with self.generic(tool):
                    old = self.printed(tool, 'synccheck', result)[1]
                self.assertLessEqual({p.rsplit('/', 1)[1] for p in differing(old, new)}, {'next_step', 'reason', 'summary'}, size)

    def test_evaluate_adds_only_the_cpu_check_text(self):
        with self.tool() as tool:
            for case in REPORTS:
                with self.subTest(case=case):
                    result = self.result(tool, case)
                    report = {'correct': False, 'failure_kind': 'kernel_timeout', 'evaluated_by': 'gpu', 'error': 'x',
                              'cpu_gate_unfinished': {'cpu_checks': {result['tool']: result}}}
                    before = copy.deepcopy(report)
                    new = tool_result(report, 1, None, messages='v11', next_steps='v2', source=SOURCE)
                    with mock.patch.object(ff, 'no_verdict_stop', lambda *args: None):
                        old = tool_result(report, 1, None, messages='v11', next_steps='v2', source=SOURCE)
                    self.assertEqual(new['details'].pop('cpu_check'), SEEN[case] + undecided(case))
                    self.assertEqual({'details': {}, **old}, new)
                    self.assertEqual((report, failure_credit(report)), (before, -1))

    def test_other_reports_keep_their_text(self):
        with self.tool() as tool:
            result = self.result(tool, 'late completion')
            finding = result['report']['findings'][0]
            for kind in ('engine_error', 'data_race', 'uninitialized_read', 'register_oversubscription',
                         'mbarrier_unknown_completion_token', 'completion_source_operation_failed', 'invented_kind'):
                finding['kind'] = kind
                own = self.own(tool, result)
                shown = ff.no_verdict_stop({'racecheck': result}, SOURCE)
                if kind in ('uninitialized_read', 'completion_source_operation_failed'):  # test_stop_messages
                    self.assertIn('stopped on an error that does not prove a defect', own, kind)
                else:
                    self.assertIsNone(own, kind)
                if kind == 'engine_error':
                    self.assertTrue(shown.startswith('racecheck stopped at an operation of the kernel ('), shown)
                elif kind != 'uninitialized_read':  # a proven kind for the gate, which the grade never sees with this failure_kind
                    self.assertEqual(shown, own, kind)
            finding['kind'] = 'deadlock'
            for failure_kind in ('checker_findings', 'checker_unsupported', None):
                result['failure_kind'] = failure_kind
                self.assertIsNone(self.own(tool, result))
                self.assertIsNone(ff.no_verdict_stop({'racecheck': result}, SOURCE))

    def test_a_message_in_no_known_form_is_quoted(self):
        with self.tool() as tool:
            for kind in sorted(k for k in tool.ENGINE_INTERNAL_KINDS if cr.BARRIER_KIND.fullmatch(k) and k != 'deadlock'):
                result = self.result(tool, 'late completion')
                result['report']['findings'] = [{'status': 'error', 'kind': kind, 'message': 'some new text'}]
                stop = self.own(tool, result)
                self.assertIn('The checker reported: some new text. Where: no kernel.py line recorded', stop, kind)
                self.assertEqual(stop, ff.no_verdict_stop({'racecheck': result}, SOURCE), kind)

    ACCESS = ("warp 27 failed: out-of-bounds access: raw shared address {address} (lane 3) exceeds allocation or does not "
              "name a declared shared-memory view: the CTA's shared memory is bytes [0, 98304) and the address is {past}; "
              'the nearest declared view is `v` (declared at kernel.py:77) at bytes [65536, {end}), {size} bytes long, and '
              'the address is {beside}')

    def test_an_access_past_the_shared_memory_is_named(self):
        operation = {'kernel_index': 0, 'global_warp_id': 27, 'source_op_id': 5, 'source': {
            'source_op_id': 5, 'op_name': 'tirx.ptx.ldmatrix',
            'source_span': {'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': 50}}}
        for address, past, end, beside, tail in (
                (98304, 'the first byte past its end', 98304, 'the first byte past its end', '.'),
                (98560, '256 bytes past its end', 81920, '16640 bytes past its end',
                 '; the address is 16640 bytes past its end.')):
            message = self.ACCESS.format(address=address, past=past, end=end, size=end - 65536, beside=beside)
            finding = {'status': 'error', 'kind': 'oob', 'message': message, 'details': {'operation': operation}}
            sha = hashlib.sha256(SOURCE.encode()).hexdigest()
            result = {'source_sha256': sha, 'tool': 'synccheck', 'report': {
                'verdict': 'error', 'summary': 'error: 1 finding(s)', 'findings': [finding]}}
            seen = ('synccheck gives no verdict because of a shared-memory access in the simulated kernel. Lane 3 of warp 27 '
                    f"at kernel.py:50 `line_50 = 50` accessed shared-memory address {address}. The CTA's shared memory is "
                    f'bytes [0, 98304), so the address is {past}. The nearest declared view is `v` (declared at '
                    f'kernel.py:77) at bytes [65536, {end}), {end - 65536} bytes long{tail} ')
            with self.tool() as tool:
                result.update(tool.diagnostic(result))
                self.assertEqual(result['failure_kind'], 'checker_execution')
                self.assertEqual(self.own(tool, result), seen + cr.ACCESS_UNDECIDED)
                self.assertEqual(ff.no_verdict_stop({'synccheck': result}, SOURCE), seen + cr.ACCESS_UNDECIDED)
                code, printed, saved = self.printed(tool, 'synccheck', result)
                self.assertEqual((code, printed['next_step'], printed['reason']),
                                 (1, seen + cr.ACCESS_UNDECIDED, 'no verdict: ' + seen.split('simulated kernel. ')[1].strip()))
                self.assertEqual(printed['report']['summary'], 'error: 1 finding(s). ' + cr.NOTES['access'])
                # Another form of the message, or an access with a proven bound, keeps its text.
                finding['message'] = message.split(':')[0] + ': out-of-bounds access: ' + (
                    'pointer byte range [4, 8) is outside tvm_access_ptr range [0, 4) on lane 1')
                self.assertIsNone(self.own(tool, result))
                self.assertIsNone(ff.no_verdict_stop({'synccheck': result}, SOURCE))

    def test_the_texts_give_no_advice(self):
        text = ' '.join([cr.BARRIER_STOP, cr.UNDECIDED, *(t for _, t in cr.BARRIER_SEEN.values()), cr.ACCESS_STOP,
                         cr.ACCESS_UNDECIDED, cr.ACCESS_SEEN, cr.ACCESS_VIEW, cr.ERROR_STOP, cr.ENGINE_STOP]).lower()
        for word in ('reward', 'score', 'grade', 'expensive', 'slow', 'minutes', 'should', 'try', 'fix', 'instead'):
            self.assertIsNone(re.search(rf'\b{word}\b', text), word)


if __name__ == '__main__':
    unittest.main()
