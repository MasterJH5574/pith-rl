"""finding_feedback: how a failed CPU check's findings are shown. Presentation only."""
import asyncio
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import sys
import tempfile
import types
import unittest
from unittest import mock

from . import finding_feedback as ff
from .core import compute_reward, tool_result
from .performance_reward import failure_credit
from .test_harness_messages import BASE, HarnessTool

cr = ff.check_record

SOURCE = '\n'.join(f'statement_{n} = {n}' for n in range(1, 301))
KERNEL = '/workspace/kernel.py'


def span(line):
    return {'source_name': KERNEL, 'line': line, 'column': 8}


def operation(op_id, line, op_name='tirx.ptx.st'):
    return {'kernel_index': 0, 'global_warp_id': 6, 'per_warp_sequence': 1366, 'source_op_id': op_id,
            'loop_frames': [{'loop_site_id': 5641, 'iteration_ordinal': 1}],
            'source': {'source_op_id': op_id, 'kind': 'Call', 'op_name': op_name, 'source_span': span(line)}}


def record(finding, source=None, others=(), report=None):
    kernel = cr.Kernel(source)
    return cr.finding_record(finding, kernel, cr.operation_lines([finding, *others], kernel), cr.loops_kept(report))


def where(finding, source=None, others=()):
    return cr.say(record(finding, source, others), 'where')


def order(finding):
    return cr.say(record(finding), 'order')


def step(findings, report):
    return cr.order_step([record(finding, report=report) for finding in findings])


def race(write_line, read_line, offset=35840, space='shared'):
    message = (f'unordered write/read on allocation#0:[{offset}, {offset + 4}) between '
               f'kernel:0/warp:6/seq:1366/source:op:983/loops:[op:5641@1]/lane:0 write {space} '
               f'allocation#0:[{offset}, {offset + 16}) and kernel:0/warp:0/seq:328/source:op:1621/'
               f'loops:[op:5641@0]/lane:0 read {space} allocation#0:[{offset}, {offset + 4}); execution '
               'ordering failure: no synchronization edge orders the actors')
    # The kernel.py line sits far past FINDING_CHARS in the serialized details, as in the recorded runs.
    padding = {'trace': ['step'] * 200}
    return {'status': 'error', 'kind': 'data_race', 'message': message,
            'details': {'status': 'error', 'kind': 'data_race', 'access_pair': 'write_read', **padding,
                        'prior': {'access_kind': 'write', 'operation': operation(983, write_line)},
                        'current': {'access_kind': 'read', 'operation': operation(1621, read_line, 'tirx.ptx.ld')}}}


def uninitialized(line, allocation=3):
    """As the checker reports it: anchored only to the kernel's definition."""
    return {'status': 'review', 'kind': 'uninitialized_read',
            'message': f'shared memory read [2856, 2856+4) from allocation#{allocation} includes uninitialized byte '
                       '2856, which nothing has written; the simulator used 0x41 for each such byte',
            'details': {'status': 'review', 'kind': 'uninitialized_read', 'space': 'shared',
                        'allocation': allocation, 'byte_offset': 2856, 'byte_len': 4,
                        'source_anchor': {'scope': 'kernel', 'kernel_index': 0, 'source_text': 'kernel k',
                                          'source_span': span(line)}}}


def checks(sync_verdict, sync_findings, race_verdict, race_findings, sync_total=None, race_total=None):
    def item(tool, verdict, findings, total):
        return {'tool': tool, 'failure_kind': 'checker_findings' if verdict != 'clean' else None,
                'status': 'failed' if verdict != 'clean' else 'passed', 'stage': tool,
                'report': {'verdict': verdict, 'findings': findings,
                           'findings_total': len(findings) if total is None else total,
                           'summary': f'{tool} {verdict.upper()} ({total or len(findings)} findings, native execution)'}}
    return {'correct': False, 'eligible': False, 'failure_kind': 'checker_findings', 'evaluated_by': 'cpu_gate',
            'cpu_checks': {'synccheck': item('synccheck', sync_verdict, sync_findings, sync_total),
                           'racecheck': item('racecheck', race_verdict, race_findings, race_total)}}


REVIEW_AND_RACE = checks('review', [uninitialized(40)] * 10, 'error', [race(104, 192)] * 6 + [race(50, 60)] * 3,
                         sync_total=65536, race_total=4098)
ALL = frozenset(ff.PARTS)


class SettingTests(unittest.TestCase):
    def test_off_by_default_and_parts_selectable(self):
        self.assertEqual(ff.finding_feedback_setting({}), frozenset())
        self.assertEqual(ff.finding_feedback_setting({'finding_feedback': False}), frozenset())
        self.assertEqual(ff.finding_feedback_setting({'finding_feedback': True}), ALL)
        self.assertEqual(ff.finding_feedback_setting({'finding_feedback': ['where', 'group']}),
                         frozenset({'where', 'group'}))
        for bad in ('v1', ['where', 'nope'], [], 1):
            with self.assertRaises(ValueError):
                ff.finding_feedback_setting({'finding_feedback': bad})

    def test_off_is_the_old_result(self):
        old = tool_result(REVIEW_AND_RACE, 3, None, next_steps='v2', source=SOURCE)
        self.assertEqual(old, tool_result(REVIEW_AND_RACE, 3, None, next_steps='v2', findings=frozenset(),
                                          source=SOURCE, report_files={'racecheck': 'x'}))
        self.assertEqual((old['stage'], old['message']), ('sync_check', 'synccheck REVIEW (65536 findings, native execution)'))
        self.assertEqual(len(old['details']['findings']), 10)
        # Each finding says where it is, before its clipped details (check_record).
        self.assertEqual(list(old['details']['findings'][0])[:3], ['kind', 'where', 'message'])
        self.assertEqual(old['details']['findings'][0]['where'],
                         cr.NO_LINE + cr.ANCHORED.format(what='whole kernel', site='kernel.py:40 `statement_40 = 40`'))


class SeverityTests(unittest.TestCase):
    def test_error_check_is_shown_before_review(self):
        shown = tool_result(REVIEW_AND_RACE, 3, None, findings=frozenset({'severity'}))
        self.assertEqual(shown['stage'], 'race_check')
        self.assertEqual(shown['details']['findings'][0]['kind'], 'data_race')
        self.assertEqual(shown['details']['also_found'], 'synccheck: 65,536 findings')
        # Without severity the first matching check is shown, as before.
        self.assertEqual(tool_result(REVIEW_AND_RACE, 3, None)['stage'], 'sync_check')

    def test_review_only_report_keeps_its_check(self):
        report = checks('review', [uninitialized(40)], 'clean', [])
        self.assertEqual(tool_result(report, 1, None, findings=ALL)['stage'], 'sync_check')

    def test_equal_verdicts_keep_report_order(self):
        report = checks('error', [race(1, 2)], 'error', [race(3, 4)])
        self.assertEqual(ff.blocking_check(report, True)[0], 'synccheck')

    def test_findings_are_ordered_errors_first(self):
        mixed = [uninitialized(40), race(104, 192), uninitialized(41)]
        self.assertEqual([f['status'] for f in ff.ordered_findings(mixed, True)], ['error', 'review', 'review'])
        self.assertEqual(ff.ordered_findings(mixed, False), mixed)


class WhereTests(unittest.TestCase):
    def test_lines_are_found_past_the_clip_with_their_text(self):
        finding = race(104, 192)
        self.assertGreater(json.dumps(finding['details']).find('"line": 104'), 400)
        self.assertEqual(where(finding, SOURCE),
                         'write at kernel.py:104 `statement_104 = 104` / read at kernel.py:192 `statement_192 = 192`')
        self.assertEqual(where(finding), 'write at kernel.py:104 / read at kernel.py:192')

    def test_a_call_chain_names_the_statement_and_its_callers(self):
        finding = race(81, 192)
        finding['details']['prior']['operation']['source']['source_span'] = {
            'kind': 'sequential', 'spans': [span(95), span(81)]}
        self.assertEqual(where(finding, SOURCE), 'write at kernel.py:81 `statement_81 = 81` (called from '
                                                    'kernel.py:95) / read at kernel.py:192 `statement_192 = 192`')

    def test_anchor_and_failed_warp_roles(self):
        self.assertEqual(where(uninitialized(83), SOURCE),
                         'no kernel.py line recorded for the operation; the finding is attributed to the whole kernel '
                         '(kernel.py:83 `statement_83 = 83`), not to one statement')
        oob = {'kind': 'oob', 'message': 'warp 960 failed: kernel:0/warp:960/seq:43872/source:op:4087/'
                                         'loops:[op:5646@63] kind:load active_mask:0xffffffff: out-of-bounds access: '
                                         'pointer byte range [2097152, 2097156) exceeds 2097152 bytes on lane 28',
               'details': {'kind': 'oob', 'operation': operation(4087, 84, 'tirx.ptx.ld_vec')}}
        self.assertEqual(where(oob), 'read at kernel.py:84')
        self.assertEqual(ff.plain(oob['message']), 'warp 960 load failed: out-of-bounds access: pointer byte range '
                                                   '[2097152, 2097156) exceeds 2097152 bytes on lane 28')

    def test_internal_ids_are_replaced(self):
        text = ff.plain(race(1, 2)['message'])
        for internal in ('allocation#', 'source:op', 'seq:', 'loops:['):
            self.assertNotIn(internal, text)
        self.assertIn('warp 6 lane 0 write shared bytes [35840, 35856)', text)

    def test_a_finding_without_kernel_lines_has_no_where(self):
        finding = {'kind': 'mbarrier_arrival_overflow', 'message': 'generation 0 received 2 arrivals, expected 1',
                   'details': {'operation': {'source_op_id': 739}}}
        self.assertEqual(where(finding, SOURCE), cr.NO_LINE)
        self.assertEqual(record(finding, SOURCE)['unknown'], ['line'])

    def test_an_operation_named_by_id_takes_the_line_another_finding_of_the_report_records(self):
        overflow = {'kind': 'mbarrier_arrival_overflow',
                    'message': 'generation 0 received 2 arrivals, expected 1 at kernel:0/warp:16/seq:35/source:op:1621/loops:[]',
                    'details': {'operation': {'kernel_index': 0, 'source_op_id': 1621}}}
        others = [race(104, 192)]
        self.assertEqual(cr.operation_lines([overflow, *others], cr.Kernel(SOURCE)), {(0, 983): (104,), (0, 1621): (192,)})
        self.assertEqual(where(overflow, SOURCE, others), 'kernel.py:192 `statement_192 = 192`')
        overflow['details'] = {}
        self.assertEqual(where(overflow, SOURCE, others), 'kernel.py:192 `statement_192 = 192`')
        # An anchored finding naming the operation in its message takes the operation's line, not the anchor.
        engine = uninitialized(40)
        engine['message'] = ('warp 7 failed: kernel:0/warp:7/seq:1/source:op:983/loops:[] kind:store '
                             'active_mask:0xffffffff: mapa CTA rank is outside the active cluster')
        self.assertEqual(where(engine, SOURCE, others), 'write at kernel.py:104 `statement_104 = 104`')
        # Ids are per kernel: the same id in kernel 1, or an id whose kernel is unknown, is not looked up.
        other = race(104, 192)
        other['details']['current']['operation']['kernel_index'] = 1
        overflow['message'] = overflow['message'].replace('kernel:0/', 'kernel:1/')
        self.assertEqual(where(overflow, SOURCE, [other]),
                         'kernel.py:192 `statement_192 = 192`')
        overflow['message'] = overflow['message'].replace('kernel:1/', 'kernel:2/')
        self.assertEqual(where(overflow, SOURCE, [other]), cr.NO_LINE)
        overflow['message'] = 'generation 0 received 2 arrivals, expected 1 at source:op:1621'
        self.assertEqual(where(overflow, SOURCE, others), cr.NO_LINE)
        overflow['message'] = 'generation 0 received 2 arrivals, expected 1 at kernel:0/warp:16/seq:35/source:op:1621/loops:[]'
        # A looked-up line takes the role of the record that names the operation, and keeps its caller.
        caller = race(104, 192)
        caller['details']['prior']['operation']['source']['source_span'] = {
            'kind': 'sequential', 'spans': [span(95), span(81)]}
        named = {'kind': 'oob', 'message': 'kernel:0/warp:1/seq:2/source:op:983/loops:[] kind:load',
                 'details': {'current': {'access_kind': 'write', 'operation': {'kernel_index': 0, 'source_op_id': 983}}}}
        self.assertEqual(where(named, SOURCE, [caller]),
                         'write at kernel.py:81 `statement_81 = 81` (called from kernel.py:95)')
        named['details'] = {}
        self.assertEqual(where(named, SOURCE, [caller]),
                         'read at kernel.py:81 `statement_81 = 81` (called from kernel.py:95)')
        # In the evaluate result, by default and with the where part.
        report = checks('clean', [], 'error', [overflow, race(104, 192)])
        for parts in (frozenset(), frozenset({'where'})):
            shown = tool_result(report, 1, None, findings=parts, source=SOURCE)
            self.assertEqual(shown['details']['findings'][0]['where'], 'kernel.py:192 `statement_192 = 192`')

    def test_where_part_shows_where_and_no_raw_details(self):
        shown = tool_result(REVIEW_AND_RACE, 3, None, findings=frozenset({'severity', 'where'}), source=SOURCE)
        first = shown['details']['findings'][0]
        self.assertEqual(first['where'], 'write at kernel.py:104 `statement_104 = 104` / read at kernel.py:192 '
                                         '`statement_192 = 192`')
        self.assertNotIn('details', first)
        self.assertEqual(len(shown['details']['findings']), 9)  # not grouped: every listed finding, up to 10


class GroupTests(unittest.TestCase):
    def test_duplicates_are_grouped_with_counts(self):
        shown = tool_result(REVIEW_AND_RACE, 3, None, findings=ALL, source=SOURCE)
        self.assertEqual([(f['kind'], f['count']) for f in shown['details']['findings']], [('data_race', 6), ('data_race', 3)])
        self.assertEqual((shown['details']['findings_total'], shown['details']['findings_listed']), (4098, 9))
        self.assertEqual(shown['message'], ff.BLOCKS.format(tool='racecheck', total='4,098 findings'))
        self.assertNotIn('REVIEW', json.dumps(shown))

    def test_at_most_three_groups(self):
        report = checks('error', [race(n, n + 1) for n in range(1, 30, 2)], 'clean', [])
        shown = tool_result(report, 1, None, findings=frozenset({'group'}))
        self.assertEqual(len(shown['details']['findings']), ff.GROUPS_SHOWN)
        self.assertEqual(shown['details']['more_groups'], 15 - ff.GROUPS_SHOWN)

    def test_review_only_says_it_blocks(self):
        report = checks('review', [uninitialized(40)] * 4, 'clean', [], sync_total=65536)
        shown = tool_result(report, 1, None, findings=frozenset({'group'}))
        self.assertEqual(shown['message'], 'synccheck found 65,536 findings in the kernel. These findings block the '
                                           'evaluation.')
        self.assertEqual(shown['details']['findings'][0]['count'], 4)

    def counts(self, findings):
        return [count for _, _, count in ff.groups(findings, [record(finding) for finding in findings])]

    def test_grouping_without_lines_uses_the_buffer(self):
        self.assertEqual(self.counts([uninitialized(83)] * 2 + [uninitialized(83, 5)]), [2, 1])


# Findings of stored rollout reports, one per kind of missing order.
RACES = json.loads((Path(__file__).parent / 'testdata/race_findings.json').read_text())
DOCS = ' See /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/docs/'
ORDERS = {
    'mma read, then copy':
        'The checker found no order between the write by cp.async (generic memory proxy) and the read by '
        'tcgen05.mma (async proxy); a barrier, a wait or a proxy fence alone may not be enough. The write by cp.async may have been '
        'issued before or after the other access. Its completion, not its issue, has '
        'to be ordered. Orders it accepts, in the thread of the write: if the read needs this write, wait until '
        "its copies have finished (cp.async.wait_all, or cp.async.wait_group after the cp.async.commit_group that closes the copy's group), then "
        '`fence.proxy.async.shared::cta`, then synchronize with the thread that issues tcgen05.mma; if the write '
        'replaces data already read, wait until the read has completed (its tcgen05.commit signals an mbarrier), '
        'then `fence.proxy.async.shared::cta`, then the write.'
        + DOCS + 'memory_proxies.md.',
    'copy, then mma read':
        'The checker found no order between the write by cp.async (generic memory proxy) and the read by '
        'tcgen05.mma (async proxy); a barrier, a wait or a proxy fence alone may not be enough. The write by cp.async may have been '
        'issued before or after the other access. Its completion, not its issue, has '
        'to be ordered. Orders it accepts, in the thread of the write: if the read needs this write, wait until '
        "its copies have finished (cp.async.wait_all, or cp.async.wait_group after the cp.async.commit_group that closes the copy's group), then "
        '`fence.proxy.async.shared::cta`, then synchronize with the thread that issues tcgen05.mma; if the write '
        'replaces data already read, wait until the read has completed (its tcgen05.commit signals an mbarrier), '
        'then `fence.proxy.async.shared::cta`, then the write.'
        + DOCS + 'memory_proxies.md.',
    'copy not finished':
        'The write by cp.async was issued before the read by ldmatrix, but nothing shows that it had completed '
        'by then; a barrier between threads does not wait for that. The missing order is from its completion '
        "(cp.async.wait_all, or cp.async.wait_group after the cp.async.commit_group that closes the copy's group) to the read by ldmatrix. cp.async.mbarrier.arrive signals to an "
        "mbarrier that a thread's cp.async copies have finished."
        + DOCS + 'mbarrier.md.',
    'read, then copy':
        'No synchronization between threads, such as a barrier or an mbarrier signal and wait, orders the read by '
        'ldmatrix and the write by cp.async. cp.async is asynchronous: if it comes first, the missing order is from '
        "its completion (cp.async.wait_all, or cp.async.wait_group after the cp.async.commit_group that closes the copy's group), not only from its issue."
        + DOCS + 'mbarrier.md.',
    'store, then tcgen05.cp':
        'The checker found no order from the write by st (generic memory proxy) to the read by tcgen05.cp (async '
        'proxy), which the same warp issued later; it does not take a barrier or wait alone as one. An order it '
        'accepts, in the thread of the write: `fence.proxy.async.shared::cta`, then synchronize with the thread '
        'that issues tcgen05.cp. The finding does not say which step is missing. cp.async.mbarrier.arrive '
        "signals that a thread's cp.async copies have finished; it does not cover this store."
        + DOCS + 'memory_proxies.md.',
    'tcgen05.cp, then store':
        'The checker found no order between the write by st (generic memory proxy) and the read by tcgen05.cp '
        '(async proxy); a barrier, a wait or a proxy fence alone may not be enough. The finding does not say which of them should '
        'come first. Orders it accepts, in the thread of the write: if the read needs this write, '
        '`fence.proxy.async.shared::cta`, then synchronize with the thread that issues tcgen05.cp; if the write '
        'replaces data already read, wait until the read has completed (its tcgen05.commit signals an mbarrier), '
        "then `fence.proxy.async.shared::cta`, then the write. cp.async.mbarrier.arrive signals that a thread's "
        'cp.async copies have finished; it does not cover this store.'
        + DOCS + 'memory_proxies.md.',
    'copy issued first, mma read recorded first':
        'The checker found no order from the write by cp.async (generic memory proxy) to the read by tcgen05.mma '
        '(async proxy), which the same warp issued later; it does not take a barrier or wait alone as one. An '
        'order it accepts, in the thread of the write: wait until its copies have finished (cp.async.wait_all, or '
        "cp.async.wait_group after the cp.async.commit_group that closes the copy's group), then "
        '`fence.proxy.async.shared::cta`, then synchronize with the thread that '
        'issues tcgen05.mma. The finding does not say which step is missing. A fence executed before the copies '
        'have finished does not cover them.'
        + DOCS + 'memory_proxies.md.',
    'copy issued first, read recorded first':
        'The write by cp.async was issued before the read by ldmatrix, but nothing shows that it had completed '
        'by then; a barrier between threads does not wait for that. The missing order is from its completion '
        "(cp.async.wait_all, or cp.async.wait_group after the cp.async.commit_group that closes the copy's group) to the read by ldmatrix. cp.async.mbarrier.arrive signals to an "
        "mbarrier that a thread's cp.async copies have finished."
        + DOCS + 'mbarrier.md.',
    'one copy, two lanes':
        'Two threads write overlapping bytes with the same statement, and nothing orders the writes.',
    'global store, load':
        'No synchronization orders the write by st and the read by ld. A barrier of one CTA orders only '
        "accesses of that CTA's threads; no barrier or mbarrier orders accesses of CTAs in different clusters.",
    'one store, two lanes':
        'Two threads write overlapping bytes with the same statement, and nothing orders the writes.',
    'copy, then mma read of another warp':
        'The checker found no order between the write by cp.async (generic memory proxy) and the read by '
        'tcgen05.mma (async proxy); a barrier, a wait or a proxy fence alone may not be enough. The write by cp.async may have been '
        'issued before or after the other access. Its completion, not its issue, has '
        'to be ordered. Orders it accepts, in the thread of the write: if the read needs this write, wait until '
        "its copies have finished (cp.async.wait_all, or cp.async.wait_group after the cp.async.commit_group that closes the copy's group), then "
        '`fence.proxy.async.shared::cta`, then synchronize with the thread that issues tcgen05.mma; if the write '
        'replaces data already read, wait until the read has completed (its tcgen05.commit signals an mbarrier), '
        'then `fence.proxy.async.shared::cta`, then the write.'
        + DOCS + 'memory_proxies.md.',
}


class RaceOrderTests(HarnessTool):
    def test_each_stored_race_names_the_missing_order(self):
        self.assertEqual(set(ORDERS), set(RACES))
        for case, text in ORDERS.items():
            with self.subTest(case=case):
                self.assertEqual(order(RACES[case]), text)

    def test_a_copy_of_a_kernel_that_closes_no_group(self):
        # Window attention episode 15 had the wait and no commit_group before it; its copy's race did not say so.
        races, said = ['read, then copy', 'copy not finished', 'global store, load'], []
        nodes = lambda *names: [types.SimpleNamespace(op=types.SimpleNamespace(name=name)) for name in names]
        frontend = types.ModuleType('tirx_harness.numsim.transpiler.native_frontend')
        frontend.post_order_nodes = lambda body: body
        packages = {name: types.ModuleType(name) for name in ('tirx_harness', 'tirx_harness.numsim', 'tirx_harness.numsim.transpiler')}
        with self.tool() as tool, mock.patch.dict(sys.modules, {**packages, frontend.__name__: frontend}):
            for body in (nodes('tirx.ptx.cp_async_cg'), nodes('tirx.ptx.cp_async_bulk_commit_group'),
                         nodes('tirx.ptx.cp_async_cg', 'tirx.ptx.cp_async_commit_group')):
                report = {'findings': copy.deepcopy([RACES[case] for case in races])}
                tool.note_groups(report, types.SimpleNamespace(body=body))
                said.append([order(finding) for finding in report['findings']])
        with_groups = [ORDERS[case] for case in races]
        self.assertEqual(said[2], with_groups)
        for texts in said[:2]:
            self.assertEqual([text.replace(cr.RACE_NO_GROUP, '') for text in texts], with_groups)
            self.assertEqual([cr.RACE_NO_GROUP in text for text in texts], [True, True, False])

    def test_without_details_the_message_decides(self):
        for case, finding in RACES.items():
            guess = record({**finding, 'details': None})
            self.assertEqual((record(finding)['guessed'], guess['guessed']), ([], ['race']))
            text = cr.say(guess, 'order')
            self.assertIsNotNone(text, case)
            self.assertNotIn('cp.async.', text)
            self.assertNotIn('tcgen05', text)
            self.assertEqual(text.split(DOCS)[1:], ORDERS[case].split(DOCS)[1:])
            # The message holds the warps and sequences: it claims an issue order in the same cases.
            self.assertEqual('which the same warp issued later' in text, 'which the same warp issued later' in ORDERS[case])

    def test_the_one_line_reason_names_the_missing_order_before_the_two_places(self):
        # Six blockwise-FP8 episodes saw this line end before "no async->generic proxy bridge".
        missing = {'missing_proxy_bridge': 'no complete order found between the two accesses (see memory_proxies.md)',
                   'async_lifetime_not_drained': 'the completion of an asynchronous access is not ordered with the other access',
                   'missing_same_warp_lane_order': 'nothing orders two threads of one warp',
                   'missing_inter_actor_sync': 'no synchronization orders the two accesses'}
        place = 'read at kernel.py:109 `txl.ptx[_MMA_STR](` / write at kernel.py:71 `txl.ptx.cp.async_.ca.shared.global_(`'
        with self.tool() as tool:
            for case, finding in RACES.items():
                says = missing[finding['details']['ordering_failure']]
                for at in (place, place * 4):
                    with self.subTest(case=case, where=len(at)):
                        self.assertEqual(cr.say(record(finding), 'missing'), says)
                        self.assertTrue(ff.shown_finding(finding, record(finding), 4000, details=True)['message'].startswith(says + ': unordered '))
                        check = {'tool': 'racecheck', 'failure_kind': 'checker_findings',
                                 'report': {'findings': [{**finding, 'where': at}]}}
                        probe = {'tool': 'probe', 'failure_kind': 'checker_findings', 'report': {'steps': {'racecheck': check}}}
                        reason = tool.reason_of(probe)
                        self.assertTrue(reason.startswith(f'racecheck: 1 finding; the first: data_race: {says} (read at '
                                                          'kernel.py:109 '), reason)
                        self.assertIn('kernel.py:71', reason)
                        self.assertLessEqual(len(reason), 300)

    def test_loop_iterations_are_those_of_the_finding_and_only_when_they_are_the_kernels(self):
        plain = {'analysis_normalization': {'verified_refolded_loops': 0, 'vectorized_loops_scalarized': 0}}
        expected = {'tcgen05.cp, then store': 'read in txl loop iteration 0, write in txl loop iteration 6',
                    'mma read, then copy': 'read in txl loop iteration 0, write in txl loop iteration 0/0',
                    'store, then tcgen05.cp': 'write in no txl loop, read in txl loop iteration 0'}
        for case, text in expected.items():
            self.assertEqual(step([RACES[case]], plain), ORDERS[case] + f' First finding: {text} (from 0, outermost first; Python loops '
                             'are not counted; an asynchronous access: when issued).')
            for changed in (None, {}, {'analysis_normalization': {'verified_refolded_loops': 2, 'vectorized_loops_scalarized': 0}},
                            {'analysis_normalization': {'verified_refolded_loops': 0, 'vectorized_loops_scalarized': 1}}):
                self.assertEqual(step([RACES[case]], changed), ORDERS[case])
        finding = copy.deepcopy(RACES['store, then tcgen05.cp'])
        finding['details']['current']['operation']['loop_frames'] = []
        self.assertEqual(cr.say(record(finding, report=plain), 'loops'), '')
        finding = copy.deepcopy(RACES['tcgen05.cp, then store'])
        finding['details']['prior']['access_kind'] = 'write'
        self.assertIn('write in txl loop iteration 0, other write in txl loop iteration 6', cr.say(record(finding, report=plain), 'loops'))

    def test_a_finding_that_does_not_say_stays_general(self):
        for finding in ({'kind': 'data_race', 'message': 'some new text'},
                        {'kind': 'alias_stale_read', 'message': RACES['read, then copy']['message']},
                        {'kind': 'data_race', 'message': 'm', 'details': {'ordering_failure': 'something_new'}}):
            self.assertIsNone(order(finding))
        self.assertTrue(ff.finding_next_step('racecheck', [record({'kind': 'data_race', 'message': 'some new text'})]).startswith(
            ff.NEXT_STEPS_BY_KIND['race']))
        # Global memory: the report does not say which access came first.
        finding = copy.deepcopy(RACES['mma read, then copy'])
        for side in ('prior', 'current'):
            finding['details'][side]['space'] = 'global'
        self.assertEqual(order(finding), cr.RACE_PROXIES + DOCS + 'memory_proxies.md.')

    def side(self, op, kind, warp=0, seq=0, loops=(), line=9):
        return {'operation': {'global_warp_id': warp, 'per_warp_sequence': seq,
                              'loop_frames': [{'iteration_ordinal': n} for n in loops],
                              'source': {'op_name': 'tirx.ptx.' + op, 'source_span': {'kind': 'span', 'line': line}}},
                'access_kind': kind, 'space': 'shared'}

    def order(self, failure, prior, current, space='shared'):
        proxy = lambda side: 'async' if re.search('bulk|tcgen05', side['operation']['source']['op_name']) else 'generic'
        for side in (prior, current):
            side['space'] = space
        return order({'kind': 'data_race', 'message': 'm', 'details': {
            'ordering_failure': failure, 'prior': prior, 'current': current,
            'proxy_bridge': {'prior_proxy': proxy(prior), 'current_proxy': proxy(current)}}})

    def test_the_models_command_never_cuts_a_text(self):
        # harness_check._bound keeps a next_step whole up to 1,280 characters, also in a kernel that closes no group.
        plain = {'analysis_normalization': {'verified_refolded_loops': 0, 'vectorized_loops_scalarized': 0}}
        other = {'kind': 'data_race', 'message': 'some new text'}
        for case, finding in RACES.items():
            finding = copy.deepcopy(finding)
            for side in map((finding.get('details') or {}).get, ('prior', 'current')):
                side['kernel_commits_groups'] = False
            self.assertLessEqual(len(step([finding, other], plain)), 1280, case)

    def test_two_warps_that_the_checker_saw_synchronized_have_one_order(self):
        def flagged(case, warp=None):
            finding = copy.deepcopy(RACES[case])
            finding['details']['issued_first'] = 'prior'
            if warp is not None:
                finding['details']['current']['operation']['global_warp_id'] = warp
            return finding
        store = order(flagged('store, then tcgen05.cp', warp=1))
        self.assertTrue(store.startswith(
            'The write by st (generic memory proxy) was issued before the read by tcgen05.cp (async proxy) by the ordering '
            'rules of the checker. That order is not complete: the checker does not take a barrier or wait alone as one. An order it accepts, in the thread of the write: `fence.proxy.async.shared::cta`, then synchronize with the '
            'thread that issues tcgen05.cp. The checker found no proxy fence that covers this store (`fence.proxy.async.shared::cta`, '
            'executed by the thread that stored) between the store and the step that puts the two in this order.'), store)
        copied = order(flagged('copy, then mma read of another warp'))  # its completion can be missing as well
        self.assertTrue(copied.startswith('The write by cp.async (generic memory proxy) was issued before the read by tcgen05.mma '), copied)
        self.assertIn('The finding does not say which step is missing.', copied)
        read = order(flagged('tcgen05.cp, then store'))
        self.assertTrue(read.startswith('The read by tcgen05.cp (async memory proxy) was issued before the write by st '), read)
        for text in (store, copied, read):
            self.assertNotIn('which of them should come first', text)
        # One warp issued both: its sequence is the order already, and the text stays.
        self.assertEqual(order(flagged('store, then tcgen05.cp')), ORDERS['store, then tcgen05.cp'])
        plain = {'analysis_normalization': {'verified_refolded_loops': 0, 'vectorized_loops_scalarized': 0}}
        other = {'kind': 'data_race', 'message': 'some new text'}
        for case in RACES:
            self.assertLessEqual(len(step([flagged(case, warp=99), other], plain)), 1024, case)

    def test_an_issue_order_is_claimed_only_within_one_warp(self):
        later = 'which the same warp issued later'
        for write, read in (('cp_async_ca_src_size', 'tcgen05_mma_ss'), ('st', 'tcgen05_cp'),
                            ('cp_async_bulk_tensor_g2s_cta', 'ldmatrix')):
            w, r = write.replace('_ca_src_size', ''), read
            for swap in (False, True):
                pair = lambda *sides: tuple(reversed(sides)) if swap else sides
                same = self.order('missing_proxy_bridge', *pair(self.side(write, 'write', 0, 20), self.side(read, 'read', 0, 60)))
                self.assertIn(later, same)
                self.assertLess(same.index('the write by'), same.index('the read by'), (w, r))
                back = self.order('missing_proxy_bridge', *pair(self.side(write, 'write', 0, 90), self.side(read, 'read', 0, 60)))
                self.assertIn(later, back)
                self.assertLess(back.index('the read by'), back.index('the write by'), (w, r))
                other = self.order('missing_proxy_bridge', *pair(self.side(write, 'write', 1, 20), self.side(read, 'read', 0, 60)))
                self.assertNotIn(later, other)
                self.assertIn('if the write replaces data already read, ', other)
        # Two writes of different proxies, in two warps: no direction and no data to need.
        self.assertTrue(self.order('missing_proxy_bridge', self.side('st', 'write', 0), self.side(
            'cp_async_bulk_tensor_g2s_cta', 'write', 1)).startswith(cr.RACE_PROXIES))

    def test_an_unfinished_access_is_the_one_issued_first(self):
        copy, read = ('cp_async_cg_src_size', 'write'), ('ldmatrix', 'read')
        lifetime = lambda *sides: self.order('async_lifetime_not_drained', *sides)
        first = 'The write by cp.async was issued before the read by ldmatrix'
        self.assertTrue(lifetime(self.side(*read, 0, 167), self.side(*copy, 0, 0)).startswith(first))
        self.assertTrue(lifetime(self.side(*copy, 0, 0), self.side(*read, 0, 167)).startswith(first))
        # Two warps: the checker's failure says that the reader had seen the issue of a copy recorded first, not more.
        self.assertTrue(lifetime(self.side(*copy, 1, 300), self.side(*read, 0, 167)).startswith(first))
        for sides in ((self.side(*read, 0, 167), self.side(*copy, 1, 0)), (self.side(*copy, 0, 5), self.side(*copy, 1, 9)),
                      (self.side(*read, 0, 1), self.side(*copy, 0, 9))):
            text = lifetime(*sides)
            self.assertNotIn('was issued before', text)
            self.assertIn('may have been issued before or after the other access. Its completion, not '
                          'its issue, has to be ordered.', text)

    def test_one_statement_that_two_threads_run_at_once(self):
        for failure, warps in (('missing_same_warp_lane_order', (0, 0)), ('async_lifetime_not_drained', (0, 0)),
                               ('missing_inter_actor_sync', (0, 1))):
            for space in ('shared', 'global'):
                sides = [self.side('cp_async_cg_src_size', 'write', warp, 7, (1,)) for warp in warps]
                self.assertEqual(self.order(failure, *sides, space=space), cr.RACE_SAME)
        # Another pass of the loop, another statement or another point of the kernel is no such case.
        one = self.side('st', 'write', 0, 7, (1,))
        for other in (self.side('st', 'write', 1, 7, (2,)), self.side('st', 'write', 1, 7, (1,), line=10),
                      self.side('st', 'write', 1, 8, (1,)), self.side('st', 'write', 0, 8, (1,))):
            self.assertNotEqual(self.order('missing_inter_actor_sync', one, other), cr.RACE_SAME)

    def test_a_bulk_copys_completion_needs_no_fence_and_a_store_needs_no_wait(self):
        text = self.order('missing_proxy_bridge', self.side('cp_async_bulk_tensor_g2s_cta', 'write', 0, 1),
                          self.side('ldmatrix', 'read', 0, 2))
        self.assertIn('has completed (the mbarrier it signals), which includes the proxy fence, then the read by ldmatrix', text)
        self.assertNotIn('fence.proxy.async', text)
        self.assertNotIn('wait until', ORDERS['store, then tcgen05.cp'])

    def test_a_bulk_copy_from_shared_memory_completes_through_its_group(self):
        group = '(in the thread that issued it: cp.async.bulk.commit_group, then cp.async.bulk.wait_group)'
        load = ('cp_async_bulk_g2s_cta', 'cp_async_bulk_tensor_g2s_cluster_multicast16', 'cp_async_bulk_s2c')
        store = ('cp_async_bulk_s2g', 'cp_async_bulk_tensor_s2g', 'cp_reduce_async_bulk_s2g_f32_noftz')
        for op in load + store:
            kind, other = ('write', 'read') if 'g2s' in op else ('read', 'write')
            generic = self.side('ld' if other == 'read' else 'st', other, 0, 2)
            name = f'the {kind} by {"cp.reduce.async.bulk" if "reduce" in op else "cp.async.bulk"}'
            for warp in (0, 1):  # one warp issued both, or two warps did
                with self.subTest(op=op, warp=warp):
                    text = self.order('missing_proxy_bridge', self.side(op, kind, warp, 1), generic)
                    self.assertIn(f'wait until {f"the {kind}" if warp else name} has completed '
                                  + (group if op in store else '(the mbarrier it signals)')
                                  + ', which includes the proxy fence, then ', text)
                    self.assertEqual('mbarrier it signals' in text, op in load)
                    self.assertEqual('wait_group' in text, op in store)
                    self.assertLessEqual(len(text + ff.RECHECK['racecheck']), 1024)
        text = self.order('missing_proxy_bridge', self.side('cp_async_bulk_tensor_s2g', 'read', 0, 1), self.side('st', 'write', 0, 2))
        self.assertIn('An order it accepts: wait until', text)  # the wait is not in the thread of the write
        self.assertIn('then synchronize with the thread of the write by st if it is another one, then the write by st.', text)
        text = self.order('missing_proxy_bridge', self.side('cp_async_bulk_tensor_s2g', 'read', 1, 1), self.side('st', 'write', 0, 2))
        self.assertIn('if the read needs this write, in the thread of the write, `fence.proxy.async.shared::cta`, then', text)
        # The texts for one proxy name the completion of each copy too.
        sides = self.side('cp_async_bulk_tensor_s2g', 'read', 0, 1), self.side('cp_async_bulk_tensor_g2s_cta', 'write', 1, 2)
        self.assertIn(f'from its completion {group} to the write by', self.order('async_lifetime_not_drained', *sides[:1], self.side(
            'cp_async_bulk_tensor_g2s_cta', 'write', 0, 2)))
        text = self.order('missing_inter_actor_sync', *sides)
        self.assertIn(f'The read by cp.async.bulk is asynchronous: if it comes first, the missing order is from its completion {group},', text)
        self.assertIn('The write by cp.async.bulk is asynchronous: if it comes first, the missing order is from its completion '
                      '(the mbarrier it signals),', text)

    def test_an_access_without_a_named_operation_is_named_by_its_kind(self):
        for warp, seq in ((0, 1), (1, 1)):
            for op, kind, other in (('cp_async_bulk_tensor_s2g', 'read', 'write'), ('cp_async_bulk_tensor_g2s_cta', 'write', 'read')):
                text = self.order('missing_proxy_bridge', self.side('new_operation', other, warp, seq), self.side(op, kind, 0, 2))
                self.assertIn(f'wait until the {other} has completed, if it is asynchronous, then `fence.proxy.async', text)
                self.assertNotIn('wait until it has', text)

    def test_the_first_shown_finding_decides_and_is_named_when_others_differ(self):
        store, copied = RACES['store, then tcgen05.cp'], RACES['copy not finished']
        for findings, first in (([store, copied, copied], ORDERS['copy not finished']),
                                ([copied, store, store], ORDERS['store, then tcgen05.cp'])):
            shown = tool_result(checks('clean', [], 'error', findings), 1, None, next_steps='v2', findings=ALL)
            self.assertEqual(shown['next_step'],
                             'About the first finding: ' + first[0].lower() + first[1:] + ff.RECHECK['racecheck'])
        shown = tool_result(checks('clean', [], 'error', [store] * 3), 1, None, next_steps='v2', findings=ALL)
        self.assertEqual(shown['next_step'], ORDERS['store, then tcgen05.cp'] + ff.RECHECK['racecheck'])

    def printed(self, tool, mode, result):
        with tempfile.TemporaryDirectory() as directory:
            kernel, out = Path(directory) / 'kernel.py', io.StringIO()
            kernel.write_text(SOURCE)
            with mock.patch.object(tool, 'check', lambda *args: copy.deepcopy(result)):
                code = tool.main([mode, str(kernel)], workspace=Path(directory), stdout=out)
            return code, json.loads(out.getvalue().replace(directory, ''))

    def test_the_models_own_check_says_it_and_only_the_next_step_changes(self):
        sha = hashlib.sha256(SOURCE.encode()).hexdigest()
        with self.tool() as tool:
            for case, order in ORDERS.items():
                for count in (1, 40):  # 40: a report cut to the printed budget
                    for probe in (False, True):
                        with self.subTest(case=case, count=count, probe=probe):
                            result = {'source_sha256': sha, 'tool': 'racecheck', 'report': {
                                'verdict': 'error', 'summary': 's', 'findings': [copy.deepcopy(RACES[case]) for _ in range(count)]}}
                            result.update(tool.diagnostic(result))
                            self.assertEqual(result['failure_kind'], 'checker_findings')
                            if probe:
                                result = {**result, 'tool': 'probe', 'report': {'ok': False, 'steps': {'racecheck': result}}}
                            code, new = self.printed(tool, result['tool'], result)
                            with mock.patch.object(tool, 'race_next_step', lambda *args: None):
                                before, old = self.printed(tool, result['tool'], result)
                            self.assertEqual((code, before), (1, 1))
                            self.assertEqual(new['next_step'], order)
                            self.assertEqual(old['next_step'], tool.NEXT_STEPS['checker_findings'])

                            def rest(node):
                                return ({k: rest(v) for k, v in node.items() if k not in ('next_step', 'reason', 'bounded')}
                                        if isinstance(node, dict) else node)
                            self.assertEqual(rest(new), rest(old))

    def test_the_pages_the_text_names_exist(self):
        for page in ('memory_proxies', 'mbarrier'):
            self.assertTrue((BASE / f'rl/tirx_lite_docs/{page}.md').is_file())



class NextStepTests(unittest.TestCase):
    def test_each_kind_has_its_own_text(self):
        for kind, cls in (('data_race', 'race'), ('oob', 'oob'), ('uninitialized_read', 'uninitialized'),
                          ('deadlock', 'deadlock'), ('mbarrier_arrival_overflow', 'barrier'),
                          ('warp_collective_divergence', 'divergence'), ('invalid_launch', 'launch'),
                          ('engine_error', 'alignment'), ('something_new', 'other')):
            self.assertEqual(ff.kind_class(kind), cls)
            finding = {'kind': kind, 'message': 'warp 0 failed: load requires 4-byte alignment on lane 1',
                       'details': {'error_type': 'misaligned_load'}}
            self.assertTrue(ff.finding_next_step('synccheck', [record(finding)]).startswith(ff.NEXT_STEPS_BY_KIND[cls]))

    def test_only_the_proven_findings_are_shown_and_counted(self):
        # The gate marks the findings that decide (harness_check.diagnostic) and puts them first.
        proven = {**race(104, 192), 'proven': True}
        report = checks('error', [proven, uninitialized(40), uninitialized(41)], 'clean', [], sync_total=4098)
        # The gate's bounded list was cut: the gate's own count of the proven findings, else "at least".
        for total, said, shown_total in ((7, 'found 7 findings in the kernel.', 7),
                                         (None, 'found at least 1 finding in the kernel.', 1)):
            item = report['cpu_checks']['synccheck']
            item.pop('proven_findings_total', None)
            if total:
                item['proven_findings_total'] = total
            for parts in (ALL, frozenset({'group'}), frozenset({'group', 'where', 'next_step'}), frozenset()):
                with self.subTest(total=total, parts=sorted(parts)):
                    shown = tool_result(report, 1, None, next_steps='v2', findings=parts, source=SOURCE)
                    text = json.dumps(shown['details'])
                    self.assertNotIn('uninitialized', text)
                    self.assertEqual(shown['details']['findings_total'], shown_total)
                    self.assertEqual(shown['message'], 'synccheck ' + said + ' These findings block the evaluation.')
                    if 'next_step' in parts:
                        self.assertTrue(shown['next_step'].startswith(order(proven)))
        # An uncut list counts what it holds.
        whole = checks('error', [proven, uninitialized(40)], 'clean', [])
        self.assertEqual(tool_result(whole, 1, None, findings=ALL, source=SOURCE)['message'],
                         'synccheck found 1 finding in the kernel. These findings block the evaluation.')
        # The report file holds the proven findings, counted, without the gate's marks.
        report['cpu_checks']['synccheck']['proven_findings_total'] = 7
        report['cpu_checks']['synccheck']['report']['findings_truncated'] = True
        saved = json.loads(ff.report_text('synccheck', report['cpu_checks']['synccheck']))
        self.assertEqual([f['kind'] for f in saved['report']['findings']], ['data_race'])
        self.assertEqual((saved['report']['findings_total'], saved['report']['findings_truncated']), (7, True))
        self.assertNotIn('summary', saved['report'])  # the checker's summary counts every finding
        self.assertNotIn('proven', json.dumps(saved))
        # Without the gate's count, no total or truncation flag that would count the unproven findings.
        del report['cpu_checks']['synccheck']['proven_findings_total']
        saved = json.loads(ff.report_text('synccheck', report['cpu_checks']['synccheck']))
        self.assertFalse({'findings_total', 'findings_truncated', 'summary'} & set(saved['report']))
        # Unmarked findings (an older gate) are all shown, as before.
        shown = tool_result(checks('error', [race(1, 2), uninitialized(3)], 'clean', []), 1, None, findings=ALL,
                            source=SOURCE)
        self.assertEqual(shown['details']['findings_total'], 2)

    def test_an_engine_error_is_about_alignment_only_when_its_type_is(self):
        for error_type, cls in (('misaligned_store', 'alignment'), ('misaligned_copy', 'alignment'), ('invalid_descriptor', 'other'),
                                (None, 'other')):
            with self.subTest(error_type=error_type):
                finding = {'kind': 'engine_error', 'message': 'vector store requires 16-byte alignment on lane 1',
                           'details': {'error_type': error_type}}
                self.assertEqual(ff.finding_class(record(finding)), cls)
                self.assertTrue(ff.finding_next_step('racecheck', [record(finding)]).startswith(ff.NEXT_STEPS_BY_KIND[cls]))

    def test_an_invalid_instruction_encoding_shows_the_checkers_message(self):
        message = 'warp 6 failed: raw mxf8f6f4 descriptor requires UE8M0 scales and valid K/reserved bits'
        finding = {'status': 'error', 'id': 'racecheck:engine_error:bad5a35e8963061c', 'kind': 'engine_error',
                   'message': message, 'details': {'kind': 'engine_error', 'message': message, 'source_anchor': {
                       'scope': 'kernel', 'kernel_index': 0, 'source_text': 'kernel grouped_fp8_gemm',
                       'source_span': {'kind': 'span', **span(39)}}}}
        report = checks('clean', [], 'error', [finding])
        del report['cpu_checks']['synccheck']
        self.assertEqual(failure_credit(report), -1)
        for parts in (frozenset(), ALL):
            with self.subTest(parts=sorted(parts)):
                shown = tool_result(report, 1, None, next_steps='v2', findings=parts, source=SOURCE)
                self.assertEqual((shown['status'], shown['stage']), ('failed', 'race_check'))
                self.assertIn(message, json.dumps(shown))
                text = json.dumps(shown).lower()
                for word in ('reward', 'graded', 'alignment', 'ue8m0 = 1', 'bit 23'):
                    self.assertNotIn(word, text)

    def test_race_next_step_without_and_with_report_file(self):
        shown = tool_result(REVIEW_AND_RACE, 3, None, next_steps='v2', findings=frozenset({'severity', 'next_step'}))
        self.assertEqual(shown['next_step'], order(race(104, 192)) + ff.RECHECK['racecheck'])
        path = ff.REPORT_FILE.format(candidate=3, tool='racecheck')
        shown = tool_result(REVIEW_AND_RACE, 3, None, next_steps='v2', findings=ALL, report_files={'racecheck': path})
        self.assertEqual(shown['next_step'], order(race(104, 192)) + f' The saved report is in {path}.')
        self.assertNotIn('harness_check', shown['next_step'])
        self.assertEqual(shown['details']['full_report'], path)

    def test_no_next_step_unless_evaluate_next_step(self):
        self.assertNotIn('next_step', tool_result(REVIEW_AND_RACE, 3, None, findings=ALL))

    def test_a_deadlock_has_its_kinds_step(self):
        deadlock = {'status': 'error', 'kind': 'deadlock',
                    'message': 'executor deadlock after 42823 polls; 2048 blocked warps and 2048 synchronization waits',
                    'details': {'kind': 'deadlock', 'operation': operation(2681, 130, 'tirx.cuda.mbarrier_wait'),
                                'blocked_operations': [{'warp_id': w, 'awaited_operation': 'mbarrier.try_wait',
                                                        'operation': operation(2681, 130, 'tirx.cuda.mbarrier_wait')}
                                                       for w in range(4)]}}
        report = checks('error', [deadlock], 'clean', [])
        shown = tool_result(report, 2, None, next_steps='v2', findings=frozenset({'next_step'}), source=SOURCE)
        self.assertEqual(shown['next_step'], ff.NEXT_STEPS_BY_KIND['deadlock'] + ff.RECHECK['synccheck'])
        self.assertEqual(ff.plain(deadlock['message']), 'deadlock; 2048 blocked warps and 2048 synchronization waits')

    def test_report_file_alone_points_at_the_file(self):
        path = ff.REPORT_FILE.format(candidate=3, tool='synccheck')
        shown = tool_result(REVIEW_AND_RACE, 3, None, next_steps='v2', findings=frozenset({'report_file'}),
                            report_files={'synccheck': path})
        self.assertEqual(shown['next_step'], ff.GENERIC_STEPS['synccheck'] + f' The saved report is in {path}.')


class UnlocatedTests(unittest.TestCase):
    def oob(self, element, op_id=44261):
        message = (f'warp 93 failed: kernel:0/warp:93/seq:14358/source:op:{op_id}/loops:[] kind:load '
                   f'active_mask:0xffffffff: out-of-bounds access: buffer element {element} (4 bytes) is outside 512 bytes on lane 0')
        return {'status': 'error', 'kind': 'oob', 'message': message,
                'details': {'kind': 'oob', 'message': message, 'operation': {
                    'source_op_id': op_id, 'source': {'source_op_id': op_id, 'kind': 'TensorLoad',
                                                      'source_text': f'v[{element}]', 'source_span': None}}}}

    def test_an_operation_without_a_line_is_named_by_its_tir_text(self):
        shown = tool_result(checks('error', [self.oob(129)], 'clean', []), 2, None, findings=ALL, source=SOURCE)
        finding = shown['details']['findings'][0]
        self.assertEqual(finding['where'], cr.NO_LINE + '; its TIR form: `v[129]` (an element read)')
        self.assertIsNone(record(race(1, 2))['tir'])
        self.assertIsNone(record(uninitialized(40))['tir'])

    def test_findings_without_lines_group_by_operation(self):
        findings = [self.oob(129), self.oob(129), self.oob(130)]
        found = ff.groups(findings, [record(finding) for finding in findings])
        self.assertEqual([count for _, _, count in found], [2, 1])


class LibraryOpTests(unittest.TestCase):
    def test_an_operation_inside_a_dsl_call_names_its_op(self):
        finding = race(81, 192)
        finding['details']['prior']['operation']['source']['source_span'] = {'kind': 'sequential', 'spans': [
            span(81), {'source_name': '/opt/venv/lib/python3.12/site-packages/tvm_tirx/lang/pipeline.py', 'line': 7}]}
        self.assertEqual(where(finding, SOURCE), 'write at kernel.py:81 `statement_81 = 81` [ptx.st] / read at '
                                                    'kernel.py:192 `statement_192 = 192`')


class ClipTests(unittest.TestCase):
    def test_a_long_message_keeps_its_cause(self):
        cause = 'memory ordering failure: no generic->async proxy bridge from shared::cta to shared::cta orders the accesses'
        text = 'unordered write/read on bytes [0, 16) between ' + 'x' * 600 + '; ' + cause
        clipped = ff.clip_message(text, 400)
        self.assertLessEqual(len(clipped), 400)
        self.assertTrue(clipped.endswith('; ' + cause))
        self.assertIn('chars cut]', clipped)
        self.assertEqual(ff.clip_message('short; ' + cause, 400), 'short; ' + cause)


class VerdictTests(unittest.TestCase):
    def test_verdict_and_credit_are_unchanged(self):
        reports = [REVIEW_AND_RACE, checks('review', [uninitialized(1)], 'clean', []),
                   checks('error', [race(1, 2)], 'error', [race(3, 4)])]
        for report in reports:
            before = copy.deepcopy(report)
            old = tool_result(report, 1, None, next_steps='v2')
            for parts in [ALL] + [frozenset({p}) for p in ff.PARTS]:
                new = tool_result(report, 1, None, next_steps='v2', findings=parts, source=SOURCE,
                                  report_files={'racecheck': 'f', 'synccheck': 'g'})
                self.assertEqual(new['status'], old['status'])
            self.assertEqual(report, before)
            self.assertEqual(failure_credit(report), -1)
            self.assertEqual(compute_reward(copy.deepcopy(report)), compute_reward(copy.deepcopy(before)))

    def test_other_failures_are_untouched(self):
        report = {'correct': False, 'failure_kind': 'correctness', 'evaluated_by': 'gpu', 'case': 'random',
                  'correctness_cases': [{'case': 'random', 'ok': False, 'failed_elements': 3}]}
        self.assertEqual(tool_result(report, 1, None, next_steps='v2'),
                         tool_result(report, 1, None, next_steps='v2', findings=ALL, source=SOURCE))


class Sandbox:
    def __init__(self, fail_at=None):
        self.files, self.commands, self.fail_at = {}, [], fail_at

    async def run(self, command):
        self.commands.append(command)
        if self.fail_at is not None and len(self.commands) == self.fail_at:
            return {'exit_code': 1, 'timed_out': False, 'output': 'No space left on device'}
        argv = shlex.split(command)
        self.assertion = argv[:3] == ['/usr/bin/python3', '-I', '-c']
        path, mode, data = argv[4], argv[5], base64.b64decode(argv[6])
        self.files[path] = (b'' if mode == 'wb' else self.files.get(path, b'')) + data
        return {'exit_code': 0, 'timed_out': False, 'output': ''}


class ReportFileTests(unittest.TestCase):
    def test_reports_are_written_in_chunks_and_read_back_whole(self):
        big = checks('error', [race(n % 200 + 1, 7) for n in range(50)], 'review', [uninitialized(3)])
        sandbox = Sandbox()
        written = asyncio.run(ff.write_reports(sandbox, 4, big))
        self.assertEqual(written, {'synccheck': '/workspace/harness-reports/candidate-4-synccheck.json',
                                   'racecheck': '/workspace/harness-reports/candidate-4-racecheck.json'})
        self.assertGreater(len(sandbox.commands), 2)  # the synccheck report needs several chunks
        self.assertTrue(all(len(c) < 100_000 for c in sandbox.commands))
        saved = json.loads(sandbox.files[written['synccheck']])
        self.assertEqual(saved['report']['findings'], big['cpu_checks']['synccheck']['report']['findings'])
        self.assertEqual(saved['tool'], 'synccheck')

    def test_oversized_report_keeps_a_prefix_of_findings(self):
        huge = checks('error', [race(1, 2)] * 2000, 'clean', [], sync_total=65536)
        saved = json.loads(ff.report_text('synccheck', huge['cpu_checks']['synccheck']))
        self.assertLessEqual(len(json.dumps(saved, indent=1)), ff.REPORT_FILE_BYTES)
        self.assertEqual(saved['report']['findings_in_file'], len(saved['report']['findings']))
        self.assertEqual(saved['report']['findings_total'], 65536)

    def test_a_failed_write_leaves_no_path(self):
        sandbox = Sandbox(fail_at=1)
        written = asyncio.run(ff.write_reports(sandbox, 1, checks('error', [race(1, 2)], 'error', [race(3, 4)])))
        self.assertEqual(list(written), ['racecheck'])

    def test_only_checker_findings_write(self):
        sandbox = Sandbox()
        report = {**checks('error', [race(1, 2)], 'clean', []), 'failure_kind': 'cpu_check_budget_exceeded'}
        self.assertEqual(asyncio.run(ff.write_reports(sandbox, 1, report)), {})
        self.assertEqual(sandbox.commands, [])


class EpisodeTests(unittest.IsolatedAsyncioTestCase):
    async def run_evaluate(self, **kwargs):
        from .core import run_episode
        from .test_core import Environment, Sample, Tokenizer
        sample, env, tokenizer, requests = Sample(), Environment(), Tokenizer(), []
        actions = ['{"name":"run_command","arguments":{"command":"write"}}', '{"name":"evaluate","arguments":{}}']

        async def infer(ids, remaining):
            requests.append(ids)
            tokens = tokenizer.encode(actions.pop(0))
            return {'meta_info': {'output_token_logprobs': [[-0.3, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}}}

        async def evaluate(source, metadata):
            return copy.deepcopy(REVIEW_AND_RACE)
        await run_episode(None, sample, tokenizer, infer, env, evaluate, max_turns=2, evaluate_next_step='v2', **kwargs)
        return sample, env

    async def test_report_files_are_written_before_the_result(self):
        sample, env = await self.run_evaluate(finding_feedback=ALL)
        writes = [c for c in env.commands if c.startswith('/usr/bin/python3 -I -c')]
        self.assertTrue(any('candidate-1-racecheck.json' in c for c in writes))
        self.assertTrue(any('candidate-1-synccheck.json' in c for c in writes))
        shown = sample.metadata['tirx_events'][-1]['observation']
        self.assertEqual(shown['details']['full_report'], '/workspace/harness-reports/candidate-1-racecheck.json')
        self.assertEqual(shown['stage'], 'race_check')
        # The candidate's report, which training and credit read, is the evaluator's, unchanged.
        self.assertEqual(sample.metadata['tirx_candidates'][0]['report'], REVIEW_AND_RACE)

    async def test_off_writes_nothing(self):
        sample, env = await self.run_evaluate()
        self.assertEqual(env.commands, ['write'])
        shown = sample.metadata['tirx_events'][-1]['observation']
        self.assertEqual(shown, tool_result(REVIEW_AND_RACE, 1, None, next_steps='v2'))

    async def test_unknown_parts_are_refused(self):
        with self.assertRaises(ValueError):
            await self.run_evaluate(finding_feedback={'nope'})


class EngineStopTests(unittest.TestCase):
    """A CPU check the engine stopped at an operation of the kernel (an engine error the gate does not take as
    proof, so the GPU tests decide) says where, and what the checker reported verbatim; it says neither that
    the kernel is wrong nor that the checker is. The verdict and credit are unchanged."""

    MAPA = ('warp 1 failed: kernel:0/warp:1/seq:9/source:op:983/loops:[] kind:Call active_mask:0x00000001: '
            'mapa CTA rank is outside the active cluster')
    COMMIT = 'warp 0 failed: tcgen05.commit requires one issuing lane, got 2'

    def unfinished(self, message):
        finding = {'status': 'error', 'kind': 'engine_error', 'message': message,
                   'details': {'kind': 'engine_error', 'message': message, 'operation': operation(983, 120)}}
        return {'synccheck': {'tool': 'synccheck', 'status': 'passed', 'failure_kind': None,
                              'report': {'verdict': 'clean', 'findings': []}},
                'racecheck': {'tool': 'racecheck', 'status': 'failed', 'failure_kind': 'checker_execution',
                              'stage': 'racecheck', 'report': {'verdict': 'error', 'findings': [finding]}}}

    def stop(self, message):
        reason = message.split(': ')[-1]
        return f'racecheck stopped with an error: st at line 120, position warp 6: {reason}'

    def test_a_gpu_failure_after_the_stop_names_it(self):
        cpu = {'correct': False, 'eligible': False, 'failure_kind': 'checker_execution', 'evaluated_by': 'cpu_gate',
               'cpu_checks': self.unfinished(self.MAPA)}
        report = {'correct': False, 'eligible': True, 'failure_kind': 'runtime_crash', 'evaluated_by': 'gpu',
                  'error': 'CUDA error: an illegal memory access was encountered', 'cpu_gate_unfinished': cpu}
        self.assertEqual(failure_credit(report), -1)
        for message in (self.MAPA, self.COMMIT):
            cpu['cpu_checks'] = self.unfinished(message)
            for parts in (frozenset(), ALL):
                shown = tool_result(report, 2, None, messages='v10', next_steps='v2', findings=parts, source=SOURCE)
                self.assertEqual((shown['status'], shown['stage']), ('failed', 'gpu_run'))
                self.assertEqual(shown['details']['cpu_check'], self.stop(message))
        # A CPU gate without an engine stop or a barrier finding (test_barrier_messages) names the check only.
        cpu['cpu_checks']['racecheck']['report']['findings'][0]['kind'] = 'register_oversubscription'
        self.assertEqual(tool_result(report, 2, None, source=SOURCE)['details'], {'cpu_check': 'racecheck did not finish.'})

    def test_an_error_before_the_check_had_a_report_is_named(self):
        # Paged decode episode 9: `probe` named the TensorMap, and evaluate said only that the checks did not finish.
        text = "implicit TensorMap 'k_tmap': TensorMap requires 301988352 global bytes, but its view has 75497472"
        finding = {'status': 'error', 'kind': 'engine_error', 'message': text, 'details': {
            'reason': text, 'subject': {'operand': 'k_tmap'}, 'operation': {'source': {**operation(1, 120)['source'], 'op_name': 'TensorMap'}}}}
        check = {'status': 'failed', 'failure_kind': 'checker_execution', 'stage': 'checker_execution',
                 'error': f'native synccheck artifact execution failed: {text}', 'error_finding': finding}
        cpu = {'correct': False, 'eligible': False, 'failure_kind': 'checker_execution', 'evaluated_by': 'cpu_gate',
               'cpu_checks': {tool: {'tool': tool, **check} for tool in ('synccheck', 'racecheck')}}
        report = {'correct': False, 'eligible': True, 'failure_kind': 'runtime_crash', 'evaluated_by': 'gpu',
                  'error': 'CUDA error: an illegal memory access was encountered', 'cpu_gate_unfinished': cpu}
        shown = tool_result(report, 2, None, source=SOURCE)
        said = f'TensorMap at line 120, operand k_tmap: {text}'
        self.assertEqual(shown['details']['cpu_check'], f'synccheck stopped with an error: {said}')
        self.assertEqual(failure_credit(report), -1)  # for the GPU's failure, as without it
        self.assertIsNone(failure_credit(cpu))
        # The words are those of the model's own check.
        self.assertEqual(ff.check_record.stopped_at(finding, ff.Kernel(SOURCE)), said)
        for item in cpu['cpu_checks'].values():  # an error that the engine recorded no facts of
            del item['error_finding']
        self.assertEqual(tool_result(report, 2, None, source=SOURCE)['details'], {'cpu_check': 'synccheck and racecheck did not finish.'})

    def test_an_unfinished_check_shown_on_its_own_keeps_the_engine_message_out(self):
        # The evaluate message of an ungraded CPU result keeps engine messages for the logs only
        # (test_cpu_gate test_an_engine_error_keeps_its_message_for_the_logs); the current gate sends such a
        # candidate to the GPU tests, whose failure carries details.cpu_check.
        report = {'correct': False, 'eligible': False, 'failure_kind': 'checker_execution', 'evaluated_by': 'cpu_gate',
                  'cpu_checks': self.unfinished(self.COMMIT)}
        self.assertIsNone(failure_credit(report))
        for messages in ('v9', 'v10'):
            shown = tool_result(report, 2, None, messages=messages, source=SOURCE)
            self.assertEqual(shown['status'], 'not_graded')
            self.assertNotIn(self.COMMIT, json.dumps(shown))
            # Neutral if ever reached: the current gate sends such a candidate on to the GPU tests.
            self.assertEqual(shown['message'], 'The CPU safety checks did not finish. The CPU checks reached no '
                                               'verdict on this kernel.')


if __name__ == '__main__':
    unittest.main()
