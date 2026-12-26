"""check_record.py: the one record of a check that the model's own command and evaluate read."""
import json
from pathlib import Path
import unittest

from .finding_feedback import check_record as cr
from .test_harness_messages import HarnessTool

KINDS = json.loads((Path(__file__).parent / 'testdata/numsim_kinds.json').read_text())
REPORTS = json.loads((Path(__file__).parent / 'testdata/barrier_reports.json').read_text())
RACES = json.loads((Path(__file__).parent / 'testdata/race_findings.json').read_text())


class CheckRecordTests(HarnessTool):
    def test_both_readers_say_the_same_about_every_kind(self):
        """evaluate has no finding_class, so check_record guesses there (likely_class). It may miss a stop that the own
        check names, for a kind at a level that the checker does not give it; it never names one that is none."""
        missed = set()
        with self.tool() as tool:
            for kind in KINDS:
                for status in ('error', 'review', 'incomplete'):
                    finding = {'status': status, 'kind': kind, 'message': 'some text', 'details': {}}
                    result = {'tool': 'racecheck', 'failure_kind': 'checker_execution', 'status': 'failed',
                              'report': {'verdict': 'error', 'findings': [finding]}}
                    if tool.finding_class(finding) == 'proven':
                        continue
                    own, evaluate = tool.stop_record(result, ''), cr.check_record(result, cr.Kernel())
                    self.assertEqual(tool.say(own, 'engine'), cr.say(evaluate, 'engine'), kind)
                    if cr.say(evaluate, 'stop') is None and own['stop']:
                        missed.add((status, kind))
                    else:
                        self.assertEqual(tool.say(own, 'stop'), cr.say(evaluate, 'stop'), (status, kind))
            self.assertEqual({kind for status, kind in missed if status == 'error'}, set(tool.REVIEW_KINDS) & set(KINDS))
            self.assertNotIn('incomplete', {status for status, _ in missed})

    def test_the_kinds_named_twice_agree(self):
        with self.tool() as tool:
            self.assertEqual(cr.UMBRELLA.pattern, tool.UMBRELLA_KIND.pattern)
            limits = {kind for kind in tool.ENGINE_LIMIT_KINDS if cr.BARRIER_KIND.fullmatch(kind)}
            self.assertEqual(limits, cr.BARRIER_LIMITS)


class RecordTests(unittest.TestCase):
    def test_what_is_read_out_of_words_is_marked(self):
        kernel = cr.Kernel('a\nb\n')
        for case, finding in RACES.items():
            self.assertEqual(cr.finding_record(finding, kernel)['guessed'], [], case)
            self.assertEqual(cr.finding_record({**finding, 'details': {}}, kernel)['guessed'], ['race'], case)
        for case, stored in REPORTS.items():
            [finding] = [f for f in stored['report']['findings'] if f['status'] == 'error'][:1]
            record = cr.finding_record(finding, kernel)
            self.assertTrue(record['guessed'], case)
            self.assertLessEqual(set(record['guessed']), set(record['evidence']))
        limit = {'kind': 'analysis_incomplete', 'message': 'm', 'details': {'reason': 'resource_limit', 'resource': 'wall_time'}}
        self.assertNotIn('limit', cr.finding_record(limit, kernel)['guessed'])

    def test_what_the_checker_did_not_say_is_marked(self):
        record = cr.finding_record({'kind': 'oob', 'message': 'm'}, cr.Kernel())
        self.assertEqual((record['unknown'], record['places'], record['raw']), (['line'], [], 'm'))
        self.assertIn('blocked waits', cr.finding_record({'kind': 'deadlock', 'message': 'm'}, cr.Kernel())['unknown'])

    def test_a_record_is_plain_data_of_its_finding(self):
        for finding in RACES.values():
            before = json.dumps(finding)
            record = cr.finding_record(finding, cr.Kernel())
            self.assertEqual(json.loads(json.dumps(record))['raw'], finding['message'])
            self.assertEqual(json.dumps(finding), before)

    def test_the_outcome_of_a_candidate(self):
        unchecked = {'correct': False, 'gpu_unchecked_pass': {'correct': True}}
        for report, credit, outcome, scored in (
                ({'correct': True, 'eligible': True}, None, 'passed', True), ({'correct': False}, -1, 'failed', True),
                (unchecked, None, 'no verdict', False), ({}, None, 'no verdict', False),
                ({'correct': True, 'eligible': False}, None, 'no verdict', False)):
            record = cr.candidate_record(report, credit)
            self.assertEqual((record['outcome'], record['scored']), (outcome, scored), report)
        self.assertEqual(cr.candidate_record(unchecked, None)['unscored_pass'], {'correct': True})

    def test_every_group_of_blocked_warps_is_named(self):
        """The groups of a checker that reports them (blocked_groups), and the first waits of one that does not."""
        kernel = cr.Kernel('\n'.join(f'line_{n}' for n in range(1, 60)), mbarriers={72: ['kernel.py:3 `init`']})

        def operation(op, line):
            return {'kernel_index': 0, 'source_op_id': op, 'source_span': {'source_name': 'kernel.py', 'line': line}}

        def mbarrier(warp, phase, arrived, generation, op=7, expected=1):
            return {'warp_id': warp, 'awaited_operation': 'mbarrier.try_wait', 'phase': phase, 'operation': operation(op, 20),
                    'barrier_byte_offset': 72, 'barrier_generation': generation, 'description':
                    f'warp {warp} awaits mbarrier.try_wait key mbarrier[allocation#0+72][op=0]@cta[0]#path=[72] phase {phase}; '
                    f'arrived=[], missing=[], expected=[], arrival_count={arrived}/{expected}, transactions=0/64'}

        def loop(warp, **more):
            return {'warp_id': warp, 'awaited_operation': cr.LOOP, 'phase': None, 'description':
                    f'warp {warp} awaits {cr.LOOP} key engine.park[op=1]@warp[{warp}]#path=[]; arrived=[], missing=[], expected=[]', **more}
        named = {'warp_id': 1, 'awaited_operation': 'bar.sync', 'phase': None, 'operation': operation(8, 30), 'description':
                 'warp 1 awaits bar.sync key named_barrier[0][op=0]@cta[0]#path=[6]; arrived=[1], missing=[], expected=[], arrival_count=224/256'}
        cluster = {'warp_id': 5, 'awaited_operation': 'barrier.cluster.wait', 'phase': 10, 'latest_operation': operation(9, 40), 'description':
                   'warp 5 awaits barrier.cluster.wait key barrier.cluster[op=1]@cluster[0]#path=[10] phase 10; arrived=[0, 1], '
                   'missing=[2], expected=[0, 1, 2]'}

        def said(**details):
            finding = {'kind': 'deadlock', 'message': 'executor deadlock after 9 polls; 2048 blocked warps and 2048 synchronization waits',
                       'details': details}
            return cr.say(cr.finding_record(finding, kernel, cr.operation_lines([finding], kernel)), 'deadlock')
        start = "No thread can continue in the simulation: 2048 warps were blocked in the kernel's own waits. "
        bar = 'at kernel.py:30 `line_30` {} at named barrier 0 of {} ({}: 224 of 256 threads arrived).'
        one = ('waits', 'CTA 0', 'recorded')
        self.assertEqual(said(blocked_group_count=2, blocked_groups=[
            loop(0, warp_count=256, polled=[mbarrier(0, 0, 0, 4)]), {**named, 'warp_count': 1792}]), start +
            'All of them, by wait: 256 warps (the first: warp 0) at kernel.py:20 `line_20` are each in a loop that tests phase value 0 of the '
            'mbarrier at shared-memory byte 72 of its CTA (initialized at kernel.py:3 `init`) (recorded for warp 0, CTA 0: 0 of 1 arrivals, 0 of 64 '
            'transaction bytes; the barrier is in phase 5 since its initialization, which has value 0). '
            '1792 warps (the first: warp 1) ' + bar.format('each wait', 'its CTA', 'recorded for warp 1, CTA 0'))
        many = said(blocked_group_count=12, blocked_groups=[
            {**mbarrier(3, 1, 0, 1), 'warp_count': 1}, loop(4, warp_count=2, latest_operation=operation(9, 40)), {**cluster, 'warp_count': 8},
            loop(6, warp_count=1)] + [{**named, 'warp_count': 2}] * 5)
        for text in ('warp 3 at kernel.py:20 `line_20` waits for phase value 1 on the mbarrier',
                     '; the barrier is in phase 2 since its initialization, which has value 1). 2 warps (the first: warp 4) are each in a '
                     'loop whose repetitions change nothing; the last operation recorded of warp 4 is at kernel.py:40 `line_40`. '
                     '8 warps (the first: warp 5) each wait at a barrier of its cluster (recorded for warp 5, cluster 0: 2 of 3 warps arrived)',
                     'Warp 6 is in a loop whose repetitions change nothing; no kernel.py line recorded. ', ' 4 more groups of waits are not listed.'):
            self.assertIn(text, many)
        self.assertIn(start + 'By wait: warp 3 at', many)  # the listed groups do not hold all 2048 warps
        self.assertEqual(said(blocked_operations=[loop(0), named, {**named, 'warp_id': 2}, loop(8)]), start +
                         'For example, warp 0 is in a loop whose repetitions change nothing; no kernel.py line recorded. Warp 1 '
                         + bar.format(*one))
        done = loop(0, warp_count=1, polled=[mbarrier(0, 1, 1, 0)])
        done['polled'][0]['description'] = done['polled'][0]['description'].replace('0/64', '64/64')
        self.assertIn('tests phase value 1 of the mbarrier at shared-memory byte 72 of CTA 0 (initialized at kernel.py:3 `init`) '
                      '(recorded: the last completed phase has value 0, with 1 of 1 arrivals and 64 of 64 transaction bytes; no arrive '
                      'since then for the next phase, which has value 1).', said(blocked_group_count=1, blocked_groups=[done]))

    def test_a_second_run_without_a_result_says_why(self):
        def report(**details):
            return {'tool': 'racecheck', 'status': 'failed', 'failure_kind': 'checker_execution', 'report': {'verdict': 'error', 'findings': [{
                'kind': 'deadlock', 'status': 'error', 'message': 'executor deadlock after 9 polls; 2 blocked warps and 2 synchronization waits',
                'details': {'stuck': {'in_this_order': False, 'reason': 'r'}, **details}}]}}

        def said(part, **details):
            return cr.say(cr.check_record(report(**details), cr.Kernel('')), part)
        again = (' The checker ran the kernel again, with the lanes of a warp in turns; the second run has no result: it used more than '
                 '1200 seconds of processor time.')
        outcome = 'the second run has no result: it used more than 1200 seconds of processor time'
        self.assertEqual(said('stop_reason', second_run=outcome + '.\ntraceback'), said('stop_reason') + again)
        plain, text = said('stop'), said('stop', second_run=outcome)
        self.assertIn('did not crash or reach a time or size limit', plain)
        self.assertNotIn('ran the kernel again', plain)
        self.assertIn(again + ' racecheck gives no verdict on it. The checker does not know whether', text)
        self.assertNotIn('limit', text)  # it may have reached one
        self.assertEqual(said('stop', second_run=None), plain)

    def test_part_of_a_warp_that_waits_for_the_rest(self):
        # The engine's run of the two sides of a waiting branch in turns: the text of numsim's error (BlockedOperation's Display).
        def said(awaited):
            message = (f'executor deadlock after 5 polls; blocked warps: [3]; warp 3 awaits {awaited} key engine.lane_group[op=1]@warp[3]'
                       '#path=[]; arrived=[], missing=[], expected=[], arrival_count=0/1')
            return cr.say(cr.finding_record({'kind': 'deadlock', 'message': message}, cr.Kernel()), 'deadlock')
        self.assertTrue(said('simulation.join').endswith(
            'For example, the simulation holds back some threads of warp 3 until the other threads of their warp arrive; on the GPU '
            'nothing here makes them wait.'), said('simulation.join'))
        self.assertTrue(said('cta_sync').endswith(
            'For example, some threads of warp 3 wait for the other threads of their warp at what the checker calls cta_sync, which all '
            'threads of a warp execute together.'), said('cta_sync'))

    def test_a_register_that_nothing_had_set_is_told_with_its_lines(self):
        def read(op, space='register', **more):
            return {'status': 'review', 'kind': 'uninitialized_read', 'message': 'm', 'space': space, 'kernel_index': 0,
                    'source_op_id': op, 'global_warp_id': 1, **more}

        class Entry:
            def __init__(self, op_id):
                self.op_id = op_id

            def site(self):
                return {'source_op_id': self.op_id, 'source_span': {'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': self.op_id}}
        kernel = type('Kernel', (), {'source_map': [Entry(n) for n in range(1, 6)]})
        module = type('Module', (), {'spec': type('Spec', (), {'kernels': [kernel]})})
        said = lambda *items: cr.register_never_set(  # noqa: E731
            cr.register_reads(type('Result', (), {'diagnostics': items}), module), cr.Kernel('a\nb\nc\nd\ne'))
        self.assertIsNone(said())
        self.assertIsNone(said(read(1, 'tmem'), read(2, 'shared')))
        self.assertEqual(said(read(2), read(2, global_warp_id=9), read(1, 'tmem')),
                         'The CPU simulation read a register that nothing had set, at kernel.py:2 `b`; it used 0.')
        self.assertIn('at kernel.py:4 `d` / kernel.py:1 `a` / kernel.py:2 `b` / other lines; it', said(read(4), read(1), read(2), read(3)))
        self.assertIn(f'at {cr.NO_LINE}; it', said(read(9)))
        self.assertIn(f'at {cr.NO_LINE}; it', said({'kind': 'uninitialized_read', 'space': 'register'}))
        self.assertEqual(cr.register_reads(object(), None), [])

    def test_one_is_singular(self):
        def blocked(warps):
            message = f'executor deadlock after 2 polls; blocked warps: {warps}; no more'
            return cr.say(cr.finding_record({'kind': 'deadlock', 'message': message}, cr.Kernel()), 'deadlock')

        self.assertIn(": 1 warp was blocked in the kernel's own waits.", blocked([0]))
        self.assertIn(": 2 warps were blocked in the kernel's own waits.", blocked([0, 1]))
        shown = [f'kernel.py:{n}' for n in range(cr.MBARRIER_SITES + 2)]
        self.assertTrue(cr._initialized(shown[:-1]).endswith(' and at 1 more place'))
        self.assertTrue(cr._initialized(shown).endswith(' and at 2 more places'))
        self.assertNotIn('more', cr._initialized(shown[:-2]))
        record = cr.finding_record({'kind': 'oob', 'message': 'm'}, cr.Kernel())
        place = {'line': 1, 'role': None, 'code': 'a'}
        for count, said in ((1, ' / 1 more line'), (2, ' / 2 more lines')):
            places = [place] * (cr.PLACES_SHOWN + count)
            self.assertTrue(cr.say({**record, 'places': places}, 'where').endswith(said))


if __name__ == '__main__':
    unittest.main()
