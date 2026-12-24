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
