"""The texts our tools show a model are true for kernels whose defect is known (setup/tirx-b200/truth). recorded.json there
holds the checkers' results of the corpus as the sandbox image gave them; the texts are this checkout's own. The texts
that only a run in the image makes (traces, compile errors, the statements of a barrier) are checked by truth.py."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from . import performance_reward

ROOT = Path(__file__).resolve().parents[2]
TRUTH = ROOT / 'setup/tirx-b200/truth'
sys.path.insert(0, str(TRUTH))
try:
    import checks
    import cold_reader
    import corpus
    import truth
finally:
    sys.path.remove(str(TRUTH))
RECORDED = json.loads((TRUTH / 'recorded.json').read_text())
# (kernel, rule) of texts that are known to be false today, each with its fix. Remove a line when its fix is in.
KNOWN = set()
ARRIVAL = ('completion source mode-aware-completions failed: before completion: synccheck waiter for completion action '
           'PhysicalCompletionAction { action_id: PhysicalCompletionActionId(1), barrier_id: PhysicalBarrierId { allocation_id: '
           '0, byte_offset: 256, target_global_cta_id: 0 }, generation: 0, kind: Arrival { warp_id: 1, arrival_count: 1 } } did '
           'not register generation 0: Ready { generation: Some(0), consumed_now: false }')
STOPPED = {'report': {'verdict': 'error', 'findings': [
    {'status': 'error', 'kind': 'completion_source_operation_failed', 'message': ARRIVAL, 'details': {}}]}}


class MessagesAreTrue(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts = truth.Texts(ROOT)

    def only_known(self, name, problems):
        new = [checks.show(p, name) for p in problems
               if p[1] == 'false' and not {(name, p[0]), ('*', p[0])} & KNOWN]
        self.assertEqual(new, [])

    def test_the_corpus(self):
        self.assertGreater(len(RECORDED), 10)
        for name, raw in RECORDED.items():
            facts = corpus.CORPUS[name]
            views = [self.texts.check(check, result, facts['source'], facts.get('file', 'kernel.py')) for check, result in raw.items()]
            report = truth.evaluation(raw)
            if report and 'file' not in facts:  # evaluate always reads kernel.py
                views.append({**self.texts.evaluate(report, facts['source']), 'check': 'evaluate'})
            for view in views:
                with self.subTest(name, where=view['where']):
                    truth_of = checks.expected(facts, view['check'])
                    self.only_known(name, [*checks.check_view(view, facts['source']), *checks.check_story([view], truth_of)])

    def test_evaluate_names_the_deadlock_that_a_check_stopped_at(self):
        for name, seen in (('deadlock_count_too_high', '64 of 65 arrivals'), ('deadlock_two_init_loops', '0 of 1 arrivals'),
                           ('barrier_in_a_branch', '32 of 64 threads')):
            facts, cpu = corpus.CORPUS[name], truth.evaluation(RECORDED[name])
            lost = {'correct': False, 'eligible': False, 'failure_kind': 'gpu_environment_error', 'evaluated_by': 'gpu',
                    'error': 'no device', 'cpu_gate_unfinished': cpu}
            for report in (cpu, lost):
                before = json.dumps(report)
                view = {**self.texts.evaluate(report, facts['source']), 'check': 'evaluate'}
                shown = view['text']
                with self.subTest(name, by=report['evaluated_by']):
                    self.assertIn(seen, shown['details']['cpu_check'])
                    self.assertEqual([p for p in checks.check_view(view, facts['source'], facts) if p[1] in ('missing', 'false')], [])
                    self.assertNotIn('nothing was found wrong', json.dumps(shown))
                    self.assertTrue(shown['next_step'].startswith('No verdict was reached. '))
                    # The verdict and the credit are those from before the text named the deadlock.
                    self.assertEqual((shown['status'], shown['stage'], shown['best'], performance_reward.failure_credit(report)),
                                     ('not_graded', 'sync_check' if report is cpu else 'gpu_run', None, None))
                    self.assertEqual(json.dumps(report), before)
        # A check that says nothing about its stop keeps the old text.
        report = {'correct': False, 'eligible': False, 'failure_kind': 'checker_execution', 'evaluated_by': 'cpu_gate'}
        self.assertIn('nothing was found wrong', self.texts.evaluate(report, '')['text']['next_step'])

    async def test_all_places_tell_one_story(self):
        unscored = {'correct': False, 'eligible': False, 'failure_kind': 'checker_unsupported', 'evaluated_by': 'cpu_gate',
                    'gpu_unchecked_pass': truth.GPU_PASS}
        failed = {'correct': False, 'failure_kind': 'numerical_mismatch', 'evaluated_by': 'gpu'}
        for name, report, outcome in (('GPU pass without a CPU verdict', unscored, 'no verdict'),
                                      ('wrong output', failed, 'failed'), ('correct', truth.GPU_PASS, 'passed')):
            with self.subTest(name):
                self.only_known(name, checks.check_story(await self.texts.story([report]), outcome))

    def test_a_probe_is_about_one_step(self):
        source = corpus.CORPUS['correct']['source']
        stopped = {'failure_kind': 'checker_execution', 'error': 'executor deadlock after 91 polls'}
        for name, later in (('a later step fails', {'numsim': stopped}), ('nothing else fails', {})):
            with self.subTest(name):
                self.only_known(name, checks.check_story([self.texts.probe({'synccheck': copy.deepcopy(STOPPED), **later}, source)]))


class ChecksSeeFalseTexts(unittest.TestCase):
    """Each rule reports a false text and accepts the true one."""

    def rules(self, text, name='race_python_loop', **view):
        source = corpus.CORPUS[name]['source']
        shown = {'where': 'x', 'text': text, **view}
        return {p[0] for p in (*checks.check_view(shown, source), *checks.check_story([shown]))}

    def test_lines(self):
        for text, false in (('kernel.py:12 `txl.ptx.ld.global_.f32(v, X...`', False), ('kernel.py:12 `txl.cuda.cta_sync()`', True),
                            ('kernel.py:99', True), ('`pool = txl.smem_pool()` (line 9)', False), ('`pool = txl.smem_pool()` (line 8)', True)):
            self.assertEqual(self.rules(text), {'line'} if false else set(), text)

    def test_loops_and_threads(self):
        span = lambda line: {'source_span': {'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': line}}  # noqa: E731
        side = lambda kind, line, warp: {'access_kind': kind, 'operation': {'global_warp_id': warp, 'source': span(line)}}  # noqa: E731
        details = {'prior': side('write', 13, 0), 'current': side('read', 15, 1)}
        for said, false in (('write in no loop, read in loop iteration 0', {'loops'}), ('write in no txl loop, read in txl loop iteration 0', set()),
                            ('write in txl loop iteration 0, read in txl loop iteration 0', {'loops'}),
                            ('write in loop iteration 1, read in loop iteration 0', set())):
            for more, wrong in (('', set()), ('Different threads of one warp execute both. ', {'threads'})):
                result = {'tool': 'racecheck', 'next_step': f'{more}First finding: {said} (from 0, outermost first).', 'report': {'findings': [
                    {'kind': 'data_race', 'where': 'write at kernel.py:13 / read at kernel.py:15', 'details': details}]}}
                self.assertEqual(self.rules(result), false | wrong, said)
        result['report']['findings'][0]['where'] = 'write at kernel.py:13'
        self.assertIn('one place', self.rules(result))
        result['report']['findings'][0]['where'] = 'no kernel.py line recorded for the operation'
        self.assertIn('missing line', self.rules(result))

    def test_barriers(self):
        name, first, second = 'deadlock_two_init_loops', '`txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([i]), txl.uint32(64))`', (
            '`txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([j]), txl.uint32(1))`')
        text = 'waits on the mbarrier at shared-memory byte 280 of CTA 0 (initialized at {})'
        true, false = f'kernel.py:16 {second} (element 3)', f'kernel.py:14 {first} (element 3)'
        self.assertEqual(self.rules(text.format(true), name), set())
        self.assertEqual(self.rules(text.format(f'{false} and at {true}'), name), {'barrier'})
        facts, source = corpus.CORPUS[name], corpus.CORPUS[name]['source']
        found = list(checks.barriers_agree(text.format('kernel.py:14'), checks.Kernel(source), {280: 16}))
        self.assertEqual([p[0] for p in found], ['barrier'])
        self.assertIn(280, facts['barriers'])

    def test_outcomes(self):
        passed = {'tool': 'synccheck', 'status': 'passed', 'failure_kind': None, 'reason': None}
        self.assertEqual(self.rules(passed, exit=0, progress=['synccheck finished: passed; x']), set())
        self.assertEqual(self.rules(passed, exit=1), {'outcome'})
        self.assertEqual(self.rules(passed, progress=['synccheck finished: no verdict; x']), {'outcome'})
        self.assertEqual(self.rules({**passed, 'status': 'failed', 'failure_kind': 'checker_execution', 'reason': 'x'}), {'status word'})
        self.assertEqual(self.rules({'candidate': 1, 'status': 'passed', 'best': None}), {'outcome'})

    def test_cuts_and_what_no_text_may_say(self):
        self.assertEqual(self.rules({'tool': 'x', 'reason': 'a rule (txl.assign for a...'}), {'cut'})
        self.assertEqual(self.rules({'tool': 'x', 'reason': 'write at kernel.py:13 `txl.ptx.st.sha...'}), set())
        self.assertEqual(self.rules('a full reward for a fast kernel'), {'forbidden'})

    def test_facts_of_the_corpus(self):
        for name, facts in corpus.CORPUS.items():
            kernel = checks.Kernel(facts['source'])
            self.assertLessEqual(set(facts['checks'].values()), set(checks.OUTCOMES), name)
            for text in [*(facts.get('sites') or {}).values(), *(facts.get('barriers') or {}).values()]:
                self.assertTrue(kernel.line_of(text), name)
        view = {'where': 'racecheck', 'check': 'racecheck', 'text': {'failure_kind': 'checker_findings', 'reason': 'kernel.py:12'}}
        facts = corpus.CORPUS['race_no_barrier']
        self.assertEqual([p[2] for p in checks.check_view(view, facts['source'], facts)], ['read at kernel.py:13'])


class ColdReaderTests(unittest.TestCase):
    def read(self, reader):
        """The report for one kernel with a stub in place of the model."""
        view = {'where': 'racecheck', 'check': 'racecheck', 'progress': [], 'text': {'reason': 'the message'}}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as out:
            found, stub = Path(directory) / 'found.json', Path(directory) / 'stub.py'
            found.write_text(json.dumps({'race_no_barrier': {'views': [view]}}))
            stub.write_text(f'import json, sys\ntext = sys.stdin.read()\n{reader}')
            command = f'{sys.executable} {stub}'
            code = cold_reader.main([str(found), '--reader', command, '--judge', command])
        return code, out.getvalue()

    def test_a_message_that_misleads_is_reported(self):
        answer = ('if "Two people" in text:\n    print("yes" if "no barrier" in text.split("B:")[1] else "no")\nelse:\n'
                  '    wrong = "the message" in text and {}\n    assert "  12     txl.ptx.st.shared" in text\n'
                  '    print("I think\\n" + json.dumps(dict(outcome="failed", line=5 if wrong else 12, cause="x" if wrong else "no barrier")))')
        self.assertEqual(self.read(answer.format('False'))[0], 0)
        code, printed = self.read(answer.format('True'))
        self.assertEqual(code, 1)
        self.assertIn('MISLEADS race_no_barrier / racecheck wrong: line, cause', printed)

    def test_an_answer_without_json_is_wrong(self):
        self.assertIn('wrong    race_no_barrier', self.read('print("no idea")')[1])


if __name__ == '__main__':
    unittest.main()
