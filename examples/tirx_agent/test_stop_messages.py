"""What the model's own checks say about a check that stopped, and about compile and trace errors whose own text names
neither the kernel line nor the fact behind them. Sources: the blockwise FP8 median-start episodes (run 5486805.252)."""
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import types

from unittest import mock

from .test_harness_messages import HarnessTool, ir_modules, node

LINES = [f'line_{n} = {n}' for n in range(1, 200)]
SOURCE = '\n'.join(LINES) + '\n'
ARRIVAL = ('completion source mode-aware-completions failed: completion source mode-aware-completions operation failed: '
           'before completion: synccheck waiter for completion action PhysicalCompletionAction { action_id: '
           'PhysicalCompletionActionId(111), barrier_id: PhysicalBarrierId { allocation_id: 2, byte_offset: 82088, '
           'target_global_cta_id: 2 }, generation: 0, kind: Arrival { warp_id: 10, arrival_count: 1 } } did not register '
           'generation 0: Ready { generation: Some(0), consumed_now: false }')
DEADLOCK = ('NumSim artifact execution failed: NumSim kernel phase 0 failed: executor deadlock after 91 polls; blocked warps: [0, 1, 2]; warp 0 awaits mbarrier.try_wait key '
            'mbarrier[allocation#0+82088][op=0]@cta[0]#path=[82088] phase 0; arrived=[2], missing=[], expected=[], '
            'arrival_count=1/1, transactions=0/0; warp 1 awaits mbarrier.try_wait key mbarrier[allocation#0+82088][op=0]@cta[0]'
            '#path=[82088] phase 0; arrived=[2], missing=[], expected=[], arrival_count=1/1, transactions=0/0; warp 2 awaits '
            'mbarrier.try_wait key mbarrier[allocation#0+72][op=0]@cta[0]#path=[72] phase 1; arrived=[], missing=[], '
            'expected=[], arrival_count=0/1, transactions=0/16')
INIT = 'kernel.py:81 `txl.ptx.mbarrier.init.shared.b64(b_done.ptr_to([0]), txl.uint32(1))`'
REINIT = ('mbarrier.init attempted on valid PhysicalBarrierId { allocation_id: 1, byte_offset: 24, target_global_cta_id: 1 } '
          'generation 0 (Pending) without mbarrier.inval; prior event: kernel:0/warp:8/seq:1/source:op:146/loops:[] at '
          'kernel:0/warp:8/seq:12/source:op:278/loops:[]')


def error(kind, message):
    return {'status': 'error', 'kind': kind, 'message': message, 'details': {}}


class Checks(HarnessTool):
    def run_main(self, mode, reports, argv=(), sites=None):
        """(exit code, printed result, progress lines) of main with these checker reports, one per check."""
        with self.tool() as tool, tempfile.TemporaryDirectory() as directory:
            kernel, out = Path(directory) / 'kernel.py', io.StringIO()
            kernel.write_text(SOURCE)
            lines = []

            def registry(path, name, spec):
                tool.MBARRIERS.update(sites or {})
                found = copy.deepcopy(reports[name])
                result = {'source_sha256': tool.hashlib.sha256(SOURCE.encode()).hexdigest(), 'tool': name}
                if isinstance(found, Exception):
                    return tool.failure(result, 'checker_execution', found)
                result['report'] = found
                return {**tool.diagnostic(result), **result}
            tool.check_registry_task = registry
            with mock.patch.object(tool.Progress, 'line', lambda self, text: lines.append(text)):
                code = tool.main([mode, str(kernel), *argv], workspace=Path(directory), stdout=out)
            return code, json.loads(out.getvalue()), lines


class ErrorStopTests(Checks):
    """An error verdict of which no finding proves a defect is no verdict in the model's own check."""
    REPORT = {'verdict': 'error', 'findings': [error('completion_source_operation_failed', ARRIVAL), {
        'status': 'review', 'kind': 'uninitialized_read', 'message': 'reads TMEM', 'details': {}}], 'summary': 'synccheck ERROR'}
    SEEN = ('The checker counted an asynchronous arrive of warp 10 on the mbarrier at shared-memory byte 82088 of CTA 2 '
            f'(initialized at {INIT}) for phase 0, and that phase was already complete when the arrive took effect.')

    def test_the_check_says_that_it_has_no_verdict(self):
        code, printed, lines = self.run_main('synccheck', {'synccheck': self.REPORT}, sites={82088: [INIT]})
        self.assertEqual((code, printed['status'], printed['failure_kind']), (1, 'no verdict', 'checker_execution'))
        self.assertEqual(printed['reason'], 'no verdict: ' + self.SEEN)
        self.assertEqual(printed['next_step'], (
            'synccheck gives no verdict: the checker stopped on an error that does not prove a defect. '
            f'{self.SEEN} Operations after that point, if any, were not checked. The cause may be the kernel or the checker.'))
        self.assertIn('there is no verdict (see next_step)', printed['report']['summary'])
        # The last line, which a cut output still shows, ends with the printed reason itself.
        self.assertRegex(lines[-1], '^synccheck finished: no verdict; result in ')
        self.assertTrue(lines[-1].endswith('synccheck-report.json. Reason: ' + printed['reason']), lines[-1])

    def test_another_error_is_quoted(self):
        for message, said in (('some new text', 'The checker reported: some new text. Where: no kernel.py line'),
                              ('PhysicalBarrierId { allocation_id: 0, byte_offset: 8, target_global_cta_id: 3 } lost',
                               'It names the mbarrier at shared-memory byte 8 of CTA 3. Where: ')):
            report = {'verdict': 'error', 'findings': [error('completion_source_not_quiescent', message)]}
            self.assertIn(said, self.run_main('racecheck', {'racecheck': report})[1]['next_step'])

    def test_copies_in_no_group_at_the_end_are_named_in_plain_words(self):
        message = ('completion source mode-aware-completions failed: completion source async_groups is not quiescent at kernel exit: '
                   + '; '.join(f'warp 0 lane {n} cp.async has 56 uncommitted issue(s)' for n in range(32)))
        finding = {**error('completion_source_not_quiescent', message), 'details': {'error_type': None}}
        said = ('The checker reported: the kernel ended with cp.async copies that no cp.async.commit_group followed (the first thread '
                'listed: warp 0, lane 0, with 56 such copies). Where: no kernel.py line')
        printed = self.run_main('synccheck', {'synccheck': {'verdict': 'error', 'findings': [finding]}})[1]
        self.assertEqual((printed['status'], printed['failure_kind']), ('no verdict', 'checker_execution'))
        self.assertIn('the checker stopped on an error that does not prove a defect. ' + said, printed['next_step'])
        self.assertNotIn('quiescent', printed['reason'] + printed['next_step'])
        pending = message.replace('56 uncommitted issue(s)', '1 execution batch(es) / 1 issue(s) pending full completion (...)')
        printed = self.run_main('synccheck', {'synccheck': {'verdict': 'error', 'findings': [{**finding, 'message': pending}]}})[1]
        self.assertIn('pending full completion', printed['next_step'])

    def test_the_launch_grid_is_the_kernels_own(self):
        # Causal prefill episode 19 read "checked_ctas":2,"launched_ctas":64 as a limit of the simulator.
        report = {'verdict': 'clean', 'findings': [], 'analysis_normalization': {
            'verified_refolded_loops': 0, 'checked_ctas': 2, 'launched_ctas': 64}}
        said = {'verified_refolded_loops': 0, 'ctas': "64 CTAs in the kernel's own launch grid; 2 of them were simulated, and every other "
                                                      'one is equivalent to one of these'}
        whole = {**report, 'analysis_normalization': {'verified_refolded_loops': 0}}
        # A kernel that data steers passed on zeros, reduced, and then on random values, on every CTA.
        both = {**report, 'analysis_normalization': {**report['analysis_normalization'], 'full_run_too': True}}
        printed = self.run_main('synccheck', {'synccheck': both})[1]
        self.assertEqual(printed['report']['analysis_normalization'],
                         {'verified_refolded_loops': 0, 'ctas': "64 CTAs in the kernel's own launch grid, all of them simulated"})
        with mock.patch.object(Path, 'write_text', autospec=True, side_effect=Path.write_text) as write:
            printed = self.run_main('synccheck', {'synccheck': report})[1]
            probe = self.run_main('probe', {'dump': {'ok': True}, 'racecheck': whole, 'synccheck': report, 'numsim': {'ok': True}})[1]
        self.assertEqual(printed['report']['analysis_normalization'], said)
        steps = probe['report']['steps']
        self.assertEqual(steps['synccheck']['report']['analysis_normalization'], said)
        self.assertEqual(steps['racecheck']['report']['analysis_normalization'], {'verified_refolded_loops': 0})
        self.assertEqual([call.args[1] for call in write.call_args_list if '"checked_ctas"' in str(call.args[1])
                          and call.args[0].parent.name == 'harness-reports'], [])

    def test_a_cut_list_of_findings_names_no_cause(self):
        # The finding left out may be the one that stopped the check, or one that proves a defect.
        for cut in ({'findings_truncated': True}, {'findings_total': 3}):
            printed = self.run_main('synccheck', {'synccheck': {**self.REPORT, **cut}}, sites={82088: [INIT]})[1]
            with self.subTest(cut=cut), self.tool() as tool:
                self.assertEqual((printed['status'], printed['failure_kind']), ('no verdict', 'checker_execution'))
                self.assertEqual(printed['next_step'], tool.NEXT_STEPS['checker_execution'])
                self.assertNotIn('does not prove a defect', json.dumps(printed))
        whole = self.run_main('synccheck', {'synccheck': {**self.REPORT, 'findings_total': 2, 'findings_truncated': False}})[1]
        self.assertIn('does not prove a defect', whole['next_step'])

    def test_the_probe_goes_on_and_never_says_passed(self):
        clean = {'verdict': 'clean', 'findings': []}
        reports = {'dump': {'ok': True}, 'synccheck': self.REPORT, 'racecheck': clean, 'numsim': {'ok': True}}
        code, printed, lines = self.run_main('probe', reports, sites={82088: [INIT]})
        self.assertEqual((code, printed['status'], printed['failure_kind'], list(printed['report']['steps']), printed['report']['ok']),
                         (1, 'no verdict', 'checker_execution', ['dump', 'racecheck', 'synccheck', 'numsim'], False))
        self.assertEqual([step['status'] for step in printed['report']['steps'].values()], ['passed', 'passed', 'no verdict', 'passed'])
        self.assertTrue(printed['reason'].startswith('synccheck: no verdict: The checker counted'))
        self.assertIn('probe: synccheck gave no verdict; running numsim (4 of 4)', lines)
        self.assertRegex(lines[-1], '^probe finished: no verdict from synccheck;')
        self.assertFalse([line for line in lines if 'synccheck passed' in line])
        # A later step that fails gives the probe's result, as when the earlier one had passed.
        reports['numsim'] = {'ok': False}
        code, printed, lines = self.run_main('probe', reports)
        self.assertEqual((printed['failure_kind'], printed['reason'][:7]), ('numerical_mismatch', 'numsim:'))
        self.assertRegex(lines[-1], '^probe finished: failed at numsim, no verdict from synccheck;')
        self.assertTrue(lines[-1].endswith('. Reason: ' + printed['reason']), lines[-1])
        code, _, lines = self.run_main('probe', {**reports, 'synccheck': clean, 'numsim': {'ok': True}})
        self.assertEqual(code, 0)
        self.assertRegex(lines[-1], r'^probe finished: passed; result in \S+/probe-report\.json$')

    def test_only_a_failure_ends_the_probe(self):
        clean = {'verdict': 'clean', 'findings': []}
        incomplete = {'verdict': 'incomplete', 'findings': [{'status': 'incomplete', 'kind': 'poll_limit', 'message': 'p'}]}
        race = {'verdict': 'error', 'findings': [error('data_race', 'r')]}
        dump, right, wrong, steps = {'ok': True}, {'ok': True}, {'ok': False}, ('dump', 'racecheck', 'synccheck', 'numsim')
        for name, reports, ran, status, kind, at, closing in (
                ('then a pass', (dump, incomplete, clean, right), 4, 'no verdict', 'checker_unsupported', 'racecheck',
                 'no verdict from racecheck'),
                ('then a failure', (dump, incomplete, clean, wrong), 4, 'failed', 'numerical_mismatch', 'numsim',
                 'failed at numsim, no verdict from racecheck'),
                ('then none either', (dump, incomplete, RuntimeError('stopped'), right), 4, 'no verdict', 'checker_execution', 'synccheck',
                 'no verdict from synccheck, no verdict from racecheck'),
                ('an error of the checker, then a race', (dump, clean, race, right), 3, 'failed', 'checker_findings', 'synccheck',
                 'failed at synccheck'),
                ('none, then a proven defect', (dump, RuntimeError('stopped'), race, right), 3, 'failed', 'checker_findings', 'synccheck',
                 'failed at synccheck, no verdict from racecheck'),
                ('a race', (dump, race, clean, right), 2, 'failed', 'checker_findings', 'racecheck', 'failed at racecheck'),
                ('no compile', (wrong, clean, clean, right), 1, 'failed', 'compile_error', 'dump', 'failed at dump')):
            with self.subTest(name):
                code, printed, lines = self.run_main('probe', dict(zip(steps, reports, strict=True)))
                self.assertEqual((code, list(printed['report']['steps']), printed['report']['ok']), (1, list(steps[:ran]), False))
                self.assertEqual((printed['status'], printed['failure_kind']), (status, kind))
                self.assertEqual(printed['next_step'], printed['report']['steps'][at]['next_step'])
                self.assertTrue(printed['reason'].startswith(f'{at}: '), printed['reason'])
                self.assertIn(f'probe finished: {closing}; result in ', lines[-1])
                self.assertEqual([step for step, one in printed['report']['steps'].items() if one['status'] == 'no verdict'],
                                 [part.split()[-1] for part in reversed(closing.split(', ')) if part.startswith('no verdict')])

    def test_a_wrong_result_says_which_outputs_are_wrong(self):
        parts = [{'output': 'OUT (output)', 'failed': 3, 'checked': 64}, {'output': 'S (state)', 'failed': 5, 'checked': 8,
                 'written_as_nan': {'elements': 2}}, {'output': 'T', 'failed': 0, 'checked': 4}]
        said = 'the NumSim outputs differ from the expected ones'
        with self.tool() as tool:
            for given, text in (([], said + '; see report.'), (parts[:1], said + ': 3 of 64 elements of OUT (output) are wrong; see report.'),
                                (parts, said + ': 3 of 64 elements of OUT (output) are wrong, 5 of 8 elements of S (state) are wrong; '
                                 'of the wrong elements, 2 were written as NaN; see report.')):
                self.assertEqual(tool.reason_of({'status': 'failed', 'failure_kind': 'numerical_mismatch', 'tool': 'numsim',
                                                 'report': {'ok': False, 'mismatches': given}}), text)

    def test_the_probes_next_step_is_about_the_step_its_reason_names(self):
        late = {'verdict': 'error', 'findings': [error('completion_source_not_quiescent', 'some new text')]}
        clean = {'verdict': 'clean', 'findings': []}
        for synccheck, numsim, step, says in (
                (clean, RuntimeError(DEADLOCK), 'numsim', None), (late, RuntimeError(DEADLOCK), 'numsim', None),
                (late, {'ok': True}, 'synccheck', 'synccheck gives no verdict: '), (clean, {'ok': True}, 'racecheck',
                                                                                    'racecheck gives no verdict: ')):
            _, printed, lines = self.run_main('probe', {'dump': {'ok': True}, 'racecheck': self.REPORT, 'synccheck': synccheck,
                                                        'numsim': numsim}, sites={82088: [INIT]})
            with self.subTest(step=step, says=says), self.tool() as tool:
                self.assertEqual(printed['reason'].split(':')[0], step)
                self.assertRegex(lines[-1], f'^probe finished: (no verdict from|failed at) {step}[,;]')
                self.assertEqual(printed['failure_kind'], 'checker_execution')
                if says:
                    self.assertTrue(printed['next_step'].startswith(says), printed['next_step'])
                else:
                    self.assertEqual(printed['next_step'], tool.NEXT_STEPS['checker_execution'])

    def test_the_number_of_findings_is_only_in_the_saved_report(self):
        notes = [{'status': 'review', 'kind': 'uninitialized_read', 'message': f'reads TMEM {n}' * 40, 'details': {}} for n in range(50)]
        report = {**self.REPORT, 'findings': [self.REPORT['findings'][0], *notes], 'findings_total': 65537, 'findings_truncated': True}
        clean = {'verdict': 'review', 'findings': notes, 'findings_total': 65536, 'findings_truncated': True}
        with mock.patch.object(Path, 'write_text', autospec=True, side_effect=Path.write_text) as write:
            printed = self.run_main('synccheck', {'synccheck': report}, sites={82088: [INIT]})[1]
        self.assertTrue(any('"findings_total":65537' in call.args[1] for call in write.call_args_list))
        self.assertNotRegex(json.dumps(printed), '6553|findings_not_shown')
        short = {**report, 'findings': report['findings'][:2], 'summary': 'synccheck ERROR (65537 findings, native execution)'}
        printed = self.run_main('synccheck', {'synccheck': short}, sites={82088: [INIT]})[1]
        self.assertEqual(printed['report']['summary'], 'synccheck ERROR (native execution). The CPU check did not reach a verdict on this kernel.')
        self.assertNotRegex(json.dumps(printed), '6553')
        steps = self.run_main('probe', {'dump': {'ok': True}, 'synccheck': report, 'racecheck': clean, 'numsim': {'ok': True}})[1]
        steps = steps['report']['steps']
        self.assertNotIn('findings_not_shown', steps['synccheck']['report'])
        self.assertGreater(steps['racecheck']['report']['findings_not_shown'], 65000)  # a review verdict passes, as before
        self.assertEqual(steps['racecheck']['status'], 'passed')

    def test_a_proven_defect_ends_the_probe_and_an_unfinished_finding_does_not(self):
        for kind, failure, ran in (('data_race', 'checker_findings', 3), ('deadlock', 'checker_execution', 4)):
            report = {'verdict': 'error', 'findings': [*self.REPORT['findings'], error(kind, 'x')]}
            printed = self.run_main('probe', {'dump': {'ok': True}, 'racecheck': {'verdict': 'clean', 'findings': []}, 'synccheck': report,
                                              'numsim': {'ok': True}})[1]
            self.assertEqual((printed['failure_kind'], list(printed['report']['steps'])),
                             (failure, ['dump', 'racecheck', 'synccheck', 'numsim'][:ran]))

    def test_open_equal_writes_are_no_unfinished_analysis(self):
        from .test_cpu_gate import EQUAL_WRITES
        where = f'write at kernel.py:12 `{LINES[11]}` / write at kernel.py:14 `{LINES[13]}`'
        report = {'verdict': 'incomplete', 'findings': [EQUAL_WRITES], 'summary': 'racecheck INCOMPLETE'}
        code, printed, lines = self.run_main('racecheck', {'racecheck': report})
        self.assertEqual((code, printed['status'], printed['failure_kind']), (1, 'no verdict', 'checker_unsupported'))
        self.assertEqual(printed['next_step'], f'Two unordered writes to one address stored equal values in the check on zeros: {where}. '
                                               'The check could not show that the values are always equal, so it gives no verdict.')
        self.assertTrue(printed['reason'].startswith('no verdict: Two unordered writes'))
        self.assertNotIn('analysis is incomplete', json.dumps(printed))
        with self.tool() as tool:
            made = tool.without_verdict({'verdict': 'clean', 'findings': []}, [{'message': 'the two writes store the same value'}], '', '')
        self.assertEqual(made['findings'][0]['message'], 'the two writes store the same value on zeros')

    def test_the_gate_passes_only_the_check_that_ran_to_its_end(self):
        with self.tool() as tool:
            for verdict, status, kind in (('error', 'failed', 'checker_execution'), ('review', 'passed', None)):
                result = {'tool': 'synccheck', 'report': {**copy.deepcopy(self.REPORT), 'verdict': verdict}}
                self.assertEqual(tool.diagnostic(result), {'status': status, 'stage': 'synccheck', 'failure_kind': kind})
            tool.WARNINGS = []
            self.assertEqual(tool.diagnostic(result)['status'], 'passed')  # a review verdict: the check ran to its end


class SimulatorErrorTests(Checks):
    def test_a_deadlock_keeps_its_beginning(self):
        long = DEADLOCK + '; warp 3 awaits x' * 400
        sites = {82088: [INIT]}
        printed = self.run_main('numsim', {'numsim': RuntimeError(long)}, sites=sites)[1]
        start = ("No thread can continue in the simulation: 3 warps were blocked in the kernel's own waits. For example, warp 0 "
                 f'waits for phase value 0 on the mbarrier at shared-memory byte 82088 of CTA 0 (initialized at {INIT}) (recorded: '
                 'the last completed phase has value 1, with 1 of 1 arrivals and 0 of 0 transaction bytes; no arrive since then for '
                 'the next phase, which has value 0). Warp 2 waits for phase value 1 on the mbarrier at shared-memory byte 72 '
                 'of CTA 0 (recorded: 0 of 1 arrivals, 0 of 16 transaction bytes).\nNumSim artifact execution failed: ')
        self.assertEqual(printed['error'][:len(start)], start)
        self.assertEqual(printed['reason'][:200], start[:200])
        self.assertIn('characters left out] ...', printed['error'])

    def test_the_counts_of_a_blocked_wait_are_given_with_their_phase(self):
        def said(phase, arrived, expected, done, bytes_expected):
            return self.run_main('numsim', {'numsim': RuntimeError(
                'executor deadlock after 9 polls; blocked warps: [0]; warp 0 awaits mbarrier.try_wait key mbarrier[allocation#0+72]'
                f'[op=0]@cta[0]#path=[72] phase {phase}; arrived=[0], missing=[], expected=[], '
                f'arrival_count={arrived}/{expected}, transactions={done}/{bytes_expected}')})[1]['error'].split('(recorded: ')[1].split(').')[0]

        completed = ('the last completed phase has value {}, with {} of {} arrivals and {} of {} transaction bytes; no arrive since '
                     'then for the next phase, which has value {}')
        for wait, text in (
                ((0, 1, 1, 0, 0), completed.format(1, 1, 1, 0, 0, 0)),  # arrive; wait(0); arrive; wait(0): the value is wrong
                ((1, 1, 1, 0, 0), completed.format(0, 1, 1, 0, 0, 1)),  # arrive; wait(1), or a missing second arrive
                ((1, 1, 1, 64, 64), completed.format(0, 1, 1, 64, 64, 1)),
                ((1, 2, 2, 0, 0), completed.format(0, 2, 2, 0, 0, 1)),  # one of two arrivals dropped out: still 2 in that phase
                ((1, 1, 2, 0, 0), '1 of 2 arrivals, 0 of 0 transaction bytes'),  # initialized for 3, one dropped out, one arrived since
                ((0, 1, 1, 0, 64), '1 of 1 arrivals, 0 of 64 transaction bytes'),
                ((0, 0, 1, 0, 0), '0 of 1 arrivals, 0 of 0 transaction bytes'),
                ((0, 3, 4, 0, 0), '3 of 4 arrivals, 0 of 0 transaction bytes'),
                ((1, 0, 0, 0, 0), '0 of 0 arrivals, 0 of 0 transaction bytes')):  # no counts to tell a completed phase by
            with self.subTest(wait=wait):
                self.assertEqual(said(*wait), text)

    def test_a_barrier_without_an_initialization_has_no_phase(self):
        raw = "mbarrier.try_wait used uninitialized physical barrier 72"
        printed = self.run_main('numsim', {'numsim': RuntimeError(raw)})[1]
        self.assertIn(raw, printed['error'])
        self.assertNotIn('completed phase', json.dumps(printed))

    def test_a_long_reason_ends_with_a_sentence(self):
        from . import finding_feedback as ff
        cr = ff.check_record
        first, second = 'One `a. b` ' + 'x' * 300 + '.', 'Two ' + 'y' * 300 + '.'
        self.assertEqual(cr.clip_sentences(f'{first} {second}', 700), f'{first} {second}')
        cut = cr.clip_sentences(f'{first} {second} `c. ' + 'z' * 300, 700)
        self.assertEqual(cut, f'{first} {second} (more in next_step)')
        self.assertEqual(cr.clip_sentences(first + ' `c. ' + 'z' * 600, 700), f'{first} (more in next_step)')
        self.assertLessEqual(len(cr.clip_sentences('x' * 900, 700)), 700)

    def finding(self, reason, line=2, op='tirx.ptx.tcgen05_mma_ss', file='/workspace/kernel.py', **details):
        source = {'op_name': op, 'source_span': {'kind': 'span', 'source_name': file, 'line': line}}
        return {'status': 'error', 'kind': 'engine_error', 'message': f'warp 5 failed: {reason}', 'details': {
            'reason': reason, 'operation': {'kernel_index': 0, 'global_warp_id': 5, 'per_warp_sequence': 7, 'source_op_id': 9,
                                            'source': source}, **details}}

    def test_every_error_has_one_form_without_what_is_unknown(self):
        cell = lambda cta=0, lane=5: {'cta_in_cluster': cta, 'lane': lane, 'column': 64, 'byte': 0, 'value': 127}  # noqa: E731
        away = 'the access is outside [0, 512)'
        release = {'kernel_index': 0, 'source_op_id': 3, 'source': {'op_name': 'tirx.ptx.tcgen05_dealloc', 'source_span': {
            'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': 1}}}
        with self.tool() as tool:
            cr = tool.check_record
            kernel = tool.checked_kernel('x = 1\nmma(d, a, b)\n')
            for finding, text in (
                    (self.finding(away), f'tcgen05.mma at line 2, position warp 5: {away}'),
                    (self.finding(away, subject={'operand': 'taddr'}, lane=3), f'tcgen05.mma at line 2, operand taddr, position warp 5, lane 3: {away}'),
                    (self.finding(away, subject={'operand': 'A', 'index': 5, 'cells': [cell(), cell(lane=37)]}),
                     f'tcgen05.mma at line 2, operand A, position warp 5, element 5, lane 5 column 64 byte 0 and lane 37 column 64 byte 0: {away}'),
                    (self.finding(away, subject={'operand': 'B', 'index': 5, 'cells': [cell(), cell(cta=1)]}),
                     f'tcgen05.mma at line 2, operand B, position warp 5, element 5, lane 5 column 64 byte 0 of CTA 0 and lane 5 column 64 byte 0 of CTA 1: {away}'),
                    # A line of the library is not the kernel's.
                    (self.finding(away, file='/opt/pipeline.py'), f'tcgen05.mma, position warp 5: {away}'),
                    (self.finding('not allocated', released_by=release),
                     'tcgen05.mma at line 2, position warp 5: not allocated; released by tcgen05_dealloc at line 1'),
                    ({'message': 'warp 5 failed: ' + away, 'details': {'reason': away, 'operation': {'source': {
                        'op_name': 'TensorMap', 'source_span': {'source_name': 'kernel.py', 'line': 1}}}, 'subject': {'operand': 'b_map'}}},
                     f'TensorMap at line 1, operand b_map: {away}'),
                    ({'message': away, 'details': {'reason': away}}, away)):
                with self.subTest(text=text):
                    self.assertEqual(cr.stopped_at(finding, kernel), text)
                    self.assertEqual(cr.say(cr.finding_record(finding, kernel), 'message'), text)
            self.assertEqual(cr.say(cr.finding_record(self.finding('x', released_by=release), kernel), 'where'),
                             'kernel.py:2 `mma(d, a, b)` / release at kernel.py:1 `x = 1`')

    def test_a_stopped_simulation_has_the_form(self):
        raw = 'NumSim artifact execution failed: NumSim kernel phase 0 failed: warp 5 failed: '
        source = 'x = 1\nmma(d, a, b)\n'
        error = RuntimeError(raw + 'other')
        error.finding = self.finding('other')
        with self.tool() as tool:
            tool.WARNINGS = []
            text = 'tcgen05.mma at line 2, position warp 5: other'
            self.assertEqual(tool.failure({'tool': 'numsim'}, 'checker_execution', error, source=source)['error'], text)
            # What the check adds to the error stays.
            self.assertEqual(tool.failure({'tool': 'numsim'}, 'checker_execution', error, f'{error}\nnote', source)['error'], f'{text}\nnote')
            kernel = tool.checked_kernel(source, '/workspace/x.py')
            error.finding = self.finding('other', file='/workspace/x.py')
            self.assertEqual(tool.simulator_error(str(error), error, kernel), text)
            tool.WARNINGS = None  # the gate
            self.assertEqual(tool.failure({'tool': 'racecheck'}, 'checker_execution', error, source=source)['error'], str(error))

    def test_a_loop_that_reached_the_limit_names_its_line(self):
        reason = "the loop did not end within 1000000 iterations, the simulator's own limit for one loop"
        finding = self.finding('resource_limit', op=None, resource='native_loop_iterations', limit=1000000)
        finding.update(status='incomplete', kind='analysis_incomplete', message=reason)
        printed = self.run_main('synccheck', {'synccheck': {'verdict': 'incomplete', 'findings': [finding]}})[1]
        self.assertEqual(printed['next_step'], f"line 2, position warp 5: {reason}. This is not evidence for or against the kernel's correctness.")

    def test_a_read_of_unwritten_bytes_is_a_plain_observation(self):
        message = 'register memory read [48, 48+4) from allocation#3 includes uninitialized byte 48, which nothing has written; the simulator used 0'
        finding = {'status': 'review', 'kind': 'uninitialized_read', 'message': message, 'details': {
            'kernel_index': 0, 'source_op_id': 9, 'global_warp_id': 5, 'space': 'register',
            'source': {'op_name': 'tirx.ptx.tcgen05_mma_ss', 'source_span': {'source_name': 'kernel.py', 'line': 2}}}}
        with self.tool() as tool:
            cr = tool.check_record
            self.assertEqual(cr.say(cr.finding_record(finding, tool.checked_kernel('')), 'message'), f'tcgen05.mma at line 2, position warp 5: {message}')

    def test_the_length_and_the_gate(self):
        with self.tool() as tool:
            for text in ('x' * 4000, 'start' + 'x' * 5000 + 'end', DEADLOCK * 9):
                tool.WARNINGS = []
                kept = tool.failure({'tool': 'numsim'}, 'checker_execution', RuntimeError(text))['error']
                self.assertLessEqual(len(kept), 4000)
                self.assertEqual(kept[-3:], text[-3:])
                tool.WARNINGS = None
                self.assertEqual(tool.failure({'tool': 'numsim'}, 'checker_execution', RuntimeError(text))['error'], text[-4000:])


class InitializedAgainTests(Checks):
    KERNEL = ('first = pool.alloc((3,), "uint64", align=8)\nsecond = pool.alloc((3,), "uint64", align=8)\n'
              'init(first.ptr_to([i]))\ninit(second.ptr_to([i]))\n')

    def nodes(self, *inits):
        """The IR of two arrays of three mbarriers, at bytes 0 and 24, and of these (array, index, line)."""
        space = types.SimpleNamespace

        class Var:
            def __init__(self, shape):
                self.ty = space(shape=[space(value=n) for n in shape], dtype=space(dtype=space(bits=64)))

            def same_as(self, other):
                return self is other
        arrays, body = [Var([3]), Var([3])], []
        for number, array in enumerate(arrays):
            place = space(op=space(name='tirx.ptr_byte_offset'), args=[space(), space(value=24 * number)],
                          ty=space(scope='shared.dyn'))
            bind = node('', line=number + 1)
            bind.var, bind.value = array, space(op=space(name='tirx.decl_tensor'), args=[place])
            body.append(bind)
        for array, index, line in inits:
            element = space(source=arrays[array], indices=[space(value=index) if isinstance(index, int) else index])
            body.append(node('tirx.ptx.mbarrier_init', space(args=[space(args=[element])]), 1, line=line))
        return body

    def sites(self, *inits):
        with self.tool() as tool, ir_modules():
            return tool.mbarrier_sites(self.nodes(*inits), '/w/kernel.py', self.KERNEL)

    def test_both_statements_and_the_index_outside_its_array(self):
        sites = self.sites((0, 0, 3), (0, 3, 3), (1, 0, 4))
        again = ['kernel.py:3 `init(first.ptr_to([i]))` with index 3, which is outside the array\'s 3 elements (kernel.py:1 '
                 '`first = pool.alloc((3,), "uint64", align=8)`)', 'kernel.py:4 `init(second.ptr_to([i]))`']
        self.assertEqual(sites, {0: ['kernel.py:3 `init(first.ptr_to([i]))`'], 24: again})
        report = {'verdict': 'error', 'findings': [error('mbarrier_reinit_without_inval', REINIT)]}
        printed = self.run_main('synccheck', {'synccheck': report}, sites=sites)[1]
        cause = f'The mbarrier at shared-memory byte 24 is initialized at {again[0]} and at {again[1]}.'
        self.assertEqual(printed['report']['findings'][0]['cause'], cause)
        self.assertEqual(printed['reason'][:120], f'1 finding; the first: mbarrier_reinit_without_inval: {cause}'[:120])
        self.assertEqual(printed['failure_kind'], 'checker_findings')

    def test_an_index_of_a_loop_of_the_kernel(self):
        # Test doubles of the IR's nodes; the same cases on real TIR ran in the image.
        kinds = {name: type(name, (types.SimpleNamespace,), {'same_as': lambda self, other: self is other})
                 for name in ('Var', 'Add', 'For', 'SeqStmt', 'Evaluate', 'If', 'Break')}
        number = lambda n: types.SimpleNamespace(value=n)  # noqa: E731

        def sites(begin, end, shift=0, wrap=lambda one: [one], bound=number):
            i = kinds['Var'](name='i')
            nodes = self.nodes((1, kinds['Add'](a=i, b=number(shift)) if shift else i, 4))
            nodes[-1].same_as = lambda other, call=nodes[-1]: other is call
            body = kinds['SeqStmt'](seq=wrap(kinds['Evaluate'](value=nodes[-1])))
            loop = kinds['For'](var=i, begin=number(begin), end=bound(end), step=number(1), body=body)
            with self.tool() as tool, ir_modules():
                return tool.mbarrier_sites([loop, *nodes], '/w/kernel.py', self.KERNEL)
        element = lambda i: f'kernel.py:4 `init(second.ptr_to([i]))` (element {i})'  # noqa: E731
        self.assertEqual(sites(0, 2), {24: [element(0)], 32: [element(1)]})
        self.assertEqual(sites(2, 3), {40: [element(2)]})
        self.assertEqual(sites(0, 2, shift=1), {32: [element(1)], 40: [element(2)]})
        self.assertIn('with index 3, which is outside', sites(2, 4)[48][0])
        # Not known: another variable, a range that is not constant, a pass that skips the statement.
        self.assertEqual(self.sites((1, types.SimpleNamespace(name='i'), 4)), {})
        self.assertEqual(sites(0, 2, bound=lambda n: types.SimpleNamespace(name='n')), {})
        self.assertEqual(sites(0, 2, wrap=lambda one: [kinds['If'](then_case=kinds['SeqStmt'](seq=[one]), else_case=None)]), {})
        self.assertEqual(sites(0, 2, wrap=lambda one: [kinds['If'](then_case=kinds['Break'](), else_case=None), one]), {})

    def test_an_array_of_vectors_names_no_statement(self):
        with self.tool() as tool, ir_modules():
            nodes = self.nodes((0, 1, 3))
            nodes[0].var.ty.dtype.dtype.lanes = 2
            self.assertEqual(tool.mbarrier_sites(nodes, '/w/kernel.py', self.KERNEL), {})

    def test_an_unknown_barrier_gets_no_cause(self):
        report = {'verdict': 'error', 'findings': [error('mbarrier_reinit_without_inval', REINIT)]}
        self.assertNotIn('cause', self.run_main('synccheck', {'synccheck': report})[1]['report']['findings'][0])


class CompileCauseTests(HarnessTool):
    def cause(self, source, message):
        with self.tool() as tool:
            text = tool.explain(source, 'k', (), 'compile_error', RuntimeError(message), path='/w/kernel.py')
            return text.removesuffix(message)

    def test_an_unknown_data_type(self):
        message = 'Unrecognized PTX data type e8m0\n\nError in codegen: cuda'
        source = 'import x\ntxl.cuda.encode(  # out of memory\n    f(d), a_dtype="float8_e4m3fn",\n    sfa_dtype="e8m0", sfb_dtype="e8m0")\n'
        def parse(name):
            if name in ('tf32', 'e2m1'):
                raise RuntimeError(f'Unrecognized PTX data type {name}')
            return 0
        said = 'line 2: `txl.cuda.encode(`: sfa_dtype, sfb_dtype: "e8m0" is not a data type name of the compiler.'
        ffi = types.ModuleType('tvm_ffi')
        ffi.get_global_func = {'tirx.intrinsics.cuda.PTXDTypeFromString': parse}.__getitem__
        with mock.patch.dict(sys.modules, {'tvm_ffi': ffi, 'tvm_tirx': types.ModuleType('tvm_tirx')}):
            text = self.cause(source, message)
        self.assertTrue(text.startswith(said + ' Names it accepts include float4_e2m1fn, float6_e2m3fn or e2m3, '), text)
        self.assertIn('float8_e8m0fnu or ue8m0', text)
        self.assertNotIn('tf32', text)
        # A compiler that cannot be asked: no names.
        with mock.patch.dict(sys.modules, {'tvm_ffi': None}):
            self.assertEqual(self.cause(source, message), said + '\n')
        self.assertTrue(self.cause('SF = "e8m0"\nencode(SF)\n', message).startswith('line 1: `SF = "e8m0"`: "e8m0" is not'))
        self.assertTrue(self.cause('encode(SF)\n', message).startswith('"e8m0" is not'))

    def test_a_tensor_map_passed_by_value(self):
        message = ('NVRTC compilation failed:\ntvm_kernels.cu(438): error: no suitable conversion function from "const '
                   'CUtensorMap" to "const void *" exists')
        source = ('a_map = txl.stack_alloca("tensormap", 1)\nencode(a_map)\ntxl.ptx[LOAD](\n    dst, a_map, x)\n'
                  'txl.ptx[LOAD](dst, txl.address_of(a_map), x)\ntxl.ptx[LOAD](dst, a_map, x)\n')
        self.assertEqual(self.cause(source, message), (
            'line 3: `txl.ptx[LOAD](`: operand 2, `a_map`, is the tensor map itself (a CUtensorMap made by stack_alloca), and '
            'the instruction takes the address of a tensor map (a const void *), which is txl.address_of(a_map). The same at '
            'line 6.\n'))
        self.assertEqual(self.cause('helper()\n', message), '')


class TraceCauseTests(HarnessTool):
    def raised(self, source, names, exc=None):
        """explain_trace's text for the error that running `source` as the kernel file raises."""
        with self.tool() as tool, tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel.py'
            path.write_text(source)
            try:
                exec(compile(source, str(path), 'exec'), names)
            except Exception as error:
                return tool.explain_trace(source, error, str(path))

    def test_the_address_space_of_a_form(self):
        def fail(name, space):
            raise ValueError(f"{name}: operand 'addr' is a {space} address but got a shared-scope pointer")
        slot = types.SimpleNamespace
        entry = lambda space, choices, fixed='': slot(  # noqa: E731
            name='x', mnemonic='mbarrier.arrive.expect_tx', operands=[slot(name='addr', space=fixed)],
            slots=[slot(name='space', choices=choices)] if choices else [])
        table = types.ModuleType('table')
        table.TABLE = {'optional': entry('', ('shared', 'shared::cta')), 'named': entry('', ('global',)),
                       'fixed': entry('', (), 'global'), 'silent': entry('', ())}
        with mock.patch.dict(sys.modules, {'tvm_tirx': types.ModuleType('a'), 'tvm_tirx.backend': types.ModuleType('b'),
                                           'tvm_tirx.backend.cuda': types.ModuleType('c'),
                                           'tvm_tirx.backend.cuda.ptx': types.ModuleType('d'),
                                           'tvm_tirx.backend.cuda.ptx.table': table}):
            for name, space, rule in (
                    ('optional', 'generic', "an address-space modifier in the instruction gives the address space of 'addr'; without "
                     'one, as here, it is a generic address. The instruction takes the address-space modifiers .shared, '
                     '.shared::cta.'),
                    ('named', 'global', "the address space of 'addr' is the modifier .global of the instruction. "
                     'The instruction takes the address-space modifier .global (txl.ptx attribute .global_).'),
                    ('fixed', 'global', "'addr' of this instruction is always a global address."), ('silent', 'generic', None)):
                text = self.raised(f'fail("{name}", "{space}")\n', {'fail': fail})
                self.assertTrue(text.startswith(f'line 1: `fail("{name}", "{space}")`: {name}: operand'), text)
                self.assertEqual(text.partition('\nRule: ')[2] or None, rule)

    def test_a_staged_tile_without_a_stage(self):
        smem = types.ModuleType('smem_under_test')
        exec('class KTile:\n    shape = (2, 128, 64)\n'
             'class KTileView:\n    def ptr_to(self, row, col): pass\n    def encode(self, major="k", mma_k=None): pass\n'
             '    @property\n    def rows(self): pass\n', smem.__dict__)
        with mock.patch.dict(sys.modules, {'smem_under_test': smem}):
            text = self.raised('desc = f(a_sm.ptr_to([0, 0, 0]))\n', {'a_sm': smem.KTile(), 'f': print})
            self.assertEqual(text, (
                "line 1: `desc = f(a_sm.ptr_to([0, 0, 0]))`: 'KTile' object has no attribute 'ptr_to'\n`a_sm` is a KTile of shape "
                "(2, 128, 64). `a_sm[stage]` is a KTileView, one stage of it, with ptr_to(row, col), encode(major='k', "
                'mma_k=None), rows.'))
            other = self.raised('a_sm.nothing\n', {'a_sm': smem.KTile()})
            self.assertNotIn('KTileView', other)
