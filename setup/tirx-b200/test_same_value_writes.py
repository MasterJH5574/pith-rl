"""racecheck on unordered writes of equal bytes: python -m unittest test_same_value_writes.

Requires the native TIRx/NumSim runtime (the sandbox image), not CI. Such writes pass only if they store literals or
stored equal bytes on data that can tell values apart, too; otherwise the check has no verdict (harness_check.settle).
"""
import io
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import harness_check
from test_control_inputs import TASKS, oracle_of, spec_of

# Every lane of a warp stores VALUE to one word.
KERNEL = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def ENTRY(PARAMS):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=GRID, block=BLOCK))
    cta = txl.cta_id()
    tid = txl.thread_id()
    word = txl.local_scalar("DTYPE")
    shared = txl.smem_pool().alloc((4,), "DTYPE")
    txl.ptx.ld.global_.BITS(word, SOURCE)
    txl.ptx.st.SPACE.BITS(TARGET, VALUE)
    LAST
'''
FLOATS = dict(ENTRY='probe', PARAMS='X: txl.Tensor((64,), "float32"), OUT: txl.Tensor((4,), "float32")', BLOCK='32',
              GRID='1', LAST='pass', DTYPE='float32', BITS='f32', SPACE='global_', TARGET='OUT.ptr_to([0])',
              SOURCE='X.ptr_to([0])', VALUE='word')


def source(**fields):
    text = KERNEL
    for name, value in {**FLOATS, **fields}.items():
        text = text.replace(name, value)
    return text


def grouped(column):
    """A kernel of the grouped_gemm task whose lanes store X[0, column] to Y[0, 0]."""
    spec = spec_of('grouped_gemm')
    params = ', '.join(f'{name}: txl.Tensor({shape}, "{dtype}")' for name, (_, shape, dtype, _) in
                       zip(spec['parameters'], oracle_of('grouped_gemm').BUFFERS))
    return source(ENTRY=spec['entry'], PARAMS=params, DTYPE='uint16', BITS='b16', TARGET='Y.ptr_to([0, 0])',
                  SOURCE=f'X.ptr_to([0, {column}])')


class SameValueWriteTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'kernel.py'
        tasks = mock.patch.object(harness_check, 'TASKS', TASKS)
        tasks.start()
        self.addCleanup(tasks.stop)

    def check(self, text, entry='probe', task='grouped_gemm'):
        self.path.write_text(text)
        with mock.patch.dict(os.environ, {'TIRX_TASK': task}):
            return harness_check.check(self.path, 'racecheck', entry)

    def assert_passed(self, result, data):
        self.assertEqual((result['status'], result['report']['verdict']), ('passed', 'clean'), result)
        self.assertTrue(result['report']['native']['same_value_writes'])
        self.assertIn(f'Checked with {data} in ', result['report']['inputs'])

    def assert_refused(self, result, text):
        self.assertEqual((result['status'], result['failure_kind']), ('failed', 'checker_findings'), result)
        finding = result['report']['findings'][0]
        self.assertEqual((finding['kind'], finding['details']['access_pair']), ('data_race', 'write_write'))
        self.assertIn(text, finding['message'])
        report = result['report']  # which says so throughout
        self.assertEqual(report['verdict'], 'error')
        # A note on an unfinished analysis may follow.
        self.assertTrue(report['summary'].startswith(
            f"racecheck ERROR ({len(report['findings'])} findings, native execution)"), report['summary'])

    def assert_open(self, result):
        """No verdict: nothing shows that the values are always equal, or that they differ."""
        self.assertEqual((result['status'], result['failure_kind']), ('unsupported', 'checker_unsupported'), result)
        report, finding = result['report'], result['report']['findings'][0]
        self.assertEqual((report['verdict'], finding['status'], finding['kind']), ('incomplete', 'incomplete', 'data_race'))
        self.assertIn('store the same value on zeros', finding['message'])
        self.assertTrue(report['summary'].startswith(
            f"racecheck INCOMPLETE ({len(report['findings'])} findings, native execution)"), report['summary'])

    def test_one_value_stored_by_all_lanes_passes_on_nonzero_data(self):
        self.assert_passed(self.check(source()), 'random values')
        self.assert_passed(self.check(source(BLOCK='64')), 'random values')

    def test_values_that_differ_only_on_nonzero_data_are_refused(self):
        self.assert_refused(self.check(source(SOURCE='X.ptr_to([tid])')), 'store different values')

    def test_two_elements_of_an_input_stored_to_one_word_are_refused(self):
        # Both elements are 0 in the first run, which alone cannot tell the stores apart.
        shared = dict(SPACE='shared', TARGET='shared.ptr_to([0])')
        for name, fields in {
                'two lanes': dict(SOURCE='X.ptr_to([tid % 2])'),
                'two lanes, shared memory': dict(SOURCE='X.ptr_to([tid % 2])', **shared),
                'two warps': dict(BLOCK='64', SOURCE='X.ptr_to([tid // 32])'),
                'two blocks': dict(GRID='2', SOURCE='X.ptr_to([cta])'),
                'two warps, shared memory': dict(BLOCK='64', SOURCE='X.ptr_to([tid // 32])', **shared)}.items():
            with self.subTest(name):
                with mock.patch.object(harness_check, 'data_inputs', return_value=({}, None)):
                    self.assert_open(self.check(source(**fields)))
                self.assert_refused(self.check(source(**fields)), 'store different values')

    def test_partial_sums_of_a_warp_are_refused(self):
        # The lanes of a warp add their values up and all store to one word. After the first form only lane 0 has the
        # sum, and the word holds whichever lane wrote last; after the second every lane has it.
        step = ('for step in range(5):\n        peer = txl.local_scalar("float32")\n        txl.ptx.shfl_sync.MODE.b32('
                'peer, word, txl.uint32(1 << step), txl.uint32(31), txl.uint32(0xFFFFFFFF))\n        '
                'txl.assign(word, NEXT)\n    txl.ptx.st.shared.f32(shared.ptr_to([0]), word)')
        fields = dict(SOURCE='X.ptr_to([tid])', VALUE='txl.float32(0)')
        partial = step.replace('MODE', 'down').replace('NEXT', 'txl.Select(tid + (1 << step) < 32, word + peer, word)')
        self.assert_refused(self.check(source(LAST=partial, **fields)), 'store different values')
        self.assert_passed(self.check(source(LAST=step.replace('MODE', 'bfly').replace('NEXT', 'word + peer'), **fields)),
                           'random values')

    def test_a_reduced_launch_keeps_its_same_value_writes(self):
        # One CTA stands for the four; an uninitialized read makes its verdict review.
        params = ', '.join(f'{name}: txl.Tensor((4, 32), "float32")' for name in ('X', 'OUT', 'TAIL'))
        fields = dict(PARAMS=params, GRID='4', SOURCE='X.ptr_to([0, 0])', TARGET='OUT.ptr_to([cta, 0])')
        last_store = 'txl.ptx.st.global_.f32(TAIL.ptr_to([cta, tid]), txl.local_scalar("float32"))'
        for last, verdict in (('pass', 'clean'), (last_store, 'review')):
            with self.subTest(verdict):
                same = {**fields, 'LAST': last}
                with mock.patch.object(harness_check, 'data_inputs', return_value=({}, None)):
                    result = self.check(source(**same))
                self.assertEqual(result['report']['analysis_normalization'].get('checked_ctas'), 1)
                self.assert_open(result)
                result = self.check(source(**same))
                self.assertEqual((result['status'], result['report']['verdict']), ('passed', verdict), result)
                self.assert_refused(self.check(source(**{**same, 'SOURCE': 'X.ptr_to([0, tid])'})), 'store different values')

    def test_a_kernel_that_data_steers_is_reduced_on_zeros_unless_it_has_such_writes(self):
        # Its writes are compared with the second run's by ids, which a reduced launch does not have.
        params = ', '.join(f'{name}: txl.Tensor((4, 32), "float32")' for name in ('X', 'OUT', 'TAIL'))
        steered = ('with txl.if_(word > txl.float32(0)), txl.then_():\n'
                   '        txl.ptx.st.global_.f32(TAIL.ptr_to([cta, tid]), word)')
        for column, ctas in (('tid', 1), ('0', None)):
            with self.subTest(column):
                result = self.check(source(PARAMS=params, GRID='4', SOURCE='X.ptr_to([0, 0])', LAST=steered,
                                           TARGET=f'OUT.ptr_to([cta, {column}])'))
                self.assertEqual((result['status'], result['report']['verdict']), ('passed', 'clean'), result)
                self.assertIn('Checked with random values in ', result['report']['inputs'])
                self.assertEqual(result['report']['analysis_normalization'].get('checked_ctas'), ctas)

    def test_a_literal_needs_no_second_run(self):
        with mock.patch.object(harness_check, 'data_inputs', side_effect=AssertionError):
            result = self.check(source(VALUE='txl.float32(0)'))
        self.assertEqual((result['status'], result['report']['verdict']), ('passed', 'clean'), result)
        self.assertNotIn('inputs', result['report'])

    def test_run_kernel_does_not_call_equal_writes_settled(self):
        import run_kernel
        for value, told in (('word', True), ('txl.float32(0)', False)):
            with self.subTest(value):
                self.path.write_text(source(VALUE=value))
                out = io.StringIO()
                self.assertEqual(run_kernel.main([str(self.path), '--cpu', '--check'], out), 0, out.getvalue())
                self.assertIn('racecheck: clean, 0 finding(s)', out.getvalue())
                self.assertEqual(run_kernel.EQUAL_WRITES in out.getvalue(), told, out.getvalue())

    def test_without_telling_data_the_writes_get_no_verdict(self):
        params = FLOATS['PARAMS'] + ', LEN: txl.Tensor((1,), "int32")'
        result = self.check(source(PARAMS=params))
        self.assert_open(result)
        self.assertIn('With random values in X, OUT; LEN: zeros the check did not show', result['report']['inputs'])
        # The buffers that have data may still prove that the values differ.
        self.assert_refused(self.check(source(PARAMS=params, SOURCE='X.ptr_to([tid])')), 'store different values')
        with mock.patch.object(harness_check, 'data_inputs', return_value=({}, None)):
            result = self.check(source())
        self.assert_open(result)
        self.assertIn(harness_check.NO_TELLING_DATA, result['report']['inputs'])

    def test_a_check_that_stops_on_zeros_still_finds_a_race_on_data(self):
        # Both runs stop at the copy, which is never committed, and that proves no defect.
        copy = ('txl.ptx["cp.async.ca.shared.global"](shared.ptr_to([tid]), X.ptr_to([tid]), txl.uint32(4), txl.uint32(4))')
        behind_a_branch = ('other = txl.local_scalar("float32")\n'
                           '    txl.ptx.ld.global_.f32(other, X.ptr_to([tid]))\n'
                           '    with txl.if_(word != txl.float32(0)), txl.then_():\n'
                           '        txl.ptx.st.global_.f32(OUT.ptr_to([1]), other)\n    ')
        analyzed, real = [], harness_check.data_independent

        def data_independent(*args):
            analyzed.append(real(*args))
            return analyzed[-1]
        for name, (text, independent) in {
                'a branch on data': (source(VALUE='txl.float32(0)', LAST=behind_a_branch + copy), False),
                'equal writes, no data steers': (source(SOURCE='X.ptr_to([tid])', LAST=copy), True)}.items():
            with self.subTest(name), mock.patch.object(harness_check, 'BEGAN', time.monotonic()), \
                    mock.patch.object(harness_check, 'data_independent', data_independent):
                text = text.replace('alloc((4,)', 'alloc((32,)')
                with mock.patch.object(harness_check, 'in_time', return_value=(None, 'late')):
                    result = self.check(text)
                self.assertEqual((result['status'], result['failure_kind']), ('failed', 'checker_execution'), result)
                self.assertIn('was stopped at its time limit', result['report']['inputs'])
                self.assertEqual(analyzed[-1][0], independent, analyzed)
                result = self.check(text)
                self.assertEqual((result['status'], result['failure_kind']), ('failed', 'checker_findings'), result)
                self.assertEqual(result['report']['findings'][0]['kind'], 'data_race')
                self.assertIn('stopped on an error that does not prove a defect', result['report']['inputs'])

    def second_run(self, change, text=None):
        """The result when change(report) stands in for the second run's report."""
        import tirx_harness
        real, runs = tirx_harness.racecheck, []

        def racecheck(func, inputs):
            report = real(func, inputs)
            runs.append(report)
            return SimpleNamespace(to_dict=lambda: change(report.to_dict())) if len(runs) == 2 else report
        with mock.patch.object(tirx_harness, 'racecheck', racecheck):
            result = self.check(text or source())
        self.assertEqual(len(runs), 2)
        return result

    def test_a_second_run_that_does_not_finish_refuses_nothing(self):
        def stopped(report):
            raise MemoryError('out of memory')
        for change in (stopped, lambda report: {**report, 'verdict': 'incomplete', 'findings': []}):
            result = self.second_run(change)
            self.assertNotEqual(result['status'], 'passed')
            self.assertNotEqual(result['failure_kind'], 'checker_findings')

    def test_a_second_run_that_stops_leaves_the_writes_without_a_verdict(self):
        # Nothing shows that the values differ, so this is no proven race.
        unproven = {'status': 'error', 'kind': sorted(harness_check.REVIEW_KINDS)[0], 'message': 'stopped here'}
        result = self.second_run(lambda report: {**report, 'verdict': 'error', 'findings': [unproven]})
        self.assertEqual((result['status'], result['failure_kind']), ('failed', 'checker_execution'), result)

    def test_a_write_the_second_run_never_makes_is_not_proven(self):
        # On zeros every lane stores to OUT[1]; on other data none does, and nothing compares X[1] with X[2].
        guarded = source(LAST='other = txl.local_scalar("float32")\n'
                              '    txl.ptx.ld.global_.f32(other, X.ptr_to([1 + tid % 2]))\n'
                              '    with txl.if_(word == txl.float32(0)), txl.then_():\n'
                              '        txl.ptx.st.global_.f32(OUT.ptr_to([1]), other)')
        result = self.check(guarded)
        self.assert_open(result)
        self.assertEqual(len([f for f in result['report']['findings'] if f['kind'] == 'data_race']), 1, result)
        self.assertIn('did not show that they are always equal', result['report']['inputs'])

    def test_a_task_kernel_is_run_on_its_public_case(self):
        self.assert_passed(self.check(grouped('0'), None), "the public numsim case's values")
        self.assert_refused(self.check(grouped('tid'), None), 'store different values')


if __name__ == '__main__':
    unittest.main()
