"""public_case.py: where a kernel's outputs differ from the task's public NumSim case, in numsim's report
and in run_kernel.py --task-case, whose GPU launch is the only step left out here."""
import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from . import task_registry, test_registry_sandbox as sandbox
from .test_registry_sandbox import BASE, REGISTRY_TASKS, FakeFunc, load

PADDED = (('add_rmsnorm', 'XR'), ('gdn_decode', 'S'), ('gdn_verify', 'S'), ('kda_decode', 'S'))
SHAPES = [(task, shape) for task in REGISTRY_TASKS for shape in task_registry.get_task(task).shapes]


def entry_of(task, shape=None):
    spec = task_registry.get_task(task)
    return {'name': task, 'parameters': spec.parameters, 'oracle': spec.shape(shape).oracle}


def corrupted(array, at):
    """A copy with the elements at these flat indices far off."""
    array = array.copy()
    if array.dtype.kind in 'iu':
        array.reshape(-1)[at] ^= 0x55
    else:
        array.reshape(-1)[at] = 1e4
    return array


def as_bits(array):
    return array.view(f'uint{8 * array.itemsize}')


class CaseTests(unittest.TestCase):
    def setUp(self):
        import ml_dtypes  # noqa: F401
        import torch  # noqa: F401
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        self.cases = importlib.import_module('public_case')

    def correct(self, case, oracle):
        """{parameter: what a correct kernel leaves}, from the oracle's Torch reference."""
        func = FakeFunc(oracle, flat=False)
        inputs = {p.name: case.before[name] for p, (name, *_) in zip(func.params, case.buffers)}
        written = [p.name for p, (*_, role) in zip(func.params, case.buffers) if role != 'input']
        out = sandbox.HarnessCheckRegistryTests.correct(oracle, func, inputs, written)
        return {name: out[p.name].view(case.before[name].dtype) for p, (name, *_) in zip(func.params, case.buffers)
                if p.name in written}

    def test_every_task_shape_reports_where_its_outputs_are_wrong(self):
        for task, shape in SHAPES:
            with self.subTest(task=task, shape=shape):
                entry = entry_of(task, shape)
                oracle = importlib.import_module(entry['oracle']['module'].removesuffix('.py'))
                case = self.cases.registry_case(entry)
                good = self.correct(case, oracle)
                report = case.report(good)
                self.assertTrue(report['ok'], report)
                self.assertEqual(report, case.report(good, detail=False))  # nothing added to a pass
                rng = np.random.default_rng(1)
                for output in good:
                    size = good[output].size
                    # An early row (padding and unchecked rows aside, always checked) and a few anywhere.
                    at = np.unique(np.concatenate([np.arange(3), rng.integers(0, size, 40)]))
                    wrong = {**good, output: corrupted(good[output], at)}
                    plain = case.report(wrong, detail=False)
                    report = case.report(wrong)
                    self.check_positions(case, wrong, report)
                    self.assertFalse(report['ok'])
                    self.assertNotIn('mismatches_unavailable', report)
                    self.check(plain, report, case, output, set(at.tolist()))

    def check_positions(self, case, wrong, report):
        """The evaluation's failed_where is the same detail with positions and no value."""
        oracle = types.SimpleNamespace(BUFFERS=case.buffers, assess=lambda before, after, expected: case.assess(after))
        found = self.cases.failed_where(oracle, case.before, {**case.before, **wrong}, None)
        self.assertEqual(found, [{**{key: value for key, value in part.items() if key != 'samples'},
                                  'positions': [sample['index'] for sample in part['samples']]}
                                 for part in report['mismatches']])

    def check(self, plain, report, case, output, at):
        """The verdict is unchanged; the detail counts what it counts, bounded, at the corrupted places."""
        mismatches = report.pop('mismatches')
        self.assertEqual(repr(report), repr(plain))
        self.assertTrue(mismatches)
        self.assertLess(len(json.dumps(mismatches)), 6000)
        if 'failed_scales' in plain:
            counts = {part['output'].split()[0]: part['failed'] for part in mismatches}
            # Any codes are accepted under a zero scale: the oracle counts them there, the detail does not.
            self.assertLessEqual(counts.get('codes', 0), plain['failed_elements'])
            self.assertEqual(counts.get('scales', 0), plain['failed_scales'])
        else:
            counted = [part['failed'] for part in mismatches if 'must not change' not in part['output']]
            self.assertEqual(sum(counted), plain['failed_elements'])
            self.assertEqual(plain.get('padding_unchanged', True), len(counted) == len(mismatches))
        for part in mismatches:
            self.assertLessEqual(len(part['samples']), self.cases.SAMPLES)
            self.assertEqual(len(part['axes']), len(part['shape']))
            for axis in part['axes']:
                self.assertLessEqual(len(axis['indices'].split(', ')), self.cases.RANGES + 1)
            if part['output'] == output and part['shape'] == list(case.before[output].shape):
                for sample in part['samples']:
                    self.assertIn(int(np.ravel_multi_index(sample['index'], part['shape'])), at)
                    self.assertNotEqual(sample['actual'], sample['expected'])

    def test_axes_and_samples_of_a_known_pattern(self):
        actual, expected = np.zeros((6, 8), 'float32'), np.zeros((6, 8), 'float32')
        actual[1:3, 5], actual[4, 5], actual[4, 0] = 7, np.nan, np.inf
        part = self.cases.difference('Y', actual, expected, ~(actual == expected))
        self.assertEqual((part['failed'], part['checked'], part['shape']), (4, 48, [6, 8]))
        self.assertEqual(part['axes'], [
            {'axis': 0, 'indices_failing': 3, 'of': 6, 'indices': '1-2, 4',
             'most_failures': [{'index': 4, 'failed': 2}, {'index': 1, 'failed': 1}, {'index': 2, 'failed': 1}]},
            {'axis': 1, 'indices_failing': 2, 'of': 8, 'indices': '0, 5',
             'most_failures': [{'index': 5, 'failed': 3}, {'index': 0, 'failed': 1}]}])
        self.assertEqual(part['samples'], [
            {'index': [1, 5], 'actual': 7.0, 'expected': 0.0}, {'index': [2, 5], 'actual': 7.0, 'expected': 0.0},
            {'index': [4, 0], 'actual': 'inf', 'expected': 0.0}, {'index': [4, 5], 'actual': 'nan', 'expected': 0.0}])

    def test_gemm(self):
        gemm = self.cases.registry_case(entry_of('gemm'))
        a, b = (gemm.before[name].astype('float32') for name in 'AB')
        for case, output, good in ((gemm, 'C', a @ b.T),):
            with self.subTest(case=case.name):
                good = good.astype(case.before[output].dtype)
                self.assertTrue(case.report({output: good})['ok'])
                self.assertNotIn('mismatches', case.report({output: good}))
                report = case.report({output: corrupted(good, [70])})
                self.assertFalse(report['ok'])
                part, = report['mismatches']
                self.assertEqual((part['output'], part['failed'], part['samples'][0]['index'],
                                  part['samples'][0]['actual']),
                                 (output, 1, list(np.unravel_index(70, good.shape)), float(np.array(1e4, good.dtype))))
                part, = case.report({})['mismatches']  # never written: NaN
                self.assertEqual((part['failed'], part['still_initial']), (good.size, {
                    'elements': good.size, 'meaning': self.cases.HELD_FILL}))

    def test_a_changed_input_is_shown_and_a_failing_description_keeps_the_verdict(self):
        case = self.cases.registry_case(entry_of('silu_and_mul'))
        name = next(name for name, _, _, role in case.buffers if role == 'input')
        report = case.report({name: corrupted(case.before[name], [5])})
        self.assertIn(f'{name} (input, must not change)', [part['output'] for part in report['mismatches']])
        with mock.patch.object(self.cases, 'difference', side_effect=ValueError('x')):
            report = case.report({})
        self.assertEqual((report['ok'], report['mismatches_unavailable']), (False, 'ValueError: x'))
        self.assertNotIn('mismatches', report)

    def test_changed_padding_is_shown_at_the_buffers_own_indices(self):
        for task, output in PADDED:
            with self.subTest(task=task):
                entry = entry_of(task)
                oracle = importlib.import_module(entry['oracle']['module'].removesuffix('.py'))
                case = self.cases.registry_case(entry)
                good = self.correct(case, oracle)
                shape = good[output].shape
                wrong = {output: good[output].copy()}
                as_bits(wrong[output])[1, ..., -2:] ^= 1  # the lowest bit, NaN payloads included
                plain, report = case.report(wrong, detail=False), case.report(wrong)
                part, = report.pop('mismatches')
                self.assertEqual((repr(report), report['ok'], report['padding_unchanged'], report['failed_elements']),
                                 (repr(plain), False, False, 0))
                self.assertEqual((part['output'], part['shape'], part['failed']),
                                 (f'{output} (padding, must not change)', list(shape), 2 * int(np.prod(shape[1:-1]))))
                self.assertEqual((part['axes'][0]['indices'], part['axes'][-1]['indices']),
                                 ('1', f'{shape[-1] - 2}-{shape[-1] - 1}'))
                for sample in part['samples']:
                    self.assertEqual((sample['index'][0], sample['index'][-1] >= shape[-1] - 2), (1, True))
                    self.assertNotEqual(sample['actual'], sample['expected'])

    def test_a_kernel_must_have_the_tasks_parameters(self):
        entry = entry_of('gemm')
        case = self.cases.registry_case(entry)
        params = [(name, (128, 128), 'bfloat16') for name in 'ABC']
        self.assertEqual(case.values('k', params)['A'].shape, (128, 128))
        self.assertFalse(np.shares_memory(case.values('k', params)['C'], case.before['C']))  # numsim writes to its arrays
        self.assertEqual(case.values('k', [('A', (16384,), 'bfloat16'), *params[1:]])['A'].shape, (16384,))
        for bad in (params[:2], [('A', (128, 128), 'float32'), *params[1:]], [('A', (64, 256), 'bfloat16'), *params[1:]],
                    [('A', None, 'bfloat16'), *params[1:]], [('A', (16, 16), 'bfloat16'), *params[1:]]):
            with self.subTest(bad=bad), self.assertRaisesRegex(self.cases.CaseError, 'by position: A: bfloat16'):
                case.values('k', bad)
            with self.subTest(bad=bad), self.assertRaises(self.cases.CaseError):
                self.cases.check_parameters(entry, 'k', bad)
        for task, shape in SHAPES:  # without making the case
            entry = entry_of(task, shape)
            oracle = importlib.import_module(entry['oracle']['module'].removesuffix('.py'))
            params = [(name, size, dtype) for name, size, dtype, _ in self.cases.registry_buffers(entry, oracle)]
            with self.subTest(task=task, shape=shape), \
                    mock.patch.object(oracle, 'numsim_case', side_effect=AssertionError('made')):
                self.cases.check_parameters(entry, 'k', params)
                with self.assertRaises(self.cases.CaseError):
                    self.cases.check_parameters(entry, 'k', params[1:])


class FailedWhereTests(unittest.TestCase):
    """public_case.failed_where, which the GPU evaluation adds to a failed case; needs no Torch."""

    def oracle(self):
        def assess(before, after, expected):
            out, ref = after['D'], expected['D']
            ok = out == ref
            return {'ok': bool(ok.all()), 'failed_elements': int((~ok).sum())}
        return types.SimpleNamespace(BUFFERS=(('X', (4,), 'float32', 'input'), ('D', (4, 8), 'float32', 'output')), assess=assess)

    def setUp(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        self.failed_where = importlib.import_module('public_case').failed_where

    def test_positions_and_counts_without_any_value(self):
        before = {'X': np.zeros(4, 'float32'), 'D': np.full((4, 8), np.nan, 'float32')}
        expected = {'D': np.full((4, 8), 123.25, 'float32')}
        out = expected['D'].copy()
        out[2, 3:6] = 77.5
        found = self.failed_where(self.oracle(), before, {**before, 'D': out}, expected)
        self.assertEqual(found, [{'output': 'D', 'shape': [4, 8], 'failed': 3, 'checked': 32, 'axes': [
            {'axis': 0, 'indices_failing': 1, 'of': 4, 'indices': '2'},
            {'axis': 1, 'indices_failing': 3, 'of': 8, 'indices': '3-5'}], 'positions': [[2, 3], [2, 4], [2, 5]]}])
        for value in ('123', '77'):
            self.assertNotIn(value, json.dumps(found))

    def test_elements_that_hold_the_bits_from_before(self):
        before = {'X': np.zeros(4, 'float32'), 'D': np.full((4, 8), np.nan, 'float32')}
        expected = {'D': np.ones((4, 8), 'float32')}
        oracle, out = self.oracle(), expected['D'].copy()
        out[1:3, 6:] = np.nan
        out[0, 0] = 5
        meaning = importlib.import_module('public_case').HELD_NAN  # this case is filled with NumPy's NaN
        part, = self.failed_where(oracle, before, {**before, 'D': out}, expected)
        self.assertEqual((part['failed'], part['still_initial']), (5, {'elements': 4, 'meaning': meaning, 'axes': [
            {'axis': 0, 'indices_holding': 2, 'of': 4, 'indices': '1-2'},
            {'axis': 1, 'indices_holding': 2, 'of': 8, 'indices': '6-7'}]}))
        part, = self.failed_where(oracle, before, before, expected)  # nothing written: no ranges to repeat
        self.assertEqual((part['failed'], part['still_initial']), (32, {'elements': 32, 'meaning': meaning}))
        # An oracle that cannot assess the buffers before the launch: the rest of the detail stays.
        assess = oracle.assess
        def once(state, after, wanted):
            if after['D'] is before['D']:
                raise ValueError('x')
            return assess(state, after, wanted)
        oracle.assess = once
        part, = self.failed_where(oracle, before, {**before, 'D': out}, expected)
        self.assertEqual((part['failed'], 'still_initial' in part), (5, False))

    def test_trouble_of_the_detail_is_never_the_evaluations(self):
        oracle = self.oracle()
        oracle.assess = mock.Mock(side_effect=RuntimeError('no'))
        self.assertEqual(self.failed_where(oracle, {}, {}, None), [])


class ParameterNamesTests(unittest.TestCase):
    """Three KDA decode episodes named their parameters otherwise, which the source rules allow; needs no Torch."""

    BUFFERS = [('X', (2, 4), 'float32', 'input'), ('S', (2,), 'float32', 'inout')]

    def setUp(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        self.cases = importlib.import_module('public_case')
        self.kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')

    def test_other_names_are_taken_by_position(self):
        before = {'X': np.arange(8, dtype='float32').reshape(2, 4), 'S': np.zeros(2, 'float32')}

        def assess(after):
            out, ref = after['S'], np.array([1, 2], 'float32')
            ok = out == ref
            return {'ok': bool(ok.all()), 'failed_elements': int((~ok).sum())}
        case = self.cases.Case('c', self.BUFFERS, before, assess)
        values = case.values('k', [('x', (8,), 'float32'), ('state', (2,), 'float32')])
        self.assertEqual((list(values), values['x'].tolist()), (['x', 'state'], list(range(8))))
        for written, shown in (([1, 2], 'MATCH'), ([1, 0], 'MISMATCH\n  This comparison uses the task\'s names: X is x here, S is state here\n'
                                                           '  failed_elements=1\n  S [2]: 1 of 2 checked elements fail\n')):
            printer = self.kernel.Printer()
            self.kernel.compare_case(printer, case, {'state': np.array(written, 'float32')})
            self.assertTrue(printer.text().startswith('task case c: ' + shown), printer.text())
            self.assertEqual("uses the task's names" in printer.text(), shown != 'MATCH')

    def test_the_integer_inputs_are_named_with_the_verdict(self):
        buffers = [('X', (2,), 'float32', 'input'), ('CU', (4,), 'int32', 'input'), ('LEN', (64,), 'int32', 'input'),
                   ('N', (2,), 'int32', 'output')]
        before = {'X': np.zeros(2, 'float32'), 'CU': np.array([0, 1000, 3048, 4096], 'int32'),
                  'LEN': np.arange(3, 67, dtype='int32'), 'N': np.zeros(2, 'int32')}
        case = self.cases.Case('c', buffers, before, lambda after: {'ok': True, 'failed_elements': 0})
        case.values('k', [('x', (2,), 'float32'), ('cu', (4,), 'int32'), ('n', (64,), 'int32'), ('out', (2,), 'int32')])
        printer = self.kernel.Printer()
        self.kernel.compare_case(printer, case, {'out': before['N']})
        self.assertEqual(printer.text().splitlines()[0],
                         'task case c (cu = [0, 1000, 3048, 4096], n = int32[64] from 3 to 66): MATCH')

    def test_the_parameter_that_differs_is_named(self):
        for params, text in (
                ([('X', (2, 4), 'float32')], 'it has 1 parameters, the task 2'),
                ([('X', (2, 4), 'float32'), ('state', (4,), 'float32')],
                 "parameter 2, state, is float32[4] here, and the task's S is float32[2]"),
                ([('x', (2, 4), 'bfloat16'), ('S', (2,), 'float32')],
                 "parameter 1, x, is bfloat16[2, 4] here, and the task's X is float32[2, 4]"),
                ([('X', None, 'float32'), ('S', (2,), 'float32')],
                 "parameter 1, X, is float32 (a scalar) here, and the task's X is float32[2, 4]"),
                ([('S', (2, 4), 'float32'), ('X', (2,), 'float32')], 'S is parameter 1 here and parameter 2 of the task')):
            with self.subTest(text=text), self.assertRaises(self.cases.CaseError) as refused:
                self.cases.require_parameters(self.BUFFERS, 'k', params)
            self.assertEqual(str(refused.exception), f"k does not have the task's parameters: {text}. The task's, by "
                                                     'position: X: float32[2, 4], S: float32[2]')


class NumsimPaddingTests(sandbox.HarnessCheckRegistryTests):
    """harness_check numsim with a simulator that writes into the arrays it is given, as NumSim does."""

    def in_place(self, damage):
        def engine(oracle, func, inputs, outputs):
            for name, value in self.correct(oracle, func, inputs, outputs).items():
                inputs[name][...] = value
                damage(as_bits(inputs[name]).reshape(next(s for n, s, *_ in oracle.BUFFERS if n == name)))
            return {name: inputs[name] for name in outputs}
        return engine

    def test_numsim_and_the_task_case_agree(self):
        sys.modules.pop('public_case', None)
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')

        def padding(array):
            array[0, ..., -1] ^= 1

        def value(array):
            array[1, ..., 0] = 0x7f80 if array.itemsize == 2 else 0x7f800000  # inf
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel.py'
            path.write_text('kernel source')
            for task, output in PADDED:
                public = importlib.import_module('public_case')
                case = public.registry_case(entry_of(task))
                oracle = importlib.import_module(entry_of(task)['oracle']['module'].removesuffix('.py'))
                good = CaseTests.correct(self, case, oracle)[output]
                for damage in (lambda array: None, padding, value):
                    with self.subTest(task=task, damage=damage.__name__):
                        with self.tool(task, self.in_place(damage)) as tool:
                            report = tool.check(path, 'numsim')['report']
                        wrong = good.copy()
                        damage(as_bits(wrong))
                        on_gpu = case.report({output: wrong})
                        self.assertEqual(report['ok'], damage.__name__ == '<lambda>', report)
                        self.assertEqual(report['padding_unchanged'], damage is not padding)
                        self.assertEqual(report.get('mismatches'), on_gpu.get('mismatches'))
                        self.assertEqual(report['failed_elements'], on_gpu['failed_elements'])
                        printer = kernel.Printer()
                        kernel.compare_case(printer, case, {output: wrong})
                        self.assertEqual(': MATCH' in printer.text(), report['ok'])
                        self.assertEqual('evaluate runs other cases' in printer.text(), report['ok'])
                        self.assertEqual('(padding, must not change)' in printer.text(), damage is padding)


class HeldTextTests(sandbox.HarnessCheckRegistryTests):
    """What numsim, run_kernel.py --task-case and evaluate say of wrong elements that hold their old bits, for kernels that
    wrote them or did not: gqa_varlen_prefill episode 17, whose kernel computed NaN, read that nothing was written."""
    CLAIMS_NOT_WRITTEN = 'most likely not written, or computed from an output or padding element that was not written'
    CLAIMS_VALUE = 'each was either not written or written with the value it already held'

    def texts(self, task, write):
        """The three texts on a kernel that does write(output array, the correct one)."""
        from .core import _failed_where
        spec = entry_of(task)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel.py'
            path.write_text('kernel source')

            def engine(oracle, func, inputs, outputs):
                for name, good in self.correct(oracle, func, inputs, outputs).items():
                    write(as_bits(inputs[name]).reshape(-1), as_bits(np.ascontiguousarray(good)).reshape(-1))
                return {name: inputs[name] for name in outputs}
            with self.tool(task, engine) as tool:
                result = tool.check(path, 'numsim')
                self.assertEqual(result['failure_kind'], 'numerical_mismatch')
                shown = tool.reason_of(result)
        case = self.cases.registry_case(spec)
        oracle = importlib.import_module(spec['oracle']['module'].removesuffix('.py'))
        after = {name: array.copy() for name, array in case.before.items()}
        for name, good in CaseTests.correct(self, case, oracle).items():
            write(as_bits(after[name]).reshape(-1), as_bits(good).reshape(-1))
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')
        printer = kernel.Printer()
        kernel.compare_case(printer, case, after)
        where = [{**part, 'positions': []} for part in case.report(after)['mismatches']]  # as failed_where
        return shown, printer.text(), _failed_where(where)[0]

    def setUp(self):
        super().setUp()
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        self.cases = importlib.import_module('public_case')
        self.worker = importlib.import_module('task_worker')

    def test_not_written_and_written_as_nan_read_differently(self):
        for task in ('gemm', 'gdn_prefill'):  # BF16, and BF16 with FP32 in one buffer of bytes
            for text in self.texts(task, lambda output, good: None):
                with self.subTest(task=task, text=text[:60]):
                    self.assertIn(f'hold the same bytes as before the launch ({self.CLAIMS_NOT_WRITTEN})', text)
                    self.assertNotIn('NaN', text)
        for code in (0x7fc0, 0xffc0, 0x7fff):  # what NumSim computes for 0/0, inf - inf and a conversion
            for text in self.texts('gemm', lambda output, good: output.fill(code)):
                with self.subTest(code=hex(code), text=text[:60]):
                    self.assertIn('were written as NaN', text)
                    self.assertNotIn('before the launch', text)

    def test_a_state_buffer_says_it_of_its_output_column_alone(self):
        state, output = self.cases.registry_case(entry_of('gdn_decode')).report({})['mismatches']
        self.assertEqual((state['still_initial']['meaning'], output['still_initial']['meaning']),
                         (self.cases.HELD, self.cases.HELD_FILL))

    def test_each_of_the_two_is_counted_where_it_is(self):
        def some(output, good):
            output[:] = good
            output[:128] = 0x7fff
            output[128:384] = self.worker.UNWRITTEN['bfloat16']
        for text in self.texts('gemm', some):
            with self.subTest(text=text[:60]):
                self.assertRegex(text, r'\b256 (of \S+ (384|wrong elements) )?hold the same bytes')
                self.assertRegex(text, r'\b128 (of \S+ (384|wrong elements) )?were written as NaN')

    def test_outputs_begin_with_a_nan_that_kernels_do_not_compute(self):
        """In every task: the fill is NaN, no element has NumPy's NaN any more, and a kernel that writes nothing fails."""
        for spec in task_registry.tasks().values():
            entry = entry_of(spec.name)
            if 'numsim_case' not in vars(importlib.import_module(entry['oracle']['module'].removesuffix('.py'))):
                continue
            with self.subTest(task=spec.name):
                case = self.cases.registry_case(entry)
                oracle = importlib.import_module(entry['oracle']['module'].removesuffix('.py'))
                self.assertFalse(case.report({}, detail=False)['ok'])
                for name, _, _, role in case.buffers:
                    if role == 'input':
                        continue
                    array = case.before[name]
                    for part in oracle.split(array) if name == 'OUT' and hasattr(oracle, 'split') else [array]:
                        code = self.worker.UNWRITTEN.get(str(part.dtype))
                        if code is not None:
                            nan = as_bits(np.full(1, np.nan, part.dtype))[0]
                            self.assertFalse((as_bits(part) == nan).any())
                            marked = part[as_bits(part) == code]
                            self.assertTrue(np.isnan(marked).all())
                            if role == 'output':
                                self.assertEqual(marked.size, part.size)

    def test_the_payload_survives_the_types_an_oracle_reads_it_in(self):
        import ml_dtypes
        for name, code in self.worker.UNWRITTEN.items():
            values = np.array([code], f'u{2 + 2 * (name == "float32")}').view(np.dtype(getattr(ml_dtypes, name, name)))
            for dtype in (values.dtype, 'float32', 'float64'):
                self.assertTrue(self.cases.unwritten(values.astype(dtype)).all())
                self.assertFalse(self.cases.unwritten(np.full(1, np.nan, values.dtype).astype(dtype)).any())

    def test_an_output_that_did_not_begin_as_nan(self):
        for write in (lambda output, good: None, lambda output, good: output.fill(output[0])):  # top_k_top_p begins with -1
            for text in self.texts('top_k_top_p', write):
                self.assertIn(self.CLAIMS_VALUE, text)
                self.assertNotIn('NaN', text)

    def test_show_prints_values_of_different_shapes(self):
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')  # episode 17 got NumPy's error for a tuple like this
        self.assertEqual(kernel.formatted((np.arange(3), 3, [[0, 1], [5]])), '([0 1 2],\n 3,\n [[0 1],\n  [5]])')
        self.assertEqual(kernel.formatted((1, 2)), '[1 2]')  # one array, as before
        self.assertTrue(kernel.formatted([[0], *range(99)]).endswith(',\n ... (68 more)]'))

    def test_the_run_and_its_help_say_what_was_compared(self):
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')
        self.assertEqual((kernel.CHANGED, kernel.SAME), ('output (its bytes changed)', 'same bytes as before the launch'))
        help_text = ' '.join(kernel.__doc__.split())
        self.assertIn('every parameter not set, inputs as well as outputs, holds before the launch', help_text)
        self.assertNotIn('nan shows unwritten elements', help_text)


for _name in dir(sandbox.HarnessCheckRegistryTests):
    if _name.startswith('test_'):
        setattr(HeldTextTests, _name, None)

# Only its own test: the inherited ones run in test_registry_sandbox.
for _name in dir(sandbox.HarnessCheckRegistryTests):
    if _name.startswith('test_'):
        setattr(NumsimPaddingTests, _name, None)


# These tests stand for the GPU machine, which gets the case's files with the request. run_kernel.py looks in /opt first,
# where the sandbox image has files of the same names.
GPU_MACHINE = unittest.skipIf(Path('/opt/public_case.py').is_file(), 'the sandbox image has its own public_case.py')


class CompareStageTests(unittest.TestCase):
    """run_kernel.py's --task-case stages, in their own processes beside the files a request uploads."""

    def run_stage(self, directory, *args):
        done = subprocess.run([sys.executable, str(directory / 'trusted/run_kernel.py'), '--stage', 'compare', '--compiled',
                               str(directory / 'case'), 'k.py', '--task-case', '--save', str(directory / 'o.npz'), *args],
                              capture_output=True, text=True, cwd=directory)
        return done.returncode, done.stdout, done.stderr

    @GPU_MACHINE
    def test_compare_reads_the_kept_outputs(self):
        from .gpu_run import case_files
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(sys, 'path', [str(BASE), *sys.path]):
            directory = Path(directory)
            (directory / 'trusted').mkdir()
            for name, text in {**case_files('silu_and_mul'), 'run_kernel.py': (BASE / 'run_kernel.py').read_text()}.items():
                (directory / 'trusted' / name).write_text(text)
            entry = entry_of('silu_and_mul')
            oracle = importlib.import_module(entry['oracle']['module'].removesuffix('.py'))
            case = importlib.import_module('public_case').registry_case(entry)
            good = CaseTests.correct(self, case, oracle)
            output, = good
            values = {name: case.before[name] for name, *_ in case.buffers}
            meta = {'entry': 'k', 'parameters': [[name, list(shape), dtype] for name, shape, dtype, _ in case.buffers]}
            rows, columns = good[output].shape
            for outputs, verdict in ((good, 'MATCH'), ({output: corrupted(good[output], [columns + 2])}, 'MISMATCH'),
                                     ({}, 'MISMATCH')):
                with self.subTest(verdict=verdict, written=len(outputs)):
                    kernel.keep_outputs(directory / 'case', {**values, **outputs}, list(outputs))
                    (directory / 'case/kernel.json').write_text(json.dumps(meta))
                    code, text, stderr = self.run_stage(directory, '--save-only', f'head={output}[:2, :3]')
                    self.assertEqual(code, 0, text + stderr)
                    self.assertIn(f'task case {case.name}: {verdict}\n', text)
                    with np.load(directory / 'o.npz') as saved:
                        self.assertEqual((saved.files, saved['head'].shape), (['head'], (2, 3)))
                    if len(outputs) and verdict == 'MISMATCH':
                        self.assertIn(f'{output} [{rows}, {columns}]: 1 of {rows * columns} checked elements fail\n'
                                      f'    axis 0: at 1 of {rows} indices: 1\n    axis 1: at 1 of {columns} indices: 2\n'
                                      '    [1, 2]: actual ', text)
                    self.assertLess(len(text), 4000)
            # --expect reads the parameters as the launch got them, also one that the kernel changed.
            name = next(n for n, _, dtype, role in case.buffers if role == 'input' and dtype == 'bfloat16')
            changed = -kernel.from_storage(case.before[name].shape, 'bfloat16', case.before[name])
            kernel.keep_outputs(directory / 'case', {**values, name: changed}, [name])
            code, text, stderr = self.run_stage(directory, '--expect', f'{name}=-{name}', '--expect', f'{name}={name}',
                                                '--show', f'({name} != 0).any()', '--save-only', f'head={name}[:2, :3]')
            self.assertEqual(code, 0, text + stderr)
            self.assertIn(f'expect {name}: MATCH: 0 of {changed.size}', text)
            self.assertIn(f'expect {name}: MISMATCH: ', text)
            with np.load(directory / 'o.npz') as saved:  # what is saved is the array after the launch
                self.assertEqual(saved['head'].tolist(), changed[:2, :3].astype('float32').tolist())
            # The whole output is over the limit of a saved file; a wrong expression is the request's error.
            code, text, _ = self.run_stage(directory, '--save-only', output)
            self.assertRegex(text, 'not saved: the arrays take .* limit; --save-only NAME=EXPR saves only what EXPR selects\n')
            # A Python file beside FILE, which compare_case brings, is called by its name (top_k_top_p, 5486805.3178).
            (directory / 'ref.py').write_text('def double(x):\n    return x * 2\n')
            code, text, _ = self.run_stage(directory, '--show', f'ref.double({name})[0, 0]', '--expect', f'{name}=ref.double({name}) / -2',
                                           '--save-only', f'a=ref.double({name})[:1]')
            self.assertEqual((code, 'NameError' in text), (0, False), text)
            code, text, _ = self.run_stage(directory)
            self.assertRegex(text, 'not saved: the parameters take .* limit; use --save-only, --show or --expect\n')
            self.assertFalse((directory / 'o.npz').exists())
            self.assertEqual(self.run_stage(directory, '--save-only', 'a=nope')[0], 2)
            meta['parameters'][0][1] = [4, 4]
            (directory / 'case/kernel.json').write_text(json.dumps(meta))
            code, text, _ = self.run_stage(directory)
            self.assertEqual(code, 2)
            self.assertIn("--task-case: k does not have the task's parameters", text)

    def test_a_packed_output_is_compared_and_shown_in_its_parts(self):
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_parts')
        with mock.patch.object(sys, 'path', [str(BASE), *sys.path]):
            oracles = {name: importlib.import_module(name) for name in ('gdn_prefill_reference', 'kda_prefill_reference',
                                                                        'moe_routing_reference')}
        names = {}
        for module, oracle in oracles.items():
            name, shape, dtype, _ = next(b for b in oracle.BUFFERS if b[3] == 'output')
            raw = np.random.default_rng(1).integers(0, 100, shape).astype(dtype)
            parts = kernel.packed_parts(name, raw)
            self.assertEqual([p[0] for p in kernel.packed_parts(name, raw.reshape(-1))], [p[0] for p in parts])  # flat too
            if hasattr(oracle, 'split'):
                self.assertEqual([p[1] for p in parts], ['bfloat16', 'float32'])
                for (_, _, got), want in zip(parts, oracle.split(raw), strict=True):
                    self.assertTrue(got.shape == want.shape and got.tobytes() == want.tobytes())
            names[module] = [p[0] for p in parts]
        self.assertEqual(names['gdn_prefill_reference'], ['OUT[0:16777216]', 'OUT[16777216:19922944]'])
        self.assertEqual(names['moe_routing_reference'], ['OUT[:, 0]', 'OUT[:, 1]'])

        oracle = oracles['gdn_prefill_reference']
        output, state = np.ones((4096, 16, 128), 'float32'), np.ones((3, 16, 128, 128), 'float32')
        want = oracle.join(output, state)
        output[5, 6, 7] = 1.25
        state[2, 1, 0, 3] = 1.00001
        got = oracle.join(output, state)

        def text(expected, atol):
            printer = kernel.Printer()
            kernel.compare(printer, 'OUT', got, expected, atol, 0.0)
            return printer.text()
        said = text(want, 1e-3)
        self.assertIn("expect OUT: the task's OUT holds 2 parts, each compared in its own type\n"
                      'expect OUT[0:16777216] as bfloat16[4096, 16, 128]: MISMATCH: 1 of 8388608 elements differ', said)
        self.assertIn('  [5, 6, 7]: actual 1.25, expected 1\n', said)
        self.assertIn('expect OUT[16777216:19922944] as float32[3, 16, 128, 128]: MATCH: 0 of 786432', said)
        self.assertIn('  [2, 1, 0, 3]: actual 1.00001, expected 1', text(want, 0.0))
        self.assertIn(f'expect OUT: MISMATCH: ', text(want.astype('float32') + 0.5, 0.0))  # not the buffer's integers
        self.assertEqual([heading for heading, _ in kernel.previewed('OUT', got)],
                         ['OUT[0:16777216] as bfloat16[4096, 16, 128]', 'OUT[16777216:19922944] as float32[3, 16, 128, 128]'])
        self.assertEqual([heading for heading, _ in kernel.previewed('Y', got[:8])], ['Y'])

    def test_integer_inputs_that_only_the_fill_gave_are_named(self):
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_parts')
        params = [('Q', (4,), 'bfloat16'), ('LENS', (4,), 'int32'), ('CODES', (4,), 'uint8'), ('OUT', (4,), 'int32'), ('n', None, 'int32')]

        def said(params, values, fill, changed, given):
            bound = {name: kernel.to_storage(name, shape, dtype, fill if np.isfinite(fill) else 0, False) for name, shape, dtype in params}
            return kernel.uniform_integers(params, values, bound, changed, given)
        self.assertEqual(said(params, {}, 1.0, ['OUT'], '1'),
                         '  the kernel left the integer parameter LENS (int32) unchanged; every element is 1 (--fill 1)')
        self.assertIn('LENS (int32), OUT (int32) unchanged; every element is 0 (--fill nan)', said(params, {}, float('nan'), [], 'nan'))
        self.assertIsNone(said(params, {'LENS': 1}, 1.0, ['OUT'], '1'))
        # The value the kernel received, where the type does not hold the number.
        for fill, signed, unsigned in ((-1.0, -1, 2**32 - 1), (float(1 << 31), -2**31, 2**31)):
            self.assertEqual(said([('A', (4,), 'int32'), ('B', (4,), 'uint32')], {}, fill, [], 'F').splitlines(), [
                f'  the kernel left the integer parameter {name} unchanged; every element is {value} (--fill F)'
                for name, value in (('A (int32)', signed), ('B (uint32)', unsigned))])
        with np.errstate(invalid='ignore'):
            bound = kernel.to_storage('B', (37,), 'uint32', 3e10, False)
        text = kernel.uniform_integers([('B', (37,), 'uint32')], {}, {'B': bound}, [], '3e10')
        self.assertEqual({int(value) for value in text.split('every element is ')[1].split(' (')[0].split(' or ')}, set(bound.tolist()))
        self.assertIn('is 7 or 5 (', kernel.uniform_integers([('B', (3,), 'uint32')], {}, {'B': np.array([7, 7, 5], 'uint32')}, [], 'x'))

    def test_options_it_does_not_go_with(self):
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')
        for extra in (['--set', 'X=1'], ['--inputs', 'x.npz'], ['--fill', '1'], ['--raw', 'X']):
            with self.subTest(extra=extra):
                options = kernel.command_line().parse_args(['k.py', '--task-case', *extra])
                refused = kernel.check_arguments(options, signature=('k', []))
                self.assertIn(f'does not go with {extra[0]}', refused[0])

    def test_other_parameters_are_refused_before_a_request(self):
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')
        with mock.patch.object(sys, 'path', [str(BASE), *sys.path]):
            cases = importlib.import_module('public_case')
            entry = entry_of('silu_and_mul')
            buffers = cases.registry_buffers(entry, importlib.import_module(entry['oracle']['module'].removesuffix('.py')))
            params = [(name, shape, dtype) for name, shape, dtype, _ in buffers]
            options = kernel.command_line().parse_args(['k.py', '--task-case', '--show', 'nope'])
            with mock.patch.object(cases, 'task_entry', return_value=entry):
                self.assertIsNone(kernel.check_arguments(options, signature=('k', params)))  # left to the GPU machine
                text, code = kernel.check_arguments(options, signature=('k', params[1:]))
                self.assertIsNone(kernel.check_arguments(options))  # k.py does not load: the GPU machine says why
            self.assertEqual(code, 2)
            self.assertIn("--task-case: k does not have the task's parameters: it has 1 parameters, the task 2. The "
                          "task's, by position: X: bfloat16", text)
            with mock.patch.object(cases, 'task_entry', side_effect=RuntimeError('no task')):
                self.assertIsNone(kernel.check_arguments(options, signature=('k', params[1:])))

    def test_a_timed_run_without_inputs_takes_the_task_case(self):
        # MXFP8 quantization episodes 4 and 15: --bench on zeros said 10.9 and 6.9 us, evaluate 25.4 and 9.4 us.
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')
        with mock.patch.object(sys, 'path', [str(BASE), *sys.path]):
            cases = importlib.import_module('public_case')
            entry = entry_of('silu_and_mul')
            buffers = cases.registry_buffers(entry, importlib.import_module(entry['oracle']['module'].removesuffix('.py')))
            params = [(name, shape, dtype) for name, shape, dtype, _ in buffers]
            def check(*argv, params=params):
                return kernel.check_arguments(kernel.command_line().parse_args(['k.py', *argv]), signature=('k', params))
            takes = (kernel.TAKES_TASK_CASE, 0)
            with mock.patch.object(cases, 'task_entry', return_value=entry):
                for argv in (['--bench'], ['--profile'], ['--bench', '--profile', '--reps', '5', '--show', 'X']):
                    self.assertEqual(check(*argv), takes, argv)
                # No timing, inputs of the model's own (also a given --fill 0), or another kernel: as before.
                for argv in ([], ['--show', 'X[0]'], ['--bench', '--fill', '0'], ['--bench', '--fill=0'],
                             ['--bench', '--set', 'X=1'], ['--profile', '--fill', '1'], ['--bench', '--task-case']):
                    self.assertIsNone(check(*argv), argv)
                self.assertIsNone(check('--bench', params=params[1:]))
                self.assertIsNone(check('--bench', params=[('X', (4, 8), 'float32')]))
                self.assertEqual(check('--bench', '--reps', '0')[1], 2)
            with mock.patch.object(cases, 'task_entry', side_effect=RuntimeError('no task')):
                self.assertIsNone(check('--bench'))
        # The run that is sent gets the option; --check-args says so.
        for argv, sent in ((['k.py', '--bench'], ['k.py', '--bench', '--task-case']), (['k.py'], ['k.py'])):
            with mock.patch.object(kernel, 'check_arguments', return_value=takes if '--bench' in argv else None), \
                    mock.patch.object(kernel, 'channel_run', return_value=0) as channel:
                out = io.StringIO()
                self.assertEqual((kernel.main(argv, stdout=out), out.getvalue()), (0, ''))
                self.assertEqual(channel.call_args.args[0], sent)
                self.assertEqual(kernel.main([*argv, '--check-args'], stdout=out), 0)
                self.assertEqual(out.getvalue(), kernel.TAKES_TASK_CASE + '\n' if '--bench' in argv else '')
                channel.assert_called_once()

    def test_the_timing_line_names_the_filled_parameters(self):
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')
        params = [('X', (4, 8), 'float32'), ('Y', (4,), 'bfloat16'), ('I', (4,), 'int32'), ('n', None, 'int32')]
        for given, fill, text in (((), 0.0, ' X, Y, I and n were filled with 0.'),
                                  (('X', 'I', 'n'), 0.5, ' Y was filled with 0.5.'),
                                  (('n',), float('nan'), ' X and Y were filled with nan. I was filled with 0.'),
                                  (('X', 'Y', 'I', 'n'), 0.0, '')):
            self.assertEqual(kernel.filled(params, dict.fromkeys(given), fill), text)

    def test_the_case_is_made_with_the_compile_and_read_by_the_run(self):
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')
        params = [['X', [2, 4], 'bfloat16'], ['Y', [3], 'float32'], ['n', None, 'int32']]
        values = {'n': np.asarray(7, np.int32), 'Y': np.array([0.0, -0.0, np.nan], np.float32),
                  'X': kernel.from_storage((2, 4), 'bfloat16', np.arange(8, dtype=np.uint16).reshape(2, 4))}
        with tempfile.TemporaryDirectory() as directory:
            kernel.keep_task_case(directory, params, values)
            found = kernel.kept_task_case(directory, params)
        self.assertEqual(list(found), ['X', 'Y', 'n'])
        for name, value in values.items():
            self.assertEqual((found[name].dtype, found[name].shape, found[name].tobytes()),
                             (value.dtype, value.shape, value.tobytes()))

    @GPU_MACHINE
    def test_the_case_stage_makes_the_values_without_the_kernel(self):
        from .gpu_run import case_files
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(sys, 'path', [str(BASE), *sys.path]):
            directory = Path(directory)
            (directory / 'trusted').mkdir()
            for name, text in {**case_files('silu_and_mul'), 'run_kernel.py': (BASE / 'run_kernel.py').read_text()}.items():
                (directory / 'trusted' / name).write_text(text)
            case = importlib.import_module('public_case').registry_case(entry_of('silu_and_mul'))
            params = [[name, list(shape), dtype] for name, shape, dtype, _ in case.buffers]
            for given, code in ((params, 0), (params[1:], 2)):
                (directory / 'kernel.json').write_text(json.dumps({'entry': 'k', 'parameters': given}))
                done = subprocess.run([sys.executable, str(directory / 'trusted/run_kernel.py'), '--stage', 'case', '--compiled',
                                       str(directory), '--out', str(directory / f'out{code}'), '-', '--task-case'],
                                      capture_output=True, text=True, cwd=directory)
                self.assertEqual(done.returncode, code, done.stdout + done.stderr)
            self.assertIn("k does not have the task's parameters", done.stdout)
            for name, value in kernel.kept_task_case(directory / 'out0', params).items():
                self.assertEqual(value.tobytes(), case.before[name].tobytes())

    def test_the_run_stage_times_the_kept_values(self):
        # The run reads the compile's values, never public_case; only a run with --out leaves outputs to compare.
        kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')
        params = [['X', [4], 'float32'], ['Y', [4], 'float32']]
        values = {'X': np.arange(4, dtype=np.float32), 'Y': np.ones(4, np.float32)}
        for out in (True, False):
            with self.subTest(out=out), tempfile.TemporaryDirectory() as directory:
                (Path(directory) / 'kernel.json').write_text(json.dumps({'entry': 'k', 'parameters': params}))
                kernel.keep_task_case(directory, params, values)
                launched = []
                def gpu_stage(options, entry, params, host, given, printer):
                    launched.append({name: np.asarray(value).tolist() for name, value in given.items()})
                    return None, None, {**given, 'Y': given['X'] * 2}, ['Y']
                argv = ['--stage', 'run', '--compiled', directory, 'k.py', '--task-case', '--bench', '--profile',
                        '--expect', 'Y=X*2', '--show', 'Y.sum()', '--save', directory + '/o.npz',
                        *(['--out', directory + '/case'] if out else [])]
                said = io.StringIO()
                with mock.patch.multiple(kernel, gpu_stage=gpu_stage, bench=mock.DEFAULT, profile=mock.DEFAULT,
                                         open_task_case=mock.DEFAULT, _mark=mock.DEFAULT) as mocks:
                    self.assertEqual(kernel.main(argv, stdout=said), 0)
                # Without a compare stage the run evaluates --expect and --show itself, and says what it did not compare.
                for text in (kernel.CASE_NOT_COMPARED, 'expect Y: MATCH: 0 of 4', 'Y.sum() =\n12.'):
                    self.assertEqual(text in said.getvalue(), not out, said.getvalue())
                self.assertEqual(launched, [{'X': [0, 1, 2, 3], 'Y': [1, 1, 1, 1]}])
                mocks['bench'].assert_called_once()
                mocks['profile'].assert_called_once()
                mocks['open_task_case'].assert_not_called()
                self.assertEqual((Path(directory) / 'case/outputs.npz').is_file(), out)

    def test_an_input_that_does_not_fit_ends_the_run_before_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            compiled = Path(directory) / 'compiled'
            compiled.mkdir()
            (compiled / 'kernel.json').write_text(json.dumps({'entry': 'k', 'parameters': [['X', [4, 8], 'float32']]}))
            for value, error in (('np.ones((8, 4))', 'is declared float32[4, 8]; the value given has shape (8, 4)'),
                                 ("np.array(['a'])", 'holds no numbers')):
                done = subprocess.run([sys.executable, str(BASE / 'run_kernel.py'), '--stage', 'run', '--wait-go',
                                       '--compiled', str(compiled), 'k.py', '--set', f'X={value}'],
                                      stdin=subprocess.DEVNULL, capture_output=True, text=True, cwd=directory)
                self.assertEqual((done.returncode, done.stdout.count('\n')), (2, 1), done.stdout + done.stderr)
                self.assertTrue(done.stdout.startswith('run_kernel: Parameter X'), done.stdout)
                self.assertIn(error, done.stdout)

    @GPU_MACHINE
    def test_without_the_cases_files_it_is_refused_before_the_kernel_is_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'run_kernel.py').write_text((BASE / 'run_kernel.py').read_text())
            done = subprocess.run([sys.executable, 'run_kernel.py', '--stage', 'compile', 'missing.py', '--task-case'],
                                  capture_output=True, text=True, cwd=directory)
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("--task-case works only in a task's workspace", done.stdout)


class RequestTests(unittest.TestCase):
    def setUp(self):
        from . import gpu_run
        self.gpu_run = gpu_run

    def program(self, args, **options):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.gpu_run.GpuRunner('http://127.0.0.1:1', directory, **options)
            with mock.patch.object(runner, 'execute', return_value=({}, {})) as execute:
                runner.request({'k.py': b'k'}, args, None)
        ops = execute.call_args.args[0].instructions
        functions = {op['id']: op for op in ops if op['op'] == 'get_function'}
        return ops, [(functions[op['fn']['$ref']]['name'], functions[op['fn']['$ref']].get('cpu_only', False), op['args'])
                     for op in ops if op['op'] == 'run']

    def test_only_a_task_case_request_brings_the_case(self):
        # --show is evaluated after the lease, by the same function and without the case.
        for args, after in ((['/work/k.py'], []), (['/work/k.py', '--show', 'task-case', '--save', 'x'], [('compare_case', True)])):
            ops, runs = self.program(args, task='silu_and_mul')
            self.assertEqual(ops, self.program(args)[0])  # as for a runner that knows no task
            self.assertEqual([run[:2] for run in runs], [('compile_user', True), ('run_user', False), *after])
            self.assertEqual(runs[0][2][1].get('shown_later', False), bool(after))
            self.assertEqual(set(runs[0][2][0]), set(self.gpu_run.TRUSTED))
            self.assertNotIn('task_case', runs[0][2][1])
        ops, runs = self.program(['/work/k.py', '--task-case'], task='silu_and_mul')
        self.assertEqual([run[:2] for run in runs], [('compile_user', True), ('run_user', False), ('compare_case', True)])
        self.assertTrue(runs[0][2][1]['task_case'])
        self.assertEqual([op['key'] for op in ops if op['op'] == 'return'], ['run', 'rendered'])
        returned = next(i for i, op in enumerate(ops) if op['op'] == 'return')
        self.assertEqual(ops[returned + 1]['op'], 'get_function')  # the launch's result is returned first

    def test_a_profiled_run_kernel_with_the_task_case_brings_the_case(self):
        run = ['python', '/workspace/.tirx/run_kernel.py', 'k.py']
        requests = {'kcoral_ncu': {'application': run, 'ncu_args': [], 'export': 'r', 'force_overwrite': False},
                    'kcoral_nsys': {'application': run, 'nsys_args': [], 'export': 'r', 'force_overwrite': False},
                    'kcoral_compute_sanitizer': {'arguments': run, 'fetch': []}, 'kcoral_iket': {'arguments': run}}
        for tool, fields in requests.items():
            for case in (False, True):
                with self.subTest(tool=tool, case=case), tempfile.TemporaryDirectory() as directory:
                    key = 'application' if 'application' in fields else 'arguments'
                    request = {'tool': tool, 'env': {}, **fields, key: run + ['--task-case'] * case}
                    runner = self.gpu_run.GpuRunner('http://127.0.0.1:1', directory, task='silu_and_mul')
                    with mock.patch.object(runner, 'execute', return_value=({}, {})) as execute:
                        runner.tool_request(request, b'')
                    self.assertEqual(execute.call_args.args[1], 300 + 120 * case)
                    runs = [op['args'] for op in execute.call_args.args[0].instructions if op['op'] == 'run']
                    self.assertEqual(set(runs[0][0]), set(self.gpu_run.TRUSTED) | (set(runner.case) if case else set()))

    def test_the_case_is_only_what_the_tasks_sandbox_shows(self):
        for task, shape in [*SHAPES, ('gemm', None)]:
            with self.subTest(task=task, shape=shape):
                files = self.gpu_run.case_files(task, shape)
                entry = json.loads(files.pop('public_case.json'))
                mounted = {Path(path).name: source.read_text() for path, source in {
                    **task_registry.task_mounts(task, shape), '/opt/public_case.py': BASE / 'public_case.py'}.items() if path.count('/') == 2}
                self.assertLessEqual(files.items(), mounted.items())
                self.assertEqual(set(entry), {'name', 'parameters', 'oracle'})
                if task in REGISTRY_TASKS:
                    self.assertIn(entry['oracle']['module'], files)

    def test_a_case_that_is_not_made_is_not_the_kernels_failure_and_not_counted(self):
        import asyncio
        for long, how in ((True, 'took too long and was stopped'), (False, 'failed')):
            outcome = {'step': 'case', 'too_long': long, 'exit_code': None, 'timed_out': long, 'stdout': '', 'stderr': ''}
            async def attempts(call, record, outcome=outcome):
                return dict(outcome), {'status': 'COMPLETED'}
            with tempfile.TemporaryDirectory() as directory:
                runner = self.gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=5, task='silu_and_mul')
                with mock.patch.object(runner, '_attempts', attempts), mock.patch('builtins.print'):
                    results = [asyncio.run(runner._run(['k.py', '--bench', '--task-case'], {}, None, None, 'x'))[0],
                               asyncio.run(runner._tool('kcoral_ncu', [], {'export': '/workspace/r'}, b''))[0]]
                self.assertEqual(runner.used, 0)
            for tool, result in zip(('run_kernel', 'kcoral_ncu'), results):
                self.assertTrue(result['output'].startswith(f'{tool}: making the task case {how}. This says nothing about '
                                                            'the kernel'), result['output'])
                self.assertEqual(result['exit_code'], 1)

    def test_the_outcome_joins_the_launch_and_the_comparison(self):
        describe = lambda **more: self.gpu_run.GpuRunner.describe(types.SimpleNamespace(limit=40), {
            'exit_code': 0, 'stdout': 'ran k once\n', 'stderr': '', 'step': 'run', **more}, {'status': 'COMPLETED'}, 1)
        head = '[GPU runs used: 1 of 40; 39 left]\nran k once'
        self.assertEqual(describe(), (head, 0))
        self.assertEqual(describe(task_case=True, case={'exit_code': 0, 'stdout': 'task case x: MATCH\n', 'stderr': ''}),
                         (head + '\ntask case x: MATCH', 0))
        self.assertEqual(describe(task_case=True, case={'exit_code': 2, 'stdout': 'run_kernel: bad', 'stderr': 'w'}),
                         (head + '\nrun_kernel: bad', 2))
        crashed = self.gpu_run.GpuRunner.describe(types.SimpleNamespace(limit=40), {
            'exit_code': 139, 'stdout': '', 'stderr': '', 'step': 'run'}, {'status': 'COMPLETED'}, 1)
        self.assertIn('the GPU launch process ended with SIGSEGV', crashed[0])
        self.assertNotIn(self.gpu_run.NOT_COMPARED, crashed[0])
        for lost in ({}, {'case': {'exit_code': None, 'timed_out': True}}, {'case_error': 'x'}):
            self.assertEqual(describe(task_case=True, **lost), (head + '\n' + self.gpu_run.NOT_COMPARED, 0))

    def test_a_lost_comparison_names_the_options_it_left_unevaluated(self):
        import asyncio
        async def attempts(call, record):
            return {'exit_code': 0, 'stdout': 'ran k once\n', 'stderr': '', 'step': 'run', 'task_case': True}, {'status': 'COMPLETED'}
        for options, said in (([], ''), (['--expect', 'Y=X'], ' --expect was not evaluated.'),
                              (['--show=Y', '--expect', 'Y=X'], ' --expect and --show were not evaluated.'),
                              (['--save-only', 'Y', '--show', 'Y', '--expect=Y=X'],
                               ' --expect, --show and --save-only were not evaluated.')):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                runner = self.gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=5, task='silu_and_mul')
                with mock.patch.object(runner, '_attempts', attempts):
                    result = asyncio.run(runner._run(['k.py', '--task-case', *options], {}, None, None, 'x'))[0]
                self.assertTrue(result['output'].endswith(self.gpu_run.NOT_COMPARED + said), result['output'])
                self.assertEqual(result['exit_code'], 0)


class RemoteRunnerTests(unittest.TestCase):
    def setUp(self):
        self.runner = load(BASE / 'remote_runner.py', 'remote_runner_under_test')

    def test_the_trusted_files_a_request_may_bring(self):
        class Box(Exception):
            pass
        tvm = types.SimpleNamespace(__file__='/x/tvm_tirx/__init__.py', base=types.SimpleNamespace(
            _LOADED_LIBS={'tvm_tirx_compiler': types.SimpleNamespace(_name='/x/lib.so')}))
        base, extra = dict.fromkeys(self.runner.TRUSTED, ''), {'public_case.py': '', 'oracle.py': ''}
        modules = {'tvm_tirx': tvm, 'tvm_tirx.base': tvm.base,
                   'kcoral.support.sandbox': types.SimpleNamespace(Sandbox=mock.Mock(side_effect=Box))}
        with mock.patch.dict(sys.modules, modules):
            for trusted, error in ((base, Box), ({**base, **extra}, Box), ({**base, 'oracle.py': ''}, ValueError),
                                   (extra, ValueError), ({**base, **extra, '../x.py': ''}, ValueError)):
                with self.subTest(trusted=list(trusted)), self.assertRaises(error):
                    self.runner._command(trusted, {}, [], gpu=False)

    def test_the_compiles_files_are_kept_only_when_regular(self):
        with tempfile.TemporaryDirectory() as directory:
            box = types.SimpleNamespace(workspace=Path(directory))
            (box.workspace / '.compiled').mkdir()
            for name in ('kernel.so', 'kernel.json'):
                (box.workspace / '.compiled' / name).write_bytes(name.encode())
            names = lambda kept: sorted(path.name for path in kept.iterdir())
            with mock.patch.object(tempfile, 'tempdir', directory):
                self.assertEqual(names(self.runner._keep_compiled(box)), ['kernel.json', 'kernel.so'])
                library = box.workspace / '.compiled/kernel.so'
                library.unlink()
                library.symlink_to('/etc/hostname')
                before = set(Path(directory).iterdir())
                with self.assertRaises(OSError):
                    self.runner._keep_compiled(box)
                self.assertEqual(set(Path(directory).iterdir()), before)  # nothing left behind
        from .gpu_run import CASE_SECONDS
        self.assertEqual(self.runner.CASE_SECONDS, CASE_SECONDS)
        self.assertEqual(self.runner.TASK_CASE_VALUES, load(BASE / 'run_kernel.py', 'run_kernel_under_test').TASK_CASE_VALUES)

    def make_case(self, **outcome):
        """(_make_case's answer, whether the values were kept, the sandbox's arguments) for a case stage's outcome."""
        with tempfile.TemporaryDirectory() as directory:
            box = types.SimpleNamespace(workspace=Path(directory, 'box'), close=mock.Mock())
            (box.workspace / '.compiled').mkdir(parents=True)
            (box.workspace / '.compiled' / self.runner.TASK_CASE_VALUES).write_bytes(b'npz')
            artifacts = Path(directory, 'artifacts')
            artifacts.mkdir()
            outcome = {'exit_code': 0, 'timed_out': False, 'stdout': '', 'stderr': '', **outcome}
            with mock.patch.object(self.runner, '_launch', return_value=(outcome, box)) as launch:
                found = self.runner._make_case({'t': ''}, artifacts)
            box.close.assert_called_once()
            return found, (artifacts / self.runner.TASK_CASE_VALUES).is_file(), launch.call_args

    def test_the_case_is_made_apart_from_the_compile(self):
        found, kept, call = self.make_case()
        self.assertEqual((found, kept), (None, True))
        self.assertEqual((call.args[1], call.args[2][:2]), ({}, ['--stage', 'case']))  # none of the model's files
        self.assertEqual((call.kwargs['timeout'], call.kwargs['gpu']), (self.runner.CASE_SECONDS, False))
        for outcome, step, long in (({'exit_code': None, 'timed_out': True}, 'case', True), ({'exit_code': 152}, 'case', True),
                                    ({'exit_code': 137}, 'case', True), ({'exit_code': 1}, 'case', False),
                                    ({'exit_code': 2, 'stdout': 'run_kernel: --task-case: x'}, 'run', None)):
            found, kept, _ = self.make_case(**outcome)
            self.assertEqual((found['step'], found.get('too_long'), kept), (step, long, False), outcome)

    def test_a_case_that_is_not_made_ends_the_request_before_the_run_sandbox(self):
        failed = {'exit_code': None, 'timed_out': True, 'step': 'case', 'too_long': True, 'stdout': '', 'stderr': ''}
        with tempfile.TemporaryDirectory() as directory:
            def keep(box):
                kept = Path(tempfile.mkdtemp(dir=directory))
                (kept / 'kernel.so').write_bytes(b'so')
                return kept
            box = mock.Mock()
            with mock.patch.multiple(self.runner, _launch=mock.Mock(return_value=({'exit_code': 0, 'stdout': ''}, box)),
                                     _keep_compiled=keep, _make_case=mock.Mock(return_value=failed),
                                     _command=mock.DEFAULT, _user_files=mock.Mock(return_value={}),
                                     _tirx_files=mock.Mock(return_value=({}, None)),
                                     _application=mock.Mock(return_value=[sys.executable, 'run_kernel.py', 'k.py',
                                                                          '--task-case'])) as mocks:
                prepared = self.runner.compile_user({}, {'files': {}, 'task_case': True}, ['k.py', '--task-case'])
                self.assertEqual(prepared.result, failed)
                program, artifacts, outcome = self.runner._run_kernel_application({}, {'k.py': b''}, [])
                self.assertEqual((program, artifacts, outcome['step'], outcome['returncode']), (None, None, 'case', 1))
                mocks['_command'].assert_not_called()
                self.runner._make_case.reset_mock()
                self.runner._application.return_value = [sys.executable, 'run_kernel.py', 'k.py']
                self.assertIsNone(self.runner._run_kernel_application({}, {'k.py': b''}, [])[2])
                self.runner._make_case.assert_not_called()
            self.assertEqual(len(list(Path(directory).iterdir())), 1)  # only the last call's, which goes on to run

    def run_user(self, code, outputs=None, limit=1000):
        """(result, prepared) of run_user on a --task-case run that ended with `code` (None: a timeout)."""
        def communicate(timeout=None):
            if code is None and timeout is not None:
                raise subprocess.TimeoutExpired('run', timeout)
            return b'ran k once\n', b''
        prepared = self.runner._Prepared()
        prepared.compile = {'exit_code': 0}
        prepared.beside = {'ref.py': b'the model\'s'}
        prepared.proc = mock.Mock(returncode=code, communicate=communicate)
        with tempfile.TemporaryDirectory() as directory:
            workspace, artifacts = Path(directory, 'box'), Path(directory, 'artifacts')
            (workspace / self.runner.CASE).mkdir(parents=True)
            artifacts.mkdir()
            (artifacts / 'kernel.json').write_bytes(b'{}')
            if outputs is not None:
                (workspace / self.runner.CASE / 'outputs.npz').write_bytes(outputs)
            prepared.box, prepared.artifacts = mock.Mock(workspace=workspace), artifacts
            with mock.patch.object(tempfile, 'gettempdir', return_value=directory), \
                    mock.patch.object(self.runner, '_device_uuid', return_value='u'), \
                    mock.patch.object(self.runner, 'CASE_LIMIT', limit), \
                    mock.patch.object(self.runner, '_canary', return_value={'ok': True}):
                return self.runner.run_user(prepared, {}, {'files': {}, 'task_case': True}, []), prepared

    def test_the_launch_keeps_its_outputs_only_when_it_finished(self):
        result, prepared = self.run_user(0, b'npz')
        self.assertTrue(result['task_case'])
        self.assertEqual(prepared.case, {'.case/outputs.npz': b'npz', '.case/kernel.json': b'{}', 'ref.py': b'the model\'s'})
        for outputs in (None, b'x' * 1001):  # missing, or over the limit: described as not compared
            result, prepared = self.run_user(0, outputs)
            self.assertEqual((result['task_case'], prepared.case), (True, None))
            self.assertEqual(self.runner.compare_case({}, prepared, []), {})
        for code in (139, 1, None):  # a crash, an error, a timeout: the launch's own outcome
            result, prepared = self.run_user(code, b'npz')
            self.assertEqual((result['exit_code'], result['timed_out']), (code, code is None))
            self.assertEqual(('task_case' in result, prepared.case), (False, None))
            self.assertEqual(self.runner.compare_case({}, prepared, []), {})

    def test_the_comparison_runs_without_the_gpu_and_never_raises(self):
        prepared = self.runner._Prepared()
        self.assertEqual(self.runner.compare_case({}, prepared, []), {})  # nothing launched
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, self.runner.ARRAYS).parent.mkdir()
            Path(directory, self.runner.ARRAYS).write_bytes(b'npz')
            box = types.SimpleNamespace(workspace=Path(directory), close=mock.Mock())
            prepared.case = {'.case/outputs.npz': b'o', '.case/kernel.json': b'{}'}
            with mock.patch.object(self.runner, '_launch', return_value=({'exit_code': 0}, box)) as launch:
                found = self.runner.compare_case({'t': ''}, prepared, ['k.py', '--task-case'])
        self.assertEqual((found['case'], found['arrays']), ({'exit_code': 0}, 'bnB6'))
        self.assertEqual(launch.call_args.args[1:], ({'.case/outputs.npz': b'o', '.case/kernel.json': b'{}'}, [
            '--stage', 'compare', '--compiled', '/work/.case', 'k.py', '--task-case']))
        self.assertFalse(launch.call_args.kwargs['gpu'])
        box.close.assert_called_once()
        self.assertIsNone(prepared.case)
        prepared.case = {}
        with mock.patch.object(self.runner, '_launch', side_effect=OSError('full')):
            self.assertEqual(self.runner.compare_case({}, prepared, [])['case_error'], 'OSError: full')


if __name__ == '__main__':
    unittest.main()
