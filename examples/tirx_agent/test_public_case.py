"""public_case.py: where a kernel's outputs differ from the task's public NumSim case, in numsim's report."""
import importlib
import json
import sys
import unittest
from unittest import mock

import numpy as np

from . import task_registry
from .test_registry_sandbox import BASE, REGISTRY_TASKS, FakeFunc, HarnessCheckRegistryTests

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
        out = HarnessCheckRegistryTests.correct(oracle, func, inputs, written)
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
                    self.assertFalse(report['ok'])
                    self.assertNotIn('mismatches_unavailable', report)
                    self.check(plain, report, case, output, set(at.tolist()))

    def check(self, plain, report, case, output, at):
        """The verdict is unchanged; the detail counts what it counts, bounded, at the corrupted places."""
        mismatches = report.pop('mismatches')
        self.assertEqual(repr(report), repr(plain))
        self.assertTrue(mismatches)
        self.assertLess(len(json.dumps(mismatches)), 6000)
        if 'failed_scales' in plain:
            counts = {part['output'].split()[0]: part['failed'] for part in mismatches}
            self.assertEqual(counts.get('codes', 0), plain['failed_elements'])
            self.assertEqual(counts.get('scales', 0), plain['failed_scales'])
        else:
            self.assertEqual(sum(part['failed'] for part in mismatches), plain['failed_elements'])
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

    def test_gemm_and_attention(self):
        gemm = self.cases.gemm_case(['A', 'B', 'C'], 64)
        a, b = (gemm.before[name].astype('float32') for name in 'AB')
        attention = self.cases.attention_case(['Q', 'K', 'V', 'O'])
        ref = importlib.import_module('attention_reference')
        for case, output, good in ((gemm, 'C', a @ b.T), (attention, 'O', ref.reference(
                *(attention.before[name].astype('float32') for name in 'QKV')))):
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
                self.assertEqual(case.report({})['mismatches'][0]['failed'], good.size)  # never written: NaN

    def test_a_changed_input_is_shown_and_a_failing_description_keeps_the_verdict(self):
        case = self.cases.registry_case(entry_of('silu_and_mul'))
        name = next(name for name, _, _, role in case.buffers if role == 'input')
        report = case.report({name: corrupted(case.before[name], [5])})
        self.assertIn(f'{name} (input, must not change)', [part['output'] for part in report['mismatches']])
        with mock.patch.object(self.cases, 'difference', side_effect=ValueError('x')):
            report = case.report({})
        self.assertEqual((report['ok'], report['mismatches_unavailable']), (False, 'ValueError: x'))
        self.assertNotIn('mismatches', report)

    def test_a_kernel_must_have_the_tasks_parameters(self):
        case = self.cases.gemm_case(['A', 'B', 'C'], 16)
        params = [(name, (16, 16), 'bfloat16') for name in 'ABC']
        self.assertEqual(case.values('k', params)['A'].shape, (16, 16))
        self.assertFalse(np.shares_memory(case.values('k', params)['C'], case.before['C']))  # numsim writes to its arrays
        self.assertEqual(case.values('k', [('A', (256,), 'bfloat16'), *params[1:]])['A'].shape, (256,))
        for bad in (params[:2], [('A', (16, 16), 'float32'), *params[1:]], [('A', (8, 32), 'bfloat16'), *params[1:]],
                    [('X', (16, 16), 'bfloat16'), *params[1:]], [('A', None, 'bfloat16'), *params[1:]]):
            with self.subTest(bad=bad), self.assertRaisesRegex(self.cases.CaseError, 'task\'s parameters: A: bfloat16'):
                case.values('k', bad)


if __name__ == '__main__':
    unittest.main()
