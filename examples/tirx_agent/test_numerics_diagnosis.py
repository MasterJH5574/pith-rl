"""The `diagnosis` a failed GDN/KDA case reports: where the kernel's values are wrong (tiny tensors)."""
from pathlib import Path
import importlib
import sys
import unittest
from unittest import mock

import numpy as np

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
sys.path.insert(0, str(BASE))
common = importlib.import_module('oracle_common')


class HelperTests(unittest.TestCase):
    def test_index_ranges(self):
        self.assertEqual(common.index_ranges([0, 1, 2, 3], 4), 'all')
        self.assertEqual(common.index_ranges([3], 16), '3')
        self.assertEqual(common.index_ranges([8, 9, 10, 11, 12, 13, 14, 15], 16), '8-15')
        self.assertEqual(common.index_ranges(list(range(0, 128, 2)), 128), '0-126 step 2')
        self.assertEqual(common.index_ranges([1, 4, 5, 6, 9], 16), '1, 4-6, 9')
        self.assertEqual(common.index_ranges([0, 2, 3, 5, 7, 8, 10, 12, 14, 16, 18, 19], 32),
                         '0, 2-3, 5, 7-8, 10, 12, 14, 16, ... (9 ranges)')

    def test_unchanged_compares_bits(self):
        before = np.array([np.nan, 1.0, 2.0], dtype='float32')
        after = before.copy()
        after[1] = 1.5
        after.view('uint32')[0] = 0x7fffffff  # a computed NaN (CUDA's pattern) counts as written
        self.assertEqual(common.unchanged(after, before).tolist(), [False, False, True])

    def test_first_true_scans_in_row_major_order(self):
        mask = np.zeros((3, 5), dtype=bool)
        mask[2, 1] = mask[0, 4] = mask[1, 0] = mask[2, 4] = True
        self.assertEqual(common.first_true(mask, 3, chunk=4), [(0, 4), (1, 0), (2, 1)])
        self.assertEqual(common.first_true(np.zeros(4, dtype=bool), 3), [])

    def test_tensor_entry(self):
        shape = (2, 4, 3)
        expected = np.arange(24, dtype='float64').reshape(shape)
        got = expected.copy()
        got[:, 2:, :] += 1.0          # axis 1 indices 2-3 wrong everywhere
        got[1, 0, 1] = np.nan          # one non-finite element
        allowed = np.full(shape, 0.25)
        allowed[0, 3, 2] = 0.125       # the largest error-to-allowed ratio
        ok = np.isfinite(got) & (np.abs(got - expected) <= allowed)
        same = np.zeros(shape, dtype=bool)
        same[1, 0, 1] = True
        entry = common.diagnose_tensor('output', ('n', 'h', 'v'), got, expected, allowed, ok, same)
        self.assertEqual(entry['failed'], 13)
        self.assertEqual(entry['elements'], 24)
        self.assertEqual(entry['non_finite'], 1)
        self.assertEqual(entry['unchanged_since_launch'], 1)
        self.assertEqual(entry['failing_indices'], {'n': {'some_fail': 'all'},
                                                   'h': {'all_fail': '2-3', 'some_fail': '0', 'pass': '1'},
                                                   'v': {'some_fail': 'all'}})
        self.assertEqual(entry['worst'], {'index': [0, 3, 2], 'got': 12.0, 'expected': 11.0, 'allowed_error': 0.125})
        self.assertEqual([e['index'] for e in entry['first_failures']], [[0, 2, 0], [0, 2, 1], [0, 2, 2]])
        self.assertIsNone(common.diagnose_tensor('state', ('n',), expected[0, 0], expected[0, 0], allowed[0, 0],
                                                 np.ones(3, dtype=bool), np.zeros(3, dtype=bool)))

    def test_only_non_finite_failures_have_no_worst(self):
        got = np.full((2, 2), np.nan)
        entry = common.diagnose_tensor('output', ('n', 'v'), got, np.zeros((2, 2)), np.ones((2, 2)),
                                       np.zeros((2, 2), dtype=bool), np.ones((2, 2), dtype=bool))
        self.assertNotIn('worst', entry)
        self.assertEqual(entry['first_failures'][0], {'index': [0, 0], 'got': 'nan', 'expected': 0.0})
        self.assertEqual(entry['failing_indices'], {'n': {'all_fail': 'all'}, 'v': {'all_fail': 'all'}})


class DecodeAssessTests(unittest.TestCase):
    """kda_decode's and gdn_decode's assess() on a shrunken S [N, H, D, D + 4] (N = H = 2, D = 4)."""

    def check(self, module_name):
        oracle = importlib.import_module(module_name)
        n, h, d = 2, 2, 4
        rng = np.random.default_rng(0)
        before = {'Q': np.zeros(3, dtype='float32'),
                  'S': rng.normal(size=(n, h, d, d + 4)).astype('float32')}
        before['S'][..., d] = np.nan
        state = before['S'][..., :d].astype('float64') * 0.5
        output = np.arange(n * h * d, dtype='float64').reshape(n, h, d)
        zeros = np.zeros_like
        expected = {'state': state, 'output': output, 'state_bound': zeros(state), 'output_bound': zeros(output),
                    'state_flush': zeros(state), 'output_flush': zeros(output)}
        after = {name: value.copy() for name, value in before.items()}
        after['S'][..., :d] = state
        after['S'][:, 0, :, d] = output[:, 0]          # head 1's outputs are never written
        after['S'][1, 0, 2, 1] += 1.0                  # one wrong state element
        with mock.patch.multiple(oracle, D=d, OUT=d, INPUTS=('Q',)):
            report = oracle.assess(before, after, expected)
            self.assertFalse(report['ok'])
            tensors = {entry['tensor']: entry for entry in report['diagnosis']['tensors']}
            self.assertEqual(tensors['output']['axes'], ['n', 'h', 'v'])
            self.assertEqual(tensors['output']['failed'], n * d)
            self.assertEqual(tensors['output']['unchanged_since_launch'], n * d)
            self.assertEqual(tensors['output']['failing_indices']['h'], {'all_fail': '1', 'pass': '0'})
            self.assertEqual(tensors['state']['axes'], ['n', 'h', 'v', 'k'])
            self.assertEqual(tensors['state']['failed'], 1)
            self.assertEqual(tensors['state']['worst']['index'], [1, 0, 2, 1])
            self.assertNotIn('changed_inputs', report['diagnosis'])
            after['Q'][0] = 1.0
            self.assertEqual(oracle.assess(before, after, expected)['diagnosis']['changed_inputs'], ['Q'])
            after['S'][..., :d] = state
            after['S'][:, 1, :, d] = output[:, 1]
            after['Q'][0] = 0.0
            passed = oracle.assess(before, after, expected)
            self.assertTrue(passed['ok'])
            self.assertNotIn('diagnosis', passed)

    def test_kda_decode(self):
        self.check('kda_decode_reference')

    def test_gdn_decode(self):
        self.check('gdn_decode_reference')


if __name__ == '__main__':
    unittest.main()
