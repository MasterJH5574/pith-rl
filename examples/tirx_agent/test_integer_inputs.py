"""The integer inputs of the registry tasks follow their contracts (setup/tirx-b200/*_reference.py docstrings).

synccheck and racecheck run every kernel on them (harness_check.control_input_runs), and an offset that
decreases or a page out of range would make a correct kernel fail. They come from each task's own case
generator, never from arbitrary random numbers. The rules are written out here again, not taken from the
oracles, and the awkward legal values must stay among the cases: the GPU evaluation relies on them.
"""
import contextlib
import importlib
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

from . import task_registry

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
SEEDS = range(4)


def offsets(values, count, total):
    """A cumulative-length array: count + 1 offsets from 0 to total that never decrease."""
    values = np.asarray(values)
    assert values.dtype == np.int32 and values.shape == (count + 1,), values
    assert values[0] == 0 and values[-1] == total, values
    assert (np.diff(values.astype('int64')) >= 0).all(), values
    return np.diff(values)


def segment_groups(inputs):
    """grouped_gemm: M_INDPTR, the rows of each of 4 groups."""
    return offsets(inputs['M_INDPTR'], 4, 4096)


def mxfp8_segment_groups(inputs):
    """grouped_mxfp8_gemm: the same over 2048 rows."""
    return offsets(inputs['M_INDPTR'], 4, 2048)


def block_groups(inputs):
    """grouped_fp8_gemm: M_INDICES, per 128-row block the rows of one group and then only padding (-1)."""
    values = np.asarray(inputs['M_INDICES'])
    assert values.dtype == np.int32 and values.shape == (16384,)
    assert values.min() >= -1 and values.max() < 4
    counts = []
    for block in values.reshape(-1, 128):
        rows = int((block != -1).sum())
        assert (block[:rows] == block[0]).all() and (block[rows:] == -1).all(), block
        counts.append((int(block[0]), rows))
    return counts


def pages(inputs):
    """paged_gqa_decode (and _fp8kv), mla_decode: KV_LEN in [256, 4096], at most 32768 in all; PAGE_TABLE a distinct page in [0, 576) for
    each of the ceil(KV_LEN / 64) used slots, and -1 after them."""
    lengths, table = np.asarray(inputs['KV_LEN']), np.asarray(inputs['PAGE_TABLE'])
    assert lengths.dtype == table.dtype == np.int32 and lengths.shape == (16,) and table.shape == (16, 64)
    assert lengths.min() >= 256 and lengths.max() <= 4096 and lengths.sum() <= 32768, lengths
    used = []
    for length, row in zip(lengths, table):
        count = -(-int(length) // 64)
        assert (row[count:] == -1).all(), row
        used += row[:count].tolist()
    assert min(used) >= 0 and max(used) < 576 and len(set(used)) == len(used)
    return lengths


def sequences(inputs):
    """gdn_prefill, kda_prefill: CU_SEQLENS, which the contract fixes."""
    offsets(inputs['CU_SEQLENS'], 3, 4096)
    assert inputs['CU_SEQLENS'].tolist() == [0, 1000, 3048, 4096]
    return np.diff(inputs['CU_SEQLENS'])


def varlen_sequences(inputs):
    """gqa_varlen_prefill: CU_SEQLENS, 7 sequences of 2048 rows in all."""
    return offsets(inputs['CU_SEQLENS'], 7, 2048)


def appended_tokens(inputs):
    """rope_kv_append: OFFSETS, 32 runs of new tokens that end at 8192 at most (padding follows); POS, no sequence
    past 4096 positions; PAGE_TABLE, a distinct page in [0, 512) for each page a sequence then uses, and -1 after
    them."""
    ends, table = np.asarray(inputs['OFFSETS']), np.asarray(inputs['PAGE_TABLE'])
    start = np.asarray(inputs['POS'])
    new = offsets(ends, 32, ends[-1])
    assert ends[-1] <= 8192 and start.dtype == table.dtype == np.int32
    assert start.shape == (32,) and table.shape == (32, 64)
    assert start.min() >= 0 and (start + new).max() <= 4096
    used = []
    for length, row in zip(start + new, table):
        count = -(-int(length) // 64)
        assert (row[count:] == -1).all(), row
        used += row[:count].tolist()
    assert min(used) >= 0 and max(used) < 512 and len(set(used)) == len(used)
    return list(zip(start.tolist(), new.tolist()))


def convolved_tokens(inputs):
    """causal_conv_silu: OFFSETS, 32 runs of tokens that end at 16384 at most (padding follows)."""
    assert inputs['OFFSETS'][-1] <= 16384
    return offsets(inputs['OFFSETS'], 32, inputs['OFFSETS'][-1])


def rotation_rows(inputs):
    """video_qkv_projection: POSITIONS, the row of COS_SIN of each of 512 tokens."""
    values = np.asarray(inputs['POSITIONS'])
    assert values.dtype == np.int32 and values.shape == (512,)
    assert ((values >= 0) & (values < 4096)).all()
    return values


def kept_tokens(inputs):
    """top_k_top_p: TOP_K, a count in 1 .. 32000 for each of 64 rows."""
    values = np.asarray(inputs['TOP_K'])
    assert values.dtype == np.int32 and values.shape == (64,)
    assert values.min() >= 1 and values.max() <= 32000, values
    return values


def row_lengths(inputs):
    """top_k_varlen: SEQ_LEN, a count of scores in 0 .. 65536 for each of 64 rows."""
    values = np.asarray(inputs['SEQ_LEN'])
    assert values.dtype == np.int32 and values.shape == (64,)
    assert values.min() >= 0 and values.max() <= 65536, values
    return values


def listed_blocks(inputs):
    """block_sparse_attention: BLOCK_OFFSETS, 64 lists in BLOCK_INDICES[1024]; the key blocks of a list, distinct and
    ascending in [0, 128), and -1 after the last list."""
    ends, blocks = np.asarray(inputs['BLOCK_OFFSETS']), np.asarray(inputs['BLOCK_INDICES'])
    lengths = offsets(ends, 64, ends[-1])
    assert ends[-1] <= 1024 and blocks.dtype == np.int32 and blocks.shape == (1024,)
    assert (blocks[ends[-1]:] == -1).all()
    for a, b in zip(ends, ends[1:]):
        assert ((blocks[a:b] >= 0) & (blocks[a:b] < 128)).all() and (np.diff(blocks[a:b]) > 0).all()
    return lengths


RULES = {'grouped_gemm': segment_groups, 'grouped_fp8_gemm': block_groups, 'grouped_mxfp8_gemm': mxfp8_segment_groups,
         'paged_gqa_decode': pages, 'mla_decode': pages, 'gdn_prefill': sequences, 'kda_prefill': sequences,
         'gqa_varlen_prefill': varlen_sequences, 'rope_kv_append': appended_tokens, 'top_k_top_p': kept_tokens,
         'causal_conv_silu': convolved_tokens, 'video_qkv_projection': rotation_rows,
         'top_k_varlen': row_lengths, 'paged_gqa_decode_fp8kv': pages, 'block_sparse_attention': listed_blocks}
# Smaller data dimensions for the generated cases: only their integers are read here. The tasks' own fixed case
# (numsim_case, which the checks use) is read whole.
SMALL = {'grouped_gemm': {'N': 2, 'K': 2}, 'paged_gqa_decode': {'D': 2}, 'rope_kv_append': {'D': 2, 'HALF': 1},
         'causal_conv_silu': {'C': 2}, 'video_qkv_projection': {'K': 2}}


class IntegerInputTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))

    @staticmethod
    def oracle(task):
        return importlib.import_module(task_registry.get_task(task).oracle['module'].removesuffix('.py'))

    def cases(self, task):
        """Every case's (name, what its integers describe), over the seeds."""
        oracle = self.oracle(task)
        with contextlib.ExitStack() as stack:
            for name, value in SMALL.get(task, {}).items():
                stack.enter_context(mock.patch.object(oracle, name, value))
            for seed in SEEDS if task in SMALL else (0,):
                for name, inputs in oracle.cases(seed):
                    yield name, RULES[task](inputs)

    def test_every_task_with_integer_inputs_has_rules(self):
        steered = {name for name, task in task_registry.tasks().items()
                   if any(dtype in ('int32', 'uint32', 'int64', 'uint64') and role != 'output'
                           for _, _, dtype, role in self.oracle(name).BUFFERS)}
        self.assertEqual(steered, set(RULES))

    def test_the_inputs_of_the_checks_follow_the_contract(self):
        import public_case
        for task, rule in RULES.items():
            with self.subTest(task):
                entry = {'parameters': [name for name, *_ in self.oracle(task).BUFFERS],
                         'oracle': task_registry.get_task(task).oracle}
                given = {name: array for _, name, array in public_case.control_inputs(entry, ('int32',))}
                rule(given)
                # The second run's integers (harness_check.settle) are the first run's.
                before = public_case.registry_case(entry).before
                for name, array in given.items():
                    np.testing.assert_array_equal(before[name], array)

    def test_the_short_sequences_are_offsets(self):
        for task in ('gdn_prefill', 'kda_prefill'):
            short = np.asarray(self.oracle(task).CHECK_INPUTS['CU_SEQLENS'], dtype='int32')
            lengths = offsets(short, 3, 384)
            self.assertIn(0, lengths)  # an empty sequence
            self.assertTrue((lengths % 128 != 0).any())  # an end inside a chunk

    def test_segment_groups_include_the_awkward_ones(self):
        for task, rows in (('grouped_gemm', 4096), ('grouped_mxfp8_gemm', 2048)):
            with self.subTest(task):
                found = dict(self.cases(task))
                self.assertEqual(found['empty_and_tiny_groups'].tolist(), [0, 1, 0, rows - 1])
                self.assertEqual(found['single_last_group'].tolist(), [0, 0, 0, rows])
                ends = np.cumsum(found['unaligned_boundaries'])[:-1] % 128  # an end one row short of a 128-row block
                self.assertIn(127, ends)

    def test_block_groups_include_the_awkward_ones(self):
        found = dict(self.cases('grouped_fp8_gemm'))
        groups = {name: {group for group, _ in counts} - {-1} for name, counts in found.items()}
        self.assertEqual(groups['empty_and_tiny_groups'], {1, 3})  # groups 0 and 2 have no row
        self.assertIn((1, 1), found['empty_and_tiny_groups'])  # a group of one row
        self.assertIn((-1, 0), found['interior_padding_blocks'][:-1])
        self.assertTrue(any(0 < rows < 128 for _, rows in found['random_groups']))

    def test_page_tables_include_the_awkward_lengths(self):
        for task in ('paged_gqa_decode', 'mla_decode'):
            with self.subTest(task):
                found = dict(self.cases(task))
                # The bounds, and one position past or short of a page's end.
                self.assertLessEqual({256, 257, 4095, 4096, 319, 320, 513}, set(found['length_extremes'].tolist()))

    def test_variable_lengths_include_the_awkward_ones(self):
        found = dict(self.cases('gqa_varlen_prefill'))
        self.assertEqual(found['empty_sequences'].tolist(), [0, 1, 0, 0, 2046, 1, 0])  # the first and the last empty
        self.assertLessEqual({1, 127, 129, 255, 257}, set(found['uniform_mean'].tolist()))

    def test_appends_include_the_awkward_ones(self):
        found = dict(self.cases('rope_kv_append'))
        self.assertLessEqual({(0, 1), (63, 1), (64, 64), (1, 63), (127, 65)}, set(found['page_edges']))
        self.assertIn((4095, 1), found['decode_step'])  # the last free position
        self.assertIn((0, 4096), found['full_sequences'])
        self.assertEqual([found['empty_sequences'][i][1] for i in (0, 31)], [0, 0])

    def test_convolved_sequences_include_the_awkward_ones(self):
        found = dict(self.cases('causal_conv_silu'))
        self.assertEqual(set(found['short_sequences'].tolist()), set(range(6)))
        self.assertEqual([found['empty_sequences'][i] for i in (0, 31)], [0, 0])
        self.assertEqual(found['one_sequence'].max(), 16384)

    def test_block_lists_include_the_awkward_ones(self):
        found = dict(self.cases('block_sparse_attention'))
        self.assertLessEqual({0, 1, 2, 3, 128}, set(found['list_extremes'].tolist()))
        self.assertEqual([found['list_extremes'][i] for i in (0, 3, 63)], [0, 128, 0])  # the first and the last list are empty
        self.assertEqual(found['random_peaked'].sum(), 1024)  # BLOCK_INDICES is full

    def test_top_k_includes_its_bounds(self):
        found = dict(self.cases('top_k_top_p'))
        self.assertLessEqual({1, 32000}, set(found['one_token'].tolist()))


if __name__ == '__main__':
    unittest.main()
