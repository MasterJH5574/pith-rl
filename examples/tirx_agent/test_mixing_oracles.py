"""CPU oracle of the causal convolution with a history state.

As in test_task_oracles, each "kernel" is a NumPy stand-in run through task_worker.check_cases."""
import unittest

import numpy as np

from .test_selection_oracles import SelectionContract
from .test_task_oracles import BF16, OracleContract

F32 = np.float32


def truncated(y):
    """BF16 by dropping the low half of each FP32 value."""
    return (np.ascontiguousarray(y, dtype=F32).view('uint32') >> 16).astype('uint16').view(BF16)


class MixingContract(SelectionContract):
    def test_non_finite_inputs_are_outside_the_contract(self):
        OracleContract.test_non_finite_inputs_are_outside_the_contract(self)
        super().test_non_finite_inputs_are_outside_the_contract()


class CausalConvSiluTests(MixingContract, unittest.TestCase):
    TASK = 'causal_conv_silu'
    REJECTED = {
        # The history.
        'history_ignored': ({'history': 'zero'}, ['random', 'one_token_each', 'short_sequences']),
        'history_reversed': ({'history': 'reversed'}, ['random', 'one_token_each', 'short_sequences']),
        'history_of_the_next_sequence': ({'history': 'next'}, ['random', 'one_token_each']),
        # No boundaries: the rows before a sequence are its history.
        'history_from_the_rows_before': ({'history': 'rows'}, ['random', 'one_token_each', 'short_sequences']),
        'window_one_row_late': ({'shift': 1}, ['random', 'short_sequences']),
        'taps_reversed': ({'taps': 'reversed'}, ['random', 'one_token_each']),
        'taps_of_the_next_channel': ({'taps': 'next'}, ['random', 'one_token_each']),
        'three_taps': ({'taps': 'three'}, ['random', 'one_token_each']),
        # The new state.
        'state_not_updated': ({'state': 'old'}, ['random', 'one_token_each', 'one_sequence']),
        'state_of_a_short_sequence_from_the_rows_before': ({'state': 'rows'}, ['random', 'one_token_each', 'short_sequences']),
        'state_of_a_short_sequence_from_zero': ({'state': 'zero'}, ['random', 'one_token_each', 'short_sequences']),
        'state_of_a_short_sequence_not_updated': ({'state': 'long_only'}, ['random', 'one_token_each']),
        'state_of_an_empty_sequence_not_written': ({'state': 'not_empty'}, ['empty_sequences', 'one_sequence', 'short_sequences']),
        'state_newest_first': ({'state': 'reversed'}, ['random', 'one_token_each']),
        'state_from_the_outputs': ({'state': 'outputs'}, ['random', 'one_token_each']),
        # Sequences and padding.
        'token_given_to_an_empty_sequence': ({'side': 'left'}, ['short_sequences', 'empty_sequences', 'random']),
        'padding_computed': ({'padding': 'computed'}, ['one_token_each', 'empty_sequences']),
        'padding_cleared': ({'padding': 'cleared'}, ['one_token_each', 'empty_sequences']),
        'at_most_1024_tokens': ({'most': 1024}, ['one_sequence']),
        'last_token_dropped': ({'dropped': 1}, ['random', 'one_token_each']),
        'last_channels_skipped': ({'channels': -8}, ['random', 'one_token_each']),
        # The numbers.
        'bias_ignored': ({'bias': 0}, ['random', 'one_token_each']),
        'bias_after_silu': ({'bias': 'after'}, ['random', 'one_token_each']),
        'silu_missing': ({'activation': 'none'}, ['random']),
        'sigmoid': ({'activation': 'sigmoid'}, ['random']),
        'gelu': ({'activation': 'gelu'}, ['random']),
        'exp_overflows': ({'activation': 'e^z / (1 + e^z)'}, ['large_values']),
        'sum_in_bf16': ({'sum': BF16}, ['random', 'one_token_each']),
        'taps_in_bf16': ({'taps': 'bf16'}, ['random', 'one_token_each']),
        'truncated_to_bf16': ({'rounding': 'down'}, ['random', 'one_token_each'])}

    def kernel(self, *, history='state', shift=0, taps='given', state='new', side='right', padding='kept', most=None,
               dropped=0, channels=None, bias=1, activation='silu', sum=F32, rounding='nearest'):
        o = self.oracle

        def silu(z):
            with np.errstate(over='ignore', invalid='ignore'):
                if activation == 'none':
                    return z
                if activation == 'gelu':
                    return z / 2 * (1 + np.tanh(F32(0.7978846) * (z + F32(0.044715) * z**3)))
                if activation == 'e^z / (1 + e^z)':
                    return z * np.exp(z) / (1 + np.exp(z))
                return (1 if activation == 'sigmoid' else z) / (1 + np.exp(-z))

        def run(given):
            x, w, old, out = given['X'], given['W'], given['STATE'], given['OUT'].copy()
            offsets = given['OFFSETS'].astype('int64')
            live, starts = int(offsets[-1]), offsets[:-1]
            token = np.arange(o.T if padding == 'computed' else max(live - dropped, 0))
            sequence = np.searchsorted(starts, token, side=side) - (side == 'right')
            sequence = np.clip(sequence, 0, o.N - 1)
            w = {'reversed': w[:, ::-1], 'next': np.roll(w, -1, axis=0), 'three': w * F32([0, 1, 1, 1]),
                 'bf16': w.astype(BF16).astype(F32)}.get(taps, w)
            before = {'zero': np.zeros_like(old), 'reversed': old[:, ::-1], 'next': np.roll(old, -1, axis=0)}.get(history, old)
            result = np.empty((len(token), o.C), dtype=BF16)
            for start in range(0, len(token), 512):
                t, n = token[start:start + 512], sequence[start:start + 512]
                z = np.broadcast_to(given['BIAS'] if bias == 1 else F32(0), (len(t), o.C)).astype(sum)
                for j in range(4):
                    at = t - 3 + j - shift
                    row = x[np.maximum(at, 0)]
                    first = at < (starts[n] if history != 'rows' else 0)
                    row[first] = before[n[first], np.clip(at - starts[n] + 3, 0, 2)[first]]
                    z = (z.astype(F32) + row.astype(F32) * w[:, j]).astype(sum)
                y = silu(z.astype(F32)) + (given['BIAS'] if bias == 'after' else F32(0))
                result[start:start + 512] = truncated(y) if rounding == 'down' else y.astype(BF16)
            taken = np.ones(len(token), dtype=bool) if most is None else token - starts[sequence] < most
            out[token[taken], :channels] = result[taken, :channels]
            if padding == 'cleared':
                out[live:o.T] = 0
            for n in range(o.N):
                a, b = offsets[n], offsets[n + 1]
                e = np.concatenate([old[n], x[max(a, b - 3):b]])[-3:]
                if state == 'old' or (state == 'long_only' and b - a < 3):
                    e = old[n]
                elif state == 'not_empty' and a == b:
                    continue
                elif state == 'reversed':
                    e = e[::-1]
                elif state == 'rows' and b >= 3:
                    e = x[b - 3:b]
                elif state == 'zero' and b - a < 3:
                    e = np.concatenate([np.zeros_like(old[n]), x[a:b]])[-3:]
                elif state == 'outputs':
                    e = np.concatenate([old[n], out[max(a, b - 3):b]])[-3:]
                out[o.T + 3 * n:o.T + 3 * n + 3, :channels] = e[:, :channels]
            return {**given, 'OUT': out}
        return run

    def test_reference_matches_a_plain_loop(self):
        """The rule written out for single elements, one sequence at a time."""
        o = self.oracle
        for name, (inputs, expected) in self.prepared.items():
            offsets = inputs['OFFSETS'].tolist()
            for n in range(0, o.N, o.N // 32):
                for c in (0, 8, 1234, o.C - 1):
                    e = [float(v) for v in inputs['STATE'][n, :, c]]
                    e += [float(v) for v in inputs['X'][offsets[n]:offsets[n + 1], c]]
                    for t in {0, 1, 2, 3, 100, len(e) - 4} & set(range(len(e) - 3)):
                        z = float(inputs['BIAS'][c]) + sum(float(inputs['W'][c, j]) * e[t + j] for j in range(4))
                        exact = z / (1 + np.exp(-z)) if z > -700 else 0
                        self.assertAlmostEqual(expected['exact'][offsets[n] + t, c], exact, delta=1e-12 * (1 + abs(z)))
                    with self.subTest(case=name, sequence=n, channel=c):
                        self.assertEqual([float(v) for v in expected['state'][3 * n:3 * n + 3, c]], e[-3:])

    def test_cases_hold_what_they_are_made_for(self):
        o = self.oracle
        lengths = {name: np.diff(state['OFFSETS']) for name, (state, _) in self.prepared.items()}
        self.assertEqual(set(lengths['short_sequences'].tolist()), set(range(o.SHORT)))
        self.assertEqual((lengths['empty_sequences'][[0, 1, 30, 31]].sum(), lengths['one_sequence'].max()), (0, o.T))
        _, visible = o.numsim_case()
        for inputs, exact in ((x, o.reference(x)['exact']) for x in (self.prepared['large_values'][0], visible)):
            self.assertGreater(exact.max(), 89)  # FP32's exp overflows
        of = np.diff(visible['OFFSETS'])
        self.assertLessEqual({0, 1, 2, 3}, set(of.tolist()))
        self.assertLess(visible['OFFSETS'][-1], o.T)
        self.assertEqual((of[0], of[-1]), (0, 0))
        self.assertGreater((visible['STATE'] != 0).mean(axis=(1, 2)).min(), 0.99)

    def test_timed_case_has_the_same_lengths_for_every_seed(self):
        (_, a), (_, b) = (list(self.oracle.cases(seed))[-1] for seed in (0, 1))
        np.testing.assert_array_equal(a['OFFSETS'], b['OFFSETS'])
        self.assertEqual(int(a['OFFSETS'][-1]), self.oracle.T)
        self.assertFalse(np.array_equal(a['X'], b['X']))

    def test_broken_offsets_are_outside_the_contract(self):
        o = self.oracle
        _, good = o.numsim_case()
        for index, value in ((0, 1), (5, int(good['OFFSETS'][6]) + 1), (o.N, o.T + 1)):
            broken = {**good, 'OFFSETS': good['OFFSETS'].copy()}
            broken['OFFSETS'][index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                o.reference(broken)

    def test_all_zero_offsets_are_valid(self):
        """Every sequence then keeps its state."""
        o = self.oracle
        _, inputs = o.numsim_case()
        expected = o.reference({**inputs, 'OFFSETS': np.zeros_like(inputs['OFFSETS'])})
        self.assertEqual(expected['output'].shape, (0, o.C))
        np.testing.assert_array_equal(expected['state'], inputs['STATE'].reshape(-1, o.C))


if __name__ == '__main__':
    unittest.main()
