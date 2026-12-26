"""CPU oracles of the causal convolution with a history state and of attention-residual mixing.

As in test_task_oracles, each "kernel" is a NumPy stand-in run through task_worker.check_cases."""
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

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
    ACTIVE = True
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


class CausalConvSiluShortTests(CausalConvSiluTests):
    SHAPE = 'n2048_t4096_c5376_w4'
    CALIBRATED = True
    REJECTED = {name: (options, cases[:1]) for name, (options, cases) in CausalConvSiluTests.REJECTED.items()}


class AttentionResidualTests(MixingContract, unittest.TestCase):
    TASK = 'attention_residual'
    ACTIVE = True
    # Correct FP32 kernels: the order of the sums, how the norm is taken, and the softmax over all scores at once or
    # block by block.
    CORRECT = {'pairwise': {}, 'one_channel_after_the_other': {'order': 'sequential'},
               'sums_of_32_lanes': {'order': 'lanes'}, 'division_and_sqrt': {'norm': 'division'},
               'approximate_rsqrt_and_exp': {'norm': 'approximate'}, 'running_softmax': {'softmax': 'running'},
               'running_softmax_sequential_approximate': {'softmax': 'running', 'order': 'sequential', 'norm': 'approximate'}}
    REJECTED = {
        'softmax_without_the_maximum': ({'softmax': 'plain'}, ['large_scores', 'negative_scores']),
        'softmax_of_the_blocks_only': ({'candidates': 'blocks'}, ['random', 'rounded_prefix']),
        'last_block_skipped': ({'candidates': 'last_skipped'}, ['random', 'large_scores']),
        'uniform_mix': ({'softmax': 'uniform'}, ['random']),
        'no_epsilon': ({'eps': 0}, ['small_rows']),
        'no_epsilon_in_the_scores': ({'eps': 0, 'out_eps': 1e-5}, ['small_rows']),
        'no_epsilon_in_the_output': ({'out_eps': 0}, ['small_rows']),
        'epsilon_of_1e-6': ({'eps': 1e-6}, ['small_rows']),
        'epsilon_after_the_root': ({'norm': 'epsilon_outside'}, ['small_rows']),
        'unrounded_residual_in_the_mix': ({'residual': 'fp32'}, ['rounded_prefix']),
        'old_residual_in_the_mix': ({'residual': 'old'}, ['rounded_prefix', 'random']),
        'sum_in_place_of_mean': ({'mean': False}, ['random']),
        'scores_without_norm': ({'norm': 'none'}, ['random', 'wide_range']),
        'norm_weight_ignored': ({'norm_w': False}, ['random']),
        'weights_of_the_next_channel': ({'weights': 1}, ['random', 'large_scores']),
        'last_channels_not_scored': ({'scored': -64}, ['random', 'large_scores']),
        'scores_of_the_next_token': ({'tokens': 1}, ['random']),
        'scores_in_bf16': ({'score_type': BF16}, ['random', 'large_scores']),
        'products_in_bf16': ({'product_type': BF16}, ['random']),
        'mix_in_bf16': ({'mix_type': BF16}, ['random']),
        'output_not_normalized': ({'output': 'mix'}, ['random']),
        'output_weight_ignored': ({'output': 'unweighted'}, ['random']),
        'output_weight_plus_one': ({'output': 'plus_one'}, ['random']),
        'halves_swapped': ({'halves': (1, 0)}, ['random']),
        'truncated_to_bf16': ({'rounding': 'down'}, ['random'])}

    def kernel(self, **options):
        fp32 = self.mixed(**options)
        halves, down = options.get('halves', (0, 1)), options.get('rounding') == 'down'

        def run(state):
            p, y = fp32(state)
            out = np.empty_like(state['OUT'])
            out[halves[0]], out[halves[1]] = p.astype(BF16), truncated(y) if down else y.astype(BF16)
            return {**state, 'OUT': out}
        return run

    def mixed(self, *, order='pairwise', norm='rsqrt', softmax='all', candidates='all', eps=None, out_eps=None,
              residual='rounded', mean=True, norm_w=True, weights=0, scored=None, tokens=0, score_type=F32,
              product_type=F32, mix_type=F32, output='normalized', halves=None, rounding=None):
        """state -> FP32 (new residual, mix before its rounding to BF16)."""
        o = self.oracle
        eps = o.EPS if eps is None else eps
        out_eps = eps if out_eps is None else out_eps

        def total(x):
            if order == 'sequential':
                return np.add.accumulate(x, axis=-1, dtype=F32)[..., -1]
            if order == 'lanes':
                return np.add.accumulate(x.reshape(*x.shape[:-1], -1, 32), axis=-2, dtype=F32)[..., -1, :].sum(-1, dtype=F32)
            return x.sum(axis=-1, dtype=F32)

        def inverse_rms(x, eps, norm):
            square = total(x * x) * F32(1 / o.H if mean else 1)
            if norm == 'none':
                return np.ones_like(square)
            if norm == 'epsilon_outside':
                return 1 / (np.sqrt(square) + F32(eps))
            r = 1 / np.sqrt(square + F32(eps))
            return r * F32(1 + 2.0**-22) if norm == 'approximate' else r

        def exp(x):
            return np.exp(x) * F32(1 - 2.0**-22) if norm == 'approximate' else np.exp(x)

        def rows(state, at):
            delta, prefix = (state[n][at].astype(F32) for n in ('DELTA', 'PREFIX'))
            p = prefix + delta
            last = {'fp32': p, 'old': prefix}.get(residual, p.astype(BF16).astype(F32))
            c = np.concatenate([state['BLOCKS'][at].astype(F32), last[:, None]], axis=1)
            weight = state['QK_W'].astype(F32) * (state['NORM_W'].astype(F32) if norm_w else F32(1))
            weight = np.roll(weight, -weights).astype(product_type).astype(F32)
            r = inverse_rms(c, eps, norm)
            if norm == 'division':
                s = total(c / (1 / r)[..., None] * weight)
            else:
                s = total((c * weight)[..., :scored]) * r
            s = np.roll(s, -tokens, axis=0).astype(score_type).astype(F32)
            used = {'blocks': slice(0, o.K), 'last_skipped': [*range(o.K - 1), o.K]}.get(candidates, slice(None))
            s, c = s[:, used], c[:, used]
            if softmax == 'running':
                top, share, m = s[:, 0], np.ones(len(s), F32), c[:, 0].copy()
                for i in range(1, s.shape[1]):
                    new = np.maximum(top, s[:, i])
                    before, scale = exp(top - new), exp(s[:, i] - new)
                    m = m * before[:, None] + c[:, i] * scale[:, None]
                    share, top = share * before + scale, new
                m = m / share[:, None]
            else:
                e = exp({'plain': s, 'uniform': s * 0}.get(softmax, s - s.max(axis=1, keepdims=True)))
                q, m = e / e.sum(axis=1, keepdims=True), np.zeros_like(c[:, 0])
                for i in range(s.shape[1]):
                    m = m + q[:, i, None] * c[:, i]
            m, w = m.astype(mix_type).astype(F32), state['OUT_W'].astype(F32)
            if output == 'mix':
                return p, m * w
            y = m * inverse_rms(m, out_eps, 'rsqrt' if norm == 'none' else norm)[:, None]
            return p, y if output == 'unweighted' else y * (1 + w if output == 'plus_one' else w)

        def run(state):
            with np.errstate(all='ignore'):
                parts = [rows(state, slice(t, t + 32)) for t in range(0, o.M, 32)]
            return tuple(np.concatenate(x) for x in zip(*parts))
        return run

    def forward_error(self, options, name):
        """The error of a kernel before its last rounding, over the part of the bound that allows for it."""
        state, expected = self.prepared[name]
        _, y = self.mixed(**options)(state)
        spacing = np.exp2(np.floor(np.log2(np.maximum(np.abs(expected['exact']), 2.0**-126))) - 7)
        allowed = expected['bound'].astype('float64') - spacing / 2
        return float((np.abs(y - expected['exact']) / allowed).max())

    def test_correct_fp32_kernels_use_little_of_the_bound(self):
        for kernel, options in self.CORRECT.items():
            self.assertTrue(self.numsim_check(self.kernel(**options))['ok'], kernel)
            for name, (state, expected) in self.prepared.items():
                with self.subTest(kernel=kernel, case=name):
                    self.assertTrue(self.oracle.assess(state, self.kernel(**options)(state), expected)['ok'])
                    self.assertLess(self.forward_error(options, name), 0.25)

    def test_reference_matches_a_plain_loop(self):
        """The rule written out for single tokens, block by block."""
        o = self.oracle
        for name, (inputs, expected) in self.prepared.items():
            nw, qk, ow = (inputs[n].astype('float64') for n in ('NORM_W', 'QK_W', 'OUT_W'))
            for t in (0, 1, 31, 32, o.M - 1):
                p = (inputs['PREFIX'][t].astype(F32) + inputs['DELTA'][t].astype(F32)).astype(BF16)
                c = [*(inputs['BLOCKS'][t, k].astype('float64') for k in range(o.K)), p.astype('float64')]
                s = [float(np.sum(x / np.sqrt(np.mean(x**2) + 1e-5) * nw * qk)) for x in c]
                q = [np.exp(x - max(s)) for x in s]
                m = sum(a * x for a, x in zip(q, c)) / sum(q)
                exact = m / np.sqrt(np.mean(m**2) + 1e-5) * ow
                with self.subTest(case=name, token=t):
                    np.testing.assert_allclose(expected['exact'][t], exact, rtol=1e-9, atol=1e-12)
                    self.assertEqual(expected['prefix'][t].tobytes(), p.tobytes())

    def test_cases_hold_what_they_are_made_for(self):
        scores = {name: np.sort(expected['scores'], axis=1) for name, (_, expected) in self.prepared.items()}
        self.assertGreater(scores['large_scores'][:, -2].min(), 89)  # FP32's exp overflows
        self.assertLess(scores['negative_scores'].max(), -104)       # and is zero
        state, expected = self.prepared['rounded_prefix']
        self.assertGreater((expected['scores'].argmax(axis=1) == self.oracle.K).mean(), 0.9)
        self.assertGreater((state['PREFIX'] != expected['prefix']).mean(), 0.1)
        square = (self.prepared['small_rows'][0]['BLOCKS'].astype(F32)**2).mean(axis=2)
        self.assertTrue((square == 0).any(axis=1).all())
        self.assertGreater(((square > 1e-6) & (square < 1e-4))[square > 0].mean(), 0.5)


class AttentionResidualEarlyTests(AttentionResidualTests):
    SHAPE = 'm2048_k2_h7168'
    CALIBRATED = True
    REJECTED = {name: (options, cases[:1]) for name, (options, cases) in AttentionResidualTests.REJECTED.items()}


if __name__ == '__main__':
    unittest.main()


class OnGpu:
    """A Torch tensor on the CPU that says it is on a GPU, where the attention oracles compile their Torch form."""
    is_cuda = True

    def __init__(self, tensor):
        self.tensor = tensor

    def __add__(self, other):
        return self.tensor + other


class CompiledTorchTests(unittest.TestCase):
    """attention_residual's torch_reference on a GPU: a request's first call, the only one of an evaluation that does not
    time Torch (staged_measure.run_cases), does not touch the compiler, and the later ones are compiled. Both forms are
    correct on every case, here of oracles cut to 32 tokens."""
    CUTS = {'attention_residual': 'M, K, H = 1024', 'attention_residual_m2048_k2_h7168': 'M, K, H = 2048'}

    def check(self, name, fresh):
        """Every case of the oracle; fresh: each as the first call of a request, else all after one first call."""
        import task_worker
        source = (Path(task_worker.__file__).parent / f'{name}_reference.py').read_text()
        self.assertEqual(source.count(self.CUTS[name]), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f'cut_{name}.py'
            path.write_text(source.replace(self.CUTS[name], 'M, K, H = 32'))
            spec = importlib.util.spec_from_file_location(path.stem, path)
            oracle = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(oracle)
        sys.modules[spec.name] = oracle  # the compiler imports the module of the function it compiles
        self.addCleanup(sys.modules.pop, spec.name, None)

        def run(state):
            prefix, *tensors = [task_worker.to_torch(state[buffer], 'cpu') for buffer in task_worker.parameter_names(oracle)]
            if fresh:
                oracle._calls.clear()
            elif not oracle._calls:
                oracle.torch_reference(OnGpu(prefix), *tensors)
            return {**state, 'OUT': task_worker.from_torch(oracle.torch_reference(OnGpu(prefix), *tensors)['OUT'], 'bfloat16')}

        reports, failure, _ = task_worker.check_cases(oracle, 3, run, 'cpu')
        self.assertIsNone(failure)
        self.assertEqual([report['case'] for report in reports], [case for case, _ in oracle.cases(3)])

    def test_the_first_call_does_not_touch_the_compiler(self):
        import torch
        with patch.object(torch, 'compile', side_effect=AssertionError('compiled')):
            for name in self.CUTS:
                with self.subTest(name):
                    self.check(name, fresh=True)

    @unittest.skipUnless(shutil.which('g++'), 'torch.compile needs a C++ compiler on the CPU')
    def test_later_calls_are_compiled_once(self):
        import torch
        for name in self.CUTS:
            with self.subTest(name), patch.object(torch, 'compile', side_effect=torch.compile) as compiled:
                self.check(name, fresh=False)
                self.assertEqual(compiled.call_count, 1)
