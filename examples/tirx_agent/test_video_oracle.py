"""CPU oracle of the video query, key and value projection.

As in test_task_oracles, each "kernel" is a NumPy stand-in run through task_worker.check_cases."""
import unittest

import numpy as np

from .test_mixing_oracles import F32, MixingContract, truncated
from .test_task_oracles import BF16


class VideoQkvProjectionTests(MixingContract, unittest.TestCase):
    TASK = 'video_qkv_projection'
    ACTIVE = True
    # Correct FP32 kernels: the order and rounding of the sums and how the norm is taken.
    CORRECT = {'whole': {}, 'steps_of_16': {'product': 'steps'}, 'tensor_core': {'product': 'towards_zero'},
               'division': {'norm': 'division'},
               'approximate_rsqrt_and_steps': {'norm': 'approximate', 'product': 'steps'}}
    REJECTED = {
        # The projection.
        'product_in_bf16': ({'product': 'bf16'}, ['random', 'cancellation']),
        'last_channels_dropped': ({'product': 'short'}, ['random', 'zero_positions']),
        'weights_by_head_first': ({'rows': 'head_first'}, ['random', 'zero_positions']),
        'q_and_k_swapped': ({'rows': 'swapped'}, ['random', 'zero_positions']),
        'next_head': ({'rows': 'next_head'}, ['random', 'zero_positions']),
        'last_head_skipped': ({'heads': slice(0, -1)}, ['random']),
        'first_head_skipped': ({'heads': slice(1, None)}, ['random']),
        # The norm.
        'no_norm': ({'norm': 'none'}, ['random', 'near_epsilon']),
        'v_normalized': ({'v': 'normalized'}, ['random', 'near_epsilon']),
        'no_epsilon': ({'eps': 0}, ['near_epsilon']),
        'epsilon_of_1e-6': ({'eps': 1e-6}, ['near_epsilon']),
        'epsilon_after_the_root': ({'norm': 'epsilon_outside'}, ['near_epsilon']),
        'sum_in_place_of_mean': ({'mean': 'sum'}, ['random']),
        'norm_over_all_heads': ({'mean': 'token'}, ['random']),
        'norm_over_the_rotated_channels': ({'mean': 'rotated'}, ['random']),
        'k_weight_for_q': ({'weights': (1, 1)}, ['random', 'zero_positions']),
        'q_weight_for_k': ({'weights': (0, 0)}, ['random', 'zero_positions']),
        'weights_ignored': ({'weights': None}, ['random', 'zero_positions']),
        'weights_after_the_rotation': ({'weighted': 'after'}, ['random', 'one_axis']),
        # The rotation.
        'no_rotation': ({'rotated': ()}, ['random', 'one_axis']),
        'only_q_rotated': ({'rotated': (0,)}, ['random', 'one_axis']),
        'v_rotated': ({'rotated': (0, 1, 2)}, ['random', 'one_axis']),
        'rotated_backwards': ({'table': 'backwards'}, ['random', 'one_axis']),
        'cos_and_sin_swapped': ({'table': 'swapped'}, ['random', 'zero_positions']),
        'cos_and_sin_in_turns': ({'table': 'turns'}, ['random', 'zero_positions']),
        'neighbours_paired': ({'pairs': 'neighbours'}, ['random', 'one_axis']),
        'halves_of_the_whole_head_paired': ({'pairs': 'halves'}, ['random', 'one_axis']),
        'second_half_from_the_new_first': ({'pairs': 'in_place'}, ['random', 'one_axis']),
        'other_channels_zero': ({'rest': 'zero'}, ['random', 'zero_positions']),
        'other_channels_not_normalized': ({'rest': 'plain'}, ['random']),
        'other_channels_rotated': ({'rest': 'rotated'}, ['random', 'one_axis']),
        # The positions.
        'token_as_its_position': ({'positions': 'token'}, ['random', 'one_axis', 'cancellation']),
        'position_of_the_next_token': ({'positions': 'next'}, ['random', 'one_axis', 'cancellation']),
        'position_of_the_first_token': ({'positions': 'first'}, ['random', 'one_axis', 'cancellation']),
        'position_plus_one': ({'positions': 'plus_one'}, ['random', 'zero_positions']),
        'positions_below_1024': ({'positions': 'low'}, ['random', 'cancellation']),
        'frame_ignored': ({'positions': 'no_frame'}, ['random', 'one_axis']),
        'row_ignored': ({'positions': 'no_row'}, ['random', 'one_axis']),
        'column_ignored': ({'positions': 'no_column'}, ['random', 'one_axis']),
        # The numbers and the layout.
        'projection_in_bf16': ({'between': 'projection'}, ['one_axis']),
        'norm_in_bf16': ({'between': 'norm'}, ['one_axis']),
        'truncated_to_bf16': ({'rounding': 'down'}, ['random', 'zero_positions']),
        'kinds_before_heads': ({'layout': 'kinds_first'}, ['random', 'zero_positions'])}

    def projected(self, state, product):
        """A W^T in FP32, kept for the kernels that share it."""
        kept = type(self).__dict__.get('products')
        if kept is None:
            kept = type(self).products = {}
        key = product, hash(state['A'].tobytes())
        if key not in kept:
            a, w = state['A'].astype(F32), state['W'].astype(F32).T
            if product == 'short':
                a = a[:, :-16]
            if product in ('whole', 'short'):
                kept[key] = a @ w[:a.shape[1]]
            else:
                x, step = np.zeros((len(a), w.shape[1]), F32), 16 if product in ('steps', 'towards_zero') else 256
                for k in range(0, a.shape[1], step):
                    if product == 'towards_zero':
                        exact = x.astype('float64') + a[:, k:k + step].astype('float64') @ w[k:k + step].astype('float64')
                        x = exact.astype(F32)
                        x = np.where(abs(x.astype('float64')) > abs(exact), np.nextafter(x, F32(0)), x)
                        continue
                    x += a[:, k:k + step] @ w[k:k + step]
                    x = x.astype(BF16).astype(F32) if product == 'bf16' else x
                kept[key] = x
        return kept[key]

    def kernel(self, **options):
        fp32 = self.fp32(**options)

        def run(state):
            y, out = fp32(state), state['OUT'].copy()
            y = truncated(y) if options.get('rounding') == 'down' else y.astype(BF16)
            if options.get('layout') == 'kinds_first':
                y = y.transpose(0, 2, 1, 3).reshape(y.shape)
            heads = options.get('heads', slice(None))
            out[:, heads] = y[:, heads]
            return {**state, 'OUT': out}
        return run

    def fp32(self, *, product='whole', rows='kind_first', heads=None, norm='rsqrt', v='plain', eps=None, mean='head',
             weights=(0, 1), weighted='before', rotated=(0, 1), table='given', pairs='split', rest='kept', positions='given',
             between=None, rounding=None, layout=None):
        """state -> FP32 [M, HEADS, 3, D] before its rounding to BF16."""
        o = self.oracle
        eps, P = o.EPS if eps is None else eps, o.PAIRS

        def inverse_rms(x):
            part = x[..., :2 * P] if mean == 'rotated' else x
            square = (part * part).mean(axis=(1, 3) if mean == 'token' else 3, keepdims=True, dtype=F32)
            square = square * F32(o.D) if mean == 'sum' else square
            if norm == 'none':
                return np.ones_like(square)
            if norm == 'epsilon_outside':
                return 1 / (np.sqrt(square) + F32(eps))
            r = 1 / np.sqrt(square + F32(eps))
            return r * F32(1 + 2.0**-22) if norm == 'approximate' else r

        def places(p):
            grid = o.GRID
            return {'token': np.arange(o.M), 'next': np.roll(p, -1), 'first': np.full_like(p, p[0]), 'low': p % o.M,
                    'plus_one': (p + 1) % o.S, 'no_frame': p % grid**2, 'no_column': p - p % grid,
                    'no_row': p - p // grid % grid * grid}.get(positions, p)

        def rotate(y, cos, sin):
            out = y.copy()
            if pairs == 'neighbours':
                i, j = np.arange(P) * 2, np.arange(P) * 2 + 1
            else:
                i, j = np.arange(P), np.arange(P) + (o.D // 2 if pairs == 'halves' else P)
            first = y[..., i] * cos - y[..., j] * sin
            out[..., j] = y[..., j] * cos + (first if pairs == 'in_place' else y[..., i]) * sin
            out[..., i] = first
            if rest == 'rotated':
                i, j = np.arange(2 * P, o.D, 2), np.arange(2 * P + 1, o.D, 2)
                out[..., i], out[..., j] = (y[..., i] * cos[..., :len(i)] - y[..., j] * sin[..., :len(i)],
                                            y[..., j] * cos[..., :len(i)] + y[..., i] * sin[..., :len(i)])
            return out

        def run(state):
            x = self.projected(state, product)
            if rows == 'head_first':
                x = x.reshape(o.M, o.HEADS, 3, o.D)
            else:
                x = x.reshape(o.M, 3, o.HEADS, o.D).transpose(0, 2, 1, 3)
            x = x[:, :, [1, 0, 2]] if rows == 'swapped' else np.roll(x, -1, axis=1) if rows == 'next_head' else x
            if between == 'projection':
                x = x.astype(BF16).astype(F32)
            given = np.stack([state['Q_NORM_W'], state['K_NORM_W'], np.ones_like(state['K_NORM_W'])]).astype(F32)
            weight = np.ones_like(given) if weights is None else given[[*weights, 2]]
            r = inverse_rms(x)
            y = x / (1 / r) if norm == 'division' else x * r
            if weighted == 'before':
                y = y * weight
            if v == 'plain':
                y[:, :, 2] = x[:, :, 2]
            if rest == 'plain':
                y[..., 2 * P:] = x[..., 2 * P:]
            y = y.astype(BF16).astype(F32) if between == 'norm' else y
            turn = state['COS_SIN'][places(state['POSITIONS'])].astype(F32)[:, None, None]
            cos, sin = (turn[..., ::2], turn[..., 1::2]) if table == 'turns' else (turn[..., :P], turn[..., P:])
            cos, sin = {'swapped': (sin, cos), 'backwards': (cos, -sin)}.get(table, (cos, sin))
            if rotated:
                y[:, :, list(rotated)] = rotate(y[:, :, list(rotated)], cos, sin)
            if weighted == 'after':
                y = y * weight
            if rest == 'zero':
                y[:, :, :2, 2 * P:] = 0
            return y

        def quiet(state):
            with np.errstate(all='ignore'):
                return run(state)
        return quiet

    def forward_error(self, options, name):
        """The error of a kernel before its last rounding, over the part of the bound that allows for it."""
        state, expected = self.prepared[name]
        spacing = np.exp2(np.floor(np.log2(np.maximum(np.abs(expected['exact']), 2.0**-126))) - 7)
        allowed = expected['bound'].astype('float64') - spacing / 2
        error = np.abs(self.fp32(**options)(state) - expected['exact'])
        return float((error[allowed > 0] / allowed[allowed > 0]).max())

    def test_correct_fp32_kernels_use_little_of_the_bound(self):
        for kernel, options in self.CORRECT.items():
            self.assertTrue(self.numsim_check(self.kernel(**options))['ok'], kernel)
            for name, (state, expected) in self.prepared.items():
                with self.subTest(kernel=kernel, case=name):
                    self.assertTrue(self.oracle.assess(state, self.kernel(**options)(state), expected)['ok'])
                    self.assertLess(self.forward_error(options, name), 0.4)

    def test_reference_matches_a_plain_loop(self):
        """The rule written out for single heads, channel by channel."""
        o = self.oracle
        for name, (inputs, expected) in self.prepared.items():
            for t, h, kind in ((0, 0, 0), (1, 15, 1), (o.M - 1, 7, 0), (o.M - 1, 15, 2), (500, 0, 2)):
                rows = inputs['W'][[(kind * o.HEADS + h) * o.D + d for d in range(o.D)]].astype('float64')
                y = rows @ inputs['A'][t].astype('float64')
                if kind < 2:
                    weight = inputs[('Q_NORM_W', 'K_NORM_W')[kind]].astype('float64')
                    y = y * weight / np.sqrt(np.mean(y**2) + 1e-5)
                    turn = [float(v) for v in inputs['COS_SIN'][inputs['POSITIONS'][t]]]
                    old = y.copy()
                    for i in range(48):
                        y[i] = old[i] * turn[i] - old[i + 48] * turn[i + 48]
                        y[i + 48] = old[i + 48] * turn[i] + old[i] * turn[i + 48]
                with self.subTest(case=name, token=t, head=h, kind=kind):
                    np.testing.assert_allclose(expected['exact'][t, h, kind], y, rtol=1e-9, atol=1e-9)

    def test_cases_hold_what_they_are_made_for(self):
        o = self.oracle
        square = (self.prepared['near_epsilon'][1]['exact'][:, :, 2]**2).mean(axis=-1)
        self.assertTrue((square[::8] == 0).all())
        self.assertGreater(((square > 1e-6) & (square < 1e-4)).mean(), 0.5)
        at = np.stack(np.unravel_index(self.prepared['one_axis'][0]['POSITIONS'], (o.GRID,) * 3), axis=1)
        for run in range(3):
            of = at[np.arange(o.M) * 3 // o.M == run]
            self.assertEqual([len(set(x)) > 1 for x in of.T.tolist()], [axis == run for axis in range(3)])
        self.assertEqual(len(set(self.prepared['random'][0]['POSITIONS'].tolist())), o.M)

    def test_positions_outside_the_table_are_outside_the_contract(self):
        _, good = self.oracle.numsim_case()
        for value in (-1, self.oracle.S):
            broken = {**good, 'POSITIONS': good['POSITIONS'].copy()}
            broken['POSITIONS'][3] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.oracle.reference(broken)


if __name__ == '__main__':
    unittest.main()
