"""The gemm task's oracle (setup/tirx-b200/gemm_oracle.py): the contract every task's oracle meets, and the cases
and the acceptance of GEMM's former worker (b200_worker.py, task IDs up to v12), which it must keep."""
import json
import unittest

import ml_dtypes
import numpy as np

from . import task_registry
from . import test_task_oracles as common

BF16 = ml_dtypes.bfloat16
EXACT = ('identity_right', 'identity_left', 'zeros', 'ones', 'permutation')


def former_cases(size, seed):
    """b200_worker.measure's cases."""
    rng = np.random.default_rng(seed)
    shape = (size, size)
    for i, scale in enumerate([0.125, 1.0, 8.0]):
        yield f'random_{i}', rng.normal(size=shape).astype('float32')*scale, rng.normal(size=shape).astype('float32')*scale
    ramp = ((np.arange(size*size).reshape(shape) % 31)-15).astype('float32')/8
    yield 'identity_right', ramp, np.eye(size, dtype='float32')
    yield 'identity_left', np.eye(size, dtype='float32'), ramp.T.copy()
    yield 'zeros', np.zeros(shape, dtype='float32'), rng.normal(size=shape).astype('float32')
    yield 'ones', np.ones(shape, dtype='float32'), np.ones(shape, dtype='float32')
    yield 'permutation', ramp, np.eye(size, dtype='float32')[:, np.roll(np.arange(size), 7)]
    b = np.empty(shape, dtype='float32')
    b[:, 0] = 256; b[:, size-1] = -256
    b[:, 1:size-1] = np.linspace(-0.5, 0.5, size, dtype='float32')[:, None]
    yield 'cancellation', np.ones(shape, dtype='float32'), b


def former_verdict(name, a, b, actual):
    """b200_worker.measure's acceptance of each element of `actual` (BF16)."""
    af, bf = a.astype('float32'), b.astype('float32')
    size = a.shape[1]
    eps = np.finfo('float32').eps/2
    gamma_k = size*eps/(1-size*eps)
    expected = af @ bf.T
    rounded = expected.astype(BF16).astype('float32')
    bits = np.abs(rounded).astype(BF16).view('uint16')
    spacing = (bits+np.uint16(1)).view(BF16).astype('float32') - np.abs(rounded)
    allowed = spacing/2 + 2*gamma_k*(np.abs(af) @ np.abs(bf).T) + 1e-7
    actual = actual.astype('float32')
    ok = np.isfinite(actual) & (np.abs(actual-expected) <= allowed)
    return ok & (actual == rounded) if name in EXACT else ok


def nudged(c, steps, rng):
    """c with a random tenth of its elements moved by `steps` BF16 values."""
    bits = c.copy().view('uint16')
    chosen = rng.random(c.shape) < 0.1
    bits[chosen] = (bits[chosen].astype('int32') + steps).astype('uint16')
    return bits.view(BF16)


class GemmContract(common.OracleContract):
    TASK, ACTIVE = 'gemm', True

    def test_real_runs_are_refused_until_calibrated(self):
        calibrated = self.shape.task_id in json.loads(task_registry.HARNESS_CALIBRATION.read_text())['tasks']
        if calibrated:
            self.assertEqual(task_registry.require_runnable('gemm', self.SHAPE), self.shape)
        else:
            with self.assertRaisesRegex(task_registry.UncalibratedTask, 'TODO\\(B200\\)'):
                task_registry.require_runnable('gemm', self.SHAPE)

    def test_prompt_states_the_shapes_and_the_entry(self):
        prompt = task_registry.task_prompt('gemm', self.SHAPE, 48, 32768)
        size = self.oracle.M
        for text in ('exporting gemm(A,B,C)', f'{size}x{size} BF16 inputs and output', f'M=N=K={size}',
                     'Budget: 48 turns, 32768 context tokens.'):
            self.assertIn(text, prompt)

    def test_the_cases_are_the_former_workers(self):
        former = list(former_cases(self.oracle.M, 1234))
        cases = list(self.oracle.cases(1234))
        self.assertEqual([name for name, _ in cases], [name for name, *_ in former])
        for (name, inputs), (_, a, b) in zip(cases, former):
            with self.subTest(case=name):
                self.assertEqual(inputs['A'].tobytes(), a.astype(BF16).tobytes())
                self.assertEqual(inputs['B'].tobytes(), b.astype(BF16).tobytes())

    def test_each_element_is_accepted_exactly_as_by_the_former_worker(self):
        rng = np.random.default_rng(5)
        for name, inputs in self.oracle.cases(1234):
            expected = self.oracle.reference(inputs)
            state = common.worker.initial_state(self.oracle, inputs, expected)
            self.assertEqual(expected['exact'].mean(), 1 if name in EXACT else 0, name)
            good = expected['C'].astype(BF16)
            for steps in (0, 1, -1, 2, -2, 8):
                with self.subTest(case=name, steps=steps):
                    c = nudged(good, steps, rng)
                    former = former_verdict(name, inputs['A'], inputs['B'], c)
                    check = self.oracle.assess(state, {**state, 'C': c}, expected)
                    self.assertEqual(check['failed_elements'], int((~former).sum()))
                    if steps == 0:
                        self.assertTrue(check['ok'] and former.all())

    def test_wrong_kernels_are_rejected(self):
        def product(a, b, dtype='float32'):
            return (a.astype('float32') @ b.astype('float32').T).astype(dtype).astype(BF16)

        def low_precision(state):
            total = np.zeros(state['C'].shape, dtype=BF16)
            a, b = (state[name].astype('float32') for name in 'AB')
            step = max(1, a.shape[1] // 16)
            for k in range(0, a.shape[1], step):  # partial sums kept in BF16
                total = (total.astype('float32') + a[:, k:k+step] @ b[:, k:k+step].T).astype(BF16)
            return {**state, 'C': total}

        self.assert_rejected(lambda s: {**s, 'C': product(s['A'], s['B'].T)}, ['permutation'])
        self.assert_rejected(lambda s: {**s, 'C': product(s['A'], s['B']).T}, ['permutation'])
        self.assert_rejected(low_precision, ['cancellation'])
        self.assert_rejected(lambda s: s, self.spec['cases'])  # never written

        def last_row_missing(state):
            c = product(state['A'], state['B'])
            c[-1] = state['C'][-1]
            return {**state, 'C': c}
        self.assert_rejected(last_row_missing, self.spec['cases'])

        def changed_input(state):
            c = product(state['A'], state['B'])
            state['A'].view('uint16')[0, 0] ^= 1
            return {**state, 'C': c}
        self.assert_rejected(changed_input, self.spec['cases'])


class Gemm128Tests(GemmContract, unittest.TestCase):
    pass


class Gemm1024Tests(GemmContract, unittest.TestCase):
    SHAPE = '1024'


class Gemm2048Tests(GemmContract, unittest.TestCase):
    SHAPE = '2048'


if __name__ == '__main__':
    unittest.main()
