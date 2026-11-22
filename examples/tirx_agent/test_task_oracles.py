"""CPU oracles of the registry's new tasks: cases, tolerances, Torch agreement and wrong kernels.

Each "kernel" here is a NumPy/Torch stand-in run through task_worker.check_cases, the same case
loop the judge's measure step runs around the real candidate.
"""
import importlib
from pathlib import Path
import sys
import unittest

import ml_dtypes
import numpy as np

from . import task_registry

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
sys.path.insert(0, str(BASE))
worker = importlib.import_module('task_worker')
BF16 = ml_dtypes.bfloat16
NEW_TASKS = {}


def oracle_for(task_name):
    task = task_registry.get_task(task_name)
    return task, importlib.import_module(task.oracle['module'].removesuffix('.py'))


def run_torch(oracle):
    """A correct stand-in kernel: the oracle's Torch implementation on CPU."""
    dtypes = {name: dtype for name, _, dtype, _ in oracle.BUFFERS}

    def run(state):
        tensors = [worker.to_torch(state[name], 'cpu') for name in worker.parameter_names(oracle)]
        return {**state, **{name: worker.from_torch(value, dtypes[name])
                            for name, value in oracle.torch_reference(*tensors).items()}}
    return run


class OracleContract:
    """Checks every registry oracle module must pass; subclasses set TASK."""
    TASK = None

    @classmethod
    def setUpClass(cls):
        cls.task, cls.oracle = oracle_for(cls.TASK)
        cls.shape = cls.task.shape()

    def kernel_result(self, run, seed=0):
        return worker.check_cases(self.oracle, seed, run, 'cpu')

    def assert_rejected(self, run, cases=None, seed=0):
        """`run` fails some case (or each of `cases`, checked one at a time)."""
        for name, inputs in self.oracle.cases(seed):
            if cases is not None and name not in cases:
                continue
            expected = self.oracle.reference(inputs)
            state = worker.initial_state(self.oracle, inputs, expected)
            check = self.oracle.assess(state, run({k: v.copy() for k, v in state.items()}), expected)
            if cases is None and not check['ok']:
                return
            if cases is not None:
                with self.subTest(case=name):
                    self.assertFalse(check['ok'], check)
        if cases is None:
            self.fail('No case rejected the wrong kernel')

    def test_registry_entry_matches_the_oracle_module(self):
        oracle, task, shape = self.oracle, self.task, self.shape
        self.assertEqual(task.status, 'cpu_only')
        self.assertEqual(oracle.TASK_ID, shape.task_id)
        self.assertEqual(oracle.ENTRY, task.entry)
        self.assertEqual(worker.parameter_names(oracle), task.parameters)
        self.assertEqual([name for name, _ in oracle.cases(0)], task.oracle['cases'])
        self.assertEqual(oracle.TOLERANCE, task.oracle['tolerance'])
        self.assertEqual(shape.reference, task.oracle['module'])
        self.assertEqual(shape.generated_files, {shape.worker: (
            "import json\nfrom task_worker import main\nprint(json.dumps(main('"
            + task.oracle['module'].removesuffix('.py') + "')))\n")})
        self.assertTrue({'task_worker.py', 'oracle_common.py', task.oracle['module']} <= set(task.trusted_files))
        for _, buffer_shape, dtype, role in oracle.BUFFERS:
            self.assertIn(dtype, worker.DTYPES)
            self.assertIn(role, ('input', 'output', 'inout'))
        self.assertEqual(oracle.BUFFERS[-1][3] in ('output', 'inout'), True)
        self.assertTrue(all(role == 'input' for *_, role in oracle.BUFFERS[:-1]),
                        'the source contract lets a kernel write only its last parameter')

    def test_prompt_states_the_shapes_and_the_entry(self):
        prompt = task_registry.task_prompt(self.TASK, None, 48, 32768)
        self.assertIn(f'exporting {self.oracle.ENTRY}({",".join(self.task.parameters)})', prompt)
        for _, buffer_shape, _, _ in self.oracle.BUFFERS:
            self.assertIn('[' + ','.join(map(str, buffer_shape)) + ']', prompt)
        self.assertIn('Budget: 48 turns, 32768 total context tokens.', prompt)

    def test_trusted_files_and_entry_are_complete(self):
        task_id, entry, reference, files = task_registry.trusted_files(self.TASK)
        self.assertEqual((task_id, entry, reference), (self.shape.task_id, self.shape.worker, self.shape.reference))
        for module in ('task_worker', 'oracle_common', self.task.oracle['module'].removesuffix('.py')):
            self.assertIn(module + '.py', files)
        imported = {line.split()[1] for source in files.values() for line in source.splitlines()
                    if line.startswith('from ') and not line.startswith('from .')}
        local = {name.removesuffix('.py') for name in files}
        self.assertTrue({m for m in imported if (BASE / f'{m}.py').exists()} <= local)

    def test_real_runs_are_refused_until_calibrated(self):
        with self.assertRaisesRegex(ValueError, 'cpu_only'):
            task_registry.require_runnable(self.TASK)
        with self.assertRaisesRegex(task_registry.UncalibratedTask, 'TODO\\(B200\\)'):
            task_registry.calibration(self.shape.task_id)
        self.assertNotIn(self.TASK, task_registry.task_ids())

    def test_cases_are_deterministic_finite_and_well_formed(self):
        first, again, other = (list(self.oracle.cases(s)) for s in (7, 7, 8))
        self.assertEqual([n for n, _ in first], [n for n, _ in other])
        differs = False
        for (name, a), (_, b), (_, c) in zip(first, again, other):
            for buffer, value in a.items():
                self.assertTrue(np.array_equal(value.view(np.uint8), b[buffer].view(np.uint8)))
                differs |= not np.array_equal(value.view(np.uint8), c[buffer].view(np.uint8))
        self.assertTrue(differs, 'the seed must change the random cases')
        specs = {name: (shape, dtype) for name, shape, dtype, role in self.oracle.BUFFERS if role != 'output'}
        for name, inputs in first:
            self.assertEqual(set(inputs), set(specs))
            for buffer, (shape, dtype) in specs.items():
                self.assertEqual((tuple(inputs[buffer].shape), str(inputs[buffer].dtype)), (tuple(shape), dtype))

    def test_torch_and_cpu_oracles_agree_on_every_case(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                reports, failure, _ = self.kernel_result(run_torch(self.oracle), seed)
                self.assertIsNone(failure)
                self.assertEqual(len(reports), len(self.task.oracle['cases']))

    def test_untouched_outputs_never_pass(self):
        self.assert_rejected(lambda state: state, cases=self.task.oracle['cases'])

    def test_numsim_case_is_one_of_the_cases(self):
        name, inputs = self.oracle.numsim_case()
        self.assertIn(name, self.task.oracle['cases'])
        reference = dict(self.oracle.cases(0))[name]
        for buffer, value in inputs.items():
            self.assertTrue(np.array_equal(value.view(np.uint8), reference[buffer].view(np.uint8)))

    def test_non_finite_inputs_are_outside_the_contract(self):
        name, inputs = next(iter(self.oracle.cases(0)))
        for bad in (np.nan, np.inf, -np.inf):
            broken = {k: v.copy() for k, v in inputs.items()}
            buffer = next(n for n, _, d, r in self.oracle.BUFFERS if r != 'output' and d == 'bfloat16')
            broken[buffer].reshape(-1)[0] = bad
            with self.subTest(value=bad), self.assertRaises(ValueError):
                self.oracle.reference(broken)


def mutate(oracle, change):
    """A wrong kernel: the Torch result, then `change(state, result)` applied to it."""
    correct = run_torch(oracle)

    def run(state):
        before = {k: v.copy() for k, v in state.items()}
        return change(before, correct(state))
    return run


class SiluAndMulTests(OracleContract, unittest.TestCase):
    TASK = 'silu_and_mul'

    def kernel(self, function):
        D = self.oracle.D

        def run(state):
            x = state['X'].astype('float32')
            return {**state, 'Y': function(x[:, :D], x[:, D:]).astype('float32').astype(BF16)}
        return run

    def test_reference_values(self):
        o = self.oracle
        x = np.zeros((o.T, 2 * o.D), dtype='float32')
        x[0, 0], x[0, o.D] = 1.0, 3.0
        x[1, 1], x[1, o.D + 1] = -2.0, 0.5
        expected = o.reference({'X': x.astype(BF16)})['Y']
        self.assertAlmostEqual(expected[0, 0], 3 / (1 + np.exp(-1.0)), places=12)
        self.assertAlmostEqual(expected[1, 1], -1 / (1 + np.exp(2.0)), places=12)
        self.assertEqual(expected[2, 5], 0.0)

    def test_flush_to_zero_and_double_rounding_are_accepted(self):
        def ftz(a, b):
            a, b = (np.where(np.abs(v) < 2.0**-126, 0, v) for v in (a, b))
            silu = (a / (1 + np.exp(-a))).astype(BF16).astype('float32')  # vLLM rounds silu first
            return silu * b
        _, failure, _ = self.kernel_result(self.kernel(ftz))
        self.assertIsNone(failure)

    def test_wrong_kernels_are_rejected(self):
        D = self.oracle.D
        sigmoid = lambda a: 1 / (1 + np.exp(-a))
        wrong = {
            'swapped_halves': lambda a, b: b * sigmoid(b) * a,
            'sigmoid_only': lambda a, b: sigmoid(a) * b,
            'tanh_gelu': lambda a, b: 0.5 * a * (1 + np.tanh(0.7978845608 * (a + 0.044715 * a**3))) * b,
            'bf16_gate_product': lambda a, b: (a * sigmoid(a)).astype(BF16).astype('float32') * b.astype(BF16).astype('float32') * (1 + 2.0**-6),
        }
        for name, function in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(function))

        def last_row_missing(before, after):
            after['Y'][-1] = before['Y'][-1]
            return after

        def input_clobbered(before, after):
            after['X'] = after['X'].copy()
            after['X'][0, 0] = np.array(123.0, dtype=BF16)
            return after
        for name, change in (('last_row_missing', last_row_missing), ('input_clobbered', input_clobbered)):
            with self.subTest(kernel=name):
                self.assert_rejected(mutate(self.oracle, change))
        del D


class AddRmsnormTests(OracleContract, unittest.TestCase):
    TASK = 'add_rmsnorm'

    def kernel(self, update):
        """A stand-in kernel computing new (x, residual) rows from float32 x, residual and w."""
        o = self.oracle

        def run(state):
            xr = state['XR'].copy()
            x, r = xr[0, :, :o.D].astype('float32'), xr[1, :, :o.D].astype('float32')
            new_x, new_r = update(x, r, state['W'].astype('float32'), xr)
            xr[0, :, :o.D] = np.asarray(new_x, dtype='float32').astype(BF16)
            xr[1, :, :o.D] = np.asarray(new_r, dtype='float32').astype(BF16)
            return {**state, 'XR': xr}
        return run

    @staticmethod
    def normalize(z, w, eps=1e-6):
        return z / np.sqrt(np.mean(z * z, axis=-1, keepdims=True) + eps) * (1 + w)

    def test_reference_semantics_on_known_rows(self):
        o = self.oracle
        cases = dict(o.cases(0))
        expected = o.reference(cases['cancelling_rows'])
        self.assertTrue((expected['output'][0] == 0).all() and (np.asarray(expected['residual'][0], 'float64') == 0).all())
        residual = np.asarray(o.reference(cases['rounding_ties'])['residual'][0], dtype='float64')
        self.assertTrue((residual[:, 0::2] == 1.0).all())  # 1 + 2^-8: tie to even
        self.assertTrue((residual[:, 1::2] == 1 + 2.0**-6).all())  # 1 + 3 * 2^-8: tie to even, up
        unit = cases['unit_offset_weight']
        out = o.reference(unit)['output'][0]
        self.assertTrue((out[:, ::3] == 0).all(), 'w = -1 must zero the column exactly')
        padding = unit['XR'][:, :, o.D:]
        self.assertTrue(np.isnan(padding[:, :, 0].astype('float32')).all())

    def test_vllm_style_and_flushed_kernels_are_accepted(self):
        def stored_residual(x, r, w, xr):
            z = x + r
            stored = z.astype(BF16).astype('float32')
            rms = np.sqrt(np.mean(z * z, axis=-1, keepdims=True) + 1e-6)
            return stored / rms * (1 + w), z
        _, failure, _ = self.kernel_result(self.kernel(stored_residual))
        self.assertIsNone(failure)

        def flushed(x, r, w, xr):
            x, r, w = (np.where(np.abs(v) < 2.0**-126, 0, v).astype('float32') for v in (x, r, w))
            z = x + r
            return self.normalize(z, w), z
        _, failure, _ = self.kernel_result(self.kernel(flushed))
        self.assertIsNone(failure)

    def test_in_place_aliasing_bugs_are_rejected(self):
        D = self.oracle.D
        half = D // 2

        def residual_from_updated_x(x, r, w, xr):
            z = x + r
            new_x = self.normalize(z, w).astype(BF16).astype('float32')
            return new_x, new_x + r  # residual computed after x was overwritten

        def re_added_residual(x, r, w, xr):
            z = x + r
            stored = z.astype(BF16).astype('float32')
            return self.normalize(x + stored, w), z  # reads the updated residual and adds x again

        def stale_half_row(x, r, w, xr):
            # Two CTAs per row: the second half's residual was already updated when the
            # first CTA read it for the row's sum of squares.
            z = x + r
            seen = z.copy()
            seen[:, half:] = x[:, half:] + z[:, half:].astype(BF16).astype('float32')
            rms = np.sqrt(np.mean(seen * seen, axis=-1, keepdims=True) + 1e-6)
            return z / rms * (1 + w), z

        def applied_twice(x, r, w, xr):
            z = x + r
            x1 = self.normalize(z, w).astype(BF16).astype('float32')
            r1 = z.astype(BF16).astype('float32')
            z2 = x1 + r1
            return self.normalize(z2, w), z2

        for name, update in (('residual_from_updated_x', residual_from_updated_x),
                             ('re_added_residual', re_added_residual),
                             ('stale_half_row', stale_half_row), ('applied_twice', applied_twice)):
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(update))

    def test_formula_errors_are_rejected(self):
        wrong = {
            'w_not_one_plus_w': lambda x, r, w, xr: (self.normalize(x + r, w - 1), x + r),
            'eps_outside_root': lambda x, r, w, xr: ((x + r) / (np.sqrt(np.mean((x + r)**2, axis=-1, keepdims=True)) + 1e-6) * (1 + w), x + r),
            'eps_1e-5': lambda x, r, w, xr: (self.normalize(x + r, w, 1e-5), x + r),
            'normalize_x_not_sum': lambda x, r, w, xr: (self.normalize(x, w), x + r),
            'residual_unchanged': lambda x, r, w, xr: (self.normalize(x + r, w), r),
        }
        for name, update in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(update))

        o = self.oracle

        def mean_over_padding(x, r, w, xr):
            full = xr.astype('float32')
            z_full = full[0] + full[1]
            rms = np.sqrt(np.mean(z_full * z_full, axis=-1, keepdims=True) + 1e-6)
            return (x + r) / rms * (1 + w), x + r
        self.assert_rejected(self.kernel(mean_over_padding))

    def test_untouched_memory_must_be_preserved(self):
        o = self.oracle

        def padding_zeroed(before, after):
            after['XR'] = after['XR'].copy()
            after['XR'][:, :, o.D:] = np.array(0, dtype=BF16)
            return after

        def one_padding_element(before, after):
            after['XR'] = after['XR'].copy()
            after['XR'][1, -1, -1] = np.array(1.0, dtype=BF16)
            return after

        def weight_written(before, after):
            after['W'] = after['W'].copy()
            after['W'][0] = np.array(0.5, dtype=BF16)
            return after
        for name, change in (('padding_zeroed', padding_zeroed), ('one_padding_element', one_padding_element),
                             ('weight_written', weight_written)):
            with self.subTest(kernel=name):
                self.assert_rejected(mutate(o, change), cases=self.task.oracle['cases'])


if __name__ == '__main__':
    unittest.main()
