"""CPU oracles of the registry's new tasks: cases, tolerances, Torch agreement and wrong kernels.

Each "kernel" here is a NumPy/Torch stand-in run through task_worker.check_cases, the same case
loop the judge's measure step runs around the real candidate.
"""
import hashlib
import importlib
import itertools
from pathlib import Path
import sys
import types
import unittest

import ml_dtypes
import numpy as np

from . import task_registry

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
sys.path.insert(0, str(BASE))
worker = importlib.import_module('task_worker')
BF16 = ml_dtypes.bfloat16
NEW_TASKS = {}


def oracle_for(task_name, shape=None):
    """(task, the oracle module of its shape)."""
    task = task_registry.get_task(task_name)
    return task, importlib.import_module(task.shape(shape).oracle['module'].removesuffix('.py'))


def run_torch(oracle):
    """A correct stand-in kernel: the oracle's Torch implementation on CPU."""
    dtypes = {name: dtype for name, _, dtype, _ in oracle.BUFFERS}

    def run(state):
        tensors = [worker.to_torch(state[name], 'cpu') for name in worker.parameter_names(oracle)]
        return {**state, **{name: worker.from_torch(value, dtypes[name])
                            for name, value in oracle.torch_reference(*tensors).items()}}
    return run


class OracleContract:
    """Checks every registry oracle module must pass; subclasses set TASK (and ACTIVE once the
    task is calibrated on the B200 and activated), and SHAPE for a non-default shape (CALIBRATED once
    that shape has its B200 reference time)."""
    TASK = None
    ACTIVE = False
    SHAPE = None
    CALIBRATED = False

    @classmethod
    def setUpClass(cls):
        cls.task, cls.oracle = oracle_for(cls.TASK, cls.SHAPE)
        cls.shape = cls.task.shape(cls.SHAPE)
        cls.spec = cls.shape.oracle

    def kernel_result(self, run, seed=0):
        """The judge's verdict; a kernel it accepts must pass the NumSim case too."""
        result = worker.check_cases(self.oracle, seed, run, 'cpu')
        if result[1] is None:
            self.assertTrue(self.numsim_check(run)['ok'], 'the NumSim case fails a kernel that grading accepts')
        return result

    def numsim_check(self, run):
        """The verdict on `run` of the NumSim case, the only one a kernel's author can run."""
        if 'numsim' not in type(self).__dict__:
            inputs = self.oracle.numsim_case()[1]
            expected = self.oracle.reference(inputs)
            type(self).numsim = worker.initial_state(self.oracle, inputs, expected), expected
        state, expected = self.numsim
        return self.oracle.assess(state, run({k: v.copy() for k, v in state.items()}), expected)

    def assert_rejected(self, run, cases=None, seed=0, numsim=True):
        """`run` fails some case (or each of `cases`, checked one at a time), and the NumSim case: a kernel that passes
        there must not fail in grading. numsim=False: a mistake that case cannot show."""
        if numsim:
            self.assertFalse(self.numsim_check(run)['ok'], 'the NumSim case passes a kernel that grading rejects')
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
        self.assertEqual(task.status, 'active' if self.ACTIVE else 'cpu_only')
        self.assertEqual(oracle.TASK_ID, shape.task_id)
        self.assertEqual(oracle.ENTRY, task.entry)
        self.assertEqual(worker.parameter_names(oracle), task.parameters)
        self.assertEqual([name for name, _ in oracle.cases(0)], self.spec['cases'])
        self.assertEqual(oracle.TOLERANCE, self.spec['tolerance'])
        self.assertEqual(shape.reference, self.spec['module'])
        self.assertEqual(shape.generated_files, {shape.worker: (
            "import json\nfrom task_worker import main\nprint(json.dumps(main('"
            + self.spec['module'].removesuffix('.py') + "')))\n")})
        self.assertTrue({'task_worker.py', 'oracle_common.py', self.spec['module']} <= set(task.trusted_files))
        for _, buffer_shape, dtype, role in oracle.BUFFERS:
            self.assertIn(dtype, worker.DTYPES)
            self.assertIn(role, ('input', 'output', 'inout'))
        self.assertEqual(oracle.BUFFERS[-1][3] in ('output', 'inout'), True)
        self.assertTrue(all(role == 'input' for *_, role in oracle.BUFFERS[:-1]),
                        'the source contract lets a kernel write only its last parameter')

    def test_prompt_states_the_shapes_and_the_entry(self):
        prompt = task_registry.task_prompt(self.TASK, self.SHAPE, 48, 32768)
        self.assertIn(f'exporting {self.oracle.ENTRY}({",".join(self.task.parameters)})', prompt)
        for _, buffer_shape, _, _ in self.oracle.BUFFERS:
            self.assertIn('[' + ','.join(map(str, buffer_shape)) + ']', prompt)
        self.assertIn('Budget: 48 turns, 32768 context tokens.', prompt)

    def test_trusted_files_and_entry_are_complete(self):
        task_id, entry, reference, files = task_registry.trusted_files(self.TASK, self.SHAPE)
        self.assertEqual((task_id, entry, reference), (self.shape.task_id, self.shape.worker, self.shape.reference))
        for module in ('task_worker', 'oracle_common', self.spec['module'].removesuffix('.py')):
            self.assertIn(module + '.py', files)
        imported = {line.split()[1] for source in files.values() for line in source.splitlines()
                    if line.startswith('from ') and not line.startswith('from .')}
        local = {name.removesuffix('.py') for name in files}
        self.assertTrue({m for m in imported if (BASE / f'{m}.py').exists()} <= local)

    def test_real_runs_are_refused_until_calibrated(self):
        if self.SHAPE is not None:
            self.assertEqual(task_registry.sandbox_shape(self.TASK, self.SHAPE), self.SHAPE)
            if self.CALIBRATED:
                self.assertEqual(task_registry.require_runnable(self.TASK, self.SHAPE).task_id, self.shape.task_id)
                return
            if not self.ACTIVE:  # its task cannot run yet either
                with self.assertRaisesRegex(ValueError, 'cpu_only'):
                    task_registry.require_runnable(self.TASK, self.SHAPE)
                return
            with self.assertRaisesRegex(task_registry.UncalibratedTask, 'TODO\\(B200\\)'):
                task_registry.require_runnable(self.TASK, self.SHAPE)
            return
        if self.ACTIVE:
            self.assertEqual(task_registry.require_runnable(self.TASK).task_id, self.shape.task_id)
            self.assertGreater(task_registry.calibration(self.shape.task_id)['reference_ms'], 0)
            self.assertEqual(task_registry.task_ids()[self.TASK], self.shape.task_id)
            return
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
                self.assertEqual(len(reports), len(self.spec['cases']))

    def test_untouched_outputs_never_pass(self):
        self.assert_rejected(lambda state: state, cases=self.spec['cases'])

    def test_numsim_case_is_fixed_well_formed_and_named(self):
        """It need not be one of the graded cases: none of them alone fails every usual mistake (assert_rejected)."""
        name, inputs = self.oracle.numsim_case()
        self.assertIn(f'numsim_case ({name})', self.shape.cpu_gate['numsim'])
        guide = (BASE / 'docs' / self.shape.docs).read_text()
        self.assertRegex(guide, f'it runs one {name.replace("_", "[- ]")} (unequal-groups )?case;')
        again = self.oracle.numsim_case()[1]
        specs = {buffer: (shape, dtype) for buffer, shape, dtype, role in self.oracle.BUFFERS if role != 'output'}
        self.assertEqual({b: (x.shape, str(x.dtype)) for b, x in inputs.items()}, specs)
        for buffer, value in inputs.items():
            self.assertEqual(value.tobytes(), again[buffer].tobytes())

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
    ACTIVE = True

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
            'zero_below_-20': lambda a, b: np.where(a < -20, 0, a * sigmoid(a)) * b,
            'products_within_fp16': lambda a, b: np.clip(a * sigmoid(a) * b, -65504, 65504),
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
    ACTIVE = True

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
            'eps_1e-8': lambda x, r, w, xr: (self.normalize(x + r, w, 1e-8), x + r),
            'no_eps': lambda x, r, w, xr: (self.normalize(x + r, w, 0), x + r),
            'fp16_squares': lambda x, r, w, xr: ((x + r) / np.sqrt(np.mean(((x + r).astype('float16')**2).astype('float32'), axis=-1, keepdims=True) + 1e-6) * (1 + w), x + r),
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
                self.assert_rejected(mutate(o, change), cases=self.spec['cases'])


qf = importlib.import_module('quant_formats')


def bf16_values(limit):
    """Every finite BF16 value with magnitude <= limit, as float64."""
    values = np.arange(2**16, dtype='uint32').astype('uint16').view(BF16).astype('float64')
    return values[np.isfinite(values) & (np.abs(values) <= limit)]


class QuantFormatTests(unittest.TestCase):
    """The exact codecs against ml_dtypes and Torch, which implement the OCP formats independently."""

    def test_e4m3_matches_ml_dtypes_and_torch_on_every_bf16_value_and_midpoint(self):
        import torch
        finite = qf.E4M3_VALUES
        midpoints = (finite[1:] + finite[:-1]) / 2
        values = np.concatenate([bf16_values(448), midpoints, -midpoints, np.nextafter(midpoints, 0),
                                 np.nextafter(midpoints, 1000)]).astype('float32').astype('float64')
        codes = qf.e4m3_encode(values)
        self.assertTrue(np.array_equal(codes, values.astype(ml_dtypes.float8_e4m3fn).view('uint8')))
        self.assertTrue(np.array_equal(codes, torch.from_numpy(values).to(torch.float8_e4m3fn).view(torch.uint8).numpy()))
        self.assertTrue(np.array_equal(qf.e4m3_decode(codes), values.astype(ml_dtypes.float8_e4m3fn).astype('float64')))

    def test_e4m3_ties_saturation_and_codes(self):
        self.assertEqual(qf.e4m3_encode([1.0625, 1.1875, 2.0**-10, 3 * 2.0**-10]).tolist(),
                         [0x38, 0x3A, 0x00, 0x02])  # ties to the even code
        self.assertEqual(qf.e4m3_encode([448, 449, 464, 1e30, -1e30, -0.0, -2.0**-12]).tolist(),
                         [0x7E, 0x7E, 0x7E, 0x7E, 0xFE, 0x80, 0x80])
        self.assertTrue(np.array_equal(qf.e4m3_encode(qf.E4M3_VALUES), np.arange(127)))
        for bad in (np.nan, np.inf):
            with self.assertRaises(ValueError):
                qf.e4m3_encode([bad])
        with self.assertRaises(ValueError):
            qf.e4m3_decode([0x7F])

    def test_e2m1_matches_ml_dtypes_with_ties_and_saturation(self):
        # float32 values: ml_dtypes before 0.7 (the image pins 0.6.0) converts float64 through
        # float32, which double-rounds a float64 just beside a midpoint onto the midpoint.
        grid = qf.E2M1_VALUES.astype('float32')
        midpoints = (grid[1:] + grid[:-1]) / 2
        values = np.concatenate([grid, -grid, midpoints, -midpoints, np.nextafter(midpoints, np.float32(0)),
                                 np.nextafter(midpoints, np.float32(10)), np.linspace(-6, 6, 4097, dtype='float32')])
        codes = qf.e2m1_encode(values)
        reference = values.astype(ml_dtypes.float4_e2m1fn).astype('float64')
        self.assertTrue(np.array_equal(qf.e2m1_decode(codes), reference))
        self.assertEqual(qf.e2m1_encode([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, 1e9, -1e9, -0.1]).tolist(),
                         [0, 2, 2, 4, 4, 6, 6, 7, 7, 15, 8])

    def test_e2m1_packing_puts_the_even_element_in_the_low_nibble(self):
        codes = np.array([[1, 2, 15, 0]], dtype='uint8')
        packed = qf.pack_e2m1(codes)
        self.assertEqual(packed.tolist(), [[0x21, 0x0F]])
        self.assertTrue(np.array_equal(qf.unpack_e2m1(packed), codes))

    def test_ue8m0_ceil_is_the_power_of_two_ceiling(self):
        rng = np.random.default_rng(0)
        normal = np.ldexp(rng.uniform(1, 2, 20000), rng.integers(-126, 127, 20000)).astype('float32')
        expected = np.clip(np.ceil(np.log2(normal.astype('float64'))) + 127, 0, 254)
        self.assertTrue(np.array_equal(qf.ue8m0_ceil(normal), expected))
        powers = np.ldexp(1.0, np.arange(-126, 128)).astype('float32')
        self.assertTrue(np.array_equal(qf.ue8m0_ceil(powers), np.clip(np.arange(-126, 128) + 127, 0, 254)))
        subnormal = np.array([2.0**-149, 2.0**-127, 2.0**-127 + 2.0**-149, 2.0**-126 - 2.0**-149], dtype='float32')
        self.assertEqual(qf.ue8m0_ceil(subnormal).tolist(), [0, 0, 1, 1])
        self.assertEqual(qf.ue8m0_ceil(np.array([0.0, -1.0, 3e38, 2.0**127 * 1.5], dtype='float32')).tolist(), [0, 0, 254, 254])
        self.assertEqual(qf.ue8m0_decode([127, 0, 254]).tolist(), [1.0, 2.0**-127, 2.0**127])


def quant_kernel(oracle, quantize):
    """A stand-in quantization kernel: Q = quantize(x float32 [T, D], state) as (data, scales)."""
    def run(state):
        data, scales = quantize(state['X'].astype('float32'), state)
        return {**state, 'Q': np.concatenate([np.asarray(data, 'uint8').reshape(-1),
                                              np.asarray(scales, 'uint8').reshape(-1)])}
    return run


def mxfp8_numpy(x, *, scale_rule='rceil', rounding='rne', ftz=(), zero_inv=True):
    """An MXFP8 kernel written from the spec, with switchable mistakes. ftz: the subnormals it flushes, any of 'amax'
    (inputs, for the maximum), 'codes' (inputs, for the codes), 'odd codes' and 'product'. zero_inv=False: inv is
    2^127 under scale 0, as in the only recorded kernels that failed on tiny_and_subnormal alone."""
    T, D = x.shape
    zeroed = np.where(np.abs(x) < 2.0**-126, 0, x).astype('float32')
    amax = np.abs(zeroed if 'amax' in ftz else x).reshape(T, D // 32, 32).max(axis=-1)
    x = np.array(x)
    for flushed, part in (('codes', np.s_[:]), ('odd codes', np.s_[:, 1::2])):
        if flushed in ftz:
            x[part] = zeroed[part]
    blocks = x.reshape(T, D // 32, 32).astype('float64')
    product = (amax.astype('float32') * (np.float32(1) / np.float32(448))).astype('float64')
    if 'product' in ftz:
        product = np.where(product < 2.0**-126, 0, product)
    with np.errstate(divide='ignore'):
        if scale_rule == 'rceil':
            exponent = np.ceil(np.log2(product))
        elif scale_rule == 'ocp_floor':  # OCP MX v1.0: floor(log2 amax) - 8
            exponent = np.floor(np.log2(amax)) - 8
        else:  # round to the nearest power of two
            exponent = np.round(np.log2(product))
    scales = np.where(product > 0, np.clip(exponent + 127, 0, 254), 0).astype('int64')
    inv = np.where((scales == 0) & zero_inv, 0.0, np.ldexp(1.0, 127 - scales))
    values = np.clip(blocks * inv[..., None], -448, 448)
    if rounding == 'trunc':
        index = np.searchsorted(qf.E4M3_VALUES, np.abs(values), side='right') - 1
        codes = (np.where(values < 0, 0x80, 0) | index).astype('uint8')
    else:
        codes = values.astype(ml_dtypes.float8_e4m3fn).view('uint8')
    return codes.reshape(T, D), scales.astype('uint8')


class Mxfp8Tests(OracleContract, unittest.TestCase):
    TASK = 'mxfp8_quantize'
    ACTIVE = True

    def single_block(self, values):
        x = np.zeros((self.oracle.T, self.oracle.D), dtype='float32')
        x[0, :32] = values
        codes, scales = self.oracle.reference({'X': x.astype(BF16)})['as_is']
        return codes[0, :32], scales[0, 0], scales[0, 1]

    def test_reference_scale_encoding_is_bit_exact(self):
        codes, scale, empty = self.single_block(np.ones(32))
        self.assertEqual((scale, empty), (119, 0))  # ceil(log2(1/448)) = -8; all-zero block: 0
        self.assertTrue((codes == 0x78).all())  # 1 * 2^8 = 256 = 0x78
        for k in (-20, 0, 7):
            codes, scale, _ = self.single_block(np.r_[448.0 * 2.0**k, np.zeros(31)])
            self.assertEqual((scale, codes[0]), (127 + k, 0x7E))
        codes, scale, _ = self.single_block(np.r_[-(2.0**10), np.full(31, 2.0**3)])
        self.assertEqual(scale, 127 + 10 - 8)  # 2^10 / 448 -> 2^2
        self.assertEqual((codes[0], codes[1]), (0xF8, 0x40))  # -1024 / 4 = -256, 8 / 4 = 2

    def test_any_mix_of_flushed_subnormals_is_accepted_as_the_prompt_says(self):
        prompt = ' '.join(task_registry.task_prompt(self.TASK, self.SHAPE, 48, 32768).split())
        self.assertIn('. FP32 subnormals, in the inputs and in the product amax * fp32(1/448), may be flushed to zero. ', prompt)
        parts = ('amax', 'codes', 'odd codes', 'product')
        mixes = [mix for n in range(len(parts) + 1) for mix in itertools.combinations(parts, n)]
        differ = set()
        for name, inputs in self.oracle.cases(0):
            subnormal = ((np.abs(inputs['X'].astype('float32')) < 2.0**-126) & (inputs['X'] != 0)).any()
            if not subnormal:
                continue  # nothing to flush: every mix is the same kernel
            expected = self.oracle.reference(inputs)
            state = worker.initial_state(self.oracle, inputs, expected)
            for mix in mixes:
                with self.subTest(case=name, flushed=mix):
                    after = quant_kernel(self.oracle, lambda x, s: mxfp8_numpy(x, ftz=mix))({k: v.copy() for k, v in state.items()})
                    self.assertTrue(self.oracle.assess(state, after, expected)['ok'])
                    differ.add(hashlib.sha256(after['Q'].tobytes()).digest())
        self.assertGreater(len(differ), 3)  # the mixes are different kernels on these cases

    def test_codes_under_the_wrong_scale_or_without_a_subnormal_stay_rejected(self):
        self.assert_rejected(quant_kernel(self.oracle, lambda x, s: mxfp8_numpy(x, zero_inv=False)), ['tiny_and_subnormal'])
        def dropped(limit):  # flushes normal values too
            return quant_kernel(self.oracle, lambda x, s: (lambda c, sc: (np.where(np.abs(x) < limit, 0, c), sc))(*mxfp8_numpy(x)))
        self.assert_rejected(dropped(2.0**-124), ['tiny_and_subnormal'])
        def halved(x, s):  # a subnormal's code that is neither its own nor zero
            codes, scales = mxfp8_numpy(x)
            return np.where(np.abs(x) < 2.0**-126, codes ^ 1, codes), scales
        self.assert_rejected(quant_kernel(self.oracle, halved), ['tiny_and_subnormal'])

    def test_wrong_scale_rules_rounding_and_layouts_are_rejected(self):
        o = self.oracle
        wrong = {
            'ocp_floor_scale': lambda x, s: mxfp8_numpy(x, scale_rule='ocp_floor'),
            'nearest_power_scale': lambda x, s: mxfp8_numpy(x, scale_rule='round'),
            'nan_codes_in_zero_blocks': lambda x, s: (lambda c, sc: (np.where((sc == 0).repeat(32, axis=1), 0x7F, c), sc))(*mxfp8_numpy(x)),
            'least_scale_1': lambda x, s: (lambda c, sc: (c, np.maximum(sc, 1)))(*mxfp8_numpy(x)),
            'truncating_e4m3': lambda x, s: mxfp8_numpy(x, rounding='trunc'),
            'scale_off_by_one': lambda x, s: (lambda c, sc: (c, np.minimum(sc.astype('int64') + 1, 254)))(*mxfp8_numpy(x)),
            'swizzled_scales': lambda x, s: (lambda c, sc: (c, sc.reshape(o.T // 128, 4, 32, o.SCALES // 4, 4).transpose(0, 3, 2, 1, 4)))(*mxfp8_numpy(x)),
            'transposed_scales': lambda x, s: (lambda c, sc: (c, sc.T.copy()))(*mxfp8_numpy(x)),
        }
        for name, quantize in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(quant_kernel(o, quantize))

        def regions_swapped(state):
            data, scales = mxfp8_numpy(state['X'].astype('float32'))
            return {**state, 'Q': np.concatenate([scales.reshape(-1), data.reshape(-1)])}
        self.assert_rejected(regions_swapped)


def nvfp4_numpy(x, g, *, approximate=False, nibbles='low_first', scale_format='e4m3', saturate=True,
                flashinfer_zero=False):
    """An NVFP4 kernel written from the spec, with switchable mistakes; approximate=True mimics
    FlashInfer's reciprocal approximations (scale from vmax * rcp(6), ratio off by one ulp).
    flashinfer_zero=True mimics FlashInfer's zero-scale conventions: vmax / 6 flushed to zero when
    float32-subnormal, and an infinite ratio (all codes +-6) when the scale byte is zero but vmax isn't."""
    T, D = x.shape
    blocks = x.reshape(T, D // 16, 16).astype('float32')
    g = np.float32(g)
    vmax = np.abs(blocks).max(axis=-1)
    if approximate:
        sixth = vmax * (np.float32(1) / np.float32(6))
    else:
        sixth = vmax / np.float32(6)
    if flashinfer_zero:
        sixth = np.where(np.abs(sixth) < np.float32(2.0**-126), np.float32(0), sixth).astype('float32')
    s = g * sixth
    if scale_format == 'e4m3':
        scales = np.minimum(s, 448).astype(ml_dtypes.float8_e4m3fn)
        scale_values, scale_codes = scales.astype('float32'), scales.view('uint8')
    else:  # a UE8M0 power-of-two scale instead
        scale_codes = qf.ue8m0_ceil(s)
        scale_values = qf.ue8m0_decode(scale_codes).astype('float32')
    with np.errstate(divide='ignore'):
        ratio = np.where(scale_values > 0, g / scale_values, 0).astype('float32')
    if approximate:
        ratio = np.nextafter(ratio, np.float32(np.inf)).astype('float32')
    values = (blocks * ratio[..., None]).astype('float32')
    if flashinfer_zero:  # rcp(0) = inf: every nonzero element saturates to +-6
        values = np.where((scale_values == 0)[..., None] & (vmax > 0)[..., None] & (blocks != 0),
                          np.sign(blocks) * np.float32(6), values).astype('float32')
    if not saturate:
        values = np.where(np.abs(values) > 6, 0, values)
    codes = qf.e2m1_encode(np.clip(np.nan_to_num(values), -6, 6)).reshape(T, D)
    packed = qf.pack_e2m1(codes)
    if nibbles == 'high_first':
        packed = ((packed >> 4) | (packed << 4)).astype('uint8')
    return packed, scale_codes


def nvfp4_mistake(oracle, inputs, mistake=None):
    """What a kernel with one mistake (NVFP4_MISTAKES) writes for a case, or a correct kernel."""
    T, S, B = oracle.T, oracle.SCALES, 16
    x, g = np.asarray(inputs['X'], dtype='float32').reshape(T, S, B), np.float32(inputs['G'][0])
    x = {'row 0 for every row': lambda: np.broadcast_to(x[:1], x.shape),
         'block 0 for every block': lambda: np.broadcast_to(x[:, :1], x.shape),
         'neighbouring block': lambda: np.roll(x, 1, axis=1)}.get(mistake, lambda: x)()
    if mistake == 'ignores the global scale':
        g = np.float32(1)
    vmax = {'max over the first 8 values': lambda: np.abs(x[..., :8]).max(axis=-1),
            'max over the last 8 values': lambda: np.abs(x[..., 8:]).max(axis=-1),
            'max without absolute value': lambda: np.maximum(x.max(axis=-1), 0)}.get(
                mistake, lambda: np.abs(x).max(axis=-1))()
    s = (g * (vmax / np.float32(6))).astype('float32')
    scales = qf.e4m3_encode(s)
    if mistake == 'subnormal scales become zero':
        scales = np.where(s < 2.0**-6, 0, scales)
    elif mistake == 'scale rounded down':
        scales = np.searchsorted(qf.E4M3_VALUES, np.minimum(s, 448), side='right') - 1
    elif mistake == 'scale overflow gives NaN':
        scales = np.where(s >= 464, 0x7F, scales)
    decoded = qf.E4M3_VALUES[np.where(scales < 0x7F, scales, 0)]
    ratio = np.where(decoded > 0, g / np.where(decoded > 0, decoded, 1).astype('float32'), 0).astype('float32')
    scaled = np.clip((x * ratio[..., None]).astype('float32'), -1e30, 1e30).astype('float32')
    codes = qf.e2m1_encode(scaled)
    midpoints, magnitude = (qf.E2M1_VALUES[1:] + qf.E2M1_VALUES[:-1]) / 2, np.abs(scaled)
    index = {'ties away from zero': lambda: np.searchsorted(midpoints, magnitude, side='right'),
             'ties toward zero': lambda: np.searchsorted(midpoints, magnitude, side='left'),
             'codes rounded down': lambda: np.searchsorted(qf.E2M1_VALUES, magnitude, side='right') - 1}.get(mistake)
    if index:
        codes = index() | np.where(np.signbit(scaled), 8, 0)
    elif mistake == 'sign dropped':
        codes = codes & 7
    elif mistake == 'values above the maximum wrap':
        codes = np.where(magnitude > 6.5, codes & 8, codes)
    elif mistake == 'nibbles swapped':
        codes = codes.reshape(T, S, 8, 2)[..., ::-1].reshape(T, S, B)
    elif mistake == 'scales written column first':
        scales = scales.T.reshape(T, S)
    return {**inputs, 'Q': oracle.pack(codes.astype('uint8'), scales.astype('uint8'))}


# Every one but the two of a tie's direction, which the oracle accepts (SLACK), is wrong.
NVFP4_TIES = ('ties away from zero', 'ties toward zero')
NVFP4_MISTAKES = (
    'row 0 for every row', 'block 0 for every block', 'neighbouring block', 'max over the first 8 values',
    'max over the last 8 values', 'max without absolute value', 'ignores the global scale',
    'subnormal scales become zero', 'scale rounded down', 'scale overflow gives NaN', 'codes rounded down',
    'sign dropped', 'values above the maximum wrap', 'nibbles swapped', 'scales written column first')


class Nvfp4Tests(OracleContract, unittest.TestCase):
    TASK = 'nvfp4_quantize'
    ACTIVE = True

    def test_numsim_case_fails_every_mistake_that_grading_rejects(self):
        o = self.oracle
        visible = o.numsim_case()[1]
        expected = o.reference(visible)
        graded = [(inputs, o.reference(inputs)) for _, inputs in o.cases(7)]
        for mistake in (None, *NVFP4_TIES, *NVFP4_MISTAKES):
            with self.subTest(mistake=mistake):
                passes = all(o.assess(inputs, nvfp4_mistake(o, inputs, mistake), reference)['ok']
                             for inputs, reference in graded)
                self.assertEqual(passes, mistake not in NVFP4_MISTAKES)
                self.assertEqual(o.assess(visible, nvfp4_mistake(o, visible, mistake), expected)['ok'], passes)

    def test_reference_ties_codes_and_packing(self):
        o = self.oracle
        inputs = dict(o.cases(0))['rounding_ties']
        expected = o.reference(inputs)['as_is']
        self.assertTrue((expected['scales'] == 0x38).all())  # vmax 6, g 1: scale 1.0
        self.assertEqual(expected['codes'][0, 0].tolist(),
                         [0, 2, 2, 4, 4, 6, 6, 7, 8, 10, 10, 12, 12, 14, 14, 0])
        packed = o.pack(expected['codes'], expected['scales'])
        self.assertEqual(packed[:8].tolist(), [0x20, 0x42, 0x64, 0x76, 0xA8, 0xCA, 0xEC, 0x0E])

    def test_saturation_and_zero_scales(self):
        o = self.oracle
        expected = o.reference(dict(o.cases(0))['unit_global_saturation'])['as_is']
        self.assertTrue((expected['scales'] == 0x7E).any(), 'some scales saturate at 448')
        self.assertTrue((expected['scales'] == 0).any(), 'some scales underflow to zero')
        zero = expected['scales'] == 0
        self.assertTrue((expected['codes'][zero] & 0x7 == 0).all())
        saturated = expected['scales'] == 0x7E
        self.assertTrue((expected['codes'][saturated] & 0x7 == 7).any())

    def test_approximate_reciprocal_and_ftz_kernels_are_accepted(self):
        for approximate in (False, True):
            with self.subTest(approximate=approximate):
                kernel = quant_kernel(self.oracle, lambda x, s: nvfp4_numpy(x, s['G'][0], approximate=approximate))
                _, failure, _ = self.kernel_result(kernel)
                self.assertIsNone(failure)

        def ftz(x, state):
            return nvfp4_numpy(np.where(np.abs(x) < 2.0**-126, 0, x), state['G'][0])
        _, failure, _ = self.kernel_result(quant_kernel(self.oracle, ftz))
        self.assertIsNone(failure)

    def test_flashinfer_zero_scale_conventions_are_accepted(self):
        for approximate in (False, True):
            with self.subTest(approximate=approximate):
                kernel = quant_kernel(self.oracle, lambda x, s: nvfp4_numpy(
                    x, s['G'][0], approximate=approximate, flashinfer_zero=True))
                _, failure, _ = self.kernel_result(kernel)
                self.assertIsNone(failure)

    def test_relaxed_rules_stay_narrow(self):
        o = self.oracle

        def wrong_codes_under_nonzero_scale(x, s):
            packed, scales = nvfp4_numpy(x, s['G'][0])
            codes = qf.unpack_e2m1(packed).reshape(o.T, o.SCALES, 16)
            codes = np.where((scales.reshape(o.T, o.SCALES) > 0)[..., None], 0x7, codes)
            return qf.pack_e2m1(codes.reshape(o.T, o.D)), scales

        def zero_scales_where_vmax_is_normal(x, s):
            packed, scales = nvfp4_numpy(x, s['G'][0])
            return np.zeros_like(packed), np.zeros_like(scales)

        for name, quantize in (('wrong_codes_under_nonzero_scale', wrong_codes_under_nonzero_scale),
                               ('zero_scales_where_vmax_is_normal', zero_scales_where_vmax_is_normal)):
            with self.subTest(kernel=name):
                self.assert_rejected(quant_kernel(o, quantize))

    def test_wrong_kernels_are_rejected(self):
        o = self.oracle
        wrong = {
            'high_nibble_first': lambda x, s: nvfp4_numpy(x, s['G'][0], nibbles='high_first'),
            'ue8m0_scales': lambda x, s: nvfp4_numpy(x, s['G'][0], scale_format='ue8m0'),
            'global_scale_ignored': lambda x, s: nvfp4_numpy(x, 1.0),
            'no_saturation': lambda x, s: nvfp4_numpy(x, s['G'][0], saturate=False),
            'scale_off_by_one': lambda x, s: (lambda p, sc: (p, np.where(sc < 0x7E, sc + 1, sc)))(*nvfp4_numpy(x, s['G'][0])),
            'swizzled_scales': lambda x, s: (lambda p, sc: (p, sc.reshape(o.T // 128, 4, 32, o.SCALES // 4, 4).transpose(0, 3, 2, 1, 4)))(*nvfp4_numpy(x, s['G'][0])),
        }
        for name, quantize in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(quant_kernel(o, quantize))

    def test_global_scale_must_be_finite_and_positive(self):
        name, inputs = next(iter(self.oracle.cases(0)))
        for g in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(g=g), self.assertRaises(ValueError):
                self.oracle.reference({**inputs, 'G': np.array([g], dtype='float32')})



class GdnDecodeTests(OracleContract, unittest.TestCase):
    TASK = 'gdn_decode'
    ACTIVE = True

    def kernel(self, rng=None, *, l2norm=True, eps_inside=True, eps=None, linear_above=20, least_beta=0.0,
               scale=True, decay=True, exp_a_log=True,
               softplus='exact', beta=True, u_from_decayed=True, output_from_updated=True, transpose=False,
               swap_sequence_head=False, round_k=False, round_state=False, round_output=False, approx=0.0,
               ftz_decay=False):
        """A float32 stand-in kernel; the keywords select one deviation from the task's update."""
        o = self.oracle
        f32 = np.float32

        def perturb(x):
            if not approx:
                return np.asarray(x, dtype=f32)
            return (x * (1 + approx * rng.choice([-1.0, 1.0], size=np.shape(x)))).astype(f32)

        def normalize(x, factor):
            square = np.sum(x * x, axis=-1, keepdims=True, dtype=f32)
            if not l2norm:
                return x * f32(factor)
            root = 1 / np.sqrt(square + f32(o.EPS if eps is None else eps)) if eps_inside else 1 / (np.sqrt(square) + f32(o.EPS))
            return x * (perturb(root) * f32(factor))

        def run(state):
            q, k, v = (state[n].astype(f32) for n in ('Q', 'K', 'V'))
            a, b = state['A'].astype(f32), state['B'].astype(f32)
            if swap_sequence_head:
                a = a.reshape(-1).reshape(o.H, o.N).T
            q = normalize(q, o.SCALE if scale else 1.0)
            k = normalize(k, 1.0)
            if round_k:
                k = k.astype(BF16).astype(f32)
            x = a + state['DT_BIAS']
            if softplus == 'exact':
                sp = np.where(x > linear_above, x, np.log1p(np.exp(np.minimum(x, 20))))
            elif softplus == 'no_threshold':
                sp = np.logaddexp(f32(0), x)
            else:
                sp = np.maximum(x, 0)
            rate = perturb(np.exp(state['A_LOG'])) if exp_a_log else state['A_LOG']
            g = perturb(np.exp((-rate * sp).astype(f32))) if decay else np.ones_like(x)
            if ftz_decay:
                g = np.where(g < 2.0**-126, 0, g).astype(f32)
            gate = perturb(1 / (1 + np.exp(-b))) if beta else np.ones_like(b)
            gate = np.clip(gate, f32(least_beta), f32(1 - least_beta))
            s = state['S'].copy()
            h = s[..., :o.D].astype(f32)
            if transpose:
                h = np.swapaxes(h, -1, -2)
            decayed = (h * g[..., None, None]).astype(f32)
            u = np.einsum('nhvk,nhk->nhv', decayed if u_from_decayed else h, k)
            new = decayed + (gate[..., None] * (v - u))[..., None] * k[..., None, :]
            out = np.einsum('nhvk,nhk->nhv', new if output_from_updated else decayed, q)
            if transpose:
                new = np.swapaxes(new, -1, -2)
            if round_state:
                new = new.astype(BF16).astype(f32)
            if round_output:
                out = out.astype(BF16).astype(f32)
            s[..., :o.D] = new
            s[..., o.OUT] = out
            return {**state, 'S': s}
        return run

    def test_reference_semantics_on_known_cases(self):
        o = self.oracle
        cases = dict(o.cases(0))
        # g = 1, beta = 1: the delta rule makes the updated state map k to v (up to k.k = 1 - eps/|K|^2).
        full = cases['no_decay_full_write']
        expected = o.reference(full)
        k = full['K'].astype('float64')
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + o.EPS)
        self.assertTrue(np.allclose(np.einsum('nhvk,nhk->nhv', expected['state'], k), full['V'].astype('float64'),
                                    rtol=1e-6, atol=1e-6))
        # beta = 0 (B = -40) keeps only the decayed state; zero k rows change nothing but the decay.
        beta = cases['beta_extremes']
        state = o.reference(beta)['state']
        closed = beta['B'].astype('float64') == -40
        s = beta['S'][..., :o.D].astype('float64')
        self.assertTrue(closed.any())
        ratio = state[closed] / np.where(s[closed] == 0, 1, s[closed])
        self.assertTrue(np.allclose(ratio, ratio[:, :1, :1], rtol=1e-12))
        small = cases['small_qk']
        reference = o.reference(small)
        zero_k = ~small['K'].astype('float64').any(axis=-1)
        zero_q = ~small['Q'].astype('float64').any(axis=-1)
        self.assertTrue(zero_k.any() and zero_q.any())
        self.assertTrue((reference['output'][zero_q] == 0).all())
        decayed = small['S'][..., :o.D].astype('float64')[zero_k]
        self.assertTrue(np.allclose(reference['state'][zero_k] / decayed,
                                    (reference['state'][zero_k] / decayed)[:, :1, :1], rtol=1e-12))
        # Decay spans 1 to 0 and softplus is taken on both sides of 20.
        extremes = cases['decay_extremes']
        x = extremes['A'].astype('float64') + extremes['DT_BIAS']
        self.assertTrue((x < -20).any() and (x > 20).any())
        _, _, _, _, exponent, _ = o._terms(extremes)
        self.assertGreater(exponent.max(), -1e-6)
        self.assertLess(exponent.min(), -200)
        # The output column starts as NaN and the padding holds NaN and infinity.
        for inputs in cases.values():
            s = inputs['S']
            self.assertTrue(np.isnan(s[..., o.OUT]).all())
            self.assertTrue(np.isnan(s[..., o.OUT + 1 + 1]).all() and np.isinf(s[..., o.OUT + 1]).all())

    def test_float32_and_approximate_kernels_are_accepted(self):
        rng = np.random.default_rng(0)
        for name, run in (('float32', self.kernel()),
                          ('approximate_2^-20', self.kernel(rng, approx=2.0**-20)),
                          ('ftz_decay', self.kernel(ftz_decay=True)),
                          ('threshold_free_softplus', self.kernel(softplus='no_threshold'))):
            with self.subTest(kernel=name):
                reports, failure, _ = self.kernel_result(run)
                self.assertIsNone(failure)
                self.assertEqual(len(reports), len(self.spec['cases']))

    def test_wrong_kernels_are_rejected(self):
        wrong = {
            'no_l2norm': dict(l2norm=False), 'eps_outside_root': dict(eps_inside=False),
            'unscaled_q': dict(scale=False), 'no_decay': dict(decay=False), 'a_log_not_exponentiated': dict(exp_a_log=False),
            'relu_softplus': dict(softplus='relu'), 'no_beta': dict(beta=False),
            'u_from_undecayed_state': dict(u_from_decayed=False), 'output_from_decayed_state': dict(output_from_updated=False),
            'transposed_state': dict(transpose=True), 'sequence_head_swapped_gate': dict(swap_sequence_head=True),
            'bf16_normalized_k': dict(round_k=True), 'bf16_state': dict(round_state=True),
            'bf16_output': dict(round_output=True), 'no_eps': dict(eps=0), 'eps_1e-5': dict(eps=1e-5),
            'eps_1e-8': dict(eps=1e-8), 'softplus_linear_above_5': dict(linear_above=5), 'beta_clipped': dict(least_beta=0.01),
        }
        for name, options in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**options))
        # eps matters only where sum(k*k) is near it: the small_qk case alone catches it.
        self.assert_rejected(self.kernel(eps_inside=False), cases=['small_qk'])

    def test_untouched_memory_must_be_preserved(self):
        o = self.oracle

        def padding_zeroed(before, after):
            after['S'] = after['S'].copy()
            after['S'][..., o.OUT + 1:] = 0
            return after

        def one_padding_element(before, after):
            after['S'] = after['S'].copy()
            after['S'][-1, -1, -1, -1] = 1.0
            return after

        def last_output_missing(before, after):
            after['S'] = after['S'].copy()
            after['S'][-1, -1, -1, o.OUT] = before['S'][-1, -1, -1, o.OUT]
            return after

        def last_state_row_missing(before, after):
            after['S'] = after['S'].copy()
            after['S'][-1, -1, -1, :o.D] = before['S'][-1, -1, -1, :o.D]
            return after

        def input_written(before, after):
            after['V'] = after['V'].copy()
            after['V'][0, 0, 0] = np.array(123.0, dtype=BF16)
            return after

        def gate_parameter_written(before, after):
            after['DT_BIAS'] = after['DT_BIAS'].copy()
            after['DT_BIAS'][0] = 0.5
            return after
        for name, change in (('padding_zeroed', padding_zeroed), ('one_padding_element', one_padding_element),
                             ('last_output_missing', last_output_missing),
                             ('input_written', input_written), ('gate_parameter_written', gate_parameter_written)):
            with self.subTest(kernel=name):
                self.assert_rejected(mutate(o, change), cases=self.spec['cases'])
        # A skipped state row is wrong wherever the update changes it.
        self.assert_rejected(mutate(o, last_state_row_missing))


class GdnVerifyTests(OracleContract, unittest.TestCase):
    TASK = 'gdn_verify'
    ACTIVE = True

    def kernel(self, rng=None, *, l2norm=True, eps_inside=True, eps=None, linear_above=20, least_beta=0.0,
               decay=True, beta=True, chained=True,
               token_order=None, output_from_updated=True, token_head_swapped=False, last_state_everywhere=False,
               round_state=False, round_output=False, approx=0.0, ftz_decay=False, softplus='exact'):
        """A float32 stand-in kernel; the keywords select one deviation from the task's update."""
        o = self.oracle
        f32 = np.float32

        def perturb(x):
            if not approx:
                return np.asarray(x, dtype=f32)
            return (x * (1 + approx * rng.choice([-1.0, 1.0], size=np.shape(x)))).astype(f32)

        def normalize(x, factor):
            square = np.sum(x * x, axis=-1, keepdims=True, dtype=f32)
            if not l2norm:
                return x * f32(factor)
            root = 1 / np.sqrt(square + f32(o.EPS if eps is None else eps)) if eps_inside else 1 / (np.sqrt(square) + f32(o.EPS))
            return x * (perturb(root) * f32(factor))

        def run(state):
            q = normalize(state['Q'].astype(f32), o.SCALE)
            k = normalize(state['K'].astype(f32), 1.0)
            v = state['V'].astype(f32)
            x = state['A'].astype(f32) + state['DT_BIAS']
            if softplus == 'exact':
                sp = np.where(x > linear_above, x, np.log1p(np.exp(np.minimum(x, 20))))
            else:
                sp = np.logaddexp(f32(0), x)
            g = perturb(np.exp((-perturb(np.exp(state['A_LOG'])) * sp).astype(f32))) if decay else np.ones_like(x)
            if ftz_decay:
                g = np.where(g < 2.0**-126, 0, g).astype(f32)
            gate = perturb(1 / (1 + np.exp(-state['B'].astype(f32)))) if beta else np.ones_like(x)
            gate = np.clip(gate, f32(least_beta), f32(1 - least_beta))
            s = state['S'].copy()
            initial = state['S0'].astype(f32)
            h = initial
            for t in (token_order or range(o.T)):
                start = h if chained else initial
                decayed = (start * g[:, t, :, None, None]).astype(f32)
                u = np.einsum('nhvk,nhk->nhv', decayed, k[:, t])
                h = decayed + (gate[:, t, :, None] * (v[:, t] - u))[..., None] * k[:, t, :, None, :]
                out = np.einsum('nhvk,nhk->nhv', h if output_from_updated else decayed, q[:, t])
                if round_state:
                    h = h.astype(BF16).astype(f32)
                if round_output:
                    out = out.astype(BF16).astype(f32)
                if token_head_swapped:
                    view = s.reshape(o.N, o.H, o.T, o.D, o.ROW)
                    view[:, :, t, :, :o.D], view[:, :, t, :, o.OUT] = h, out
                else:
                    s[:, t, ..., :o.D], s[:, t, ..., o.OUT] = h, out
            if last_state_everywhere:
                for t in range(o.T):
                    s[:, t, ..., :o.D] = h
            return {**state, 'S': s}
        return run

    def test_reference_semantics_on_known_cases(self):
        o = self.oracle
        cases = dict(o.cases(0))
        # g = 1, beta = 1, one key over the tokens: each intermediate state maps k to that token's v.
        full = cases['repeated_key_full_write']
        expected = o.reference(full)
        k = full['K'].astype('float64')
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + o.EPS)
        recalled = np.einsum('nthvk,nthk->nthv', expected['state'], k)
        self.assertTrue(np.allclose(recalled, full['V'].astype('float64'), rtol=1e-5, atol=1e-5))
        # The tokens chain: token 1 of a one-token update from token 0's state equals token 1 here.
        rand = cases['random']
        expected = o.reference(rand)
        shifted = {**rand, 'S0': expected['state'][:, 0].astype('float32')}
        for name in ('Q', 'K', 'V', 'A', 'B'):
            shifted[name] = np.ascontiguousarray(np.roll(rand[name], -1, axis=1))
        again = o.reference(shifted)
        self.assertTrue(np.allclose(again['state'][:, 0], expected['state'][:, 1], rtol=1e-6, atol=1e-6))
        # beta = 0 (B = -40) keeps only the decayed state of the token before.
        beta = cases['beta_extremes']
        expected = o.reference(beta)
        closed = beta['B'].astype('float64') == -40
        self.assertTrue(closed[:, 1:].any())
        n, t, h = np.nonzero(closed[:, 1:])
        previous, current = expected['state'][n, t, h], expected['state'][n, t + 1, h]
        ratio = current / np.where(previous == 0, 1, previous)
        self.assertTrue(np.allclose(ratio, ratio[:, :1, :1], rtol=1e-9))
        # Decay spans 1 to 0 and softplus is taken on both sides of 20.
        extremes = cases['decay_extremes']
        x = extremes['A'].astype('float64') + extremes['DT_BIAS']
        self.assertTrue((x < -20).any() and (x > 20).any())
        _, _, _, _, exponent, _ = o._terms(extremes)
        self.assertGreater(exponent.max(), -1e-6)
        self.assertLess(exponent.min(), -200)
        # The outputs start as NaN and the padding holds NaN and infinity.
        for inputs in cases.values():
            s = inputs['S']
            self.assertTrue(np.isnan(s[..., :o.OUT + 1]).all())
            self.assertTrue(np.isinf(s[..., o.OUT + 1]).all() and np.isnan(s[..., o.OUT + 2]).all())

    def test_float32_and_approximate_kernels_are_accepted(self):
        rng = np.random.default_rng(0)
        for name, run in (('float32', self.kernel()),
                          ('approximate_2^-20', self.kernel(rng, approx=2.0**-20)),
                          ('ftz_decay', self.kernel(ftz_decay=True)),
                          ('threshold_free_softplus', self.kernel(softplus='no_threshold'))):
            with self.subTest(kernel=name):
                reports, failure, _ = self.kernel_result(run)
                self.assertIsNone(failure)
                self.assertEqual(len(reports), len(self.spec['cases']))

    def test_wrong_kernels_are_rejected(self):
        wrong = {
            'no_l2norm': dict(l2norm=False), 'no_decay': dict(decay=False), 'no_beta': dict(beta=False),
            'tokens_from_the_initial_state': dict(chained=False), 'reversed_tokens': dict(token_order=(3, 2, 1, 0)),
            'output_from_decayed_state': dict(output_from_updated=False),
            'head_major_outputs': dict(token_head_swapped=True), 'final_state_in_every_slot': dict(last_state_everywhere=True),
            'bf16_state': dict(round_state=True), 'bf16_output': dict(round_output=True),
            'no_eps': dict(eps=0), 'eps_1e-5': dict(eps=1e-5), 'eps_1e-8': dict(eps=1e-8),
            'softplus_linear_above_5': dict(linear_above=5), 'beta_clipped': dict(least_beta=0.01),
        }
        for name, options in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**options))
        # eps matters only where sum(k*k) is near it: the small_qk case alone catches it.
        self.assert_rejected(self.kernel(eps_inside=False), cases=['small_qk'])

    def test_future_token_leaks_are_rejected(self):
        """A later token's value write reaching an earlier token's output (distance 1 or 3)."""
        o = self.oracle

        def leaky(distance):
            correct = self.kernel()

            def run(state):
                after = correct(state)
                q, k = (state[n].astype('float64') for n in ('Q', 'K'))
                q, k = (x / np.sqrt(np.sum(x * x, -1, keepdims=True) + o.EPS) for x in (q, k))
                beta = 1 / (1 + np.exp(-state['B'].astype('float64')))
                s = after['S'].copy()
                for t in range(o.T):
                    for f in range(t + 1, min(o.T, t + 1 + distance)):
                        weight = o.SCALE * beta[:, f] * np.sum(q[:, t] * k[:, f], -1)
                        s[:, t, ..., o.OUT] += (weight[..., None] * state['V'][:, f].astype('float64')).astype('float32')
                return {**after, 'S': s}
            return run
        for distance in (1, 3):
            with self.subTest(distance=distance):
                self.assert_rejected(leaky(distance), cases=['future_token_spikes'])

    def test_untouched_memory_must_be_preserved(self):
        o = self.oracle

        def padding_zeroed(before, after):
            after['S'] = after['S'].copy()
            after['S'][..., o.OUT + 1:] = 0
            return after

        def last_token_output_missing(before, after):
            after['S'] = after['S'].copy()
            after['S'][-1, -1, -1, -1, o.OUT] = before['S'][-1, -1, -1, -1, o.OUT]
            return after

        def first_token_state_row_missing(before, after):
            after['S'] = after['S'].copy()
            after['S'][0, 0, 0, 0, :o.D] = before['S'][0, 0, 0, 0, :o.D]
            return after

        def initial_state_committed(before, after):
            after['S0'] = after['S'][:, -1, ..., :o.D].copy()
            return after

        def input_written(before, after):
            after['V'] = after['V'].copy()
            after['V'][0, 0, 0, 0] = np.array(123.0, dtype=BF16)
            return after
        for name, change in (('padding_zeroed', padding_zeroed), ('last_token_output_missing', last_token_output_missing),
                             ('first_token_state_row_missing', first_token_state_row_missing),
                             ('initial_state_committed', initial_state_committed), ('input_written', input_written)):
            with self.subTest(kernel=name):
                self.assert_rejected(mutate(o, change), cases=self.spec['cases'])


def gdn_prefill_numpy(o, state, *, dtype='float32', reset=True, initial=True, u_from_decayed=True,
                      output_after_update=True, decay_first=True, l2norm=False, skip_last=False, round_state=None,
                      least_beta=0.0):
    """A token-by-token stand-in kernel for gdn_prefill; the keywords select one deviation."""
    q, k, v = (state[n].astype(dtype) for n in ('Q', 'K', 'V'))
    if l2norm:
        q = q / np.sqrt(np.sum(q * q, -1, keepdims=True) + 1e-6)
        k = k / np.sqrt(np.sum(k * k, -1, keepdims=True) + 1e-6)
    x = state['A'].astype(dtype) + state['DT_BIAS']
    softplus = np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))
    g = np.exp(-np.exp(state['A_LOG'].astype(dtype)) * softplus).astype(dtype)
    beta = np.clip(1 / (1 + np.exp(-state['B'].astype(dtype))), least_beta, 1 - least_beta).astype(dtype)
    out = np.empty((o.TT, o.H, o.D), dtype)
    final = np.empty((o.NS, o.H, o.D, o.D), dtype)
    h = None
    for n in range(o.NS):
        if reset or h is None:
            h = state['S0'][n].astype(dtype) if initial else np.zeros((o.H, o.D, o.D), dtype)
        for t in range(o.CU[n], o.CU[n + 1]):
            if skip_last and t == o.CU[n + 1] - 1:
                out[t] = o.SCALE * np.einsum('hvk,hk->hv', h, q[t])
                continue
            decayed = g[t][:, None, None] * h if decay_first else h
            u = np.einsum('hvk,hk->hv', decayed if u_from_decayed else h, k[t])
            new = decayed + (beta[t][:, None] * (v[t] - u))[..., None] * k[t][:, None, :]
            if not decay_first:
                new = g[t][:, None, None] * new
            out[t] = o.SCALE * np.einsum('hvk,hk->hv', new if output_after_update else decayed, q[t])
            h = new.astype(dtype)
        final[n] = h
    if round_state is not None:
        final = final.astype(round_state).astype(dtype)
    return {**state, 'OUT': o.join(out.astype(BF16), final)}


def leak_future_tokens(o, state, after, *, distance=0, across=False, gate=False, normalize=False):
    """A prefill stand-in's OUT with a causal-mask leak added: each token's output also takes the
    value writes of the next `distance` tokens of its 64-token chunk (counted from the sequence
    start), with across=True the last output of a sequence the next sequence's first token, and
    with gate=True the next token's decay (one GDN gate per head)."""
    out, final = (np.array(x, dtype='float64') for x in o.split(after['OUT']))
    q, k, v = (state[n].astype('float64') for n in ('Q', 'K', 'V'))
    if normalize:
        q, k = (x / np.sqrt(np.sum(x * x, -1, keepdims=True) + o.EPS) for x in (q, k))
    beta = 1 / (1 + np.exp(-state['B'].astype('float64')))
    if gate:
        x = state['A'].astype('float64') + state['DT_BIAS']
        g = np.exp(-np.exp(state['A_LOG'].astype('float64')) * np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20)))))

    def write(t, f):
        out[t] += o.SCALE * (beta[f] * np.sum(q[t] * k[f], -1))[:, None] * v[f]
    for n in range(o.NS):
        start, end = o.CU[n], o.CU[n + 1]
        for t in range(start, end):
            ahead = [f for f in range(t + 1, min(end, t + 1 + max(distance, int(gate))))
                     if (f - start) // 64 == (t - start) // 64]
            for f in ahead[:distance]:
                write(t, f)
            if gate and ahead:
                out[t] *= g[ahead[0]][:, None]
        if across and n + 1 < o.NS:
            write(end - 1, end)
    return {**after, 'OUT': o.join(out.astype(BF16), final.astype('float32'))}


class GdnPrefillTests(OracleContract, unittest.TestCase):
    TASK = 'gdn_prefill'
    ACTIVE = True

    def test_chunked_reference_matches_the_recurrence(self):
        o = self.oracle
        for name, inputs in o.cases(0):
            if name not in ('random', 'decay_extremes', 'repeated_keys'):
                continue
            expected = o.reference(inputs)
            exact = gdn_prefill_numpy(o, inputs, dtype='float64')
            q, k, v, log_g, beta, s0 = o._terms(inputs)
            # float64 recurrence, compared before the BF16 output rounding.
            worst = 0.0
            for n in range(o.NS):
                h = s0[n].copy()
                for t in range(o.CU[n], o.CU[n + 1]):
                    h = np.exp(log_g[t])[:, None, None] * h
                    u = np.einsum('hvk,hk->hv', h, k[t])
                    h = h + (beta[t][:, None] * (v[t] - u))[..., None] * k[t][:, None, :]
                    o_t = o.SCALE * np.einsum('hvk,hk->hv', h, q[t])
                    worst = max(worst, float(np.max(np.abs(o_t - expected['output'][t]) / (expected['output_bound'][t] + 1e-300))))
                worst = max(worst, float(np.max(np.abs(h - expected['state'][n]) / expected['state_bound'][n])))
            with self.subTest(case=name):
                self.assertLess(worst, 1e-9)
                self.assertTrue(o.assess(inputs | o.initial_outputs(inputs, expected), exact, expected)['ok'])

    def test_float32_and_bf16_state_kernels_are_accepted(self):
        for name, run in (('float32_recurrence', lambda s: gdn_prefill_numpy(self.oracle, s)),
                          ('bf16_final_state', lambda s: gdn_prefill_numpy(self.oracle, s, round_state=BF16))):
            with self.subTest(kernel=name):
                reports, failure, _ = self.kernel_result(run)
                self.assertIsNone(failure)

    def test_wrong_kernels_are_rejected(self):
        wrong = {'state_carried_across_sequences': dict(reset=False), 'no_initial_state': dict(initial=False),
                 'u_from_undecayed_state': dict(u_from_decayed=False), 'output_before_update': dict(output_after_update=False),
                 'decay_after_update': dict(decay_first=False), 'l2_normalized_qk': dict(l2norm=True),
                 'beta_clipped': dict(least_beta=0.01)}
        for name, options in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(lambda s, options=options: gdn_prefill_numpy(self.oracle, s, **options))

    def test_future_token_leaks_are_rejected(self):
        o = self.oracle
        leaks = {'values_6_ahead': dict(distance=6), 'value_1_ahead': dict(distance=1),
                 'next_sequence_first_token': dict(across=True), 'decay_1_ahead': dict(gate=True)}
        for name, leak in leaks.items():
            with self.subTest(kernel=name):
                self.assert_rejected(lambda s, leak=leak: leak_future_tokens(o, s, gdn_prefill_numpy(o, s), **leak),
                                     cases=['future_token_spikes'])

    def test_layout_and_contract_are_enforced(self):
        o = self.oracle
        name, inputs = o.numsim_case()
        expected = o.reference(inputs)
        before = worker.initial_state(o, inputs, expected)
        good = gdn_prefill_numpy(o, before)
        self.assertTrue(o.assess(before, good, expected)['ok'])
        out, final = (np.array(x) for x in o.split(good['OUT']))
        swapped = {**good, 'OUT': o.join(out, np.swapaxes(final, -1, -2))}
        self.assertFalse(o.assess(before, swapped, expected)['ok'])
        moved = {**good, 'OUT': o.join(np.roll(out, 1, axis=0), final)}
        self.assertFalse(o.assess(before, moved, expected)['ok'])
        written = {**good, 'S0': good['S0'].copy()}
        written['S0'][0, 0, 0, 0] += 1
        self.assertFalse(o.assess(before, written, expected)['ok'])
        for bad in (np.array([0, 1024, 3072, 4096], dtype='int32'), np.array([0, 1000, 3048, 4096], dtype='int64')):
            with self.subTest(cu=bad), self.assertRaises(ValueError):
                o.reference({**inputs, 'CU_SEQLENS': bad})
        steep = {**inputs, 'K': (inputs['K'].astype('float32') * 3).astype(BF16), 'B': np.full_like(inputs['B'], 40)}
        with self.assertRaisesRegex(ValueError, 'beta'):
            o.reference(steep)


class KdaDecodeTests(OracleContract, unittest.TestCase):
    TASK = 'kda_decode'
    ACTIVE = True

    def kernel(self, rng=None, *, l2norm=True, eps_inside=True, eps=None, linear_above=20, least_beta=0.0,
               scale=True, decay=True, exp_a_log=True,
               softplus='exact', beta=True, u_from_decayed=True, output_from_updated=True, transpose=False,
               gate_on_v=False, scalar_gate=False, head_dt_bias=False, round_k=False, round_state=False,
               round_output=False, approx=0.0, ftz_decay=False):
        """A float32 stand-in kernel; the keywords select one deviation from the task's update."""
        o = self.oracle
        f32 = np.float32

        def perturb(x):
            if not approx:
                return np.asarray(x, dtype=f32)
            return (x * (1 + approx * rng.choice([-1.0, 1.0], size=np.shape(x)))).astype(f32)

        def normalize(x, factor):
            square = np.sum(x * x, axis=-1, keepdims=True, dtype=f32)
            if not l2norm:
                return x * f32(factor)
            root = 1 / np.sqrt(square + f32(o.EPS if eps is None else eps)) if eps_inside else 1 / (np.sqrt(square) + f32(o.EPS))
            return x * (perturb(root) * f32(factor))

        def run(state):
            q, k, v = (state[n].astype(f32) for n in ('Q', 'K', 'V'))
            a, b = state['A'].astype(f32), state['B'].astype(f32)
            q = normalize(q, o.SCALE if scale else 1.0)
            k = normalize(k, 1.0)
            if round_k:
                k = k.astype(BF16).astype(f32)
            dt_bias = np.repeat(state['DT_BIAS'][:, :1], o.D, axis=1) if head_dt_bias else state['DT_BIAS']
            x = a + dt_bias
            if softplus == 'exact':
                sp = np.where(x > linear_above, x, np.log1p(np.exp(np.minimum(x, 20))))
            elif softplus == 'no_threshold':
                sp = np.logaddexp(f32(0), x)
            else:
                sp = np.maximum(x, 0)
            rate = perturb(np.exp(state['A_LOG'])) if exp_a_log else state['A_LOG']
            exponent = (-rate[:, None] * sp).astype(f32)
            if scalar_gate:
                exponent = np.repeat(exponent.mean(axis=-1, keepdims=True), o.D, axis=-1)
            g = perturb(np.exp(exponent)) if decay else np.ones_like(x)
            if ftz_decay:
                g = np.where(g < 2.0**-126, 0, g).astype(f32)
            gate = perturb(1 / (1 + np.exp(-b))) if beta else np.ones_like(b)
            gate = np.clip(gate, f32(least_beta), f32(1 - least_beta))
            s = state['S'].copy()
            h = s[..., :o.D].astype(f32)
            if transpose:
                h = np.swapaxes(h, -1, -2)
            decayed = (h * (g[..., :, None] if gate_on_v else g[..., None, :])).astype(f32)
            u = np.einsum('nhvk,nhk->nhv', decayed if u_from_decayed else h, k)
            new = decayed + (gate[..., None] * (v - u))[..., None] * k[..., None, :]
            out = np.einsum('nhvk,nhk->nhv', new if output_from_updated else decayed, q)
            if transpose:
                new = np.swapaxes(new, -1, -2)
            if round_state:
                new = new.astype(BF16).astype(f32)
            if round_output:
                out = out.astype(BF16).astype(f32)
            s[..., :o.D] = new
            s[..., o.OUT] = out
            return {**state, 'S': s}
        return run

    def test_reference_semantics_on_known_cases(self):
        o = self.oracle
        cases = dict(o.cases(0))
        # g = 1, beta = 1: the delta rule makes the updated state map k to v (up to k.k = 1 - eps/|K|^2).
        full = cases['no_decay_full_write']
        expected = o.reference(full)
        k = full['K'].astype('float64')
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + o.EPS)
        self.assertTrue(np.allclose(np.einsum('nhvk,nhk->nhv', expected['state'], k), full['V'].astype('float64'),
                                    rtol=1e-6, atol=1e-6))
        # beta = 0 (B = -40) keeps only the decayed state: every column k is scaled by its own g[k].
        beta = cases['beta_extremes']
        state = o.reference(beta)['state']
        closed = beta['B'].astype('float64') == -40
        s = beta['S'][..., :o.D].astype('float64')
        _, _, _, _, exponent, _ = o._terms(beta)
        self.assertTrue(closed.any())
        self.assertTrue(np.allclose(state[closed], s[closed] * np.exp(exponent[closed])[:, None, :], rtol=1e-12))
        # The gates differ across the channels of one head: a scalar gate is not a KDA gate.
        _, _, _, _, exponent, _ = o._terms(cases['random'])
        self.assertGreater(float(np.min(exponent.max(-1) - exponent.min(-1))), 1e-3)
        # Within one head some channels keep the state and others erase it; softplus on both sides of 20.
        extremes = cases['decay_extremes']
        x = extremes['A'].astype('float64') + extremes['DT_BIAS']
        self.assertTrue((x < -20).any() and (x > 20).any())
        _, _, _, _, exponent, _ = o._terms(extremes)
        self.assertTrue(((exponent.max(-1) > -1e-6) & (exponent.min(-1) < -100)).any())
        small = cases['small_qk']
        reference = o.reference(small)
        zero_q = ~small['Q'].astype('float64').any(axis=-1)
        self.assertTrue(zero_q.any() and (reference['output'][zero_q] == 0).all())
        # The output column starts as NaN and the padding holds NaN and infinity.
        for inputs in cases.values():
            s = inputs['S']
            self.assertTrue(np.isnan(s[..., o.OUT]).all())
            self.assertTrue(np.isnan(s[..., o.OUT + 2]).all() and np.isinf(s[..., o.OUT + 1]).all())

    def test_float32_and_approximate_kernels_are_accepted(self):
        rng = np.random.default_rng(0)
        for name, run in (('float32', self.kernel()),
                          ('approximate_2^-20', self.kernel(rng, approx=2.0**-20)),
                          ('ftz_decay', self.kernel(ftz_decay=True)),
                          ('threshold_free_softplus', self.kernel(softplus='no_threshold'))):
            with self.subTest(kernel=name):
                reports, failure, _ = self.kernel_result(run)
                self.assertIsNone(failure)
                self.assertEqual(len(reports), len(self.spec['cases']))

    def test_wrong_kernels_are_rejected(self):
        wrong = {
            'no_l2norm': dict(l2norm=False), 'eps_outside_root': dict(eps_inside=False),
            'unscaled_q': dict(scale=False), 'no_decay': dict(decay=False), 'a_log_not_exponentiated': dict(exp_a_log=False),
            'relu_softplus': dict(softplus='relu'), 'no_beta': dict(beta=False),
            'u_from_undecayed_state': dict(u_from_decayed=False), 'output_from_decayed_state': dict(output_from_updated=False),
            'transposed_state': dict(transpose=True), 'gate_on_rows_v': dict(gate_on_v=True),
            'scalar_mean_gate': dict(scalar_gate=True), 'per_head_dt_bias': dict(head_dt_bias=True),
            'bf16_normalized_k': dict(round_k=True), 'bf16_state': dict(round_state=True),
            'bf16_output': dict(round_output=True), 'no_eps': dict(eps=0), 'eps_1e-5': dict(eps=1e-5),
            'eps_1e-8': dict(eps=1e-8), 'softplus_linear_above_5': dict(linear_above=5), 'beta_clipped': dict(least_beta=0.01),
        }
        for name, options in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**options))
        # eps matters only where sum(k*k) is near it: the small_qk case alone catches it.
        self.assert_rejected(self.kernel(eps_inside=False), cases=['small_qk'])
        # The realistic case alone catches a gate that is not per channel.
        for options in (dict(gate_on_v=True), dict(scalar_gate=True)):
            self.assert_rejected(self.kernel(**options), cases=['random'])

    def test_untouched_memory_must_be_preserved(self):
        o = self.oracle

        def padding_zeroed(before, after):
            after['S'] = after['S'].copy()
            after['S'][..., o.OUT + 1:] = 0
            return after

        def last_output_missing(before, after):
            after['S'] = after['S'].copy()
            after['S'][-1, -1, -1, o.OUT] = before['S'][-1, -1, -1, o.OUT]
            return after

        def last_state_row_missing(before, after):
            after['S'] = after['S'].copy()
            after['S'][-1, -1, -1, :o.D] = before['S'][-1, -1, -1, :o.D]
            return after

        def input_written(before, after):
            after['A'] = after['A'].copy()
            after['A'][0, 0, 0] = np.array(123.0, dtype=BF16)
            return after

        def gate_parameter_written(before, after):
            after['DT_BIAS'] = after['DT_BIAS'].copy()
            after['DT_BIAS'][0, 0] = 0.5
            return after
        for name, change in (('padding_zeroed', padding_zeroed), ('last_output_missing', last_output_missing),
                             ('input_written', input_written), ('gate_parameter_written', gate_parameter_written)):
            with self.subTest(kernel=name):
                self.assert_rejected(mutate(o, change), cases=self.spec['cases'])
        self.assert_rejected(mutate(o, last_state_row_missing))


def kda_prefill_numpy(o, state, *, dtype='float32', reset=True, initial=True, u_from_decayed=True,
                      output_after_update=True, decay_first=True, l2norm=True, gate_on_v=False, scalar_gate=False,
                      skip_last=False, round_state=None, transpose_state=False, eps=None, softplus_exp=False):
    """A token-by-token stand-in kernel for kda_prefill; the keywords select one deviation."""
    q, k, v = (state[n].astype(dtype) for n in ('Q', 'K', 'V'))
    if l2norm:
        eps = o.EPS if eps is None else eps
        q = q / np.sqrt(np.sum(q * q, -1, keepdims=True) + eps)
        k = k / np.sqrt(np.sum(k * k, -1, keepdims=True) + eps)
    q = q * o.SCALE
    x = state['A'].astype(dtype) + state['DT_BIAS']
    softplus = np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))
    if softplus_exp:
        softplus = np.exp(x)
    log_g = -np.exp(state['A_LOG'].astype(dtype))[:, None] * softplus
    if scalar_gate:
        log_g = np.repeat(log_g.mean(-1, keepdims=True), o.D, axis=-1)
    g = np.exp(log_g).astype(dtype)
    beta = (1 / (1 + np.exp(-state['B'].astype(dtype)))).astype(dtype)
    out = np.empty((o.TT, o.H, o.D), dtype)
    final = np.empty((o.NS, o.H, o.D, o.D), dtype)
    h = None
    for n in range(o.NS):
        if reset or h is None:
            h = state['S0'][n].astype(dtype) if initial else np.zeros((o.H, o.D, o.D), dtype)
        for t in range(o.CU[n], o.CU[n + 1]):
            if skip_last and t == o.CU[n + 1] - 1:
                out[t] = np.einsum('hvk,hk->hv', h, q[t])
                continue
            gate = g[t][:, :, None] if gate_on_v else g[t][:, None, :]
            decayed = gate * h if decay_first else h
            u = np.einsum('hvk,hk->hv', decayed if u_from_decayed else h, k[t])
            new = decayed + (beta[t][:, None] * (v[t] - u))[..., None] * k[t][:, None, :]
            if not decay_first:
                new = gate * new
            out[t] = np.einsum('hvk,hk->hv', new if output_after_update else decayed, q[t])
            h = new.astype(dtype)
        final[n] = h
    if round_state is not None:
        final = final.astype(round_state).astype(dtype)
    if transpose_state:
        final = np.swapaxes(final, -1, -2)
    return {**state, 'OUT': o.join(out.astype(BF16), final)}


class KdaPrefillTests(OracleContract, unittest.TestCase):
    TASK = 'kda_prefill'
    ACTIVE = True

    def test_chunked_reference_matches_the_recurrence(self):
        o = self.oracle
        for name, inputs in o.cases(0):
            if name not in ('random', 'decay_extremes', 'split_channel_decay'):
                continue
            expected = o.reference(inputs)
            q, k, v, log_g, beta, s0 = o._terms(inputs)
            worst = 0.0
            for n in range(o.NS):
                h = s0[n].copy()
                for t in range(o.CU[n], o.CU[n + 1]):
                    h = np.exp(log_g[t])[:, None, :] * h
                    u = np.einsum('hvk,hk->hv', h, k[t])
                    h = h + (beta[t][:, None] * (v[t] - u))[..., None] * k[t][:, None, :]
                    o_t = np.einsum('hvk,hk->hv', h, q[t])
                    worst = max(worst, float(np.max(np.abs(o_t - expected['output'][t]) / (expected['output_bound'][t] + 1e-300))))
                worst = max(worst, float(np.max(np.abs(h - expected['state'][n]) / expected['state_bound'][n])))
            with self.subTest(case=name):
                self.assertLess(worst, 1e-9)
                exact = kda_prefill_numpy(o, inputs, dtype='float64')
                self.assertTrue(o.assess(inputs | o.initial_outputs(inputs, expected), exact, expected)['ok'])

    def test_float32_and_bf16_state_kernels_are_accepted(self):
        for name, run in (('float32_recurrence', lambda s: kda_prefill_numpy(self.oracle, s)),
                          ('bf16_final_state', lambda s: kda_prefill_numpy(self.oracle, s, round_state=BF16))):
            with self.subTest(kernel=name):
                reports, failure, _ = self.kernel_result(run)
                self.assertIsNone(failure)

    def test_wrong_kernels_are_rejected(self):
        wrong = {'state_carried_across_sequences': dict(reset=False), 'no_initial_state': dict(initial=False),
                 'u_from_undecayed_state': dict(u_from_decayed=False), 'output_before_update': dict(output_after_update=False),
                 'decay_after_update': dict(decay_first=False), 'no_l2norm': dict(l2norm=False),
                 'gate_on_rows_v': dict(gate_on_v=True), 'scalar_mean_gate': dict(scalar_gate=True),
                 'skipped_last_token': dict(skip_last=True), 'transposed_final_state': dict(transpose_state=True),
                 'no_eps': dict(eps=0), 'softplus_as_exp': dict(softplus_exp=True)}
        for name, options in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(lambda s, options=options: kda_prefill_numpy(self.oracle, s, **options))

    def test_future_token_leaks_are_rejected(self):
        o = self.oracle
        leaks = {'values_6_ahead': dict(distance=6), 'value_1_ahead': dict(distance=1),
                 'next_sequence_first_token': dict(across=True)}
        for name, leak in leaks.items():
            with self.subTest(kernel=name):
                self.assert_rejected(lambda s, leak=leak: leak_future_tokens(o, s, kda_prefill_numpy(o, s), normalize=True,
                                                                            **leak), cases=['future_token_spikes'])

    def test_layout_and_contract_are_enforced(self):
        o = self.oracle
        name, inputs = o.numsim_case()
        expected = o.reference(inputs)
        before = worker.initial_state(o, inputs, expected)
        good = kda_prefill_numpy(o, before)
        self.assertTrue(o.assess(before, good, expected)['ok'])
        out, final = (np.array(x) for x in o.split(good['OUT']))
        swapped = {**good, 'OUT': o.join(out, np.swapaxes(final, -1, -2))}
        self.assertFalse(o.assess(before, swapped, expected)['ok'])
        moved = {**good, 'OUT': o.join(np.roll(out, 1, axis=0), final)}
        self.assertFalse(o.assess(before, moved, expected)['ok'])
        written = {**good, 'S0': good['S0'].copy()}
        written['S0'][0, 0, 0, 0] += 1
        self.assertFalse(o.assess(before, written, expected)['ok'])
        for bad in (np.array([0, 1024, 3072, 4096], dtype='int32'), np.array([0, 1000, 3048, 4096], dtype='int64')):
            with self.subTest(cu=bad), self.assertRaises(ValueError):
                o.reference({**inputs, 'CU_SEQLENS': bad})


def grouped_gemm_numpy(o, state, *, groups='per_block', flush_fp8_subnormals=False, sfa_first_k_block=False,
                       sfb_first_n_block=False, drop_last_k_block=False, bf16_partials=False,
                       truncate_output=False, skip_padding=False, k_block_partials=True, fp16=()):
    """A grouped FP8 GEMM written from the spec in float32, with switchable mistakes.

    Default: per 128-K block, an FP32 partial product of the decoded codes, scaled by SFA * SFB and
    summed in FP32 (the SM90 DeepGEMM promotion); k_block_partials=False scales the operands first
    and runs one FP32 matmul. groups='per_block' reads each block's first row; 'group_zero' uses
    group 0 everywhere; 'sorted_spans' assumes groups 0..G-1 in order, each padded to 128 rows;
    'stop_at_padding' treats every block from the first all-padding block on as padding."""
    a = qf.e4m3_decode(state['A']).astype('float32')
    b = qf.e4m3_decode(state['B']).astype('float32')
    if flush_fp8_subnormals:
        a = np.where(np.abs(a) < 2.0**-6, 0, a).astype('float32')
    sfa = state['SFA'][:, :1].repeat(o.KB, axis=1) if sfa_first_k_block else state['SFA']
    sfb = state['SFB'][:, :1].repeat(o.NB, axis=1) if sfb_first_n_block else state['SFB']
    sfa, sfb = (x.astype('float16').astype('float32') if name in fp16 else x for name, x in (('SFA', sfa), ('SFB', sfb)))
    first = state['M_INDICES'].reshape(o.MB, o.BLOCK)[:, 0]
    if groups == 'group_zero':
        first = np.where(first >= 0, 0, first)
    elif groups == 'stop_at_padding' and (first < 0).any():
        first = np.where(np.arange(o.MB) >= np.argmax(first < 0), -1, first)
    elif groups == 'sorted_spans':
        counts = [int((state['M_INDICES'] == g).sum()) for g in range(o.G)]
        first = np.full(o.MB, -1)
        start = 0
        for g, count in enumerate(counts):
            blocks = -(-count // o.BLOCK)
            first[start:start + blocks] = g
            start += blocks
    out = np.full((o.M, o.N), np.nan, dtype='float32')
    k_blocks = o.KB - 1 if drop_last_k_block else o.KB
    for g in range(o.G):
        rows = np.repeat(first == g, o.BLOCK)
        if not rows.any():
            continue
        sb = np.repeat(sfb[g], o.BLOCK, axis=0)  # [N, KB]
        if not k_block_partials:
            scaled_a = a[rows] * np.repeat(sfa[rows], o.BLOCK, axis=1)
            scaled_b = b[g] * np.repeat(sb, o.BLOCK, axis=1)
            out[rows] = scaled_a @ scaled_b.T
            continue
        acc = np.zeros((int(rows.sum()), o.N), dtype='float32')
        for kb in range(k_blocks):
            k = slice(kb * o.BLOCK, (kb + 1) * o.BLOCK)
            partial = a[rows, k] @ b[g, :, k].T
            acc = acc + partial * (sfa[rows, kb][:, None] * sb[:, kb][None, :])
            if bf16_partials:
                acc = acc.astype(BF16).astype('float32')
        out[rows] = acc
    if not skip_padding:
        padding = state['M_INDICES'] < 0
        out[padding] = 0.0
    if truncate_output:
        bits = out.view('uint32') & np.uint32(0xFFFF0000)
        result = (bits >> 16).astype('uint16').view(BF16)
    else:
        result = out.astype(BF16)
    return {**state, 'D': result}


class GroupedFp8GemmTests(OracleContract, unittest.TestCase):
    TASK = 'grouped_fp8_gemm'
    ACTIVE = True

    def kernel(self, **options):
        return lambda state: grouped_gemm_numpy(self.oracle, state, **options)

    def blank(self):
        o = self.oracle
        return {'A': np.zeros((o.M, o.K), 'uint8'), 'SFA': np.ones((o.M, o.KB), 'float32'),
                'B': np.zeros((o.G, o.N, o.K), 'uint8'), 'SFB': np.ones((o.G, o.NB, o.KB), 'float32'),
                'M_INDICES': np.repeat(np.array([2, 0] + [-1] * (o.MB - 2), 'int32'), o.BLOCK)}

    def test_reference_values(self):
        o = self.oracle
        inputs = self.blank()
        inputs['M_INDICES'][o.BLOCK - 3:o.BLOCK] = -1  # the end of group 2's block is padding
        inputs['A'][0, 0], inputs['SFA'][0, 0] = 0x40, 8.0  # 2.0 * 8
        inputs['B'][2, 5, 0], inputs['SFB'][2, 0, 0] = 0x38, 0.5  # 1.0 * 0.5: D[0, 5] = 8
        inputs['A'][0, 1000], inputs['SFA'][0, 7] = 0x01, 2.0**-3  # E4M3 subnormal 2^-9 * 2^-3
        inputs['B'][2, 300, 1000], inputs['SFB'][2, 2, 7] = 0xFE, 4.0  # -448 * 4
        inputs['A'][o.BLOCK + 1, 0] = 0x38  # group 0's weights: B[0] is zero, D stays 0
        inputs['B'][1, :, :] = 0x38  # group 1 has no rows
        expected = o.reference(inputs)
        self.assertEqual(expected['D'][0, 5], 8.0)
        self.assertEqual(expected['D'][0, 300], 2.0**-12 * -448 * 4)
        self.assertEqual(expected['sumabs'][0, 300], 2.0**-12 * 448 * 4)
        self.assertEqual(np.abs(expected['D'][o.BLOCK:]).max(), 0.0)
        self.assertEqual(expected['rows'].sum(), 2 * o.BLOCK - 3)
        self.assertEqual(o.check_layout(inputs['M_INDICES'])[:3].tolist(), [2, 0, -1])

    def test_accumulation_orders_and_skipped_padding_are_accepted(self):
        for options in ({}, {'k_block_partials': False}, {'skip_padding': True}):
            with self.subTest(**options):
                _, failure, _ = self.kernel_result(self.kernel(**options))
                self.assertIsNone(failure)

    def test_wrong_kernels_are_rejected(self):
        wrong = {
            'group_zero_weights': ({'groups': 'group_zero'}, None),
            'sorted_spans_assumed': ({'groups': 'sorted_spans'}, ['unsorted_split_groups']),
            'stops_at_first_padding_block': ({'groups': 'stop_at_padding'}, ['interior_padding_blocks']),
            'flushed_e4m3_subnormals': ({'flush_fp8_subnormals': True}, ['e4m3_subnormal_codes']),
            'first_k_block_scale_of_a': ({'sfa_first_k_block': True}, ['independent_scales', 'k_block_scales']),
            'first_n_block_scale_of_b': ({'sfb_first_n_block': True}, ['independent_scales']),
            'last_k_block_dropped': ({'drop_last_k_block': True}, None),
            'fp16_scales_of_a': ({'fp16': ('SFA',)}, ['independent_scales']),
            'fp16_scales_of_b': ({'fp16': ('SFB',)}, ['independent_scales']),
            'bf16_accumulator': ({'bf16_partials': True}, ['cancellation']),
        }
        for name, (options, cases) in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**options), cases=cases)

    def test_layout_and_scale_contract_is_enforced(self):
        o = self.oracle
        good = self.blank()
        broken = {
            'two_groups_in_a_block': lambda x: x['M_INDICES'].__setitem__(5, 1),
            'padding_before_group_rows': lambda x: x['M_INDICES'].__setitem__(0, -1),
            'group_out_of_range': lambda x: x['M_INDICES'].__setitem__(slice(0, o.BLOCK), o.G),
            'scale_not_a_power_of_two': lambda x: x['SFA'].__setitem__((3, 1), 3.0),
            'scale_out_of_range': lambda x: x['SFB'].__setitem__((0, 1, 2), 2.0**41),
            'scale_product_out_of_range': lambda x: (x['SFA'].__setitem__((0, 0), 2.0**40),
                                                     x['SFB'].__setitem__((1, 0, 0), 2.0**21)),
            'negative_scale': lambda x: x['SFA'].__setitem__((0, 0), -1.0),
            'e4m3_nan_code': lambda x: x['A'].__setitem__((0, 0), 0x7F),
        }
        o.reference(good)
        for name, change in broken.items():
            inputs = {k: v.copy() for k, v in good.items()}
            change(inputs)
            with self.subTest(contract=name), self.assertRaises(ValueError):
                o.reference(inputs)

    def test_non_finite_inputs_are_outside_the_contract(self):
        # Overrides the shared check, which perturbs a BF16 input: here the float inputs are the
        # scales and the codes' NaN encodings.
        inputs = self.blank()
        for buffer, index, bad in (('SFA', (0, 0), np.nan), ('SFB', (1, 2, 3), np.inf), ('SFA', (5, 1), -np.inf),
                                   ('A', (7, 9), 0x7F), ('B', (3, 1, 2), 0xFF)):
            broken = {k: v.copy() for k, v in inputs.items()}
            broken[buffer][index] = bad
            with self.subTest(buffer=buffer, value=bad), self.assertRaises(ValueError):
                self.oracle.reference(broken)


def bf16_gemm_numpy(a, b, *, k_chunk=None, acc_dtype='float32', drop_last_k=0, truncate_output=False):
    """C = A @ B.T from BF16 operands, written from the spec, with switchable mistakes: per-chunk
    FP32 partial sums added in order (k_chunk; None is one FP32 matmul), a narrower accumulator,
    dropped trailing K columns, or truncation instead of round-to-nearest."""
    a = np.asarray(a).astype('float32')
    b = np.asarray(b).astype('float32')
    k = a.shape[1] - drop_last_k
    if k_chunk is None and acc_dtype == 'float32':
        out = a[:, :k] @ b[:, :k].T
    else:
        chunk = k_chunk or 64
        out = np.zeros((a.shape[0], b.shape[0]), dtype=acc_dtype)
        for start in range(0, k, chunk):
            part = a[:, start:min(start + chunk, k)] @ b[:, start:min(start + chunk, k)].T
            out = (out.astype('float32') + part).astype(acc_dtype)
        out = out.astype('float32')
    if truncate_output:
        return ((out.view('uint32') & np.uint32(0xFFFF0000)) >> 16).astype('uint16').view(BF16)
    return out.astype(BF16)


class GroupedGemmTests(OracleContract, unittest.TestCase):
    TASK = 'grouped_gemm'
    ACTIVE = True

    def kernel(self, *, groups='offsets', **options):
        o = self.oracle

        def run(state):
            offsets, rows = state['M_INDPTR'], np.arange(o.M)
            group = np.searchsorted(offsets, rows, side='right') - 1
            if groups == 'one_step':  # the group advances by one at most per row
                group = np.zeros(o.M, dtype=int)
                for row in rows[1:]:
                    group[row] = group[row - 1] + (row >= offsets[group[row - 1] + 1])
            elif groups == 'tiles':  # each 128-row tile takes its first row's group
                group = group[rows // 128 * 128]
            elif groups == 'zero':
                group[:] = 0
            out = np.empty((o.M, o.N), dtype=BF16)
            for g in range(o.G):
                out[group == g] = bf16_gemm_numpy(state['X'][group == g], state['W'][g], **options)
            return {**state, 'Y': out}
        return run

    def test_accumulation_orders_are_accepted(self):
        for options in ({}, {'k_chunk': 128}):
            with self.subTest(**options):
                self.assertIsNone(self.kernel_result(self.kernel(**options))[1])

    def test_wrong_kernels_are_rejected(self):
        for name, (options, cases) in {
                'first_weight_for_every_group': ({'groups': 'zero'}, ['random_groups', 'single_last_group']),
                'boundaries_rounded_to_tiles': ({'groups': 'tiles'}, ['random_groups', 'unaligned_boundaries']),
                'empty_groups_not_skipped': ({'groups': 'one_step'}, ['empty_and_tiny_groups']),
                'bf16_accumulator': ({'acc_dtype': BF16}, ['cancellation']),
                'last_k_block_dropped': ({'drop_last_k': 64}, None),
                'truncated_output': ({'truncate_output': True}, None)}.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**options), cases=cases)


class GemmMlpTests(OracleContract, unittest.TestCase):
    TASK = 'gemm_mlp'
    ACTIVE = True

    def kernel(self, **options):
        return lambda state: {**state, 'C': bf16_gemm_numpy(state['A'], state['B'], **options)}

    def test_reference_values_and_exact_elements(self):
        o = self.oracle
        a = np.zeros((o.M, o.K), BF16)
        b = np.zeros((o.N, o.K), BF16)
        a[0, :] = 1.0
        b[3, :] = 1.0  # C[0, 3] = K, exact in FP32
        a[1, 0], b[5, 0] = 3.0, 0.1  # one product: exact
        a[2, :] = 0.1  # K products of 0.1 * 1: multiples of 2^-11 below 2^13 (K < 2^16), exact in FP32
        a[4, 0], a[4, 1] = 1.0, 2.0**-30  # 1 + 2^-30 needs 31 bits: not exact
        expected = o.reference({'A': a, 'B': b})
        self.assertEqual(expected['C'][0, 3], float(o.K))
        self.assertEqual(expected['sumabs'][0, 3], float(o.K))
        self.assertTrue(expected['exact'][0, 3] and expected['exact'][1, 5] and expected['exact'][7, 7])
        self.assertTrue(expected['exact'][2, 3])
        self.assertFalse(expected['exact'][4, 3])

    def test_fp32_accumulation_orders_are_accepted_far_inside_the_bound(self):
        for options in ({}, {'k_chunk': 64}, {'k_chunk': 1024}):
            with self.subTest(**options):
                _, failure, _ = self.kernel_result(self.kernel(**options))
                self.assertIsNone(failure)
        # Before the final rounding, FP32 sums sit far below gamma_K sum|products| (the bound
        # allows twice that): the measured fraction is printed for the task report.
        o = self.oracle
        for name, inputs in o.cases(0):
            if name not in ('random_1', 'scaled_rows', 'cancellation'):
                continue
            expected = o.reference(inputs)
            a, b = inputs['A'].astype('float32'), inputs['B'].astype('float32')
            for label, out in (('matmul', a @ b.T), ('chunks', np.sum([a[:, k:k + 64] @ b[:, k:k + 64].T
                                                                      for k in range(0, o.K, 64)], axis=0, dtype='float32'))):
                ratio = np.max(np.abs(out - expected['C']) / (o.GAMMA_K * expected['sumabs'] + 2.0**-126))
                print(f'gemm_mlp {name} {label}: max FP32 error / (gamma_K sum|p|) = {ratio:.3g}')
                self.assertLess(ratio, 0.1)

    def test_wrong_kernels_are_rejected(self):
        wrong = {
            'bf16_accumulator': ({'acc_dtype': BF16}, ['cancellation']),
            'fp16_accumulator': ({'acc_dtype': 'float16'}, ['cancellation']),
            'last_k_block_dropped': ({'drop_last_k': 64}, None),
            'truncated_output': ({'truncate_output': True}, ['integer_sums']),
        }
        for name, (options, cases) in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**options), cases=cases)

        def last_row_missing(before, after):
            after['C'] = after['C'].copy()
            after['C'][-1] = before['C'][-1]
            return after

        def input_written(before, after):
            after['B'] = after['B'].copy()
            after['B'][0, 0] = np.array(7.0, dtype=BF16)
            return after
        for name, change in (('last_row_missing', last_row_missing), ('input_written', input_written)):
            with self.subTest(kernel=name):
                self.assert_rejected(mutate(self.oracle, change), cases=self.spec['cases'])


def fp8_gemm_numpy(o, state, *, flush_fp8_subnormals=False, sfa_first_k_block=False, sfb_first_n_block=False,
                   drop_last_k_block=False, bf16_partials=False, k_block_partials=True, fp16=()):
    """The dense FP8 blockwise GEMM from the spec in float32 (per-128-K partial products scaled by
    SFA * SFB and summed in FP32, or one FP32 matmul of the scaled operands), with mistakes."""
    a = qf.e4m3_decode(state['A']).astype('float32')
    b = qf.e4m3_decode(state['B']).astype('float32')
    if flush_fp8_subnormals:
        a = np.where(np.abs(a) < 2.0**-6, 0, a).astype('float32')
    sfa = state['SFA'][:, :1].repeat(o.KB, axis=1) if sfa_first_k_block else state['SFA']
    sfb = state['SFB'][:1].repeat(o.NB, axis=0) if sfb_first_n_block else state['SFB']
    sfa, sfb = (x.astype('float16').astype('float32') if name in fp16 else x for name, x in (('SFA', sfa), ('SFB', sfb)))
    sb = np.repeat(sfb, o.BLOCK, axis=0)  # [N, KB]
    if not k_block_partials:
        out = (a * np.repeat(sfa, o.BLOCK, axis=1)) @ (b * np.repeat(sb, o.BLOCK, axis=1)).T
    else:
        out = np.zeros((o.M, o.N), dtype='float32')
        for kb in range(o.KB - 1 if drop_last_k_block else o.KB):
            k = slice(kb * o.BLOCK, (kb + 1) * o.BLOCK)
            out = out + (a[:, k] @ b[:, k].T) * (sfa[:, kb][:, None] * sb[:, kb][None, :])
            if bf16_partials:
                out = out.astype(BF16).astype('float32')
    return {**state, 'D': out.astype(BF16)}


class Fp8BlockwiseGemmTests(OracleContract, unittest.TestCase):
    TASK = 'fp8_blockwise_gemm'
    ACTIVE = True

    def kernel(self, **options):
        return lambda state: fp8_gemm_numpy(self.oracle, state, **options)

    def test_reference_values(self):
        o = self.oracle
        inputs = {'A': np.zeros((o.M, o.K), 'uint8'), 'SFA': np.ones((o.M, o.KB), 'float32'),
                  'B': np.zeros((o.N, o.K), 'uint8'), 'SFB': np.ones((o.NB, o.KB), 'float32')}
        inputs['A'][0, 0], inputs['SFA'][0, 0] = 0x40, 8.0  # 2.0 * 8
        inputs['B'][5, 0], inputs['SFB'][0, 0] = 0x38, 0.5  # 1.0 * 0.5: D[0, 5] = 8
        inputs['A'][3, 1000], inputs['SFA'][3, 7] = 0x01, 2.0**-3  # E4M3 subnormal 2^-9 * 2^-3
        inputs['B'][300, 1000], inputs['SFB'][2, 7] = 0xFE, 4.0  # -448 * 4
        expected = o.reference(inputs)
        self.assertEqual(expected['D'][0, 5], 8.0)
        self.assertEqual(expected['D'][3, 300], 2.0**-12 * -448 * 4)
        self.assertEqual(expected['sumabs'][3, 300], 2.0**-12 * 448 * 4)
        self.assertEqual(np.count_nonzero(expected['D']), 2)

    def test_accumulation_orders_are_accepted(self):
        for options in ({}, {'k_block_partials': False}):
            with self.subTest(**options):
                _, failure, _ = self.kernel_result(self.kernel(**options))
                self.assertIsNone(failure)

    def test_wrong_kernels_are_rejected(self):
        wrong = {
            'flushed_e4m3_subnormals': ({'flush_fp8_subnormals': True}, ['e4m3_subnormal_codes']),
            'first_k_block_scale_of_a': ({'sfa_first_k_block': True}, ['independent_scales', 'k_block_scales']),
            'first_n_block_scale_of_b': ({'sfb_first_n_block': True}, ['scaled_rows_and_blocks', 'independent_scales']),
            'last_k_block_dropped': ({'drop_last_k_block': True}, None),
            'fp16_scales_of_a': ({'fp16': ('SFA',)}, ['independent_scales']),
            'fp16_scales_of_b': ({'fp16': ('SFB',)}, ['independent_scales']),
            'bf16_accumulator': ({'bf16_partials': True}, ['cancellation']),
        }
        for name, (options, cases) in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**options), cases=cases)

    def test_scale_contract_is_enforced(self):
        o = self.oracle
        good = {'A': np.zeros((o.M, o.K), 'uint8'), 'SFA': np.ones((o.M, o.KB), 'float32'),
                'B': np.zeros((o.N, o.K), 'uint8'), 'SFB': np.ones((o.NB, o.KB), 'float32')}
        broken = {
            'scale_not_a_power_of_two': lambda x: x['SFA'].__setitem__((3, 1), 3.0),
            'scale_out_of_range': lambda x: x['SFB'].__setitem__((1, 2), 2.0**41),
            'scale_product_out_of_range': lambda x: (x['SFA'].__setitem__((0, 0), 2.0**40),
                                                     x['SFB'].__setitem__((1, 0), 2.0**21)),
            'e4m3_nan_code': lambda x: x['B'].__setitem__((0, 0), 0xFF),
            'non_finite_scale': lambda x: x['SFA'].__setitem__((0, 0), np.inf),
        }
        o.reference(good)
        for name, change in broken.items():
            inputs = {k: v.copy() for k, v in good.items()}
            change(inputs)
            with self.subTest(contract=name), self.assertRaises(ValueError):
                o.reference(inputs)

    def test_non_finite_inputs_are_outside_the_contract(self):
        pass  # the scale and code checks above cover the float inputs and NaN codes


def e4m3_fields(codes):
    """float32 values of E4M3 codes from their bit fields (independent of quant_formats' table)."""
    codes = codes.astype('int32')
    exponent, mantissa = (codes >> 3) & 15, codes & 7
    magnitude = np.where(exponent == 0, np.ldexp(np.float32(mantissa), -9), np.ldexp(np.float32(8 + mantissa), exponent - 10))
    return np.where(codes & 0x80, -magnitude, magnitude).astype('float32')


def e2m1_fields(packed, high_first=False):
    """float32 [R, 2C] of packed E2M1 bytes [R, C] from their bit fields, the low nibble first."""
    nibbles = [packed & 0xF, packed >> 4]
    codes = np.stack(nibbles[::-1] if high_first else nibbles, axis=-1).reshape(len(packed), -1).astype('int32')
    exponent, mantissa = (codes >> 1) & 3, codes & 1
    magnitude = np.where(exponent == 0, np.float32(mantissa) / 2, np.ldexp(np.float32(2 + mantissa), exponent - 2))
    return np.where(codes & 8, -magnitude, magnitude).astype('float32')


# How a kernel may misread a plain [rows, columns] scale matrix (columns = K / block).
SCALE_READS = {
    'plain': lambda s: s,
    'transposed': lambda s: s.reshape(s.shape[::-1]).T,  # stored as [K / block, rows]
    'swizzled': lambda s: s.reshape(-1, s.shape[1] // 4, 32, 4, 4).transpose(0, 3, 2, 1, 4).reshape(s.shape),  # 128 x 4 tiles
    'first_k_block': lambda s: s[:, :1].repeat(s.shape[1], axis=1),
    'doubled_block': lambda s: s[:, np.arange(s.shape[1]) // 2],  # one scale per 2 blocks, columns 0, 0, 1, 1, ..
    'pair_first': lambda s: s[:, np.arange(s.shape[1]) // 2 * 2],  # the first scale of each pair for both
    'word_reversed': lambda s: s.reshape(len(s), -1, 4)[..., ::-1].reshape(s.shape),  # bytes of each word reversed
    'next_row': lambda s: np.roll(s, -1, axis=0),
}


def block_scaled_numpy(o, state, *, sfa='plain', sfb='plain', missing=(), fp16=None, flush=False, high_first=False, globals_='divide',
                       partials=None, partial_dtype='float32', drop_last=0, truncate=False, alpha_error=0.0):
    """The MXFP8 or NVFP4 GEMM from the task text in float32, independent of the oracle's decoding, with
    switchable mistakes: a scale matrix misread (SCALE_READS) or ignored, E4M3 subnormals (codes or scales)
    flushed, A's nibbles swapped, wrong use of the global scales, a narrower accumulator, dropped K
    columns, a truncated output. `partials` is the K width of the FP32 partial sums (None: one matmul)."""
    fp4 = o.BLOCK == 16
    operands = []
    for name, scale_name, read in (('A', 'SFA', sfa), ('B', 'SFB', sfb)):
        codes = e2m1_fields(state[name], high_first and name == 'A') if fp4 else e4m3_fields(state[name])
        if flush and not fp4:
            codes = np.where(np.abs(codes) < 2.0**-6, 0, codes).astype('float32')
        scales = SCALE_READS[read](state[scale_name])
        if fp4:
            scales = e4m3_fields(scales)
            scales = np.where(scales < 2.0**-6, 0, scales).astype('float32') if flush else scales
        else:
            scales = np.ldexp(np.float32(1), scales.astype('int32') - 127)
            if scale_name == fp16:
                scales = scales.astype('float16').astype('float32')
        if scale_name in missing:
            scales = np.ones_like(scales)
        operands.append(codes * scales.repeat(o.BLOCK, axis=1))
    a, b = operands
    width, k = partials or o.K, o.K - drop_last
    out = np.zeros((o.M, o.N), dtype='float32')
    for start in range(0, k, width):
        part = slice(start, min(start + width, k))
        out = (out + a[:, part] @ b[:, part].T).astype(partial_dtype).astype('float32')
    if fp4:
        ga, gb = (np.float32(1) if name in missing else state[name][0] for name in ('GA', 'GB'))
        scale = ga * gb
        out = out * (np.float32(1) / scale * np.float32(1 + alpha_error) if globals_ == 'divide' else scale)
    if truncate:
        return {**state, 'D': ((out.view('uint32') & np.uint32(0xFFFF0000)) >> 16).astype('uint16').view(BF16)}
    return {**state, 'D': out.astype(BF16)}


class BlockScaledGemm(OracleContract):
    """What the MXFP8 and NVFP4 GEMM oracles share."""
    ACCEPTED = {'one_matmul': {}, 'per_tile_partials': {'partials': 128}, 'per_block_partials': {'partials': 32}}
    WRONG = {
        'scale_of_a_ignored': ({'missing': ('SFA',)}, None),
        'scale_of_b_ignored': ({'missing': ('SFB',)}, None),
        **{f'{read}_scales_of_{operand[-1].lower()}': ({operand.lower(): read}, ['independent_scales'])
           for operand in ('SFA', 'SFB') for read in SCALE_READS if read != 'plain'},
        'first_k_block_scale': ({'sfa': 'first_k_block'}, ['random', 'scaled_rows_and_zero_blocks']),
        'neighbour_row_scale': ({'sfb': 'next_row'}, ['scaled_rows_and_zero_blocks']),
        'last_k_tile_dropped': ({'drop_last': 128}, None),
        'bf16_accumulator': ({'partials': 128, 'partial_dtype': BF16}, ['cancellation']),
    }

    def kernel(self, **options):
        return lambda state: block_scaled_numpy(self.oracle, state, **options)

    def test_accumulation_orders_are_accepted_with_margin(self):
        for name, options in self.ACCEPTED.items():
            with self.subTest(kernel=name):
                for case, inputs in self.oracle.cases(0):
                    expected = self.oracle.reference(inputs)
                    out = np.asarray(self.kernel(**options)(inputs)['D']).astype('float64')
                    half_ulp = 0.5 * importlib.import_module('oracle_common').bf16_ulp(expected['D'])
                    # Beyond the BF16 rounding, FP32 accumulation uses a small part of the allowance E.
                    allowance = self.oracle.allowed_error(expected) - half_ulp
                    excess = np.abs(out - expected['D']) - half_ulp
                    self.assertTrue((excess <= allowance / 16).all(), case)

    def test_wrong_kernels_are_rejected(self):
        for name, (options, cases) in self.WRONG.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**options), cases=cases)

        def last_row_missing(before, after):
            return {**after, 'D': np.concatenate([after['D'][:-1], before['D'][-1:]])}

        def scale_written(before, after):
            after['SFB'] = after['SFB'].copy()
            after['SFB'][0, 0] ^= 1
            return after
        for name, change in (('last_row_missing', last_row_missing), ('input_written', scale_written)):
            with self.subTest(kernel=name):
                self.assert_rejected(mutate(self.oracle, change), cases=self.spec['cases'][:1])

    def assert_contract(self, good, broken):
        self.oracle.reference(good)
        for name, change in broken.items():
            inputs = {k: v.copy() for k, v in good.items()}
            change(inputs)
            with self.subTest(contract=name), self.assertRaises(ValueError):
                self.oracle.reference(inputs)

    def test_non_finite_inputs_are_outside_the_contract(self):
        pass  # test_scale_contract_is_enforced covers the NaN codes and the global scales


class Mxfp8GemmTests(BlockScaledGemm, unittest.TestCase):
    TASK = 'mxfp8_gemm'
    ACTIVE = True
    WRONG = {**BlockScaledGemm.WRONG,
             'one_k_block_scale_everywhere': ({'sfb': 'first_k_block'}, ['k_block_scales']),
             'flushed_e4m3_subnormals': ({'flush': True}, ['e4m3_subnormal_codes']),
             **{f'fp16_{name}': ({'fp16': name}, ['independent_scales']) for name in ('SFA', 'SFB')},
             'truncated_output': ({'truncate': True}, ['e4m3_subnormal_codes'])}

    def inputs(self):
        o = self.oracle
        return {'A': np.zeros((o.M, o.K), 'uint8'), 'SFA': np.full((o.M, o.KB), 127, 'uint8'),
                'B': np.zeros((o.N, o.K), 'uint8'), 'SFB': np.full((o.N, o.KB), 127, 'uint8')}

    def test_reference_values(self):
        inputs = self.inputs()
        inputs['A'][0, 0], inputs['SFA'][0, 0] = 0x40, 130  # 2.0 * 8
        inputs['B'][5, 0], inputs['SFB'][5, 0] = 0x38, 126  # 1.0 * 0.5: D[0, 5] = 8
        inputs['A'][3, 1000], inputs['SFA'][3, 31] = 0x01, 124  # E4M3 subnormal 2^-9 * 2^-3
        inputs['B'][300, 1000], inputs['SFB'][300, 31] = 0xFE, 129  # -448 * 4
        expected = self.oracle.reference(inputs)
        self.assertEqual(expected['D'][0, 5], 8.0)
        self.assertEqual(expected['D'][3, 300], 2.0**-12 * -448 * 4)
        self.assertEqual(expected['sumabs'][3, 300], 2.0**-12 * 448 * 4)
        # Half a BF16 ULP of 8 plus E = 2 gamma_2048 * 8.
        self.assertAlmostEqual(self.oracle.allowed_error(expected)[0, 5], 2.0**-5 + 16 * 2048 / (2**24 - 2048), places=12)
        self.assertEqual(np.count_nonzero(expected['D']), 2)

    def test_scale_contract_is_enforced(self):
        good = self.inputs()
        good['A'][:, :32], good['SFA'][:, 0] = 0x80, 0  # a block of (negative) zeros may have scale code 0
        self.assert_contract(good, {
            'scale_too_large': lambda x: x['SFA'].__setitem__((3, 1), 158),
            'scale_too_small': lambda x: x['SFB'].__setitem__((1, 2), 96),
            'scale_nan': lambda x: x['SFB'].__setitem__((1, 2), 255),
            'zero_scale_over_a_nonzero_code': lambda x: x['A'].__setitem__((7, 31), 1),
            'e4m3_nan_code': lambda x: x['B'].__setitem__((0, 0), 0xFF)})

    def test_operands_are_what_the_linear_quantizer_writes(self):
        """mxfp8_quantize's Q (its oracle's reference) split into codes and scales is this task's A and SFA."""
        o, quantizer = self.oracle, importlib.import_module('mxfp8_reference')
        x = np.random.default_rng(3).normal(size=(quantizer.T, quantizer.D)).astype('float32').astype(BF16)
        x[:, 64:96] = 0
        q = quantizer.pack(*quantizer.reference({'X': x})['as_is'])
        codes, scales = q[:x.size].reshape(x.shape), q[x.size:].reshape(len(x), -1)
        decoded = o._dequantize(codes, scales)
        self.assertTrue((scales[:, 2] == 0).all())
        # A normal E4M3 code is within 1/16 of the value.
        self.assertLess(np.abs(decoded - x.astype('float64')).max(), np.abs(x.astype('float64')).max() / 16)


class GroupedMxfp8GemmTests(BlockScaledGemm, unittest.TestCase):
    TASK = 'grouped_mxfp8_gemm'
    ACTIVE = True
    WRONG = {'scale_of_a_ignored': ({'missing': ('SFA',)}, None),
             'scale_of_b_ignored': ({'missing': ('SFB',)}, None),
             **{f'{read}_scales_of_{operand}': ({f'sf{operand}': read}, ['independent_scales'])
                for operand in 'ab' for read in ('transposed', 'swizzled', 'first_k_block', 'doubled_block', 'word_reversed')},
             'neighbour_row_scale': ({'sfb': 'next_row'}, ['unaligned_boundaries']),
             'one_k_block_scale_everywhere': ({'sfb': 'first_k_block'}, ['k_block_scales']),
             'flushed_e4m3_subnormals': ({'flush': True}, ['e4m3_subnormal_codes']),
             'truncated_output': ({'truncate': True}, ['e4m3_subnormal_codes']),
             'last_k_tile_dropped': ({'drop_last': 128}, None),
             'bf16_accumulator': ({'partials': 128, 'partial_dtype': BF16}, ['cancellation']),
             'first_weight_for_every_group': ({'groups': 'zero'}, ['random_groups', 'single_last_group']),
             'boundaries_rounded_to_tiles': ({'groups': 'tiles'}, ['random_groups', 'unaligned_boundaries', 'independent_scales']),
             'scales_of_the_first_weight': ({'groups': 'zero_scales'}, ['random_groups', 'independent_scales'])}

    def kernel(self, *, groups='segments', sfa='plain', sfb='plain', **options):
        """One MXFP8 GEMM per segment (block_scaled_numpy), with switchable mistakes in the group lookup."""
        o = self.oracle

        def run(state):
            bounds = state['M_INDPTR'].astype('int64')
            if groups == 'tiles':
                bounds = np.append((bounds[:-1] + 64) // 128 * 128, o.M)
            out = np.empty((o.M, o.N), BF16)
            for g in range(o.G):
                rows = slice(bounds[g], bounds[g + 1])
                if bounds[g] >= bounds[g + 1]:
                    continue
                part = {'A': state['A'][rows], 'SFA': SCALE_READS[sfa](state['SFA'])[rows],
                        'B': state['B'][0 if groups == 'zero' else g],
                        'SFB': SCALE_READS[sfb](state['SFB'][0 if groups in ('zero', 'zero_scales') else g])}
                dense = types.SimpleNamespace(BLOCK=o.BLOCK, K=o.K, M=len(part['A']), N=o.N)
                out[rows] = block_scaled_numpy(dense, part, **options)['D']
            return {**state, 'D': out}
        return run

    def inputs(self):
        o = self.oracle
        return {'A': np.zeros((o.M, o.K), 'uint8'), 'SFA': np.full((o.M, o.KB), 127, 'uint8'),
                'B': np.zeros((o.G, o.N, o.K), 'uint8'), 'SFB': np.full((o.G, o.N, o.KB), 127, 'uint8'),
                'M_INDPTR': np.array([0, 3, 3, 4, o.M], 'int32')}

    def test_reference_values(self):
        inputs = self.inputs()
        inputs['A'][2, 0], inputs['SFA'][2, 0] = 0x40, 130  # 2.0 * 8, the last row of group 0
        inputs['B'][0, 5, 0], inputs['SFB'][0, 5, 0] = 0x38, 126  # 1.0 * 0.5: D[2, 5] = 8
        inputs['A'][3, 7000], inputs['SFA'][3, 218] = 0x01, 124  # E4M3 subnormal 2^-9 * 2^-3, group 2's row
        inputs['B'][2, 300, 7000], inputs['SFB'][2, 300, 218] = 0xFE, 129  # -448 * 4
        inputs['B'][1:, 5, 0] = inputs['B'][3, 300, 7000] = 0x38  # no row above belongs to these weights
        expected = self.oracle.reference(inputs)
        self.assertEqual(expected['D'][2, 5], 8.0)
        self.assertEqual(expected['D'][3, 300], 2.0**-12 * -448 * 4)
        self.assertEqual(expected['sumabs'][3, 300], 2.0**-12 * 448 * 4)
        # Half a BF16 ULP of 8 plus E = 2 gamma_7168 * 8.
        self.assertAlmostEqual(self.oracle.allowed_error(expected)[2, 5], 2.0**-5 + 16 * 7168 / (2**24 - 7168), places=12)
        self.assertEqual(np.count_nonzero(expected['D']), 2)

    def test_scale_contract_is_enforced(self):
        good = self.inputs()
        good['B'][1, :, :32], good['SFB'][1, :, 0] = 0x80, 0  # a block of (negative) zeros may have scale code 0
        self.assert_contract(good, {
            'scale_too_large': lambda x: x['SFA'].__setitem__((3, 1), 158),
            'scale_too_small': lambda x: x['SFB'].__setitem__((3, 1, 2), 96),
            # Group 1 is empty here; its weight is still within the contract.
            'scale_nan': lambda x: x['SFB'].__setitem__((1, 1, 2), 255),
            'zero_scale_over_a_nonzero_code': lambda x: x['B'].__setitem__((1, 7, 31), 1),
            'e4m3_nan_code': lambda x: x['B'].__setitem__((1, 0, 0), 0xFF),
            'offsets_decrease': lambda x: x['M_INDPTR'].__setitem__(1, 5),
            'offsets_end_early': lambda x: x['M_INDPTR'].__setitem__(4, 2047)})

    def test_every_seed_times_the_same_groups(self):
        for seed in (0, 1):
            *_, (name, inputs) = self.oracle.cases(seed)
            self.assertEqual(name, 'independent_scales')
            self.assertEqual(np.diff(inputs['M_INDPTR']).tolist(), list(self.oracle.TIMED_SIZES))


class Nvfp4GemmTests(BlockScaledGemm, unittest.TestCase):
    TASK = 'nvfp4_gemm'
    ACTIVE = True
    ACCEPTED = {**BlockScaledGemm.ACCEPTED, 'approximate_reciprocal': {'alpha_error': 2.0**-22}}
    WRONG = {**BlockScaledGemm.WRONG,
             'swapped_nibbles_of_a': ({'high_first': True}, None),
             'global_scale_of_a_ignored': ({'missing': ('GA',)}, None),
             'global_scales_ignored': ({'missing': ('GA', 'GB')}, None),
             'multiplied_by_global_scales': ({'globals_': 'multiply'}, None),
             'flushed_e4m3_subnormal_scales': ({'flush': True}, ['e4m3_subnormal_scales']),
             'truncated_output': ({'truncate': True}, ['e4m3_subnormal_scales'])}

    def inputs(self):
        o = self.oracle
        return {'A': np.zeros((o.M, o.K // 2), 'uint8'), 'SFA': np.full((o.M, o.KB), 0x38, 'uint8'),
                'GA': np.ones(1, 'float32'), 'B': np.zeros((o.N, o.K // 2), 'uint8'),
                'SFB': np.full((o.N, o.KB), 0x38, 'uint8'), 'GB': np.ones(1, 'float32')}

    def test_reference_values(self):
        inputs = self.inputs()
        inputs['GA'][0], inputs['GB'][0] = 4.0, 0.5  # divide by 2
        inputs['A'][0, 0], inputs['SFA'][0, 0] = 0x50, 0x40  # element 1 is 3, scale 2
        inputs['B'][5, 0], inputs['SFB'][5, 0] = 0xA7, 0x30  # element 0 is 6, element 1 is -1, scale 0.5
        inputs['A'][3, 1000], inputs['SFA'][3, 125] = 0x01, 0x01  # element 2000 is 0.5, subnormal scale 2^-9
        inputs['B'][300, 1000], inputs['SFB'][300, 125] = 0x0F, 0x7E  # -6 * 448
        expected = self.oracle.reference(inputs)
        self.assertEqual(expected['D'][0, 5], 3 * 2 * -1 * 0.5 / 2)
        self.assertEqual(expected['D'][3, 300], 0.5 * 2.0**-9 * -6 * 448 / 2)
        self.assertEqual(expected['sumabs'][3, 300], 0.5 * 2.0**-9 * 6 * 448 / 2)
        # Half a BF16 ULP of 1.5 plus E = 2 gamma_4104 * 1.5.
        self.assertAlmostEqual(self.oracle.allowed_error(expected)[0, 5], 2.0**-8 + 3 * 4104 / (2**24 - 4104), places=12)
        self.assertEqual(np.count_nonzero(expected['D']), 2)

    def test_scale_contract_is_enforced(self):
        self.assert_contract(self.inputs(), {
            'scale_nan': lambda x: x['SFA'].__setitem__((3, 1), 0x7F),
            'negative_scale': lambda x: x['SFB'].__setitem__((1, 2), 0x81),
            'zero_global_scale': lambda x: x['GA'].__setitem__(0, 0.0),
            'large_global_scale': lambda x: x['GB'].__setitem__(0, 2.0**31),
            'nan_global_scale': lambda x: x['GB'].__setitem__(0, np.nan)})

    def test_operands_are_what_the_linear_quantizer_writes(self):
        """nvfp4_quantize's Q (its oracle's reference) split into codes and scales is this task's A and SFA,
        and G its GA: the decoded values are the quantizer's input."""
        o, quantizer = self.oracle, importlib.import_module('nvfp4_reference')
        x = np.random.default_rng(3).uniform(0.5, 1, size=(quantizer.T, quantizer.D)).astype('float32').astype(BF16)
        g = np.array([2688.0], 'float32')
        expected = quantizer.reference({'X': x, 'G': g})['as_is']
        q = quantizer.pack(expected['codes'], expected['scales'])
        packed, scales = q[:quantizer.DATA].reshape(len(x), -1), q[quantizer.DATA:].reshape(len(x), -1)
        decoded = o._dequantize(packed, scales) / g[0]
        # The largest E2M1 step below 6 is 2: at most 1/6 of the block's largest value, plus the scale's rounding.
        self.assertLess(np.abs(decoded - x.astype('float64')).max(), 0.25)


def compressed_weight_numpy(o, state, *, sfb='plain', scale='right', high_first=False, unsigned=False, flush=False,
                            bf16_weights=False, bf16_activations=False, partials=None, partial_dtype='float32', drop_last=0, truncate=False,
                            round_first=False, scale_error=0.0, rows_of_b='right'):
    """The GEMM of a BF16 operand with NVFP4 or FP8 weights from the task text in float32, independent of the oracle's
    decoding, with switchable mistakes: a scale matrix misread (SCALE_READS) or ignored, the scale of the whole
    matrix left out, applied twice, inverted or rounded to BF16, swapped nibbles, signs dropped, E4M3 subnormals
    flushed, weights or activations rounded to BF16 with the scale, a narrower accumulator, dropped K columns, a result that is
    truncated or rounded before the scale. `partials` is the K width of the FP32 partial sums (None: one matmul)."""
    fp4 = 'SFB' in state
    if fp4:
        w, factor = e2m1_fields(state['B'], high_first), np.float32(1) / state['GB'][0]
        if sfb != 'ignored':
            blocks = e4m3_fields(SCALE_READS[sfb](state['SFB']))
            blocks = np.where(blocks < 2.0**-6, 0, blocks).astype('float32') if flush else blocks
            w = w * blocks.repeat(16, axis=1)
    else:
        w, factor = e4m3_fields(state['B']), state['SB'][0]
        w = np.where(np.abs(w) < 2.0**-6, 0, w).astype('float32') if flush else w
    w = np.abs(w) if unsigned else w
    w = np.roll(w, -1, axis=0) if rows_of_b == 'next' else w
    factor = {'right': factor, 'missing': np.float32(1), 'twice': factor * factor, 'inverted': 1 / factor,
              'bf16': np.float32(BF16(factor))}[scale]
    if bf16_weights:
        w, factor = (w * factor).astype(BF16).astype('float32'), np.float32(1)
    a = state['A'].astype('float32')
    if bf16_activations:
        a, factor = (a * factor).astype(BF16).astype('float32'), np.float32(1)
    width, k = partials or o.K, o.K - drop_last
    out = np.zeros((o.M, o.N), dtype='float32')
    for start in range(0, k, width):
        part = slice(start, min(start + width, k))
        out = (out + a[:, part] @ w[:, part].T).astype(partial_dtype).astype('float32')
    out = out.astype(BF16).astype('float32') if round_first else out
    out = out * (factor * np.float32(1 + scale_error))
    if truncate:
        return {**state, 'D': (out.view('uint32') >> 16).astype('uint16').view(BF16)}
    return {**state, 'D': out.astype(BF16)}


class CompressedWeightGemm(BlockScaledGemm):
    """What the GEMMs of a BF16 operand with NVFP4 or FP8 weights share."""
    ACCEPTED = {**BlockScaledGemm.ACCEPTED, 'approximate_reciprocal': {'scale_error': 2.0**-22}}
    ONE_SIGN = None  # the case whose sums do not cancel
    WRONG = {
        'scale_left_out': ({'scale': 'missing'}, None),
        'scale_applied_twice': ({'scale': 'twice'}, None),
        'scale_inverted': ({'scale': 'inverted'}, None),
        'scale_rounded_to_bf16': ({'scale': 'bf16'}, None),
        'scaled_weights_rounded_to_bf16': ({'bf16_weights': True}, None),
        'scaled_activations_rounded_to_bf16': ({'bf16_activations': True}, None),
        'signs_dropped': ({'unsigned': True}, None),
        'neighbour_row_of_weights': ({'rows_of_b': 'next'}, None),
        'last_k_tile_dropped': ({'drop_last': 64}, None),
        'last_k_block_dropped': ({'drop_last': 16}, None),
        'bf16_accumulator': ({'partials': 128, 'partial_dtype': BF16}, ['cancellation']),
    }

    def kernel(self, **options):
        return lambda state: compressed_weight_numpy(self.oracle, state, **options)

    def test_wrong_kernels_are_rejected(self):
        for name, (options, cases) in self.WRONG.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**options), cases=cases)
        for name in ('truncate', 'round_first', 'flush'):
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**{name: True}), cases=[self.ONE_SIGN])

        def last_row_missing(before, after):
            return {**after, 'D': np.concatenate([after['D'][:-1], before['D'][-1:]])}

        def weight_written(before, after):
            after['B'] = after['B'].copy()
            after['B'][0, 0] ^= 1
            return after
        for name, change in (('last_row_missing', last_row_missing), ('input_written', weight_written)):
            with self.subTest(kernel=name):
                self.assert_rejected(mutate(self.oracle, change), cases=self.spec['cases'][:1])


class GemmBf16Nvfp4Tests(CompressedWeightGemm, unittest.TestCase):
    TASK = 'gemm_bf16_nvfp4'
    ACTIVE = True
    ONE_SIGN = 'e4m3_subnormal_scales'
    WRONG = {**CompressedWeightGemm.WRONG,
             'block_scales_ignored': ({'sfb': 'ignored'}, None),
             **{f'{read}_block_scales': ({'sfb': read}, ['independent_scales']) for read in SCALE_READS if read != 'plain'},
             'swapped_nibbles': ({'high_first': True}, None)}

    def inputs(self):
        o = self.oracle
        return {'A': np.zeros((o.M, o.K), BF16), 'B': np.zeros((o.N, o.K // 2), 'uint8'),
                'SFB': np.full((o.N, o.K // 16), 0x38, 'uint8'), 'GB': np.ones(1, 'float32')}

    def test_reference_values(self):
        inputs, half = self.inputs(), self.oracle.K // 4
        inputs['GB'][0] = 4.0
        inputs['A'][0, 1], inputs['A'][3, 2 * half] = 3, 0.5
        inputs['B'][5, 0], inputs['SFB'][5, 0] = 0xA7, 0x30  # element 0 is 6, element 1 is -1, scale 0.5
        inputs['B'][300, half], inputs['SFB'][300, half // 8] = 0x0F, 0x01  # -6 under the subnormal scale 2^-9
        expected = self.oracle.reference(inputs)
        self.assertEqual(expected['D'][0, 5], 3 * -1 * 0.5 / 4)
        self.assertEqual(expected['D'][3, 300], 0.5 * -6 * 2.0**-9 / 4)
        self.assertEqual(expected['sumabs'][3, 300], 0.5 * 6 * 2.0**-9 / 4)
        # Half a BF16 ULP of 0.375 plus E = 2 gamma_(K+8) * 0.375.
        steps = self.oracle.K + 8
        self.assertAlmostEqual(self.oracle.allowed_error(expected)[0, 5], 2.0**-10 + 0.75 * steps / (2**24 - steps), places=12)
        self.assertEqual(np.count_nonzero(expected['D']), 2)

    def test_scale_contract_is_enforced(self):
        self.assert_contract(self.inputs(), {
            'scale_nan': lambda x: x['SFB'].__setitem__((3, 1), 0x7F),
            'negative_scale': lambda x: x['SFB'].__setitem__((1, 2), 0x81),
            'zero_global_scale': lambda x: x['GB'].__setitem__(0, 0.0),
            'large_global_scale': lambda x: x['GB'].__setitem__(0, 2.0**31),
            'nan_global_scale': lambda x: x['GB'].__setitem__(0, np.nan),
            'large_activation': lambda x: x['A'].__setitem__((0, 0), 2.0**41),
            'small_activation': lambda x: x['A'].__setitem__((0, 0), 2.0**-41),
            'nan_activation': lambda x: x['A'].__setitem__((0, 0), np.nan)})


class GemmBf16Fp8Tests(CompressedWeightGemm, unittest.TestCase):
    TASK = 'gemm_bf16_fp8'
    ACTIVE = True
    ONE_SIGN = 'e4m3_subnormal_codes'

    def inputs(self):
        o = self.oracle
        return {'A': np.zeros((o.M, o.K), BF16), 'B': np.zeros((o.N, o.K), 'uint8'), 'SB': np.ones(1, 'float32')}

    def test_reference_values(self):
        inputs, last = self.inputs(), self.oracle.K - 1
        inputs['SB'][0] = 0.25
        inputs['A'][0, 1], inputs['A'][3, last] = 3, 0.5
        inputs['B'][5, 1] = 0xB8  # -1
        inputs['B'][300, last] = 0x01  # the smallest subnormal, 2^-9
        inputs['B'][300, 0] = 0x80  # -0
        expected = self.oracle.reference(inputs)
        self.assertEqual(expected['D'][0, 5], -0.75)
        self.assertEqual(expected['D'][3, 300], 2.0**-12)
        self.assertEqual(expected['sumabs'][0, 5], 0.75)
        # Half a BF16 ULP of 0.75 plus E = 2 gamma_(K+8) * 0.75.
        steps = self.oracle.K + 8
        self.assertAlmostEqual(self.oracle.allowed_error(expected)[0, 5], 2.0**-9 + 1.5 * steps / (2**24 - steps), places=12)
        self.assertEqual(np.count_nonzero(expected['D']), 2)

    def test_scale_contract_is_enforced(self):
        self.assert_contract(self.inputs(), {
            'nan_code': lambda x: x['B'].__setitem__((3, 1), 0x7F),
            'negative_nan_code': lambda x: x['B'].__setitem__((3, 1), 0xFF),
            'zero_scale': lambda x: x['SB'].__setitem__(0, 0.0),
            'negative_scale': lambda x: x['SB'].__setitem__(0, -1.0),
            'small_scale': lambda x: x['SB'].__setitem__(0, 2.0**-31),
            'large_activation': lambda x: x['A'].__setitem__((0, 0), 2.0**41),
            'nan_activation': lambda x: x['A'].__setitem__((0, 0), np.nan)})


def swiglu_numpy(o, state, *, acc_dtype='float32', round_gu=False, swap_gate_up=False, approximate=False,
                 ftz_sigmoid=False, exp_of_g=False, round_silu=False, truncate=False):
    """The fused GEMM + SwiGLU from the spec in float32, with switchable mistakes: a narrower
    accumulator, g and u rounded to BF16 before the epilogue, gate and up swapped; or accepted
    variants: approximate exp/reciprocal (perturbed by 2^-22) and a sigmoid flushed below 2^-126."""
    x, w = state['X'].astype('float32'), state['W'].astype('float32')
    if acc_dtype == 'float32':
        gu = x @ w.T
    else:
        gu = np.zeros((o.M, 2 * o.N), dtype=acc_dtype)
        for k in range(0, o.K, 128):
            gu = (gu.astype('float32') + x[:, k:k + 128] @ w[:, k:k + 128].T).astype(acc_dtype)
        gu = gu.astype('float32')
    if round_gu:
        gu = gu.astype(BF16).astype('float32')
    g, u = gu[:, :o.N], gu[:, o.N:]
    if swap_gate_up:
        g, u = u, g
    with np.errstate(over='ignore'):
        e = np.exp2((g * np.float32(-1.4426950408889634)).astype('float32'))
        if approximate:
            e = (e * np.float32(1 + 2.0**-22)).astype('float32')
        r = (np.float32(1) / (np.float32(1) + e)).astype('float32')
    if approximate:
        r = (r * np.float32(1 - 2.0**-22)).astype('float32')
    if ftz_sigmoid:
        r = np.where(r < 2.0**-126, 0, r).astype('float32')
    if exp_of_g:  # inf / inf past 88
        with np.errstate(over='ignore', invalid='ignore'):
            r = np.exp(g) / (np.float32(1) + np.exp(g))
    silu = (g * r).astype(BF16).astype('float32') if round_silu else g * r
    if truncate:
        return {**state, 'Y': ((u * silu).view('uint32') >> 16).astype('uint16').view(BF16)}
    return {**state, 'Y': (u * silu).astype(BF16)}


class GemmSwigluTests(OracleContract, unittest.TestCase):
    TASK = 'gemm_swiglu'
    ACTIVE = True

    def kernel(self, **options):
        return lambda state: swiglu_numpy(self.oracle, state, **options)

    def test_silu_reference_values(self):
        o = self.oracle
        self.assertEqual(o.silu(np.array([0.0]))[0], 0.0)
        np.testing.assert_allclose(o.silu(np.array([1.0, -1.0, 30.0, -800.0])),
                                   [1 / (1 + np.exp(-1)), -1 / (1 + np.exp(1)), 30 / (1 + np.exp(-30)), 0.0])
        x = np.zeros((o.M, o.K), BF16)
        w = np.zeros((2 * o.N, o.K), BF16)
        x[0, 0], w[3, 0], w[o.N + 3, 0] = 2.0, 1.0, 3.0  # g = 2, u = 6
        expected = o.reference({'X': x, 'W': w})
        self.assertAlmostEqual(expected['Y'][0, 3], 6 * o.silu(np.array([2.0]))[0])
        self.assertEqual(expected['Y'][1, 3], 0.0)

    def test_fp32_and_approximate_epilogues_are_accepted(self):
        for options in ({}, {'approximate': True}, {'ftz_sigmoid': True}):
            with self.subTest(**options):
                _, failure, _ = self.kernel_result(self.kernel(**options))
                self.assertIsNone(failure)

    def test_wrong_kernels_are_rejected(self):
        wrong = {
            'bf16_accumulator': ({'acc_dtype': BF16}, ['cancellation']),
            'gate_and_up_swapped': ({'swap_gate_up': True}, ['gate_up_asymmetric']),
            'gate_and_up_rounded_to_bf16': ({'round_gu': True}, ['positive_sums']),
            'silu_rounded_to_bf16': ({'round_silu': True}, None), 'truncated_output': ({'truncate': True}, None),
            'exp_of_the_gate_overflows': ({'exp_of_g': True}, None),
        }
        for name, (options, cases) in wrong.items():
            with self.subTest(kernel=name):
                self.assert_rejected(self.kernel(**options), cases=cases)


# The size variants: a non-default shape of the task, its oracle a copy of the task's oracle module
# with the shape's constants (gemv_decode's is the GEMM oracle, gemm_mlp_reference, at K = 14336).
class GemmMlpM128N14336K4096Tests(GemmMlpTests):
    SHAPE = 'm128_n14336_k4096'
    CALIBRATED = True


class GemvDecodeM16N4096K14336Tests(GemmMlpTests):
    TASK = 'gemv_decode'
    SHAPE = 'm16_n4096_k14336'
    CALIBRATED = True


class SiluAndMulT512D14336Tests(SiluAndMulTests):
    SHAPE = 't512_d14336'
    CALIBRATED = True


class AddRmsnormT768D7168Tests(AddRmsnormTests):
    SHAPE = 't768_d7168'
    CALIBRATED = True


class Mxfp8T512D14336Tests(Mxfp8Tests):
    SHAPE = 't512_d14336'
    CALIBRATED = True


class Nvfp4T512D14336Tests(Nvfp4Tests):
    SHAPE = 't512_d14336'
    CALIBRATED = True


class GemmBf16Nvfp4M128N17920K5120Tests(GemmBf16Nvfp4Tests):
    SHAPE = 'm128_n17920_k5120'
    CALIBRATED = True


class ShapeOracleCopyTests(unittest.TestCase):
    """Each size variant's oracle is its base module statement for statement, except the docstring
    and the assignments that name the shape: its constants, TASK_ID, ENTRY and TOLERANCE. OWN names what
    a variant defines itself besides."""
    COPIES = {('gemm_mlp', 'm128_n14336_k4096'): ('gemm_mlp_reference', {'M': 128, 'N': 14336, 'K': 4096}),
              ('gemv_decode', 'm16_n4096_k14336'): ('gemm_mlp_reference', {'M': 16, 'N': 4096, 'K': 14336}),
              ('silu_and_mul', 't512_d14336'): ('silu_mul_reference', {'T': 512, 'D': 14336}),
              ('add_rmsnorm', 't768_d7168'): ('add_rmsnorm_reference', {'T': 768, 'D': 7168, 'PAD': 64}),
              ('mxfp8_quantize', 't512_d14336'): ('mxfp8_reference', {'T': 512, 'D': 14336, 'BLOCK': 32}),
              ('nvfp4_quantize', 't512_d14336'): ('nvfp4_reference', {'T': 512, 'D': 14336, 'BLOCK': 16}),
              ('paged_gqa_decode', 'b64_hq32_hkv8_d128_p16'): (
                  'paged_gqa_decode_reference', {'B': 64, 'HQ': 32, 'HKV': 8, 'D': 128, 'PAGE': 16}),
              ('gqa_window_attention', 's8192_hq4_hkv1_d256_w512'): (
                  'gqa_window_attention_reference', {'S': 8192, 'HQ': 4, 'HKV': 1, 'D': 256, 'W': 512}),
              ('causal_conv_silu', 'n2048_t4096_c5376_w4'): (
                  'causal_conv_silu_reference', {'N': 2048, 'T': 4096, 'C': 5376, 'WIDTH': 4}),
              ('attention_residual', 'm2048_k2_h7168'): (
                  'attention_residual_reference', {'M': 2048, 'K': 2, 'H': 7168}),
              ('block_sparse_attention', 't16380_h4_d128'): (
                  'block_sparse_attention_reference', {'T': 16380, 'H': 4, 'D': 128})}
    OWN = {'gqa_window_attention': {'PERIOD'}, 'causal_conv_silu': {'SHORT', 'MOST', 'TIMED', 'MIXED'},
           'block_sparse_attention': {'CAP', '_timed_lists'},
           'paged_gqa_decode': {'MAXP', 'P', 'MIN_LEN', 'MAX_LEN', 'TOKENS', 'TIMED_LENGTHS', '_lengths'}}
    NAMED = {'TASK_ID', 'ENTRY', 'TOLERANCE'}

    @staticmethod
    def statements(module, own=frozenset()):
        import ast
        tree = ast.parse((BASE / f'{module}.py').read_text())
        body = tree.body[1:] if isinstance(tree.body[0], ast.Expr) else tree.body
        named = {}
        rest = []
        for node in body:
            targets = [t.id for t in getattr(node, 'targets', []) if isinstance(t, ast.Name)]
            elements = [e.id for t in getattr(node, 'targets', []) if isinstance(t, ast.Tuple)
                        for e in t.elts if isinstance(e, ast.Name)]
            if own & {*targets, *elements, getattr(node, 'name', None)}:
                continue
            if isinstance(node, ast.Assign) and (set(targets) & ShapeOracleCopyTests.NAMED
                                                  or (elements and set(elements) <= {'M', 'N', 'K', 'T', 'D', 'PAD', 'BLOCK', 'B', 'HQ', 'HKV', 'PAGE', 'S', 'W', 'C', 'WIDTH', 'H'})):
                value = node.value
                named[tuple(targets or elements)] = (ast.unparse(value) if isinstance(value, ast.BinOp)
                                                     else ast.literal_eval(value))
            else:
                rest.append(ast.dump(node))
        return named, rest

    def test_copies_differ_from_their_base_only_in_the_shape(self):
        # A shape's module that defines no function (gemm's) names its size to a shared oracle: no copy.
        self.assertEqual(set(self.COPIES), {(name, label) for name, task in task_registry.tasks().items()
                                            for label in task.shapes if label != task.default_shape
                                            and 'def ' in (BASE / task.shape(label).oracle['module']).read_text()})
        for (task, label), (base, constants) in self.COPIES.items():
            with self.subTest(task=task, shape=label):
                shape = task_registry.get_task(task).shape(label)
                own = self.OWN.get(task, frozenset())
                copy, copy_rest = self.statements(shape.oracle['module'].removesuffix('.py'), own)
                original, base_rest = self.statements(base, own)
                self.assertEqual(copy_rest, base_rest)
                self.assertEqual(copy[tuple(constants)], tuple(constants.values()))
                self.assertEqual(copy[('TASK_ID',)], shape.task_id)
                self.assertEqual(copy[('ENTRY',)], task_registry.get_task(task).entry)
                old_k, new_k = original.get(('M', 'N', 'K'), (0, 0, 0))[2], constants.get('K')
                expected = original[('TOLERANCE',)]
                if new_k and new_k != old_k:
                    expected = expected.replace(f'K = {old_k}', f'K = {new_k}')
                self.assertEqual(copy[('TOLERANCE',)], expected)


if __name__ == '__main__':
    unittest.main()
