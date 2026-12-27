"""Registry tasks outside the registry module: the image's checks, the Enroot worker, the judge tables.

The files tested here cannot import the registry (harness_check.py and the oracles run in the sandbox
image, remote_executor.py and measure_launcher.py on the judge, enroot_worker.py is pinned by hash), so
these tests hold their copies of the registry's facts to setup/tirx-b200/tasks.
"""
import contextlib
import copy
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

from . import task_registry
from .kcoral_evaluator import trusted_files

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'setup/tirx-b200'
REGISTRY_TASKS = list(task_registry.tasks())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def registry_judge_names():
    """(entries, files) the judge must accept for every registry task shape."""
    entries, files = set(), set()
    for task in task_registry.tasks().values():
        for label, shape in task.shapes.items():
            entries.add(shape.worker)
            files |= set(trusted_files(task.name, label)[3])
    return entries, files


class JudgeTablesTests(unittest.TestCase):
    def setUp(self):
        self.executor = types.ModuleType('remote_executor')
        exec((BASE / 'remote_executor.py').read_text(), self.executor.__dict__)
        self.launcher = load(BASE / 'measure_launcher.py', 'measure_launcher_under_test')
        self.worker = load(Path(__file__).with_name('enroot_worker.py'), 'enroot_worker_under_test')

    def test_judge_accepts_every_registry_entry_and_file(self):
        entries, files = registry_judge_names()
        self.assertLessEqual(entries, self.executor.ENTRIES)
        self.assertLessEqual(files | {'kernel.py'}, self.executor.ALLOWED)
        self.assertEqual(self.launcher.ENTRIES, self.executor.ENTRIES)
        self.assertEqual(self.executor.ENTRIES, entries | {'probe_worker.py'})
        self.assertEqual(self.executor.REGISTRY_ENTRIES, self.worker.REGISTRY_ENTRIES)
        registry_files = set()
        for name in task_registry.tasks():
            registry_files |= set(task_registry.get_task(name).trusted_files)
        self.assertEqual(self.executor.REGISTRY_FILES, registry_files)

    def test_expected_artifacts_follow_each_shape(self):
        for task in task_registry.tasks().values():
            for shape in task.shapes.values():
                with self.subTest(task=task.name, shape=shape.label):
                    self.assertEqual(set(self.executor.ARTIFACTS), set(shape.artifacts))


class FakeParam:
    def __init__(self, name, shape, dtype):
        self.name, self.shape, self.dtype = name, shape, dtype


class FakeFunc:
    def __init__(self, oracle, flat):
        # The first buffer is declared flat, as the contract allows.
        self.params = [FakeParam(name, [int(np.prod(shape))] if flat and i == 0 else list(shape), dtype)
                       for i, (name, shape, dtype, _) in enumerate(oracle.BUFFERS)]
        self.attrs = None  # a PrimFunc without attributes, as a kernel that authors no backend_config

    def with_attr(self, key, value):
        """A copy with one more attribute, as PrimFunc.with_attr (harness_check.with_target_arch)."""
        func = copy.copy(self)
        func.attrs = {**(self.attrs or {}), key: value}
        return func


class HarnessCheckRegistryTests(unittest.TestCase):
    """harness_check.py on a registry task, with the compiler and NumSim replaced by stand-ins."""

    def setUp(self):
        # Imported before the stubs' sys.modules patch, which would otherwise unload it again.
        import ml_dtypes  # noqa: F401
        import torch  # noqa: F401
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        self.calls = []
        self.checked = []  # the inputs of each synccheck and racecheck run
        self.verdicts = []  # the verdicts of the next runs, or (verdict, findings[, native]), or an exception to raise; then clean
        self.analyzed_arch = None
        self.independent = True  # what the analysis of the kernel's dependence on its data says
        self.given = []  # the parameters it was told hold the task's values
        self.representative_check = lambda mode, func, inputs, normalization: None  # check the full launch

    @contextlib.contextmanager
    def tool(self, task, engine):
        """harness_check imported with stub dependencies, TIRX_TASK=task, and `engine` as NumSim."""
        oracle = importlib.import_module(task_registry.get_task(task).oracle['module'].removesuffix('.py'))
        calls = self.calls
        contract = types.ModuleType('factory_contract')
        contract.validate = lambda source, entry, parameters: calls.append(('validate', entry, parameters))
        contract.load_kernel = lambda path, entry, parameters: FakeFunc(oracle, flat=True)
        compat = types.ModuleType('checker_compat')
        compat.CheckerUnsupportedError = type('CheckerUnsupportedError', (Exception,), {})
        compat.checked_loop_form = lambda path, source, func, entry, parameters: (func, [])
        compat.normalize_for_checks = lambda func: (func, {})
        compat.representative_check = self.representative_check
        compat.data_independent = lambda func, given: (self.given.append(list(given)), (self.independent, None))[1]
        harness = types.ModuleType('tirx_harness')

        def checker(mode):
            def run(func, inputs):
                calls.append((mode, {k: (str(v.dtype), v.shape) for k, v in inputs.items()}))
                self.checked.append(inputs)
                self.analyzed_arch = json.loads(func.attrs['backend_config'])['cuda']['arch']
                verdict = self.verdicts.pop(0) if self.verdicts else 'clean'
                if isinstance(verdict, Exception):
                    raise verdict
                verdict, findings, *native = verdict if isinstance(verdict, tuple) else (verdict, [])
                return types.SimpleNamespace(to_dict=lambda: {
                    'verdict': verdict, 'findings': findings, **({'native': native[0]} if native else {})})
            return run
        harness.synccheck, harness.racecheck = checker('synccheck'), checker('racecheck')
        numsim = types.ModuleType('tirx_harness.numsim')
        numsim.transpile = lambda func: func
        numsim.UnsupportedTIRxError = type('UnsupportedTIRxError', (Exception,), {})
        numsim.Engine = lambda: types.SimpleNamespace(run=lambda module, inputs, outputs: types.SimpleNamespace(
            outputs=engine(oracle, module, inputs, outputs)))
        harness.numsim = numsim
        stubs = {'factory_contract': contract, 'checker_compat': compat, 'tirx_harness': harness,
                 'tirx_harness.numsim': numsim}
        with mock.patch.dict(sys.modules, stubs), mock.patch.dict(os.environ, {'TIRX_TASK': task}):
            module = load(BASE / 'harness_check.py', 'harness_check_under_test')
            module.TASKS = task_registry.REGISTRY
            yield module

    @staticmethod
    def correct(oracle, func, inputs, outputs):
        """NumSim stand-in that runs the oracle's Torch reference on the kernel's buffers."""
        import ml_dtypes
        from task_worker import from_torch, to_torch
        state = []
        for param, (name, shape, dtype, _) in zip(func.params, oracle.BUFFERS):
            array = inputs[param.name].view(ml_dtypes.bfloat16) if dtype == 'bfloat16' else inputs[param.name]
            state.append(to_torch(array.reshape(shape), 'cpu'))
        new = oracle.torch_reference(*state)
        result = {}
        for param, (name, shape, dtype, _) in zip(func.params, oracle.BUFFERS):
            if param.name in outputs:
                value = from_torch(new[name], dtype) if name in new else inputs[param.name]
                result[param.name] = (value.view('uint16') if dtype == 'bfloat16' else value).reshape(param.shape)
        return result

    @staticmethod
    def untouched(oracle, func, inputs, outputs):
        return {name: inputs[name] for name in outputs}

    def test_registry_task_checks_use_its_entry_buffers_and_oracle_case(self):
        for task in REGISTRY_TASKS:
            spec = task_registry.get_task(task)
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                kernel = Path(directory) / 'kernel.py'
                kernel.write_text('kernel source')
                self.calls.clear()
                self.analyzed_arch = None
                with self.tool(task, self.correct) as tool:
                    sync = tool.check(kernel, 'synccheck')
                    numsim = tool.check(kernel, 'numsim')
                with self.tool(task, self.untouched) as tool:
                    wrong = tool.check(kernel, 'numsim')
                self.assertEqual(self.calls[0], ('validate', spec.entry, spec.parameters))
                oracle = importlib.import_module(spec.oracle['module'].removesuffix('.py'))
                expected = {name: ('uint16' if dtype == 'bfloat16' else dtype,
                                   (int(np.prod(shape)),) if i == 0 else tuple(shape))
                            for i, (name, shape, dtype, _) in enumerate(oracle.BUFFERS)}
                self.assertEqual(self.calls[1], ('synccheck', expected))
                self.assertEqual(self.analyzed_arch, 'sm_100a')  # the GPU evaluation's target
                self.assertEqual((sync['status'], sync['report']['verdict']), ('passed', 'clean'))
                self.assertEqual(sync['source_sha256'], hashlib.sha256(b'kernel source').hexdigest())
                self.assertEqual(numsim['status'], 'passed', numsim)
                self.assertEqual(numsim['report']['case'], oracle.numsim_case()[0])
                self.assertEqual((wrong['status'], wrong['failure_kind']), ('failed', 'numerical_mismatch'))

    def test_checks_run_on_the_public_cases_integer_inputs_and_zeros(self):
        steered = {}
        for task in REGISTRY_TASKS:
            spec = task_registry.get_task(task)
            oracle = importlib.import_module(spec.oracle['module'].removesuffix('.py'))
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                kernel = Path(directory) / 'kernel.py'
                kernel.write_text('kernel source')
                control = [name for name, _, dtype, role in oracle.BUFFERS if role != 'output' and dtype == 'int32']
                # An integer input of another width needs a place in harness_check.CONTROL_DTYPES.
                self.assertLessEqual({dtype for _, _, dtype, _ in oracle.BUFFERS}, {'bfloat16', 'float32', 'uint8', 'int32'})
                case = {**(oracle.numsim_case()[1] if control else {}), **getattr(oracle, 'CHECK_INPUTS', {})}
                with self.tool(task, self.untouched) as tool, contextlib.ExitStack() as stack:
                    if not control:  # such a task's check does not make its case
                        stack.enter_context(mock.patch.object(oracle, 'numsim_case', side_effect=AssertionError))
                    for mode in ('synccheck', 'racecheck'):
                        report = tool.check(kernel, mode)['report']
                        checked, = self.checked
                        self.checked.clear()
                        for name, *_ in oracle.BUFFERS:
                            if name in control:
                                np.testing.assert_array_equal(checked[name], case[name])
                                self.assertTrue(checked[name].any())
                            else:
                                self.assertFalse(checked[name].any(), name)
                        self.assertEqual('inputs' in report, bool(control))
                if control:
                    steered[task] = control
                    for name in control:
                        self.assertIn(name, report['inputs'])
                # The analysis of a kernel's data takes them, and nothing else, for no data.
                self.assertEqual({tuple(given) for given in self.given}, {tuple(control)})
                self.given.clear()
        self.assertEqual(steered, {'gdn_prefill': ['CU_SEQLENS'], 'kda_prefill': ['CU_SEQLENS'],
                                   'grouped_gemm': ['M_INDPTR'], 'grouped_fp8_gemm': ['M_INDICES'],
                                   'paged_gqa_decode': ['PAGE_TABLE', 'KV_LEN'],
                                   'paged_gqa_decode_fp8kv': ['PAGE_TABLE', 'KV_LEN'],
                                   'gqa_varlen_prefill': ['CU_SEQLENS'], 'mla_decode': ['PAGE_TABLE', 'KV_LEN'],
                                   'grouped_mxfp8_gemm': ['M_INDPTR'], 'top_k_top_p': ['TOP_K'],
                                   'rope_kv_append': ['OFFSETS', 'POS', 'PAGE_TABLE'],
                                   'causal_conv_silu': ['OFFSETS'],
                                   'video_qkv_projection': ['POSITIONS'],
                                   'top_k_varlen': ['SEQ_LEN'],
                                   'block_sparse_attention': ['BLOCK_OFFSETS', 'BLOCK_INDICES']})

    def test_a_short_run_settles_only_a_kernel_without_an_error(self):
        for task in ('gdn_prefill', 'kda_prefill'):
            oracle = importlib.import_module(f'{task}_reference')
            short = oracle.CHECK_INPUTS['CU_SEQLENS']
            # Starts and lengths are the task's own modulo 128: an empty sequence, a partial chunk of 128 tokens, and
            # a sequence of three such chunks. Few enough tokens for racecheck (test_control_inputs).
            lengths = [b - a for a, b in zip(short, short[1:])]
            self.assertEqual([x % 128 for x in short], [x % 128 for x in oracle.CU])
            self.assertEqual([x % 128 for x in lengths], [x % 128 for x in oracle.LENGTHS])
            self.assertEqual((short[0], sorted(-(-x // 128) for x in lengths)), (0, [0, 1, 3]))
            self.assertLessEqual(short[-1], 384)
            unproven, unfinished = ('review', [{'kind': 'uninitialized_read', 'status': 'review'}]), (
                'review', [{'kind': 'scope_mismatch', 'status': 'review'}])
            for verdicts, runs, verdict in (
                    (['clean'], [short], 'clean'), ([unproven], [short], 'review'),
                    ([unfinished, 'clean'], [short, oracle.CU], 'clean'),
                    ([unfinished, unfinished], [short, oracle.CU], 'review'),
                    (['error', 'clean'], [short, oracle.CU], 'clean'),
                    (['error', 'error'], [short, oracle.CU], 'error'),
                    (['incomplete', 'clean'], [short, oracle.CU], 'clean'),
                    ([RuntimeError('engine'), 'clean'], [short, oracle.CU], 'clean')):
                with (self.subTest(task=task, verdicts=verdicts), tempfile.TemporaryDirectory() as directory,
                      self.tool(task, self.untouched) as tool):
                    kernel = Path(directory) / 'kernel.py'
                    kernel.write_text('kernel source')
                    self.verdicts[:] = verdicts
                    self.checked.clear()
                    report = tool.check(kernel, 'racecheck')['report']
                    self.assertEqual([tuple(inputs['CU_SEQLENS']) for inputs in self.checked], runs)
                    self.assertEqual(report['verdict'], verdict)
                    self.assertEqual("the numsim case's" in report['inputs'], len(runs) == 2)

    def test_synccheck_also_runs_where_the_buffers_end(self):
        public_case = importlib.import_module('public_case')
        oob = 'error', [{'kind': 'oob', 'status': 'error', 'message': 'a read past K', 'details': {'error_type': 'outside_memory'}}]
        unproven = 'review', [{'kind': 'uninitialized_read', 'status': 'review'}]
        self.assertEqual(set(public_case.END_INPUTS), {'gdn_prefill', 'kda_prefill'})
        for task, ends in public_case.END_INPUTS.items():
            oracle = importlib.import_module(f'{task}_reference')
            short, end, own = oracle.CHECK_INPUTS['CU_SEQLENS'], ends['CU_SEQLENS'], oracle.CU
            # One sequence, the last, that ends with the buffers; its start and length are the task's own modulo 128.
            self.assertEqual((end[-1], end[0], end[1]), (own[-1], end[2], end[2]))
            self.assertEqual((end[2] % 128, (end[3] - end[2]) % 128), (own[2] % 128, (own[3] - own[2]) % 128))
            self.assertLess(end[3] - end[2], 128)
            with tempfile.TemporaryDirectory() as directory, self.tool(task, self.untouched) as tool:
                kernel = Path(directory) / 'kernel.py'
                kernel.write_text('kernel source')
                given = []  # the seconds that the extra runs may take
                cut = []  # why the next extra runs have no report; None for one that has

                def in_time(run, seconds):
                    self.assertGreater(seconds, 0)
                    given.append(seconds)
                    why = cut.pop(0) if cut else None
                    try:
                        return (None, why) if why else (run(), None)
                    except Exception:
                        return None, 'failed'
                for verdicts, stops, runs, kind, said in (
                        (['clean', 'clean'], [], [short, end], None, 'found no defect either'),
                        ([unproven, unproven], [], [short, end], None, 'found no defect either'),
                        (['clean', oob, oob], [], [short, end, own], 'checker_findings', "the numsim case's CU_SEQLENS"),
                        (['clean', oob, 'clean'], [], [short, end, own], None, 'a read past K. That proves no defect'),
                        (['clean', oob, 'incomplete'], [], [short, end, own], 'checker_unsupported', 'stopped before its end. So this check has no verdict'),
                        # The deciding run stopped on an error that proves nothing.
                        (['clean', oob, 'error'], [], [short, end, own], 'checker_execution', "the numsim case's CU_SEQLENS"),
                        (['clean', 'incomplete', 'error'], [], [short, end, own], 'checker_execution', "the numsim case's CU_SEQLENS"),
                        (['clean', 'error', RuntimeError('engine')], [], [short, end, own], 'checker_unsupported', 'ended without a result'),
                        (['clean', oob, RuntimeError('engine')], [], [short, end, own], 'checker_unsupported', 'ended without a result'),
                        (['clean', 'incomplete', 'incomplete'], [], [short, end, own], None, 'stopped before its end'),
                        (['clean', 'incomplete'], [None, 'late'], [short, end], None, 'was stopped at its time limit'),
                        (['clean', 'incomplete', oob], [], [short, end, own], 'checker_findings', "the numsim case's CU_SEQLENS"),
                        (['clean', RuntimeError('engine')], [], [short, end], None, 'ended without a result'),
                        (['clean'], ['late'], [short], None, 'was stopped at its time limit'),
                        (['clean'], ['no time'], [short], None, 'There was no time left'),
                        (['clean', oob], [None, 'late'], [short, end], 'checker_unsupported', 'which decides, was stopped at its time limit'),
                        (['clean', oob], [None, 'no time'], [short, end], 'checker_unsupported', 'there was no time left'),
                        # Without a pass on the short input, today's result stands: the task's own values reach the end.
                        (['error', 'clean'], [], [short, own], None, "the numsim case's CU_SEQLENS"),
                        (['error', oob], [], [short, own], 'checker_findings', "the numsim case's CU_SEQLENS")):
                    with self.subTest(task=task, verdicts=verdicts, stops=stops), mock.patch.object(tool, 'in_time', in_time):
                        self.verdicts[:], cut[:] = verdicts, stops
                        self.checked.clear()
                        result = tool.check(kernel, 'synccheck')
                        self.assertEqual([tuple(inputs['CU_SEQLENS']) for inputs in self.checked], runs)
                        self.assertEqual(result['failure_kind'], kind, result)
                        self.assertIn(said, result['report']['inputs'])
                        if kind == 'checker_unsupported':  # an error that nothing decided: never a pass
                            self.assertEqual((result['status'], result['report']['verdict']), ('unsupported', 'incomplete'))
                            found, = result['report']['findings']
                            self.assertEqual((found['status'], found['end_run']['own']), ('incomplete', "the numsim case's CU_SEQLENS"))
                            step = tool.with_next_steps({**result, 'tool': 'synccheck'})
                            self.assertIn(f'With CU_SEQLENS = {list(end)}, a sequence that ends where the buffers end', step['next_step'])
                            self.assertIn(found['message'], step['reason'])
                            self.assertIn(tool.check_record.END_WHY[found['end_run']['why']].format(own="the numsim case's CU_SEQLENS"), step['next_step'])
                # In the gate's first run only a check that decides about an error may use up the gate.
                for verdicts, capped in ((['clean', oob, oob], False), (['clean', 'error', 'clean'], False), (['clean', 'incomplete', 'clean'], True)):
                    with (self.subTest(task=task, verdicts=verdicts), mock.patch.object(tool, 'in_time', in_time),
                          mock.patch.object(tool, 'GATE_LIMIT', (600, time.time() + 600))):
                        self.verdicts[:] = verdicts
                        given.clear()
                        tool.check(kernel, 'synccheck')
                        self.assertEqual([seconds < 541 for seconds in given], [True, capped])
                with mock.patch.object(tool, 'in_time', in_time):  # a kernel that data can steer: both its runs pass first
                    self.independent, self.verdicts[:] = False, ['clean', 'clean', oob, oob]
                    self.checked.clear()
                    self.assertEqual(tool.check(kernel, 'synccheck')['failure_kind'], 'checker_findings')
                    self.assertEqual([tuple(inputs['CU_SEQLENS']) for inputs in self.checked], [short, short, end, own])
                    self.independent, self.verdicts[:] = True, ['clean']
                    self.checked.clear()
                    tool.check(kernel, 'racecheck')
                    self.assertEqual(len(self.checked), 1)
                    # A test kernel's other buffers may be smaller than the task's.
                    self.verdicts[:] = ['clean', oob, oob]
                    self.checked.clear()
                    self.assertEqual(tool.check(kernel, 'synccheck', entry='probe')['status'], 'passed')
                    self.assertEqual(len(self.checked), 1)

    def test_the_run_at_the_buffers_end_leaves_the_check_its_time(self):
        with self.tool('gdn_prefill', self.untouched) as tool:
            for limit, seconds in ((200, 100), (1800, 900), (-10, -5)):  # a command
                with (self.subTest(limit=limit), mock.patch.object(tool, 'timeouts', list),
                      mock.patch.dict(os.environ, {'TIRX_COMMAND_LIMIT': f'900 {time.time() + limit}'})):
                    self.assertAlmostEqual(tool.end_run_seconds(), seconds, delta=1)
                    self.assertAlmostEqual(tool.end_run_seconds(decides=True), seconds, delta=1)
            with mock.patch.object(tool, 'timeouts', lambda: [('60', 60.0)]):
                self.assertEqual(tool.end_run_seconds(), 30)
            with mock.patch.object(tool, 'timeouts', list), mock.patch.object(tool, 'BEGAN', time.monotonic() - 500):
                self.assertAlmostEqual(tool.end_run_seconds(), 40, delta=1)  # nobody told a limit
            # The gate, also under a `timeout` of its own (Docker). Its first run is run again when it reaches its limit.
            for limit, left, seconds, decides in ((600, 600, 540, None), (600, 40, -20, None), (1800, 1800, 1680, 1680),
                                                  (1800, 100, -20, -20)):
                with (self.subTest(limit=limit, left=left), mock.patch.object(tool, 'timeouts', lambda: [('600', 1.0)]),
                      mock.patch.object(tool, 'GATE_LIMIT', (limit, time.time() + left))):
                    self.assertAlmostEqual(tool.end_run_seconds(), seconds, delta=1)
                    if decides is None:
                        self.assertEqual(tool.end_run_seconds(decides=True), float('inf'))
                    else:
                        self.assertAlmostEqual(tool.end_run_seconds(decides=True), decides, delta=1)
            self.assertEqual(tool.GATE_LONG_LIMIT, task_registry.ESCALATION_SECONDS)
            self.assertLess(tool.END_RUN_LAST, task_registry.CPU_GATE_SECONDS)
            self.assertIsNone(tool.GATE_LIMIT)
            for told, limit in (('600 1000', (600, 1000)), ('', None), ('600', None), ('x y', None)):
                with mock.patch.dict(os.environ, {'TIRX_GATE_LIMIT': told}):
                    self.assertEqual(tool.gate_limit(), limit)
            self.assertEqual(tool.in_time(lambda: 1, float('inf')), (1, None))

    def test_the_gate_is_told_its_limit(self):
        from . import enroot_worker
        name, told = enroot_worker.gate_limit(600).split('=')
        self.assertEqual((name, told.split()[0]), ('TIRX_GATE_LIMIT', '600'))
        self.assertAlmostEqual(float(told.split()[1]), time.time() + 600, delta=2)
        here = Path(__file__).parent
        self.assertIn("argv = ['/usr/bin/env', gate_limit(args.timeout), '/bin/sh', '-c', GATE_COMMAND]",
                      (here / 'enroot_worker.py').read_text())
        said, = [line for line in (here / 'checked_evaluator.py').read_text().splitlines() if 'TIRX_GATE_LIMIT=' in line]
        command = said.strip().removeprefix("f'").split(' timeout ')[0].replace('{seconds}', '600')
        done = subprocess.run(['sh', '-c', command + ' env'], capture_output=True, text=True)
        told = next(line for line in done.stdout.splitlines() if line.startswith('TIRX_GATE_LIMIT=')).split('=')[1].split()
        self.assertEqual(told[0], '600')
        self.assertAlmostEqual(float(told[1]), time.time() + 600, delta=2)

    def test_a_kernel_its_data_may_steer_needs_both_runs(self):
        full_launch = lambda *_: None  # representative_check gives no report of a reduced launch
        unproven = 'review', [{'kind': 'uninitialized_read', 'status': 'review'}]
        for task in REGISTRY_TASKS:
            oracle = importlib.import_module(task_registry.get_task(task).oracle['module'].removesuffix('.py'))
            control = [name for name, _, dtype, role in oracle.BUFFERS if role != 'output' and dtype == 'int32']
            data = [name for name, *_ in oracle.BUFFERS if name not in control]
            case = oracle.numsim_case()
            filled = importlib.import_module('public_case').registry_case(
                json.loads((task_registry.REGISTRY / f'{task}.json').read_text()))
            for verdicts, runs, kind in (
                    (['clean', 'clean'], 2, None), (['error'], 1, 'checker_execution'),
                    ([unproven, 'clean'], 2, None), (['clean', unproven], 2, None),
                    ([('error', [{'kind': 'data_race'}])], 1, 'checker_findings'),
                    (['clean', ('error', [{'kind': 'data_race'}])], 2, 'checker_findings'),
                    (['incomplete'], 1, 'checker_unsupported'), (['clean', 'incomplete'], 2, 'checker_unsupported'),
                    ([RuntimeError('engine')], 1, 'checker_execution'),
                    (['clean', RuntimeError('engine')], 2, 'checker_execution')):
                with (self.subTest(task=task, verdicts=verdicts), tempfile.TemporaryDirectory() as directory,
                      mock.patch.object(oracle, 'CHECK_INPUTS', None, create=True),
                      mock.patch.object(oracle, 'numsim_case', lambda: case),
                      mock.patch('public_case.registry_case', lambda task: filled),
                      self.tool(task, self.untouched) as tool):
                    self.independent = False
                    tool.representative_check = full_launch
                    kernel = Path(directory) / 'kernel.py'
                    kernel.write_text('kernel source')
                    self.verdicts[:] = verdicts
                    self.checked.clear()
                    self.given.clear()
                    result = tool.check(kernel, 'racecheck')
                    self.assertEqual((len(self.checked), result['failure_kind']), (runs, kind), result)
                    self.assertEqual(self.given, [control])
                    for name in control:  # the task's own values, the same in each run
                        for inputs in self.checked:
                            np.testing.assert_array_equal(inputs[name], case[1][name])
                    self.assertFalse(any(self.checked[0][name].any() for name in data))
                    if runs == 2:
                        self.assertTrue(all(self.checked[1][name].any() for name in data))
                        said = result['report']['inputs'] if 'report' in result else result['error']
                        self.assertIn(f"the public numsim case's values in {', '.join(data)}", said)
                    if (verdicts[0] == unproven) or (verdicts[-1] == unproven):
                        self.assertEqual(result['report']['verdict'], 'review')

    def test_a_reduced_launch_on_zeros_does_not_replace_the_run_on_data(self):
        race = 'error', [{'kind': 'data_race', 'status': 'error'}]
        with tempfile.TemporaryDirectory() as directory, self.tool('gemm', self.untouched) as tool:
            kernel = Path(directory) / 'kernel.py'
            kernel.write_text('kernel source')
            reduced = []

            def representative(mode, func, inputs, counts):
                reduced.append(any(array.any() for array in inputs.values()))
                return {'verdict': 'clean', 'findings': []}
            for second, kind in (('clean', None), (race, 'checker_findings'), ('incomplete', 'checker_unsupported')):
                with self.subTest(second=second):
                    self.independent = False
                    tool.representative_check = representative
                    self.verdicts[:] = [second]
                    self.checked.clear()
                    reduced.clear()
                    result = tool.check(kernel, 'racecheck')
                    self.assertEqual(result['failure_kind'], kind, result)
                    # The reduced launch ran on zeros only; the one full launch, on every CTA, had the data.
                    self.assertEqual(reduced, [False])
                    inputs, = self.checked
                    self.assertTrue(all(inputs[name].any() for name in ('A', 'B')))

    def test_a_check_that_stopped_on_zeros_still_looks_for_a_proven_defect(self):
        stopped = 'error', [{'kind': 'uninitialized_read', 'status': 'error'}]
        race = 'error', [{'kind': 'data_race', 'status': 'error'}]
        with tempfile.TemporaryDirectory() as directory, self.tool('gemm', self.untouched) as tool:
            kernel = Path(directory) / 'kernel.py'
            kernel.write_text('kernel source')
            limits = []

            def in_time(run, seconds):
                limits.append(seconds)
                try:
                    return run(), None
                except Exception:
                    return None, 'failed'
            with mock.patch.object(tool, 'in_time', in_time):
                for second, kind in ((race, 'checker_findings'), ('clean', 'checker_execution'), (stopped, 'checker_execution'),
                                     ('incomplete', 'checker_execution'), (RuntimeError('engine'), 'checker_execution')):
                    with self.subTest(second=second):
                        self.independent = False
                        self.verdicts[:] = [stopped, second]
                        self.checked.clear()
                        result = tool.check(kernel, 'racecheck')
                        self.assertEqual((len(self.checked), result['status'], result['failure_kind']), (2, 'failed', kind), result)
                        self.assertEqual(result['report']['findings'][0]['kind'], race[1][0]['kind'] if second is race else 'uninitialized_read')
                        said = result['report']['inputs']
                        self.assertEqual(said.startswith(tool.ZEROS_ONLY), second is not race)
                        self.assertEqual('proved no defect either' in said, second in ('clean', stopped, 'incomplete'))
                        self.assertEqual('ended without a result' in said, isinstance(second, Exception))
                        self.assertNotIn('found no defect', result['report']['inputs'])
                for first in (race, ('error', []), ('error', [*stopped[1], {'kind': 'scope_mismatch', 'status': 'incomplete'}])):
                    self.verdicts[:] = [first]  # a proven defect, or a check that did not finish: one run
                    self.checked.clear()
                    tool.check(kernel, 'racecheck')
                    self.assertEqual(len(self.checked), 1)
                self.independent = True  # the second run would be the first again
                self.verdicts[:] = [stopped]
                self.checked.clear()
                self.assertEqual((tool.check(kernel, 'racecheck')['failure_kind'], len(self.checked)), ('checker_execution', 1))
                # Unless it stored equal values without an order on zeros: those may differ on data.
                equal = {'same_value_writes': [{'message': 'the two writes store the same value'}]}
                for writes, second, kind, runs in ((equal, race, 'checker_findings', 2), (equal, 'clean', 'checker_execution', 2),
                                                   ({'same_value_writes': [{'constant': True}]}, race, 'checker_execution', 1)):
                    with self.subTest(second=second, runs=runs):
                        self.verdicts[:] = [(*stopped, writes), second]
                        self.checked.clear()
                        result = tool.check(kernel, 'racecheck')
                        self.assertEqual((result['failure_kind'], len(self.checked)), (kind, runs), result)
            self.assertTrue(all(0 < limit <= tool.STOPPED_RUN_SECONDS for limit in limits), limits)
            for why, text in (('late', 'was stopped at its time limit'), ('no time', 'There was no time left')):
                with mock.patch.object(tool, 'in_time', return_value=(None, why)):
                    self.independent, self.verdicts[:] = False, [stopped]
                    result = tool.check(kernel, 'racecheck')
                    self.assertEqual(result['failure_kind'], 'checker_execution')
                    self.assertIn(text, result['report']['inputs'])

    def test_the_extra_run_ends_in_time_and_leaves_no_process(self):
        with self.tool('gemm', self.untouched) as tool:
            self.assertEqual(tool.in_time(lambda: {'verdict': 'clean'}, 20), ({'verdict': 'clean'}, None))
            for run, why in ((lambda: 1 / 0, 'failed'), (lambda: os.kill(os.getpid(), 9), 'failed'), (lambda: time.sleep(60), 'late')):
                began = time.monotonic()
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(tool.in_time(run, 0.5), (None, why))
                self.assertLess(time.monotonic() - began, 10)
            self.assertEqual(tool.in_time(lambda: {}, 0), (None, 'no time'))
            for name in ('os.fork', 'tempfile.TemporaryFile'):
                with mock.patch(name, side_effect=OSError('none left')):
                    self.assertEqual(tool.in_time(lambda: {}, 20), (None, 'failed'))
            with self.assertRaises(ChildProcessError):
                os.waitpid(-1, os.WNOHANG)

    def test_a_prefill_kernel_its_data_may_steer_gets_the_same_lengths_twice(self):
        short = importlib.import_module('gdn_prefill_reference').CHECK_INPUTS['CU_SEQLENS']
        with tempfile.TemporaryDirectory() as directory, self.tool('gdn_prefill', self.untouched) as tool:
            self.independent = False
            kernel = Path(directory) / 'kernel.py'
            kernel.write_text('kernel source')
            self.assertEqual(tool.check(kernel, 'racecheck')['status'], 'passed')
            self.assertEqual([tuple(inputs['CU_SEQLENS']) for inputs in self.checked], [short, short])
            self.assertEqual([bool(inputs['Q'].any()) for inputs in self.checked], [False, True])

    def test_unknown_or_malformed_task_is_an_error(self):
        with self.tool('silu_and_mul', self.correct) as tool:
            for task in ('', 'conv', '../gemm', 'Gemm'):
                with self.subTest(task=task), mock.patch.dict(os.environ, {'TIRX_TASK': task}), \
                        self.assertRaises((RuntimeError, FileNotFoundError)):
                    tool.registry_task()


class TaskMountTests(unittest.TestCase):
    """Task specifications mounted at sandbox start: the registry's mount set and pins, the Enroot
    worker's check of every pinned file, and the executor checks around them."""

    def worker(self):
        return load(Path(__file__).with_name('enroot_worker.py'), 'enroot_worker_under_test')

    def test_mounts_cover_each_task_file_oracle_and_guide(self):
        for task in REGISTRY_TASKS:
            spec = task_registry.get_task(task)
            mounts = task_registry.task_mounts(task)
            expected = {f'/opt/tirx-tasks/{task}.json', f"/opt/tirx-docs/{spec.sandbox['docs']}",
                        *(f'/opt/{f}' for f in spec.trusted_files)}
            if (BASE / 'docs' / task_registry.API_INDEX).is_file():
                expected.add(f'/opt/tirx-docs/{task_registry.API_INDEX}')
            self.assertEqual(set(mounts), expected)
            self.assertIn(f"/opt/{spec.oracle['module']}", mounts)
            pins = task_registry.task_file_pins([task])[task]
            for destination, source in mounts.items():
                self.assertEqual(pins[destination], {'source': source.relative_to(BASE).as_posix(),
                                                     'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})

    def test_knowledge_base_options_are_validated_and_canonical(self):
        self.assertEqual(task_registry.knowledge_base([]), ())
        self.assertEqual(task_registry.knowledge_base(''), ())
        with self.assertRaises(ValueError):
            task_registry.knowledge_base(['no_such_option'])
        with mock.patch.dict(os.environ, {task_registry.KNOWLEDGE_BASE_ENV: 'no_such_option'}):
            with self.assertRaises(ValueError):
                task_registry.task_mounts(REGISTRY_TASKS[0])
        options = task_registry.KNOWLEDGE_BASE_OPTIONS
        self.assertEqual(task_registry.knowledge_base(','.join(reversed(options))), tuple(sorted(options)))
        self.assertEqual(options, tuple(sorted(options)))
        if options:
            with self.assertRaises(ValueError):
                task_registry.knowledge_base([options[0], options[0]])

    def test_repin_changes_knowledge_base_documents_only(self):
        spec = importlib.util.spec_from_file_location('repin_under_test', BASE / 'rl/repin_knowledge_base.py')
        repin = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(repin)
        executor = {'runtime_id': 'x', 'task_files': task_registry.task_file_pins(options=[]), 'knowledge_base': []}
        # The options whose files exist in this checkout (generated overlays may not be built).
        options = []
        for option in task_registry.KNOWLEDGE_BASE_OPTIONS:
            try:
                task_registry.task_file_pins(options=[option])
            except ValueError:
                continue
            options.append(option)
        result = repin.repin(executor, ','.join(options))
        self.assertEqual(result['knowledge_base'], sorted(options))
        self.assertEqual(result['task_files'], task_registry.task_file_pins(options=options))
        self.assertEqual(repin.repin(result, '')['task_files'], executor['task_files'])
        stale = json.loads(json.dumps(executor))
        stale['task_files'][REGISTRY_TASKS[0]][f'/opt/tirx-tasks/{REGISTRY_TASKS[0]}.json']['sha256'] = '0' * 64
        with self.assertRaises(RuntimeError):
            repin.repin(stale, '')

    def test_worker_accepts_knowledge_base_paths_under_the_docs_only(self):
        worker = self.worker()
        accepted = ['/opt/tirx-docs/KERNEL_CATALOG.md',
                    '/opt/tirx-docs/tirx-wiki/references/manuals/ptx_isa.rst',
                    '/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/tirx_kernels/tirx_lite/examples/x_y.py']
        refused = ['/opt/tirx-docs/EXPLORATION.md', '/opt/tirx-docs/a/.hidden.md', '/opt/tirx-docs/a/b.sh',
                   '/opt/tirx-docs/a/../b.md', '/opt/tirx-docs/a//b.md', '/opt/venv/lib/x.py', '/opt/a/b.md',
                   '/opt/tirx-docs/a b/c.md']
        for path in accepted:
            self.assertTrue(worker._spec_destination('silu_and_mul', path), path)
        for path in refused:
            self.assertFalse(worker._spec_destination('silu_and_mul', path), path)

    def test_worker_mounts_exactly_the_pinned_bytes(self):
        worker = self.worker()
        with self.assertRaisesRegex(RuntimeError, 'pins no specification files'):
            worker.task_specification('gemm', {})
        for task in REGISTRY_TASKS:
            pins = task_registry.task_file_pins([task])[task]
            files, guide = worker.task_specification(task, pins, root=BASE)
            self.assertEqual(guide, '/opt/tirx-docs/' + task_registry.get_task(task).sandbox['docs'])
            self.assertEqual(files, {path: (BASE / pin['source']).read_bytes() for path, pin in pins.items()})

    def test_registry_files_are_shown_once_under_their_own_names(self):
        worker = self.worker()
        for task in REGISTRY_TASKS:
            pins = task_registry.task_file_pins([task])[task]
            files, guide = worker.task_specification(task, pins, root=BASE)
            with tempfile.TemporaryDirectory() as directory:
                image_opt = Path(directory) / 'image-opt'
                (image_opt / 'tirx-docs').mkdir(parents=True)
                view = Path(directory) / 'view'
                mounts = worker.opt_view(image_opt, view, files, {'tirx-exec.py': '/entry.py'})
                shown = {'/opt/' + p.relative_to(view).as_posix() for p in view.rglob('*') if p.is_file()}
                self.assertEqual(shown, {*files, '/opt/tirx-exec.py'})
                for destination, data in files.items():
                    self.assertEqual((view / destination[len('/opt/'):]).read_bytes(), data)
                for path in view.rglob('*'):
                    os.chmod(path, 0o755)
                os.chmod(view, 0o755)
            self.assertEqual(mounts, ['--mount', f'{view}:/opt:none:bind,ro,nosuid,nodev',
                                      '--mount', '/entry.py:/opt/tirx-exec.py:none:bind,ro,nosuid,nodev'])
            self.assertNotIn(worker.GENERIC_GUIDE, files)
            self.assertIn(f"/opt/tirx-docs/{task_registry.get_task(task).sandbox['docs']}", task_registry.task_prompt(task))

    def test_the_entry_links_a_process_to_its_own_descriptors_only(self):
        from . import enroot_entry
        with tempfile.TemporaryDirectory() as directory:
            for _ in range(2):  # a link that is there stays
                with mock.patch.object(enroot_entry.os, 'getuid', return_value=0):
                    enroot_entry.link_descriptors(directory)
            self.assertEqual({p.name: os.readlink(p) for p in Path(directory).iterdir()},
                             {'fd': '/proc/self/fd', 'stdin': '/proc/self/fd/0', 'stdout': '/proc/self/fd/1',
                              'stderr': '/proc/self/fd/2'})
            done = subprocess.run([sys.executable, '-c', f'print(open({directory + "/stdin"!r}).read())'], input='its own input',
                                  capture_output=True, text=True, timeout=60)
            self.assertEqual(done.stdout, 'its own input\n')
        with tempfile.TemporaryDirectory() as directory:  # the judge's build sandbox: another user than /dev's owner
            with mock.patch.object(enroot_entry.os, 'getuid', return_value=65534):
                enroot_entry.link_descriptors(directory)
            self.assertEqual(os.listdir(directory), [])

    def test_opt_view_hides_other_tasks_mount_points(self):
        """A shared node-local extraction carries empty mount points for other tasks' oracles, task
        files and guides; the private /opt view shows the image's real entries and this task's files."""
        worker = self.worker()
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / 'image-opt'
            (image / 'tirx-docs/tirx-wiki').mkdir(parents=True)
            (image / 'tirx-tasks').mkdir()
            (image / 'venv/bin').mkdir(parents=True)
            (image / 'tirx-docs/GEMM.md').write_text('# GEMM guide\n')
            (image / 'cpu_gate.py').write_text('# image gate\n')
            (image / 'gemm_oracle.py').write_text('# image oracle\n')
            (image / 'python').symlink_to('venv/bin/python')
            (image / 'harness-installed').touch()  # an empty marker, not a mount point
            for leftover in ('tirx-docs/ADD_RMSNORM.md', 'tirx-docs/MXFP8_QUANTIZE.md', 'tirx-tasks/add_rmsnorm.json',
                             'tirx-tasks/mxfp8_quantize.json', 'add_rmsnorm_reference.py', 'mxfp8_reference.py',
                             'tirx-exec.py'):
                (image / leftover).touch()
            files = {'/opt/tirx-docs/MXFP8_QUANTIZE.md': b'# MXFP8 guide\n', '/opt/tirx-tasks/mxfp8_quantize.json': b'{}',
                     '/opt/mxfp8_reference.py': b'# oracle\n', '/opt/cpu_gate.py': b'# pinned gate\n'}
            view = Path(directory) / 'view'
            mounts = worker.opt_view(image, view, files, {'tirx-exec.py': '/entry.py'})
            self.assertEqual(sorted(p.name for p in view.iterdir()),
                             ['cpu_gate.py', 'gemm_oracle.py', 'harness-installed', 'mxfp8_reference.py', 'python', 'tirx-docs',
                              'tirx-exec.py', 'tirx-tasks', 'venv'])
            self.assertEqual(sorted(p.name for p in (view / 'tirx-docs').iterdir()),
                             ['GEMM.md', 'MXFP8_QUANTIZE.md', 'tirx-wiki'])
            self.assertEqual(sorted(p.name for p in (view / 'tirx-tasks').iterdir()), ['mxfp8_quantize.json'])
            self.assertEqual((view / 'cpu_gate.py').read_bytes(), b'# pinned gate\n')
            self.assertEqual(os.readlink(view / 'python'), 'venv/bin/python')
            self.assertEqual(mounts, [
                '--mount', f'{view}:/opt:none:bind,ro,nosuid,nodev',
                '--mount', f'{image}/gemm_oracle.py:/opt/gemm_oracle.py:none:bind,ro,nosuid,nodev',
                '--mount', f'{image}/harness-installed:/opt/harness-installed:none:bind,ro,nosuid,nodev',
                '--mount', f'{image}/tirx-docs/GEMM.md:/opt/tirx-docs/GEMM.md:none:bind,ro,nosuid,nodev',
                '--mount', f'{image}/tirx-docs/tirx-wiki:/opt/tirx-docs/tirx-wiki:none:rbind,ro,nosuid,nodev',
                '--mount', f'{image}/venv:/opt/venv:none:rbind,ro,nosuid,nodev',
                '--mount', '/entry.py:/opt/tirx-exec.py:none:bind,ro,nosuid,nodev'])
            self.assertFalse(any('x-create' in m for m in mounts))
            # Without any verified file the task directories are still views without the leftovers.
            gemm = Path(directory) / 'gemm-view'
            worker.opt_view(image, gemm, {}, {'tirx-exec.py': '/entry.py'})
            self.assertEqual(sorted(p.name for p in (gemm / 'tirx-docs').iterdir()), ['GEMM.md', 'tirx-wiki'])
            self.assertEqual(list((gemm / 'tirx-tasks').iterdir()), [])
            with self.assertRaisesRegex(RuntimeError, 'outside /opt'):
                worker.opt_view(image, Path(directory) / 'bad', {'/etc/passwd': b''})
            for root in (view, gemm):
                for path in root.rglob('*'):
                    if not path.is_symlink():
                        os.chmod(path, 0o755)
                os.chmod(root, 0o755)
            self.assertIn('add_rmsnorm_reference.py', os.listdir(image))  # nothing changed in the image

    def copy_specification(self, directory, task):
        root = Path(directory) / 'checkout'
        pins = task_registry.task_file_pins([task])[task]
        for pin in pins.values():
            (root / pin['source']).parent.mkdir(parents=True, exist_ok=True)
            (root / pin['source']).write_bytes((BASE / pin['source']).read_bytes())
        return root, pins

    def test_worker_refuses_a_tampered_file(self):
        worker = self.worker()
        with tempfile.TemporaryDirectory() as directory:
            root, pins = self.copy_specification(directory, 'nvfp4_quantize')
            worker.task_specification('nvfp4_quantize', pins, root=root)
            for source in ('nvfp4_reference.py', 'tasks/nvfp4_quantize.json', 'docs/NVFP4_QUANTIZE.md'):
                original = (root / source).read_bytes()
                (root / source).write_bytes(original + b'\n')
                with self.subTest(source=source), self.assertRaisesRegex(RuntimeError, 'does not match'):
                    worker.task_specification('nvfp4_quantize', pins, root=root)
                (root / source).write_bytes(original)
            # A symbolic link in place of a pinned file is refused even when its target matches.
            (root / 'oracle_common.py').rename(root / 'real.py')
            (root / 'oracle_common.py').symlink_to(root / 'real.py')
            with self.assertRaises((RuntimeError, OSError)):
                worker.task_specification('nvfp4_quantize', pins, root=root)

    def test_worker_refuses_missing_or_invalid_pins(self):
        worker = self.worker()
        pins = task_registry.task_file_pins(['silu_and_mul'])['silu_and_mul']
        with self.assertRaisesRegex(RuntimeError, 'pins no specification'):
            worker.task_specification('silu_and_mul', {}, root=BASE)
        without_task_file = {k: v for k, v in pins.items() if not k.startswith('/opt/tirx-tasks/')}
        with self.assertRaisesRegex(RuntimeError, 'does not pin'):
            worker.task_specification('silu_and_mul', without_task_file, root=BASE)
        without_guide = {k: v for k, v in pins.items() if not k.startswith('/opt/tirx-docs/')}
        with self.assertRaisesRegex(RuntimeError, 'no pinned guide'):
            worker.task_specification('silu_and_mul', without_guide, root=BASE)
        oracle = pins['/opt/silu_mul_reference.py']
        for destination in ('/opt/harness_check.py', '/opt/cpu_gate.py', '/etc/passwd', '/opt/../etc/x.py',
                            '/opt/tirx-docs/EXPLORATION.md', '/opt/tirx-tasks/gemm.json', '/opt/sub/x.py'):
            with self.subTest(destination=destination), self.assertRaisesRegex(RuntimeError, 'invalid sandbox path'):
                worker.task_specification('silu_and_mul', {**pins, destination: oracle}, root=BASE)
        for source in ('../setup/tirx-b200/silu_mul_reference.py', '/etc/passwd', './silu_mul_reference.py'):
            with self.subTest(source=source), self.assertRaisesRegex(RuntimeError, 'Invalid pinned source'):
                worker.task_specification('silu_and_mul', {**pins, '/opt/silu_mul_reference.py':
                                                           {**oracle, 'source': source}}, root=BASE)
        for bad in ('../x', 'Gemm', '', 'conv-2'):
            with self.subTest(task=bad), self.assertRaises(RuntimeError):
                worker.task_specification(bad, pins, root=BASE)

    def test_worker_mounts_exactly_the_pinned_gate_files(self):
        worker = self.worker()
        self.assertEqual(worker.GATE_FILES, task_registry.GATE_FILES)
        pins = task_registry.gate_file_pins()
        self.assertEqual(set(pins), {'/opt/cpu_gate.py', '/opt/checker_compat.py', '/opt/harness_check.py', '/opt/check_record.py',
                                     '/opt/factory_contract.py', '/opt/exploration_contract.py',
                                     '/opt/public_case.py', '/opt/endless_iteration.py', '/opt/load_check.py'})
        self.assertEqual(worker.gate_files(pins, root=BASE),
                         {path: (BASE / pin['source']).read_bytes() for path, pin in pins.items()})
        # An executor promoted before gate pins keeps the image's copies.
        self.assertEqual(worker.gate_files({}, root=BASE), {})
        # One promoted before the load check existed mounts the others.
        before = {path: pin for path, pin in pins.items() if path not in ('/opt/load_check.py', '/opt/endless_iteration.py')}
        self.assertEqual(set(worker.gate_files(before, root=BASE)), set(before))
        # One promoted before the contracts were pinned mounts its three files; the contracts stay
        # the image's.
        legacy = {path: pin for path, pin in pins.items() if path.removeprefix('/opt/') in worker.LEGACY_GATE_FILES}
        self.assertEqual(set(legacy), {'/opt/cpu_gate.py', '/opt/checker_compat.py', '/opt/harness_check.py'})
        self.assertEqual(set(worker.gate_files(legacy, root=BASE)), set(legacy))

    def test_the_pinned_contracts_are_the_reviewed_copies(self):
        # The v10 image's /opt/factory_contract.py and /opt/exploration_contract.py (77cff555...,
        # a0e2a3f6...) plus one reviewed change, exploration_contract.dsl_name: a method of a txl/T
        # call's result (txl.smem_pool().offset_of) is no longer accepted as a DSL call; and the
        # friction-study change: every violation reported, constant arithmetic and txl.SwizzleMode
        # members as module-level constants, one method list for both forms; and the deny rules for the known
        # escape routes (exploration_contract.deny_violations) and the compiled-library checks
        # (factory_contract.module_violations, library_violations); and annotations set one entry at a time,
        # other parameter names, and the check for replaced library code (replaced_code); and each refusal as
        # data with its texts in one table (exploration_contract.RULES), which refuses the same source as before.
        # A contract change must update these digests deliberately.
        pins = task_registry.gate_file_pins()
        self.assertEqual(pins['/opt/factory_contract.py']['sha256'],
                         '78cdc6a8bbde79b93f508c752dde6564950adaf9c28f6679fd5e688ed2f845b2')
        self.assertEqual(pins['/opt/exploration_contract.py']['sha256'],
                         '0d2818136a4732e8eaf42e30a8512fbff74d37917e6566852865a3126e1076b9')

    def test_worker_refuses_tampered_or_incomplete_gate_pins(self):
        worker = self.worker()
        pins = task_registry.gate_file_pins()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for pin in pins.values():
                (root / pin['source']).write_bytes((BASE / pin['source']).read_bytes())
            worker.gate_files(pins, root=root)
            for pin in pins.values():
                original = (root / pin['source']).read_bytes()
                (root / pin['source']).write_bytes(original + b'\n')
                with self.subTest(source=pin['source']), self.assertRaisesRegex(RuntimeError, 'does not match'):
                    worker.gate_files(pins, root=root)
                (root / pin['source']).write_bytes(original)
            (root / 'cpu_gate.py').rename(root / 'real.py')
            (root / 'cpu_gate.py').symlink_to(root / 'real.py')
            with self.assertRaises((RuntimeError, OSError)):
                worker.gate_files(pins, root=root)
        missing = {k: v for k, v in pins.items() if k != '/opt/checker_compat.py'}
        extra = {**pins, '/opt/zoo_reference.py': {'source': 'zoo_reference.py', 'sha256': '0' * 64}}
        # The legacy three plus one contract is neither set.
        partial = {k: v for k, v in pins.items() if k != '/opt/exploration_contract.py'}
        for bad in (missing, extra, partial, None, []):
            with self.subTest(pins=bad), self.assertRaisesRegex(RuntimeError, 'exactly the gate files'):
                worker.gate_files(bad, root=BASE)
        moved = {**pins, '/opt/cpu_gate.py': {**pins['/opt/cpu_gate.py'], 'source': 'checker_compat.py'}}
        with self.assertRaisesRegex(RuntimeError, 'must come from'):
            worker.gate_files(moved, root=BASE)
        # A task pin still may not stand in for a gate file.
        task_pins = task_registry.task_file_pins(['silu_and_mul'])['silu_and_mul']
        with self.assertRaisesRegex(RuntimeError, 'invalid sandbox path'):
            worker.task_specification('silu_and_mul', {**task_pins, '/opt/checker_compat.py':
                                                       pins['/opt/checker_compat.py']}, root=BASE)

    def test_enroot_environment_passes_the_gate_pins(self):
        from .enroot_environment import EnrootEnvironment
        runtime = {'validated': True, 'runtime_id': 'x', 'task_files': {'gemm': {'/opt/a': {}}},
                   'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/r'}},
                   'python': sys.executable, 'gate_files': task_registry.gate_file_pins(),
                   'task_masks': task_registry.task_masks(['gemm'])}
        captured = {}

        async def spawn(*cmd, **kwargs):
            captured['cmd'] = cmd
            raise RuntimeError('stop before launching')
        import asyncio
        with tempfile.TemporaryDirectory() as directory:
            env = EnrootEnvironment('img', task='gemm', runtime={**runtime, 'state_directory': directory})
            with mock.patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), \
                    mock.patch('asyncio.create_subprocess_exec', spawn), self.assertRaises(RuntimeError):
                asyncio.run(env.__aenter__())
        cmd = list(captured['cmd'])
        self.assertEqual(json.loads(cmd[cmd.index('--gate-files') + 1]), runtime['gate_files'])
        self.assertEqual(json.loads(cmd[cmd.index('--masks') + 1]), runtime['task_masks']['gemm'])

    def test_select_shape_narrows_the_task_file_to_one_non_default_shape(self):
        worker = self.worker()
        spec = {'name': 't', 'summary': 'old', 'oracle': {'module': 'a.py', 'cases': [], 'tolerance': 'x'},
                'sandbox': {'docs': 'T.md'}, 'default_shape': 'base',
                'shapes': {'base': {'task_id': 'b'},
                           'big': {'task_id': 'g', 'summary': 'new', 'docs': 'T_BIG.md',
                                   'oracle': {'module': 'b.py', 'cases': [], 'tolerance': 'y'}}}}
        files = {'/opt/tirx-tasks/t.json': json.dumps(spec).encode(), '/opt/tirx-docs/T.md': b'guide'}
        self.assertIs(worker.select_shape('t', files, None), files)
        shown = worker.select_shape('t', files, 'big')
        narrowed = json.loads(shown['/opt/tirx-tasks/t.json'])
        self.assertEqual((narrowed['summary'], narrowed['oracle']['module'], narrowed['default_shape']),
                         ('new', 'b.py', 'big'))
        self.assertEqual(narrowed['shapes'], {'big': {'task_id': 'g'}})
        self.assertNotIn('docs', narrowed)
        self.assertEqual(narrowed['sandbox'], {'docs': 'T.md'})
        self.assertEqual(shown['/opt/tirx-docs/T.md'], b'guide')
        for bad in ('base', 'nope', '../x', 3):
            with self.subTest(shape=bad), self.assertRaises(RuntimeError):
                worker.select_shape('t', files, bad)

    def test_enroot_environment_passes_a_shape_and_its_pins(self):
        from .enroot_environment import EnrootEnvironment
        from .environment import SandboxInfrastructureError
        runtime = {'validated': True, 'runtime_id': 'x', 'tasks': {'silu_and_mul': {'source_image': 'img', 'rootfs': '/r'}},
                   'python': sys.executable, 'gate_files': {}, 'task_files': {'silu_and_mul': {'/opt/a': {}}},
                   'shape_files': {'silu_and_mul': {'big': {'/opt/b': {}}}}}
        captured = {}

        async def spawn(*cmd, **kwargs):
            captured['cmd'] = cmd
            raise RuntimeError('stop before launching')
        import asyncio
        for shape, pins in ((None, {'/opt/a': {}}), ('big', {'/opt/b': {}})):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as directory:
                env = EnrootEnvironment('img', task='silu_and_mul', runtime={**runtime, 'state_directory': directory},
                                        shape=shape)
                with mock.patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), \
                        mock.patch('asyncio.create_subprocess_exec', spawn), self.assertRaises(RuntimeError):
                    asyncio.run(env.__aenter__())
                cmd = list(captured['cmd'])
                self.assertEqual(json.loads(cmd[cmd.index('--task-files') + 1]), pins)
                self.assertEqual(cmd[cmd.index('--shape') + 1] if shape else None,
                                 None if '--shape' in cmd and not shape else shape)
                if not shape:
                    self.assertNotIn('--shape', cmd)
        with self.assertRaises(SandboxInfrastructureError):
            EnrootEnvironment('img', task='silu_and_mul', runtime=runtime, shape='other')

    def test_masks_become_read_only_mounts_and_leave_the_task_file(self):
        """sandbox.mask paths are covered by an empty directory or file, after every other mount; the
        sandbox's task file omits the list; a path the image lacks, a symbolic link on the way, or a path
        over a mounted file stops the sandbox."""
        worker = self.worker()
        task = 'silu_and_mul'
        # The task's own list, as a held-out executor would pin it (a training executor pins []).
        masks = task_registry.get_task(task).sandbox['mask']
        self.assertTrue(masks)
        self.assertEqual(task_registry.task_masks([task])[task], [])
        files, _ = worker.task_specification(task, task_registry.task_file_pins([task])[task], root=BASE)
        shown, checked = worker.sandbox_masks(task, files, masks)
        self.assertEqual(checked, masks)
        spec = json.loads(shown[f'/opt/tirx-tasks/{task}.json'])
        self.assertNotIn('mask', spec['sandbox'])
        self.assertFalse(any(path.encode() in data for path in masks for data in shown.values()))
        self.assertEqual({k: v for k, v in shown.items() if 'tirx-tasks' not in k},
                         {k: v for k, v in files.items() if 'tirx-tasks' not in k})
        # Unmasked (the training split): nothing is covered, and the task file still omits the list.
        self.assertEqual(worker.sandbox_masks(task, files, []), (shown, []))
        for bad in (masks[:1], [*masks, '/opt/zoo_reference.py'], list(reversed(masks)), None):
            with self.subTest(masks=bad), self.assertRaises(RuntimeError):
                worker.sandbox_masks(task, files, bad)
        self.assertEqual(worker.sandbox_masks('gemm', {}, ['/opt/zoo_reference.py']), ({}, ['/opt/zoo_reference.py']))
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / 'image-opt'
            package = image / 'venv/lib/python3.12/site-packages/tirx_kernels'
            (package / 'gemm/__pycache__').mkdir(parents=True)
            (package / 'gemm/fp16_bf16_gemm.py').write_text('# kernel\n')
            (package / 'tirx_lite').mkdir()
            (image / 'zoo_reference.py').write_text('# kernel\n')
            (image / 'tirx-docs').mkdir()
            (image / 'link').symlink_to('venv')
            view = Path(directory) / 'view'
            gemm = '/opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm'
            mounts = worker.opt_view(image, view, {}, {'tirx-exec.py': '/entry.py'}, [gemm, '/opt/zoo_reference.py'])
            empty = Path(directory) / 'empty'
            self.assertEqual(mounts[-6:], ['--mount', '/entry.py:/opt/tirx-exec.py:none:bind,ro,nosuid,nodev',
                                           '--mount', f'{empty}:{gemm}:none:bind,ro,nosuid,nodev',
                                           '--mount', f'{empty}.file:/opt/zoo_reference.py:none:bind,ro,nosuid,nodev'])
            self.assertTrue(empty.is_dir() and not any(empty.iterdir()))
            self.assertEqual(Path(f'{empty}.file').read_bytes(), b'')
            self.assertFalse(os.access(empty, os.W_OK) and os.geteuid() != 0)
            for number, bad in enumerate([['/opt/venv/lib/python3.12/site-packages/tirx_kernels/norm'],
                                          ['/opt/link/lib'], ['/opt/tirx-exec.py'], ['/opt/venv/../etc'], ['/etc/passwd']]):
                with self.subTest(mask=bad), self.assertRaises(RuntimeError):
                    worker.opt_view(image, Path(directory) / f'bad-{number}', {}, {'tirx-exec.py': '/entry.py'}, bad)
            with self.assertRaisesRegex(RuntimeError, 'covers or lies in'):
                worker.mask_mounts(image, empty, ['/opt/tirx-docs'], ['/opt/tirx-docs/GUIDE.md'])
            for root in Path(directory).iterdir():
                for path in [root, *root.rglob('*')]:
                    if not path.is_symlink():
                        os.chmod(path, 0o755)

    def test_enroot_environment_keeps_the_run_cpu_time_out_of_the_result(self):
        # The worker reports each request's CPU time; run() keeps it beside the result (last_run)
        # with the command limit, so the model's observation keeps exactly its fields.
        from .enroot_environment import EnrootEnvironment
        import asyncio
        runtime = {'validated': True, 'runtime_id': 'x', 'task_files': {'gemm': {'/opt/a': {}}},
                   'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/r'}}}
        env = EnrootEnvironment('img', task='gemm', runtime=runtime, command_timeout=220)
        replies = [{'exit_code': 137, 'timed_out': False, 'truncated': False, 'stdout': b'', 'stderr': 'Killed\n',
                    'numsim_cache': {}, 'worker_cpu_seconds': {'user': 214.25, 'system': 6.5}},
                   {'exit_code': 0, 'timed_out': False, 'truncated': False, 'stdout': b'ok', 'stderr': ''}]

        async def request(method, **kwargs):
            return replies.pop(0)
        env.request = request
        self.assertEqual(asyncio.run(env.run('python harness_check.py probe')),
                         {'exit_code': 137, 'timed_out': False, 'truncated': False, 'output': 'Killed\n'})
        self.assertEqual(env.last_run, {'cpu_seconds': 220.75, 'time_limit_seconds': 220})
        asyncio.run(env.run('true'))
        self.assertIsNone(env.last_run)  # a worker reply without CPU time
        # A worker that counts OOM kills: run() keeps the count and the sandbox's memory limit.
        replies.append({'exit_code': 137, 'timed_out': False, 'truncated': False, 'stdout': b'', 'stderr': '',
                        'worker_cpu_seconds': {'user': 10., 'system': 1.}, 'oom_kills': 1})
        asyncio.run(env.run('python harness_check.py probe'))
        self.assertEqual(env.last_run, {'cpu_seconds': 11., 'time_limit_seconds': 220, 'oom_kills': 1,
                                        'memory_limit_bytes': 16 * 1024**3})
        # A worker that counts CPU-time-limit kills: run() keeps the count.
        replies.append({'exit_code': 0, 'timed_out': False, 'truncated': False, 'stdout': b'', 'stderr': '',
                        'worker_cpu_seconds': {'user': 220., 'system': 1.}, 'oom_kills': 0, 'cpu_limit_kills': 1})
        asyncio.run(env.run('python harness_check.py probe | tail'))
        self.assertEqual(env.last_run, {'cpu_seconds': 221., 'time_limit_seconds': 220, 'oom_kills': 0,
                                        'memory_limit_bytes': 16 * 1024**3, 'cpu_limit_kills': 1})
        # A worker that reports the CPU-time limit it set: run() keeps it beside the wall-clock limit.
        replies.append({'exit_code': 0, 'timed_out': False, 'truncated': False, 'stdout': b'', 'stderr': '',
                        'worker_cpu_seconds': {'user': 300., 'system': 1.}, 'cpu_time_limit': 880})
        asyncio.run(env.run('python harness_check.py probe'))
        self.assertEqual(env.last_run, {'cpu_seconds': 301., 'time_limit_seconds': 220, 'cpu_time_limit_seconds': 880})
        # A cut output: run() keeps how much the command printed and the capture limit.
        replies.append({'exit_code': 0, 'timed_out': False, 'truncated': True, 'stdout': b'x', 'stderr': '',
                        'stdout_bytes': 26093, 'stderr_bytes': 7, 'stdout_limit': 16000,
                        'worker_cpu_seconds': {'user': .1, 'system': 0.}})
        asyncio.run(env.run('cat README.md'))
        self.assertEqual(env.last_run, {'cpu_seconds': .1, 'time_limit_seconds': 220, 'output_bytes': 26100,
                                        'output_limit_bytes': 16000})

        # The processes that ended with the command.
        for ended in ({'ended_processes': 2}, {}):
            replies.append({'exit_code': 0, 'timed_out': False, 'truncated': False, 'stdout': b'out\n', 'stderr': 'late\n',
                            'worker_cpu_seconds': {'user': .1, 'system': 0.}, 'wall_seconds': 12.3, **ended})
            self.assertEqual(asyncio.run(env.run('python probe.py &'))['output'], 'out\nlate\n')
            self.assertEqual(env.last_run, {'cpu_seconds': .1, 'time_limit_seconds': 220, 'wall_seconds': 12.3, **ended})

    def test_the_commands_shell_counts_the_processes_that_end_with_it(self):
        from . import enroot_worker
        with tempfile.TemporaryDirectory() as directory:
            end, count = Path(directory) / 'end.sh', Path(directory) / 'count'
            count.touch()
            self.assertEqual(enroot_worker.COMMAND_END_SOURCE.count(enroot_worker.COMMAND_ENDED), 1)
            end.write_text(enroot_worker.COMMAND_END_SOURCE.replace(enroot_worker.COMMAND_ENDED, str(count)))
            # A process namespace whose process 1 is the shell, by whichever tool may make one here.
            for own in (['unshare', '-rmpf', '--mount-proc', '--kill-child'],
                        ['bwrap', '--unshare-pid', '--as-pid-1', '--die-with-parent', '--bind', '/', '/', '--proc', '/proc',
                         '--dev', '/dev']):
                if shutil.which(own[0]) and not subprocess.run([*own, 'true'], capture_output=True).returncode:
                    break
            else:
                self.skipTest('no process namespaces here')

            # As the worker starts it: TERM and INT with their default effect, which unshare takes away, and no SSH_CLIENT, with
            # which bash takes a first shell for sshd's and does not read BASH_ENV.
            env = ['env', '--default-signal=TERM,INT', '-u', 'SSH_CLIENT', '-u', 'SSH2_CLIENT']

            def run(command, *environment):
                begun = time.monotonic()
                result = enroot_worker.execute([*own, *env, *environment, '/bin/bash', '-c', command], timeout=30, limit=16000)
                self.assertLess(time.monotonic() - begun, 10)
                self.assertAlmostEqual(result['wall_seconds'], time.monotonic() - begun, delta=1)
                return result['exit_code'], result['stdout'].decode(), result['stderr'].decode()
            log = f'{directory}/log'
            for command, code, out, errors, ended in (
                    ('echo a; false', 1, 'a\n', '', None), ('echo a; exit 7', 7, 'a\n', '', None),
                    ('sleep 60 & echo a', 0, 'a\n', '', 1), ('sleep 60 & sleep 60 & exit 3', 3, '', '', 2),
                    ('nohup setsid sleep 60 > /dev/null 2>&1 & sleep .1', 0, '', '', 1),
                    ('set -euf -o pipefail; set -C; shopt -s failglob; sleep 60 & true', 0, '', '', 1),
                    ('set -x; exit 4', 4, '', '+ exit 4\n', None),
                    ('sleep .05 & true', 0, '', '', None), ('echo a > >(cat)', 0, 'a\n', '', None), ('(sleep 60 &); wait', 0, '', '', 1),
                    ('yes | head -1', 0, 'y\n', '', None), ('exec echo a', 0, 'a\n', '', None),
                    # Nothing of it reaches the output, wherever the command sent that.
                    ('exec 2>&1; sleep 60 & echo a', 0, 'a\n', '', 1),
                    (f'exec > {log} 2>&1; sleep 60 & echo a', 0, '', '', 1), (f'cat {log}', 0, 'a\n', '', None),
                    # A tee of the shell's output ends with the shell and is not counted. The shell's own traps do not run for the count.
                    (f'exec > >(tee {directory}/tee); echo a; exit 2', 2, 'a\n', '', None),
                    (f'exec 2> >(tee {directory}/tee >&2); echo a >&2; sleep .1', 0, '', 'a\n', None),
                    ("set -T; trap 'echo D >&2' DEBUG; true", 0, '', 'D\n', None), ('exec 1>&-; sleep 60 & true', 0, '', '', 1),
                    ("trap 'echo E >&2' ERR; set -E; sleep 60 & true", 0, '', '', 1), ('set -v\nsleep 60 & true', 0, '', None, 1),
                    # A script and a shell that the command starts are not its shell.
                    ('bash -c "sleep .3 & echo ${BASH_ENV-unset}"; sleep .6', 0, 'unset\n', '', None),
                    ("python3 -c 'import os; os.kill(os.getpid(), 9)'", 137, '', None, None)):
                with self.subTest(command=command):
                    result = run(command, f'BASH_ENV={end}')
                    self.assertEqual(result[:2], (code, out), result)
                    if errors is not None:
                        self.assertEqual(result[2], errors)
                    self.assertEqual(enroot_worker.take_ended(count), ended)
                    self.assertEqual(count.read_bytes(), b'')
            # A signal that reaches the shell leaves it running, as it does a process 1 without the trap: `pkill -f` finds
            # its pattern in the shell's own command line. Each command ends as without the script.
            kept = [f'kill -{name} $$; echo after' for name in
                    ('HUP', 'INT', 'QUIT', 'USR1', 'USR2', 'PIPE', 'ALRM', 'TERM', 'XCPU', 'XFSZ', 'VTALRM')]
            kept += ['pkill -f harness_check; echo after; exit 0', 'sleep 60 & pkill -f "sleep 60"; echo after',
                     'exec > >(true); sleep .2; echo a; echo after >&2', 'kill -TERM -- -1; echo after']
            for command in kept + ['trap "echo mine" TERM; kill -TERM $$; echo after', 'timeout -s TERM .2 sleep 5; echo after $?']:
                with self.subTest(command=command):
                    plain, shell = run(command), run(command, f'BASH_ENV={end}')
                    self.assertEqual(shell[:2], plain[:2])
                    self.assertIn('after', shell[1] + shell[2])
                    enroot_worker.take_ended(count)
            # The command's processes keep the signals' own effect: not ignored, no handler, and ended by one.
            signals = 'python3 -c "import signal; print([s.name for s in signal.valid_signals() if ' \
                      'signal.getsignal(s) in (signal.SIG_IGN, None)])"'
            self.assertEqual(run(signals, f'BASH_ENV={end}'), run(signals))
            for name, code in (('TERM', 143), ('HUP', 129), ('PIPE', 141)):
                for child in (f"bash -c 'kill -{name} $$; echo no'", f'(kill -{name} $BASHPID; echo no)',
                              f'sleep 60 & sleep .05; kill -{name} $!; wait $!'):
                    with self.subTest(child=child):
                        self.assertEqual(run(child + '; echo $?', f'BASH_ENV={end}')[1], f'{code}\n')
                        self.assertIsNone(enroot_worker.take_ended(count))
            for _ in range(5):  # a child signalled before it is `sleep` still has the shell's traps: it writes no count of its own
                run('sleep 60 & kill $!; sleep .3', f'BASH_ENV={end}')
                self.assertIn(enroot_worker.take_ended(count), (None, 1))

    def test_a_command_starts_with_the_default_effect_of_term_and_int(self):
        from . import enroot_worker
        def ignored(command, argv):  # as unshare leaves its child
            ran = subprocess.run([*argv, command], capture_output=True, text=True, timeout=30,
                                 preexec_fn=lambda: [signal.signal(name, signal.SIG_IGN) for name in (signal.SIGTERM, signal.SIGINT)])
            return ran.stdout
        kill = "sleep 5 & sleep .1; kill $!; wait $!; echo $?"
        self.assertEqual(ignored(kill, ['/bin/bash', '-c']), '0\n')
        self.assertEqual(ignored(kill, enroot_worker.COMMAND_ARGV), '143\n')
        # A child that python started: subprocess gives it back SIGPIPE only.
        self.assertEqual(ignored("python3 -c 'import subprocess as s; p = s.Popen([\"sleep\", \"5\"]); p.terminate(); print(p.wait())'",
                                 enroot_worker.COMMAND_ARGV), '-15\n')
        self.assertEqual(ignored("(kill -INT $BASHPID; echo no); echo $?", enroot_worker.COMMAND_ARGV), '130\n')

    def test_a_command_cannot_signal_the_workers_process_group(self):
        # The real entry program under a stand-in for the worker (enroot_worker.execute in a session of its own).
        own = ['bwrap', '--unshare-pid', '--as-pid-1', '--die-with-parent', '--ro-bind', '/usr', '/usr', '--symlink', 'usr/bin', '/bin',
               '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64', '--ro-bind', '/etc', '/etc', '--proc', '/proc',
               '--dev', '/dev', '--dir', '/workspace', '--ro-bind', str(Path(__file__).with_name('enroot_entry.py')), '/entry.py',
               '/usr/bin/python3', '/entry.py', str(32 * 1024**3), str(1024**3), '60']
        if not shutil.which('bwrap') or subprocess.run([*own, '/bin/true'], capture_output=True).returncode:
            self.skipTest('the entry program does not run here')
        worker = ('import json, sys, time; sys.path.insert(0, sys.argv[1]); import enroot_worker as w; own = json.loads(sys.argv[2])\n'
                  'for command, timeout in json.loads(sys.argv[3]):\n'
                  '    r = w.execute(own + ["/bin/bash", "-c", command], timeout=timeout, limit=16000)\n'
                  '    print(json.dumps([r["exit_code"], r["timed_out"], r["stdout"].decode(), r["wall_seconds"] < 5]), flush=True)\n')
        # kill 0 from the shell and from a child; then the time limit, which still ends the command.
        commands = [('kill 0; echo after', 20), ('kill -HUP 0; echo after', 20), ('sleep 60 & kill -KILL 0; echo after', 20),
                    ('(kill -USR2 0); echo after', 20), ('sleep 5 & sleep 5', 1), ('echo last', 20)]
        ran = subprocess.run([sys.executable, '-B', '-c', worker, str(Path(__file__).parent), json.dumps(own), json.dumps(commands)],
                             capture_output=True, text=True, start_new_session=True, timeout=60)
        self.assertEqual([json.loads(line) for line in ran.stdout.splitlines()],
                         [[0, False, 'after\n', True]] * 4 + [[-9, True, '', True], [0, False, 'last\n', True]], ran.stderr)

    def test_the_count_of_ended_processes_is_taken_once_and_only_as_a_number(self):
        from . import enroot_worker
        with tempfile.TemporaryDirectory() as directory:
            count = Path(directory) / 'count'
            for text, value in (('3\n', 3), ('', None), ('0\n', None), ('-1\n', None), ('x\n', None), ('3', None), ('9' * 5000, None)):
                count.write_text(text)
                self.assertEqual((enroot_worker.take_ended(count), count.read_text()), (value, ''))

    def test_worker_counts_oom_kills_under_its_binding_step_limit(self):
        # memory.events counts the subtree's OOM kills; the worker reads the cgroup whose memory.max
        # binds (the smallest finite one of its Slurm step) and reports None when it cannot.
        worker = load(Path(__file__).with_name('enroot_worker.py'), 'enroot_worker_under_test')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            step, task = root / 'step_0', root / 'step_0' / 'task_0'
            task.mkdir(parents=True)
            (step / 'memory.max').write_text('17179869184\n')
            (step / 'memory.events').write_text('low 0\nhigh 0\nmax 4\noom 2\noom_kill 2\n')
            (task / 'memory.max').write_text('max\n')
            with mock.patch.object(worker, 'step_memory_cgroups', return_value=[(17179869184, step)]):
                self.assertEqual(worker.oom_kills(), 2)
            (step / 'memory.events').unlink()
            with mock.patch.object(worker, 'step_memory_cgroups', return_value=[(17179869184, step)]):
                self.assertIsNone(worker.oom_kills())
            with mock.patch.object(worker, 'step_memory_cgroups', return_value=[]):
                self.assertIsNone(worker.oom_kills())

    def test_a_cpu_time_limit_kill_shows_in_the_exit_and_the_children_cpu_time(self):
        # What the worker measures around a request (RUSAGE_CHILDREN) and core.cpu_limit_kill reads:
        # a process at RLIMIT_CPU (soft = hard, as enroot_entry.py sets it) is killed, and the CPU time
        # of the reaped processes reaches the limit, whether bash runs the program directly or forks.
        import resource
        from . import enroot_worker
        from .core import cpu_limit_kill
        limit = 1
        script = ('import os, resource, sys; resource.setrlimit(resource.RLIMIT_CPU, (%d, %d)); '
                  'os.execv("/bin/bash", ["bash", "-c", sys.argv[1]])' % (limit, limit))
        spin = f'{sys.executable} -c "while True: pass"'
        for command in (spin, f'cd / && {spin}; exit $?'):
            with self.subTest(command=command):
                before = resource.getrusage(resource.RUSAGE_CHILDREN)
                result = enroot_worker.execute([sys.executable, '-c', script, command], timeout=60, limit=16000)
                after = resource.getrusage(resource.RUSAGE_CHILDREN)
                cpu = after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime
                self.assertIn(result['exit_code'], {-9, 137})
                self.assertTrue(cpu_limit_kill(result['exit_code'], result['timed_out'], cpu, limit), cpu)

    def test_the_gate_cpu_time_limit_is_its_budget_on_every_allotted_cpu(self):
        # RLIMIT_CPU counts every thread: equal to the budget, it stopped a 4-CPU gate at about a quarter
        # of the budget's wall time. The gate's wall-clock limit stays the budget (execute's timeout).
        from . import enroot_worker
        self.assertEqual(enroot_worker.cpu_time_limit('cpu_gate', 600, 4), 2400)
        self.assertEqual(enroot_worker.cpu_time_limit('cpu_gate', 649, 2), 1298)
        # The model's commands too: their wall-clock limit on every allotted CPU.
        self.assertEqual(enroot_worker.cpu_time_limit('run', 196, 4), 784)
        for method in ('artifact', 'snapshot'):
            self.assertEqual(enroot_worker.cpu_time_limit(method, 600, 4), 600)

    def test_the_worker_counts_a_cpu_time_limit_kill_behind_a_pipe(self):
        # v12e: harness_check killed at RLIMIT_CPU inside `...; echo exit=$?` or `... | tail` exits 0.
        # The worker's watch of the request's processes counts the kill whatever the exit status; a
        # short process, and the wall-clock limit's own kill, are not counted.
        from . import enroot_worker
        # The last sample before the kill must fall within the last 5% of the limit: 0.2 s of CPU here,
        # while execute's loop samples about every 0.1 s.
        limit = 4
        script = ('import os, resource, sys; resource.setrlimit(resource.RLIMIT_CPU, (%d, %d)); '
                  'os.execv("/bin/bash", ["bash", "-c", sys.argv[1]])' % (limit, limit))
        spin = f'{sys.executable} -c "while True: pass"'
        with mock.patch.object(enroot_worker, 'CPU_SAMPLE_SECONDS', .05):
            for command, kills in ((f'{spin} | cat; echo piped=$?', 1), (f'{spin}; echo exit=$?', 1),
                                   (f'{sys.executable} -c "pass" | cat', 0)):
                with self.subTest(command=command):
                    result = enroot_worker.execute([sys.executable, '-c', script, command], timeout=60, limit=16000,
                                                   cpu_limit=limit)
                    self.assertEqual(result['exit_code'], 0)
                    self.assertEqual(result['cpu_limit_kills'], kills)
            result = enroot_worker.execute([sys.executable, '-c', script, 'sleep 30 | cat'], timeout=1, limit=16000,
                                           cpu_limit=limit)
            self.assertTrue(result['timed_out'])
            self.assertEqual(result['cpu_limit_kills'], 0)
        self.assertNotIn('cpu_limit_kills', enroot_worker.execute(['/bin/true'], timeout=5, limit=100))

    def test_enroot_environment_refuses_a_task_the_executor_lacks_or_does_not_pin(self):
        from .enroot_environment import EnrootEnvironment
        from .environment import SandboxInfrastructureError
        runtime = {'validated': True, 'runtime_id': 'x', 'task_files': {'gemm': {'/opt/a': {}}},
                   'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/r'}}}
        with self.assertRaisesRegex(SandboxInfrastructureError, 'silu_and_mul'):
            EnrootEnvironment('img', task='silu_and_mul', runtime=runtime)
        runtime['tasks']['silu_and_mul'] = {'source_image': 'img', 'rootfs': '/r'}
        with self.assertRaisesRegex(SandboxInfrastructureError, 'does not pin'):
            EnrootEnvironment('img', task='silu_and_mul', runtime=runtime)
        runtime['task_files'] |= task_registry.task_file_pins(['silu_and_mul'])
        EnrootEnvironment('img', task='silu_and_mul', runtime=runtime)
        EnrootEnvironment('img', task='gemm', runtime=runtime)

    def test_the_image_build_no_longer_installs_task_files(self):
        self.assertFalse((BASE / 'rl/install_task_registry.py').exists())
        self.assertNotIn('install_task_registry', (BASE / 'rl/install_sandbox_additions.sh').read_text())
        self.assertFalse(hasattr(task_registry, 'carried_tasks'))

    def test_every_registry_task_has_a_guide_naming_its_export(self):
        for task in REGISTRY_TASKS:
            spec = task_registry.get_task(task)
            guide = (BASE / 'docs' / spec.sandbox['docs']).read_text()
            self.assertIn(f"`{spec.entry}({', '.join(spec.parameters)})`", guide)
            self.assertNotIn('max(0,i-16)', guide)


if __name__ == '__main__':
    unittest.main()


class FakeFlashInfer:
    """FlashInfer's quantize API on CPU tensors, answering with the oracle's own exact result."""
    __version__ = 'fake'

    def __init__(self, swap_nibbles=False):
        self.swap_nibbles = swap_nibbles

    @staticmethod
    def _inputs(x):
        import ml_dtypes
        return np.ascontiguousarray(x.view(__import__('torch').int16).numpy()).view(ml_dtypes.bfloat16)

    def mxfp8_quantize(self, x, is_sf_swizzled_layout=True):
        import torch
        import mxfp8_reference as oracle
        q = oracle.pack(*oracle.reference({'X': self._inputs(x)})['as_is'])
        return (torch.from_numpy(q[:oracle.T * oracle.D].reshape(oracle.T, oracle.D)),
                torch.from_numpy(q[oracle.T * oracle.D:].copy()))

    def fp4_quantize(self, x, g, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True):
        import torch
        import nvfp4_reference as oracle
        exact = oracle.reference({'X': self._inputs(x), 'G': g.numpy()})['as_is']
        q = oracle.pack(exact['codes'], exact['scales'])
        data = q[:oracle.DATA]
        if self.swap_nibbles:
            data = ((data & 0x0F) << 4) | (data >> 4)
        return (torch.from_numpy(data.astype(np.uint8).reshape(oracle.T, oracle.D // 2)),
                torch.from_numpy(q[oracle.DATA:].reshape(oracle.T, oracle.SCALES).copy()))


class ClusterScriptTests(unittest.TestCase):
    """The judge-side FlashInfer cross-check and the calibration entry, without a GPU or judge."""

    def setUp(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        self.crosscheck = load(BASE / 'quant_crosscheck.py', 'quant_crosscheck_under_test')
        self.files = {}
        for task in ('mxfp8_quantize', 'nvfp4_quantize'):
            for name in task_registry.get_task(task).trusted_files:
                self.files[name] = (BASE / name).read_text()

    def test_crosscheck_packs_flashinfer_output_into_the_task_buffer(self):
        with mock.patch.object(self.crosscheck, 'TASKS', {'nvfp4_quantize': self.crosscheck.TASKS['nvfp4_quantize']}):
            result = self.crosscheck.crosscheck(self.files, seeds=(0,), device='cpu', flashinfer=FakeFlashInfer())
        rows = result['tasks']['nvfp4_quantize']['cases']
        self.assertTrue(result['passed'], rows)
        self.assertTrue(all(r['exact'] and r['differing_bytes'] == 0 for r in rows))
        with mock.patch.object(self.crosscheck, 'TASKS', {'nvfp4_quantize': self.crosscheck.TASKS['nvfp4_quantize']}):
            swapped = self.crosscheck.crosscheck(self.files, seeds=(0,), device='cpu',
                                                 flashinfer=FakeFlashInfer(swap_nibbles=True))
        self.assertFalse(swapped['passed'])
        self.assertTrue(any(r.get('ok_with_swapped_nibbles') for r in swapped['tasks']['nvfp4_quantize']['cases']))

    def test_crosscheck_mxfp8_and_api_errors_are_reported(self):
        with mock.patch.object(self.crosscheck, 'TASKS', {'mxfp8_quantize': self.crosscheck.TASKS['mxfp8_quantize']}):
            result = self.crosscheck.crosscheck(self.files, seeds=(0,), device='cpu', flashinfer=FakeFlashInfer())
            self.assertTrue(result['passed'], result)
            broken = types.SimpleNamespace(__version__='x', mxfp8_quantize=lambda x, **kw: (x, x))
            failed = self.crosscheck.crosscheck(self.files, seeds=(0,), device='cpu', flashinfer=broken)
        self.assertFalse(failed['passed'])
        self.assertIn('expected', failed['tasks']['mxfp8_quantize']['cases'][0]['error'])

    def test_calibration_entry_and_report_checks(self):
        calibrate = load(BASE / 'rl/calibrate_registry_task.py', 'calibrate_registry_task_under_test')
        task_id, worker, reference, files = trusted_files('silu_and_mul')
        from .performance_reward import HARNESS_CALIBRATION
        good = {'correct': True, 'eligible': True, 'numerically_correct': True, 'task_id': task_id,
                'timer_id': HARNESS_CALIBRATION['timer_id'], 'reference_sha256': calibrate.digest(files[reference]),
                'trusted_source_hashes': {**HARNESS_CALIBRATION['timing_sha256'], worker: calibrate.digest(files[worker])},
                'timing_backends': ['cupti'] * 6, 'latency_ms': 0.02, 'baseline_ms': 0.05}
        self.assertIsNone(calibrate.check_report(good, task_id, files, worker, reference))
        for change in ({'correct': False}, {'timer_id': 'other'}, {'reference_sha256': 'x'},
                       {'trusted_source_hashes': {**good['trusted_source_hashes'], 'gpu_timing.py': 'x'}}):
            with self.subTest(change=change):
                self.assertIsNotNone(calibrate.check_report({**good, **change}, task_id, files, worker, reference))
        reports = [{**good, 'latency_ms': t, 'baseline_ms': 2 * t} for t in (0.03, 0.01, 0.02)]
        entry = calibrate.entry(reports, worker, files, reference)
        self.assertEqual((entry['reference_ms'], entry['reference_from'], entry['worker']), (0.02, 'control', 'silu_and_mul_worker.py'))
        self.assertEqual((entry['control_ms'], entry['pytorch_ms'], entry['pytorch_range_ms'], entry['requests']), (.02, .04, [.02, .06], 3))
        faster = calibrate.entry([{**r, 'baseline_ms': r['latency_ms'] / 2} for r in reports], worker, files, reference)
        self.assertEqual((faster['reference_ms'], faster['reference_from'], faster['control_ms']), (.01, 'pytorch', .02))
        with self.assertRaisesRegex(RuntimeError, 'PyTorch'):
            calibrate.entry([{k: v for k, v in r.items() if k != 'baseline_ms'} for r in reports], worker, files, reference)
        with self.assertRaises(RuntimeError):
            calibrate.entry([*reports[:2], {**good, 'timing_backends': ['cuda_event']}], worker, files, reference)

    def test_crosscheck_program_uploads_the_module_and_oracles(self):
        driver = load(BASE / 'rl/crosscheck_quant_oracles.py', 'crosscheck_quant_oracles_under_test')
        files = driver.oracle_files()
        self.assertEqual(set(files), {'task_worker.py', 'oracle_common.py', 'quant_formats.py',
                                      'mxfp8_reference.py', 'nvfp4_reference.py',
                                      'mxfp8_quantize_t512_d14336_reference.py',
                                      'nvfp4_quantize_t512_d14336_reference.py'})
        instructions = json.dumps(driver.program(files).instructions)
        self.assertIn('crosscheck', instructions)
