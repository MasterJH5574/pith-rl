"""Registry tasks outside the registry module: the image's checks, the Enroot worker, the judge tables.

The files tested here cannot import the registry (harness_check.py and the oracles run in the sandbox
image, remote_executor.py and measure_launcher.py on the judge, enroot_worker.py is pinned by hash), so
these tests hold their copies of the registry's facts to setup/tirx-b200/tasks.
"""
import contextlib
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from . import task_registry
from .kcoral_evaluator import trusted_files

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'setup/tirx-b200'
REGISTRY_TASKS = [name for name in task_registry.tasks() if name not in task_registry.LEGACY_TASKS]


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
        legacy = {'probe_worker.py', 'b200_worker.py', 'factory_worker.py', 'attention_worker.py'}
        self.assertEqual(self.executor.ENTRIES - legacy, entries - legacy)
        self.assertEqual(self.executor.REGISTRY_ENTRIES, self.worker.REGISTRY_ENTRIES)
        registry_files = set()
        for name in REGISTRY_TASKS:
            registry_files |= set(task_registry.get_task(name).trusted_files)
        self.assertEqual(self.executor.REGISTRY_FILES, registry_files)

    def test_expected_artifacts_follow_each_shape(self):
        for task in task_registry.tasks().values():
            for shape in task.shapes.values():
                with self.subTest(task=task.name, shape=shape.label):
                    self.assertEqual(self.executor._expected_artifacts(shape.worker), set(shape.artifacts))


class FakeParam:
    def __init__(self, name, shape, dtype):
        self.name, self.shape, self.dtype = name, shape, dtype


class FakeFunc:
    def __init__(self, oracle, flat):
        # The first buffer is declared flat, as the contract allows.
        self.params = [FakeParam(name, [int(np.prod(shape))] if flat and i == 0 else list(shape), dtype)
                       for i, (name, shape, dtype, _) in enumerate(oracle.BUFFERS)]


class HarnessCheckRegistryTests(unittest.TestCase):
    """harness_check.py on a registry task, with the compiler and NumSim replaced by stand-ins."""

    def setUp(self):
        # Imported before the stubs' sys.modules patch, which would otherwise unload it again.
        import ml_dtypes  # noqa: F401
        import torch  # noqa: F401
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        self.calls = []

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
        harness = types.ModuleType('tirx_harness')

        def checker(mode):
            def run(func, inputs):
                calls.append((mode, {k: (str(v.dtype), v.shape) for k, v in inputs.items()}))
                return types.SimpleNamespace(to_dict=lambda: {'verdict': 'clean', 'findings': []})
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
                self.assertEqual((sync['status'], sync['report']['verdict']), ('passed', 'clean'))
                self.assertEqual(sync['source_sha256'], hashlib.sha256(b'kernel source').hexdigest())
                self.assertEqual(numsim['status'], 'passed', numsim)
                self.assertEqual(numsim['report']['case'], oracle.numsim_case()[0])
                self.assertEqual((wrong['status'], wrong['failure_kind']), ('failed', 'numerical_mismatch'))

    def test_gemm_and_attention_never_read_the_registry(self):
        for task in task_registry.LEGACY_TASKS + ('',):
            with self.subTest(task=task), self.tool('silu_and_mul', self.correct) as tool, \
                    mock.patch.dict(os.environ, {'TIRX_TASK': task}):
                tool.TASKS = Path('/nonexistent')
                self.assertIsNone(tool.registry_task())

    def test_unknown_or_malformed_task_is_an_error(self):
        with self.tool('silu_and_mul', self.correct) as tool:
            for task in ('conv', '../gemm', 'Gemm'):
                with self.subTest(task=task), mock.patch.dict(os.environ, {'TIRX_TASK': task}), \
                        self.assertRaises((RuntimeError, FileNotFoundError)):
                    tool.registry_task()


class ImageRegistryTests(unittest.TestCase):
    """install_task_registry.py, the Enroot worker's task check and promotion's carried tasks."""

    def install(self, root):
        installer = load(BASE / 'rl/install_task_registry.py', 'install_task_registry_under_test')
        (root / 'opt/tirx-docs').mkdir(parents=True)
        for legacy in ('EXPLORATION.md', 'ATTENTION.md'):
            (root / 'opt/tirx-docs' / legacy).write_text('installed by install_tirx_runtime.sh')
        (root / 'opt/task-provenance.json').write_text('{"/opt/existing.py": "0"}')
        return installer, installer.install(BASE, root)

    def test_installed_image_carries_every_task_and_pins_its_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            installer, installed = self.install(root)
            provenance = json.loads((root / 'opt/task-provenance.json').read_text())
            self.assertEqual(provenance['/opt/existing.py'], '0')
            for path, digest in installed.items():
                self.assertEqual(provenance[path], digest)
                self.assertEqual(hashlib.sha256((root / path.lstrip('/')).read_bytes()).hexdigest(), digest)
            self.assertNotIn('/opt/b200_worker.py', installed)  # GEMM/attention files stay as they were
            self.assertEqual(task_registry.carried_tasks(root), list(task_registry.tasks()))
            self.assertEqual(installer.install(BASE, root), installed)  # idempotent

    def test_carried_tasks_refuse_a_stale_image_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.install(root)
            (root / 'opt/tirx-tasks/mxfp8_quantize.json').unlink()
            carried = task_registry.carried_tasks(root)
            self.assertNotIn('mxfp8_quantize', carried)
            self.assertIn('nvfp4_quantize', carried)
            (root / 'opt/nvfp4_reference.py').write_text('# changed')
            with self.assertRaisesRegex(ValueError, 'nvfp4_quantize'):
                task_registry.carried_tasks(root)
            # A budget change alone does not need a rebuild.
            spec = json.loads((root / 'opt/tirx-tasks/silu_and_mul.json').read_text())
            spec['cpu_gate']['seconds'] = 1200
            (root / 'opt/tirx-tasks/silu_and_mul.json').write_text(json.dumps(spec))
            (root / 'opt/nvfp4_reference.py').write_bytes((BASE / 'nvfp4_reference.py').read_bytes())
            self.assertIn('silu_and_mul', task_registry.carried_tasks(root))
            spec['entry'] = 'other'
            (root / 'opt/tirx-tasks/silu_and_mul.json').write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, 'silu_and_mul'):
                task_registry.carried_tasks(root)

    def test_installer_refuses_to_replace_other_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'opt').mkdir()
            (root / 'opt/oracle_common.py').write_text('# someone else')
            with self.assertRaisesRegex(RuntimeError, 'oracle_common'):
                self.install(root)

    def test_worker_accepts_only_tasks_the_image_carries_and_mounts_their_guide(self):
        worker = load(Path(__file__).with_name('enroot_worker.py'), 'enroot_worker_under_test')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIsNone(worker.task_guide(root, 'gemm'))
            self.assertEqual(worker.task_guide(root, 'attention'), 'ATTENTION.md')
            with self.assertRaisesRegex(RuntimeError, 'does not carry'):
                worker.task_guide(root, 'silu_and_mul')
            self.install(root)
            for task in REGISTRY_TASKS:
                self.assertEqual(worker.task_guide(root, task), task_registry.get_task(task).sandbox['docs'])
            for bad in ('../x', 'Gemm', '', 'conv'):
                with self.subTest(task=bad), self.assertRaises(RuntimeError):
                    worker.task_guide(root, bad)

    def test_enroot_environment_refuses_a_task_the_executor_lacks(self):
        from .enroot_environment import EnrootEnvironment
        from .environment import SandboxInfrastructureError
        runtime = {'validated': True, 'runtime_id': 'x', 'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/r'}}}
        with self.assertRaisesRegex(SandboxInfrastructureError, 'silu_and_mul'):
            EnrootEnvironment('img', task='silu_and_mul', runtime=runtime)

    def test_every_registry_task_has_a_guide_naming_its_export(self):
        for task in REGISTRY_TASKS:
            spec = task_registry.get_task(task)
            guide = (BASE / 'docs' / spec.sandbox['docs']).read_text()
            self.assertIn(f"`{spec.entry}({', '.join(spec.parameters)})`", guide)
            self.assertNotIn('attention', guide.lower())


if __name__ == '__main__':
    unittest.main()
