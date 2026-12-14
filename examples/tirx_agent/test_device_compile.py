"""The GPU load's NVRTC compile, run in the prepare step (task_worker.prepare): CPU-only, with stub TVM.

python3 -m unittest examples.tirx_agent.test_device_compile -v

tvm.compile in the CPU prepare sandbox keeps the generated CUDA source uncompiled, and the GPU worker
compiles it with NVRTC when its measure step loads the library. prepare now runs that compile first:
NVRTC rejecting the source is the kernel's compile_error (graded -1), with the CPU gate's wording, and
no judge request is made; a failure naming the build environment is not the kernel's and the library is
exported as before.
"""
import ast
import contextlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from examples.tirx_agent.core import tool_result
from examples.tirx_agent.performance_reward import failure_credit

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
NVRTC_LOG = ('NVRTC compilation failed:\n'
             'tvm_kernels.cu(12): warning #177-D: variable "unused" was declared but never referenced\n'
             'tvm_kernels.cu(434): error: identifier "v_8" is undefined\n'
             '1 error detected in the compilation of "tvm_kernels.cu".\n')
# What the CPU gate reports for the same NVRTC failure (harness_check.compile_device_source's message,
# taken whole by harness_check.failure for a TVMCompileError).
GATE_ERROR = ('NVRTC compilation failed:\ntvm_kernels.cu(434): error: identifier "v_8" is undefined\n'
              '1 error detected in the compilation of "tvm_kernels.cu".\n\n' + NVRTC_LOG)


def assigned_regex(path, name):
    """The pattern string of `name = re.compile(<string>, ...)` in a module, read without importing it."""
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets):
            return ast.literal_eval(node.value.args[0])
    raise AssertionError(f'{name} not found in {path}')


class FakeModule:
    def __init__(self, kind='cuda', fmt='cuda', code=b'__global__ void k() {}', config='{"arch": "sm_100a"}'):
        self.kind, self.fmt, self.code, self.config = kind, fmt, code, config

    def get_function(self, name):
        assert name == '__tvm_cuda_binary'
        return lambda: (self.code, self.fmt, None)

    def inspect_source(self, fmt=''):
        return self.config if fmt == 'backend_config' else self.code.decode()


class FakeExecutable:
    def __init__(self, modules):
        self.mod = types.SimpleNamespace(imports=modules)

    def export_library(self, path):
        Path(path).write_bytes(b'library')


class DeviceCompileTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp())
        self.calls = []
        self.nvrtc = None  # the exception the fake NVRTC raises, or None
        self.modules = [FakeModule(kind='llvm'), FakeModule()]

        def compile_callback(code, config):
            self.calls.append((code, config))
            if self.nvrtc is not None:
                raise self.nvrtc
            return b'cubin'

        target = types.SimpleNamespace(export=lambda: {'kind': 'cuda', 'arch': 'sm_100a'})
        tvm = types.ModuleType('tvm_tirx')
        tvm.__version__ = '0.0.0-stub'
        tvm.tirx = types.ModuleType('tvm_tirx.tirx')
        tvm.target = types.SimpleNamespace(Target=lambda spec: target)
        tvm.IRModule = dict
        tvm.compile = lambda module, target: FakeExecutable(self.modules)
        ffi = types.ModuleType('tvm_ffi')
        ffi.get_global_func = lambda name: {'tvm_callback_cuda_compile': compile_callback}[name]
        contract = types.ModuleType('factory_contract')
        contract.validate = lambda *args, **kwargs: None
        contract.load_kernel = lambda *args, **kwargs: types.SimpleNamespace(params=[])
        timing = types.ModuleType('gpu_timing')
        timing.TIMER_ID = 'stub-timer'
        oracle = types.ModuleType('stub_oracle')
        oracle.TASK_ID, oracle.ENTRY, oracle.SHAPE, oracle.BUFFERS = 'stub_task', 'kernel', {}, ()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(sys.modules, {
            'tvm_tirx': tvm, 'tvm_tirx.tirx': tvm.tirx, 'tvm_ffi': ffi, 'factory_contract': contract,
            'gpu_timing': timing, 'stub_oracle': oracle}))
        stack.enter_context(mock.patch.object(sys, 'path', [str(BASE), *sys.path]))
        sys.modules.pop('task_worker', None)
        self.worker = importlib.import_module('task_worker')
        stack.callback(sys.modules.pop, 'task_worker', None)
        (self.temp / 'trusted').mkdir()
        (self.temp / 'trusted/kernel.py').write_text('def kernel(): pass\n')
        (self.temp / 'trusted/stub_oracle.py').write_text('# stub oracle\n')
        stack.enter_context(mock.patch.multiple(self.worker, TRUSTED=self.temp / 'trusted',
                                                ARTIFACTS=self.temp / 'artifacts'))
        stack.enter_context(mock.patch('os.getuid', return_value=65534))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp, ignore_errors=True)

    def test_environment_errors_equal_the_gates(self):
        self.assertEqual(self.worker.ENVIRONMENT_ERRORS.pattern, assigned_regex(BASE / 'cpu_gate.py', 'ENVIRONMENT_ERRORS'))

    def test_a_clean_build_compiles_the_cuda_source_and_exports(self):
        self.assertEqual(self.worker.prepare('stub_oracle'), {'prepared': True})
        # NVRTC ran once, on the CUDA module's own source and backend configuration.
        self.assertEqual(self.calls, [('__global__ void k() {}', '{"arch": "sm_100a"}')])
        identity = json.loads((self.temp / 'artifacts/prepare.json').read_text())['identity']
        self.assertTrue(identity['compiled'])
        self.assertNotIn('device_compile_unchecked', identity)
        self.assertTrue((self.temp / 'artifacts/candidate.so').exists())

    def test_an_already_compiled_module_is_not_compiled_again(self):
        self.modules = [FakeModule(fmt='cubin')]
        self.assertEqual(self.worker.prepare('stub_oracle'), {'prepared': True})
        self.assertEqual(self.calls, [])

    def test_an_nvrtc_source_error_is_the_kernels_compile_error(self):
        self.nvrtc = RuntimeError(NVRTC_LOG)
        report = self.worker.prepare('stub_oracle')
        self.assertEqual((report['failure_kind'], report['compiled'], report['correct']), ('compile_error', False, False))
        # The gate's wording: NVRTC's error lines first, then its whole log.
        self.assertEqual(report['error'], GATE_ERROR[:4000])
        self.assertFalse((self.temp / 'artifacts').exists())  # nothing is exported, so no judge request
        self.assertEqual(failure_credit(report), -1.)

    def test_a_build_environment_failure_is_not_the_kernels(self):
        for error in (RuntimeError('Cannot find CUDA headers in /usr/local/cuda. Searched in: [].'),
                      RuntimeError('Failed to compile CUDA with NVRTC because the `cuda-bindings` package is not available.'),
                      RuntimeError('NVRTC compilation failed: NVRTC_ERROR_OUT_OF_MEMORY'),
                      RuntimeError('NVRTC compilation failed:\ntvm_kernels.cu(1): catastrophic error: cannot open '
                                   'source file "cuda_fp8.h"\n1 catastrophic error detected'),
                      MemoryError(), OSError('No space left on device')):
            with self.subTest(error=repr(error)):
                self.nvrtc = error
                self.assertEqual(self.worker.prepare('stub_oracle'), {'prepared': True})
                identity = json.loads((self.temp / 'artifacts/prepare.json').read_text())['identity']
                self.assertTrue(identity['device_compile_unchecked'])
                import shutil
                shutil.rmtree(self.temp / 'artifacts')

    def test_the_model_reads_the_same_result_as_for_the_gates_compile_error(self):
        self.nvrtc = RuntimeError(NVRTC_LOG)
        prepared = {**self.worker.prepare('stub_oracle'), 'evaluated_by': 'gpu',
                    'cpu_checks': {name: {'tool': name, 'status': 'passed', 'report': {'verdict': 'clean'}}
                                   for name in ('synccheck', 'racecheck')}}
        gate = {'correct': False, 'eligible': False, 'failure_kind': 'compile_error', 'stage': 'compile',
                'evaluated_by': 'cpu_gate',
                'cpu_checks': {name: {'tool': name, 'status': 'failed', 'stage': 'compile', 'failure_kind': 'compile_error',
                                      'error': GATE_ERROR, 'report': {'verdict': 'incomplete'}}
                               for name in ('synccheck', 'racecheck')}}
        shown = tool_result(prepared, 3, None, messages='v10')
        self.assertEqual(shown, tool_result(gate, 3, None, messages='v10'))
        self.assertEqual((shown['status'], shown['stage']), ('failed', 'compile'))
        self.assertTrue(shown['message'].startswith('NVRTC compilation failed:\ntvm_kernels.cu(434): error: '))


if __name__ == '__main__':
    unittest.main()
