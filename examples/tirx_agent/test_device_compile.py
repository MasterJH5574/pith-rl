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
import os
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
# NVRTC's log as tvm.compile raised it on image v12p (verbatim, from a gate sandbox probe: the
# undefined-identifier device function test_checker_diagnostics appends): warnings before the error.
REAL_LOG = (
    'NVRTC compilation failed:\n'
    'tvm_kernels.cu(150): warning #177-D: variable "t" was declared but never referenced\n'
    '    int t = ((int)threadIdx.x);\n'
    '        ^\n\n'
    'Remark: The warnings can be suppressed with "-diag-suppress <warning-number>"\n\n'
    'tvm_kernels.cu(162): error: identifier "no_such_identifier" is undefined\n'
    '  __device__ int numsim_gate_probe() { return no_such_identifier; }\n'
    '                                              ^\n\n'
    'tvm_kernels.cu(75): warning #177-D: function "__pack_nv_bfloat162" was declared but never referenced\n'
    '  __pack_nv_bfloat162(const nv_bfloat16 x, const nv_bfloat16 y) {\n'
    '  ^\n\n'
    '1 error detected in the compilation of "tvm_kernels.cu".\n')
# What the CPU gate reports for the same NVRTC failure (harness_check.compile_device_source's message,
# taken whole by harness_check.failure for a TVMCompileError).
GATE_ERROR = ('NVRTC compilation failed:\ntvm_kernels.cu(434): error: identifier "v_8" is undefined\n'
              '1 error detected in the compilation of "tvm_kernels.cu".\n\n' + NVRTC_LOG)


def function_body(path, name):
    """ast.dump of a module-level function's body without its docstring, read without importing."""
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            body = node.body[1:] if isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) else node.body
            return [ast.dump(statement) for statement in body]
    raise AssertionError(f'{name} not found in {path}')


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
        self.tvm_compile_error = None  # the exception tvm.compile raises (NVRTC inside code generation), or None
        self.load_error = None  # the exception load_kernel raises, or None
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
        def compile_(module, target):
            if self.tvm_compile_error is not None:
                raise self.tvm_compile_error
            return FakeExecutable(self.modules)

        def load_kernel(*args, **kwargs):
            if self.load_error is not None:
                raise self.load_error
            return types.SimpleNamespace(params=[])

        tvm.compile = compile_
        ffi = types.ModuleType('tvm_ffi')
        ffi.get_global_func = lambda name: {'tvm_callback_cuda_compile': compile_callback}[name]
        contract = types.ModuleType('factory_contract')
        contract.validate = lambda *args, **kwargs: None
        contract.load_kernel = load_kernel
        # The compiled-candidate checks (factory_contract.module_violations, library_violations) pass.
        contract.module_violations = lambda executable: []
        contract.library_violations = lambda library: []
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

    def test_environment_errors_and_error_ordering_equal_the_gates(self):
        self.assertEqual(self.worker.ENVIRONMENT_ERRORS.pattern, assigned_regex(BASE / 'cpu_gate.py', 'ENVIRONMENT_ERRORS'))
        self.assertEqual(self.worker.NVRTC_ERROR_LINE.pattern, assigned_regex(BASE / 'harness_check.py', 'NVRTC_ERROR_LINE'))
        self.assertEqual(function_body(BASE / 'task_worker.py', 'nvrtc_errors_first'),
                         function_body(BASE / 'harness_check.py', 'nvrtc_errors_first'))

    def test_the_real_nvrtc_log_leads_with_its_error(self):
        text = self.worker.nvrtc_errors_first(REAL_LOG)
        self.assertEqual(text.split('\n\n')[0], 'NVRTC compilation failed:\n'
                         'tvm_kernels.cu(162): error: identifier "no_such_identifier" is undefined\n'
                         '1 error detected in the compilation of "tvm_kernels.cu".')
        self.assertTrue(text.endswith(REAL_LOG))
        self.assertEqual(self.worker.nvrtc_errors_first('Check failed: x'), 'Check failed: x')

    def test_nvrtc_in_tvm_compile_is_the_kernels_compile_error_errors_first(self):
        # Image v12p: CUDA code generation runs NVRTC inside tvm.compile, here too.
        self.tvm_compile_error = RuntimeError(REAL_LOG)
        report = self.worker.prepare('stub_oracle')
        self.assertEqual(report['failure_kind'], 'compile_error')
        self.assertEqual(report['error'], self.worker.nvrtc_errors_first(REAL_LOG)[:4000])
        self.assertIn('error: identifier "no_such_identifier"', report['error'][:200])
        self.assertFalse((self.temp / 'artifacts').exists())

    def test_nvrtc_failing_for_the_environment_in_tvm_compile_is_an_ungraded_candidate(self):
        for text in ('NVRTC compilation failed: NVRTC_ERROR_OUT_OF_MEMORY',
                     'Failed to compile CUDA with NVRTC because the `cuda-bindings` package is not available.',
                     'NVRTC compilation failed:\ntvm_kernels.cu(1): catastrophic error: cannot open source file "cuda_fp8.h"'):
            with self.subTest(text=text):
                self.tvm_compile_error = RuntimeError(text)
                report = self.worker.prepare('stub_oracle')  # a report, not an exit: the episode goes on
                self.assertEqual(report['failure_kind'], 'compile_environment_error')
                self.assertIsNone(failure_credit(report))
                self.assertFalse((self.temp / 'artifacts').exists())
                shown = tool_result({**report, 'evaluated_by': 'gpu'}, 2, None, messages='v10', next_steps='v2')
                self.assertEqual(shown['status'], 'not_graded')
                # No new wording: the generic not-graded text of an evaluation-system failure.
                self.assertEqual(shown['message'], 'The evaluation reached no verdict. This is a limit of the evaluation '
                                 'system, not a defect found in the kernel. The kernel was not graded.')
                self.assertNotIn('details', shown)

    def test_other_tvm_and_kernel_load_errors_keep_their_compile_error(self):
        self.tvm_compile_error = RuntimeError('Check failed: reinterpret expects the same number of bits')
        self.assertEqual(self.worker.prepare('stub_oracle')['failure_kind'], 'compile_error')
        self.tvm_compile_error = None
        # A kernel's own exception naming a file is its error, not the environment's.
        self.load_error = FileNotFoundError('[Errno 2] No such file or directory: CUDA.txt')
        self.assertEqual(self.worker.prepare('stub_oracle')['failure_kind'], 'compile_error')

    def test_an_nvrtc_rejection_at_the_gpu_load_is_the_kernels_compile_error(self):
        report = {'sha256': 'x', 'compiled': True, 'numerically_correct': None, 'correct': False}
        failed = self.worker.load_failure(report, RuntimeError(REAL_LOG))
        self.assertEqual((failed['failure_kind'], failed['compiled']), ('compile_error', False))
        self.assertEqual(failed['error'], self.worker.nvrtc_errors_first(REAL_LOG)[:4000])
        self.assertEqual(failure_credit(failed), -1.)
        environment = self.worker.load_failure(report, RuntimeError('NVRTC compilation failed: NVRTC_ERROR_OUT_OF_MEMORY'))
        self.assertEqual(environment['failure_kind'], 'compile_environment_error')
        self.assertIsNone(failure_credit(environment))
        for error in (RuntimeError('CUDA_ERROR_NO_DEVICE'), OSError('candidate.so: cannot open shared object file')):
            self.assertIsNone(self.worker.load_failure(report, error))

    def test_both_measure_steps_grade_a_load_failure_through_load_failure(self):
        for path in (BASE / 'task_worker.py', BASE / 'staged_measure.py'):
            measure = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'measure')
            tries = [n for n in ast.walk(measure) if isinstance(n, ast.Try)
                     and any('load_module' in ast.dump(s) for s in n.body)]
            self.assertEqual(len(tries), 1, path)
            self.assertIn("id='load_failure'", ast.dump(tries[0].handlers[0]), path)

    def test_kernel_output_while_tracing_leaves_the_report_parseable(self):
        # The caller (kcoral_evaluator._build) parses the prepare step's whole stdout as its report: a print
        # in kernel source while it is loaded and traced goes to stderr instead.
        def load_kernel(*args, **kwargs):
            print('kernel print while tracing')
            os.write(1, b'raw fd 1 write\n')
            return types.SimpleNamespace(params=[])

        sys.modules['factory_contract'].load_kernel = load_kernel
        out, err = tempfile.TemporaryFile(), tempfile.TemporaryFile()
        saved = os.dup(1), os.dup(2)
        try:
            sys.stdout.flush()
            os.dup2(out.fileno(), 1)
            os.dup2(err.fileno(), 2)
            print(json.dumps(self.worker.main('stub_oracle', 'prepare')), flush=True)
        finally:
            sys.stdout.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            for fd in saved:
                os.close(fd)
        out.seek(0)
        err.seek(0)
        self.assertEqual(json.loads(out.read()), {'prepared': True})
        self.assertIn(b'kernel print while tracing', err.read())
        # The other worker entries wrap their prepare step the same way.
        for name in ('b200_worker.py', 'attention_worker.py', 'task_worker.py'):
            main = next(n for n in ast.parse((BASE / name).read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'main')
            withs = [n for n in ast.walk(main) if isinstance(n, ast.With)
                     and 'kernel_output_to_stderr' in ast.unparse(n.items[0].context_expr)]
            self.assertTrue(withs and 'prepare(' in ast.unparse(withs[0]), name)

    def test_a_clean_build_compiles_the_cuda_source_and_exports(self):
        self.assertEqual(self.worker.prepare('stub_oracle'), {'prepared': True})
        # NVRTC ran once, on the CUDA module's own source and backend configuration.
        self.assertEqual(self.calls, [('__global__ void k() {}', '{"arch": "sm_100a"}')])
        identity = json.loads((self.temp / 'artifacts/prepare.json').read_text())['identity']
        self.assertTrue(identity['compiled'])
        self.assertNotIn('device_compile_unchecked', identity)
        self.assertTrue((self.temp / 'artifacts/candidate.so').exists())

    def test_a_refused_compiled_candidate_is_a_source_contract_failure(self):
        contract = sys.modules['factory_contract']
        # Refused after tvm.compile: before the CUDA compile, which would run the named compiler.
        with mock.patch.object(contract, 'module_violations', lambda executable: ['Unsupported CUDA backend_config: x']):
            report = self.worker.prepare('stub_oracle')
        self.assertEqual((report['failure_kind'], report['error']), ('source_contract', 'Unsupported CUDA backend_config: x'))
        self.assertEqual(self.calls, [])
        self.assertFalse((self.temp / 'artifacts').exists())
        # Refused after export_library: the library is removed.
        with mock.patch.object(contract, 'library_violations', lambda library: ['Unsupported host call: write']):
            report = self.worker.prepare('stub_oracle')
        self.assertEqual((report['failure_kind'], report['error']), ('source_contract', 'Unsupported host call: write'))
        self.assertNotIn('generated_code', report)
        self.assertFalse((self.temp / 'artifacts').exists())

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
