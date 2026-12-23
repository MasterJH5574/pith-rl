"""'Did you mean ...?' for a trace or load that failed on a T/txl name that does not exist (api_hints,
harness_check.name_hint): the text the model receives from evaluate, the kernel probe and the GPU tools names
the closest existing names, first, so that no cut of a long error drops it. It changes no verdict."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import unittest

from . import api_hints, core

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
SOURCE = '''import tirx_kernels.tirx_lite as txl
from tvm_tirx.script import tirx as T


@txl.kernel()
def gemm(A: txl.Tensor((32,), "float32"), B: txl.Tensor((32,), "float32"), C: txl.Tensor((32,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    b = txl.cuda.block_id("x")
    txl.cta_sync()
    w = T.bit_and(b, 1)
'''
# What the trace raises for each name (tirx-lite, its CUDA proxy and T's builder module).
ERRORS = {
    'txl.cuda.block_idx': "AttributeError: module 'tvm_tirx.backend.cuda.script' has no attribute 'block_id'",
    'txl.cuda.cta_sync': "AttributeError: module 'tirx_kernels.tirx_lite' has no attribute 'cta_sync'",
    'T.bitwise_and': "AttributeError: module 'tvm_tirx.tirx.script.ir_builder' has no attribute 'bit_and'",
}
TRACEBACK = 'Traceback (most recent call last):\n' + '  File "/opt/venv/lib/x.py", line 1, in f\n    g()\n' * 200


def trace_report(error):
    return {'correct': False, 'eligible': False, 'failure_kind': 'trace_error', 'error': TRACEBACK + error,
            'traceback': TRACEBACK + error}


class NameHints(unittest.TestCase):
    def test_the_index_names_the_real_names(self):
        for real, error in ERRORS.items():
            with self.subTest(real=real):
                self.assertIn(real, api_hints.hint(error, SOURCE))
        self.assertEqual(api_hints.hint("AttributeError: 'Var' object has no attribute 'shape'", SOURCE), '')
        # A name tirx-lite refuses (txl.meta_var, txl.cuda.ballot_sync) is never suggested.
        self.assertNotIn('txl.meta_var', api_hints.names())
        self.assertNotIn('txl.cuda.ballot_sync', api_hints.names())
        self.assertIn('T.cuda.ballot_sync', api_hints.names())
        # A library module path is suggested; a denied route never is.
        self.assertIn('T.ir_builder', api_hints.hint(
            "AttributeError: module 'x' has no attribute 'ir_buildr'", 'w = T.ir_buildr.x\n'))
        self.assertNotIn('T.call_extern', api_hints.hint(
            "AttributeError: module 'x' has no attribute 'call_extrn'", 'w = T.call_extrn\n'))

    def test_evaluate_tool_result_leads_with_the_hint(self):
        # core.tool_result is what the episode returns for an evaluate call; the error ends a long traceback.
        for real, error in ERRORS.items():
            with self.subTest(real=real):
                shown = core.tool_result(trace_report(error), 3, None, source=SOURCE)
                self.assertEqual((shown['status'], shown['stage']), ('failed', 'trace'))
                self.assertLessEqual(len(shown['message']), core.MESSAGE_CHARS)
                self.assertIn(real, shown['message'].split('\n', 1)[0])
        # No hint is added twice, and an error with no missing name is unchanged.
        once = core.tool_result({**trace_report(''), 'error': 'x does not exist; did you mean y?\nboom'}, 3, None,
                                source=SOURCE)
        self.assertEqual(once['message'].count('did you mean'), 1)

    def test_kernel_probe_line_keeps_the_hint_and_the_error(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        # harness_check.failure imports the checker's numsim for its exception type only.
        import types
        from unittest import mock
        numsim = types.ModuleType('tirx_harness.numsim')
        numsim.UnsupportedTIRxError = type('UnsupportedTIRxError', (Exception,), {})
        from .finding_feedback import check_record
        patcher = mock.patch.dict(sys.modules, {
            'check_record': check_record, 'tirx_harness': types.ModuleType('tirx_harness'), 'tirx_harness.numsim': numsim})
        patcher.start()
        self.addCleanup(patcher.stop)
        spec = importlib.util.spec_from_file_location('harness_check_for_hints', BASE / 'harness_check.py')
        try:
            harness = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(harness)
        except ImportError as error:  # the controller venv may lack the checker's dependencies
            self.skipTest(f'harness_check needs {error.name}')
        existing = api_hints.names()
        for real, error in ERRORS.items():
            with self.subTest(real=real):
                exc = AttributeError(error.split(': ', 1)[1])
                found = harness.name_hint(SOURCE, exc, existing)
                self.assertIn(real, found)
                message = f'{found}\n' + TRACEBACK + error
                result = harness.failure({'tool': 'dump'}, 'trace_error', exc, message)
                self.assertTrue(result['error'].startswith(found))
                line, _ = core.kernel_probe_result({'output': 'kernel-probe ' + json.dumps(
                    {'status': 'failed', 'stage': 'trace_error', 'error': result['error']})})
                self.assertIn(real, line)

    def test_gpu_tool_output_names_the_real_names(self):
        try:
            from . import gpu_run
        except ImportError as error:  # gpu_run needs the kcoral client
            self.skipTest(f'gpu_run needs {error.name}')
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode='w') as tar:
            data = SOURCE.encode()
            info = tarfile.TarInfo('workspace/kernel.py')
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        self.assertEqual(gpu_run.archive_kernel(archive.getvalue()), SOURCE)
        for real, error in ERRORS.items():
            with self.subTest(real=real):
                text = gpu_run.with_name_hint('[GPU runs used: 1 of 8; 7 left]\n' + TRACEBACK + error,
                                              TRACEBACK + error, SOURCE.encode())
                self.assertIn(real, text.splitlines()[1])


if __name__ == '__main__':
    unittest.main()
