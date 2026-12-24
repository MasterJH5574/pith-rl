"""The quick GPU check (gpu_check.py) and its place before the full one (remote_runner._canary)."""
import contextlib
import ctypes
import io
import importlib.util
from pathlib import Path
import unittest
from unittest import mock

SETUP = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'


def module(name):
    spec = importlib.util.spec_from_file_location(name + '_under_test', SETUP / f'{name}.py')
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


class Driver:
    """A CUDA driver without a GPU: every call succeeds but those in `errors`; `value` spoils one element, `total` the sum."""

    def __init__(self, check, errors=(), spoiled=False, total=0):
        self.check, self.errors, self.spoiled, self.total, self.calls = check, errors, spoiled, total, []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append(name)
            if name == 'cuGetErrorName':
                args[1]._obj.value = b'CUDA_ERROR_STUB'
                return 0
            if name in self.errors:
                return 999
            if name == 'cuMemcpyDtoH_v2':
                count, size = self.check.COUNT, args[2].value
                if size == 8:
                    args[0]._obj.value = count * (count - 1) + self.total
                else:
                    values = (ctypes.c_uint64 * count).from_address(args[0].value)
                    values[:] = range(0, 2 * count, 2)
                    if self.spoiled:
                        values[count - 1] += 1
            return 0
        return call


class QuickCheckTests(unittest.TestCase):
    def setUp(self):
        self.check = module('gpu_check')

    def run_with(self, driver):
        out = io.StringIO()
        with mock.patch.object(self.check.ctypes, 'CDLL', return_value=driver), contextlib.redirect_stdout(out):
            return self.check.main(), out.getvalue()

    def test_it_passes_on_a_working_gpu_and_every_failed_call_is_a_doubt(self):
        driver = Driver(self.check)
        code, printed = self.run_with(driver)
        self.assertEqual(code, 0, printed)
        self.assertRegex(printed, '^gpu check ok; launches [0-9.]+ ms\n$')
        # What the full check does on the GPU: a context, memory, a kernel, waiting for it, the result back.
        self.assertLessEqual({'cuInit', 'cuDevicePrimaryCtxRetain', 'cuMemAlloc_v2', 'cuModuleLoadData', 'cuLaunchKernel',
                              'cuCtxSynchronize', 'cuMemcpyDtoH_v2'}, set(driver.calls))
        for name in sorted(set(driver.calls)):
            with self.subTest(failed=name):
                code, printed = self.run_with(Driver(self.check, errors=(name,)))
                self.assertEqual((code, printed), (1, f'gpu check: {name} returned CUDA_ERROR_STUB (999)\n'))

    def test_a_wrong_or_late_result_is_a_doubt(self):
        self.assertEqual(self.run_with(Driver(self.check, spoiled=True)), (1, 'gpu check: wrong values\n'))
        self.assertIn('wrong sum', self.run_with(Driver(self.check, total=2))[1])
        with mock.patch.object(self.check, 'SLOW_SECONDS', -1):
            self.assertIn('the launches took', self.run_with(Driver(self.check))[1])
        with mock.patch.object(self.check.ctypes, 'CDLL', side_effect=OSError('no driver')):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.check.main(), 1)

    def test_the_full_check_decides_unless_the_quick_one_passes(self):
        runner = module('remote_runner')
        self.assertEqual(runner.QUICK_CHECK_OK, self.check.OK)
        good = {'exit_code': 0, 'stdout': 'gpu check ok; launches 0.8 ms\n', 'stderr': '', 'timed_out': False}
        full = {'exit_code': 0, 'stdout': 'canary ok\n', 'stderr': '', 'timed_out': False}
        doubts = ({**good, 'exit_code': 1, 'stdout': 'gpu check: wrong values\n'}, {**good, 'exit_code': 1},
                  {**good, 'exit_code': None, 'timed_out': True}, {**good, 'exit_code': -11, 'stdout': ''},
                  {**good, 'stdout': ''}, {**good, 'stdout': 'x\n' + good['stdout']}, RuntimeError('no sandbox'))

        def canary(reason, quick, decided):
            calls = []

            def launch(trusted, files, args, **kwargs):
                calls.append('quick' if kwargs.get('program') else 'full')
                self.assertTrue(kwargs['gpu'])
                if calls[-1] == 'quick' and isinstance(quick, Exception):
                    raise quick
                return (quick if calls[-1] == 'quick' else decided), mock.Mock()
            marks = {}
            with mock.patch.object(runner, '_launch', launch):
                return runner._canary({}, marks, reason), calls, marks['canaries'][0]
        result, calls, span = canary('timeout', good, None)
        self.assertEqual((result['ok'], calls, span['quick']), (True, ['quick'], True))
        for doubt in doubts:
            for decided, ok in ((full, True), ({**full, 'exit_code': 1, 'stdout': 'canary wrong result 1\n'}, False)):
                with self.subTest(doubt=doubt, ok=ok):
                    result, calls, span = canary('exit 134', doubt, decided)
                    self.assertEqual((result['ok'], calls, result['quick']['ok']), (ok, ['quick', 'full'], False))
                    self.assertNotIn('quick', span)
        # A GPU that failed its check once is trusted again only by the full check.
        result, calls, _ = canary(runner.MARKED, good, full)
        self.assertEqual((result['ok'], calls), (True, ['full']))


if __name__ == '__main__':
    unittest.main()
