"""What validate_lease_trim.py accepts, and that it sends each request as it says, against a stub of the judge."""
import asyncio
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

RL = Path(__file__).resolve().parents[2] / 'setup/tirx-b200/rl'


def script():
    spec = importlib.util.spec_from_file_location('validate_lease_trim_test', RL / 'validate_lease_trim.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ValidateTests(unittest.TestCase):
    def setUp(self):
        self.script = script()

    def test_faults_need_the_full_check_to_fail_too(self):
        end = lambda quick, full: {'quick': {'ok': quick}, 'full': {'ok': full}}
        good = {name: end(True, True) for request in self.script.FAULTS.values() for name, *_ in request}
        good.update({name: end(False, False) for name in self.script.BOTH_FAIL})
        problem = self.script.fault_problem
        self.assertIsNone(problem(good))
        self.assertIsNone(problem({**good, '600 MiB free': end(False, False), '1000 MiB free': end(False, True), 'busy': end(False, True)}))
        for name, ends in (('no device', end(False, True)), ('4 MiB free', end(True, True)), ('busy', end(True, False)),
                           ('healthy', end(False, True)), ('busy', {'not made': 'x'}), ('4 MiB free', {'not made': {'free_mib': 9}}), ('4 MiB free', None)):
            self.assertIn(name, problem({**good, name: ends}) or '')

    def test_a_fault_that_does_not_prove_itself_has_no_result(self):
        with tempfile.TemporaryDirectory() as directory:
            stub = Path(directory, 'stub.py')
            for answers, second, made in (
                    ([True, True], {'error': 'cuDevicePrimaryCtxRetain: CUDA_ERROR_OUT_OF_MEMORY (2)'}, True),
                    ([True, True], {'free_mib': 5}, True), ([True, True], {'free_mib': 90000}, False),
                    ([True, True], {'error': 'cuInit: CUDA_ERROR_NO_DEVICE (100)'}, False),
                    ([False], {'free_mib': 5}, False), ([True, False], {'free_mib': 5}, False), ([], {'free_mib': 5}, False)):
                stub.write_text(f'import json, sys\nfor ok in {answers}:\n    sys.stdin.readline()\n'
                                '    print(json.dumps({"proved": ok}), flush=True)\n')
                with self.subTest(answers=answers, second=second), mock.patch.object(self.script, '__file__', str(stub)), \
                        mock.patch.object(self.script, 'second_process', lambda: dict(second)), \
                        mock.patch.object(self.script, 'checks', lambda: {'quick': {}, 'full': {}}):
                    ends = self.script.under('memory', 4)
                    self.assertEqual(('quick' in ends, 'not made' in ends), (made, not made), ends)

    def test_the_requests_and_the_summary(self):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:
            self.skipTest(str(error))
        sent, text = [], '  X: given\nran affine once on a stub\n'

        def execute(runner, p, timeout, *rest):
            compare = any(op.get('name') == 'compare_case' for op in p.instructions)
            name = Path(runner.directory).name
            sent.append((name, compare, self.script.SHORT in runner.module))
            if name == 'slow-after' and sent.count(sent[-1]) == 1:
                raise RuntimeError('an outage')
            if name in self.script.FAULTS:
                fail = lambda state: {'ok': state not in self.script.BOTH_FAIL, 'seconds': 1}
                lines = [json.dumps({'state': state, 'quick': fail(state), 'full': fail(state)}) for state, *_ in self.script.FAULTS[name]]
                return {'returncode': 0, 'stdout': '\n'.join(lines) + '\n', 'stderr': ''}, {'status': 'COMPLETED'}
            limit = name.startswith('time-limit')
            end = {'exit_code': None if limit else 0, 'timed_out': limit, 'stdout': '' if limit else text, 'stderr': '',
                   'step': 'run'}
            return {**end, **({'shown_later': True, 'shown': True} if compare else {})}, {'status': 'COMPLETED', 'lease_held_ms': 1}
        original = gpu_run.shown_later
        self.addCleanup(setattr, gpu_run, 'shown_later', original)
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(gpu_run.GpuRunner, 'execute', execute), \
                mock.patch.dict(os.environ, {'TIRX_KCORAL_URL': 'http://127.0.0.1:1'}), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(asyncio.run(self.script.send(Path(directory))), 3)
            self.assertIn('NOT DONE slow-after: ', printed.getvalue())
            self.assertIn('an outage', printed.getvalue())
            gpu_run.shown_later = original
            self.assertEqual(asyncio.run(self.script.send(Path(directory))), 0)
            summary = json.loads(Path(directory, 'summary.json').read_text())
        self.assertEqual((summary['missing'], summary['same_text']), ([], True))
        self.assertTrue(summary['faults_caught'], summary)
        self.assertEqual(len(sent), 13)  # the lost request alone was sent again
        for name, compare, short in sent:
            self.assertEqual((compare, short), (name.endswith('-after'), name.startswith('time-limit')), name)

    def test_a_dry_run_fails_when_a_request_is_not_built(self):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:
            self.skipTest(str(error))
        self.addCleanup(setattr, gpu_run, 'shown_later', gpu_run.shown_later)
        decide, refuse = gpu_run.shown_later, mock.Mock(side_effect=RuntimeError('closed port'))
        for broken, code in ((False, 0), (True, 1)):
            gpu_run.shown_later = decide
            with self.subTest(broken=broken), tempfile.TemporaryDirectory() as directory, \
                    mock.patch.object(gpu_run.GpuRunner, 'execute', refuse), \
                    mock.patch.dict(os.environ, {'TIRX_KCORAL_URL': 'http://127.0.0.1:1'}), \
                    contextlib.redirect_stdout(io.StringIO()) as printed, \
                    mock.patch.object(gpu_run.GpuRunner, 'tool_request', side_effect=ValueError('not built')) if broken \
                    else contextlib.nullcontext():
                self.assertEqual(self.script.main(['--dry', directory]), code, printed.getvalue())
                self.assertIn(f'"built": {10 if broken else 12}', printed.getvalue())


if __name__ == '__main__':
    unittest.main()
