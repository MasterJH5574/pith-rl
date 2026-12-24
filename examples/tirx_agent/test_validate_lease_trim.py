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
        self.assertIsNone(problem({**good, '700 MiB free': end(False, True), 'busy': end(False, True)}))
        for name, ends in (('no device', end(False, True)), ('4 MiB free', end(True, True)), ('busy', end(True, False)),
                           ('healthy', end(False, True)), ('busy', {'not made': 'x'}), ('4 MiB free', None)):
            self.assertIn(name, problem({**good, name: ends}) or '')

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
            limit = name.startswith('time-limit')
            end = {'exit_code': None if limit else 0, 'timed_out': limit, 'stdout': '' if limit else text, 'stderr': '',
                   'step': 'run'}
            return {**end, **({'shown_later': True, 'shown': True} if compare else {})}, {'status': 'COMPLETED', 'lease_held_ms': 1}
        original = gpu_run.shown_later
        self.addCleanup(setattr, gpu_run, 'shown_later', original)
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(gpu_run.GpuRunner, 'execute', execute), \
                mock.patch.dict(os.environ, {'TIRX_KCORAL_URL': 'http://127.0.0.1:1'}), \
                mock.patch.object(self.script, 'FAULTS', {}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(asyncio.run(self.script.send(Path(directory))), 3)
            gpu_run.shown_later = original
            self.assertEqual(asyncio.run(self.script.send(Path(directory))), 0)
            summary = json.loads(Path(directory, 'summary.json').read_text())
        self.assertEqual((summary['missing'], summary['same_text']), ([], True))
        self.assertEqual(len(sent), 11)  # the lost request alone was sent again
        for name, compare, short in sent:
            self.assertEqual((compare, short), (name.endswith('-after'), name.startswith('time-limit')), name)


if __name__ == '__main__':
    unittest.main()
