"""The quick end of a finished GPU process (the RL config's "quick_exit": run_kernel.quick_exit, measure_launcher.quick_exit)."""
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

SETUP = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
ENV = {'TIRX_QUICK_EXIT': '1'}


def module(name):
    spec = importlib.util.spec_from_file_location(name + '_quick_test', SETUP / f'{name}.py')
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def definition(name):
    text = (SETUP / f'{name}.py').read_text()
    return next(ast.get_source_segment(text, node) for node in ast.parse(text).body
                if isinstance(node, ast.FunctionDef) and node.name == 'quick_exit')


# What an end does: Python's and C's buffered output, a teardown, a thread that still runs.
ENDS = '''import atexit, ctypes, os, sys, threading, time
QUICK_EXIT_ENV = 'TIRX_QUICK_EXIT'
{function}
atexit.register(lambda: print('teardown'))
libc = ctypes.CDLL(None)
print('python', end=' ')
libc.printf(b'c ')
sys.stderr.write('error text')
open('kept.txt', 'w').write('file')
{before}
quick_exit()
print('went on')
'''


class EndTests(unittest.TestCase):
    def end(self, env, before='', **options):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / 'end.py'
            script.write_text(ENDS.format(function=definition('run_kernel'), before=before))
            done = subprocess.run([sys.executable, str(script)], cwd=directory, env=env, text=True, timeout=30,
                                  **{'stdout': subprocess.PIPE, 'stderr': subprocess.PIPE, **options})
            return done, (Path(directory) / 'kept.txt').read_text()

    def test_both_programs_hold_one_copy(self):
        self.assertEqual(definition('run_kernel'), definition('measure_launcher'))
        names = [module(name).QUICK_EXIT_ENV for name in ('run_kernel', 'measure_launcher', 'remote_runner', 'remote_executor')]
        self.assertEqual(names, list(ENV) * 4)

    def test_all_output_is_written_and_the_teardown_left_out(self):
        done, kept = self.end(ENV)
        self.assertEqual((done.returncode, done.stdout, done.stderr, kept), (0, 'python c ', 'error text', 'file'))
        thread = 'threading.Thread(target=time.sleep, args=(20,)).start()'
        self.assertEqual(self.end(ENV, thread)[0].stdout, 'python c ')

    def test_without_the_switch_the_end_is_the_normal_one(self):
        for env in ({}, {'TIRX_QUICK_EXIT': '0'}):
            done, _ = self.end(env)
            self.assertEqual((done.returncode, done.stdout), (0, 'python went on\nteardown\nc '))

    def test_output_that_cannot_be_written_is_not_hidden(self):
        with open('/dev/full', 'w') as full:
            self.assertNotEqual(self.end(ENV, stdout=full)[0].returncode, 0)


class RunTests(unittest.TestCase):
    def ends(self, *args, params=(('X', (4,), 'float32'),), fails=None):
        """(code, whether the quick end was asked for) of a run stage with a stub launch."""
        tool = module('run_kernel')
        launched = mock.Mock(side_effect=fails, return_value=(None, [], {'X': np.ones(4, 'f')}, ['X']))
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(tool, 'gpu_stage', launched), \
                mock.patch.object(tool, 'quick_exit') as quick, mock.patch.object(tool, 'profile'), \
                mock.patch.object(tool, 'bench'), contextlib.redirect_stdout(io.StringIO()):
            (Path(directory) / 'kernel.json').write_text(json.dumps({'entry': 'k', 'parameters': params}))
            args = [arg.replace('DIR', directory) for arg in args]
            code = tool.main([f'{directory}/k.py', '--stage', 'run', '--compiled', directory, '--save', f'{directory}/o.npz', *args])
        return code, quick.called

    def test_only_a_run_without_an_error_ends_quickly(self):
        for args in ([], ['--bench'], ['--show', 'X'], ['--show', 'X', '--out', 'DIR/kept']):
            self.assertEqual(self.ends(*args), (0, True), args)
        for args in (['--profile'], ['--profiled']):  # a profiler reports at its application's normal end
            self.assertEqual(self.ends(*args), (0, False), args)
        self.assertEqual(self.ends('--show', 'X[9]'), (2, False))
        self.assertEqual(self.ends(fails=RuntimeError('CUDA error')), (1, False))

    def test_the_sandbox_gets_the_switch_only_when_asked(self):
        from .test_launch_deadline import RunnerTests
        command = RunnerTests('compile_command').compile_command
        self.assertEqual(command({'files': {}, 'quick_exit': True})['env_extra'], ENV)
        self.assertEqual(sorted(command({'files': {}, 'quick_exit': True, 'launch_deadline': True})['env_extra']),
                         sorted([module('remote_runner').DEADLINE_ENV, *ENV]))
        self.assertIsNone(command({'files': {}, 'quick_exit': False})['env_extra'])
        with self.assertRaises(ValueError):
            module('remote_runner').compile_user({}, {'files': {}, 'quick_exit': 1.5}, [])


class MeasureTests(unittest.TestCase):
    def test_the_report_is_the_one_of_the_normal_end(self):
        from .test_staged_measure import KERNELS, measure, verdict
        steady = ('latency', 'baseline', 'samples', 'seconds', 'span', 'time')

        def read(envelope):
            found = verdict(envelope)
            if found.get('report'):
                found['report'] = {k: v for k, v in found['report'].items() if not any(word in k for word in steady)}
            return found
        for name in ('correct', 'wrong_third_case', 'execution_error_second_case', 'crash_second_case'):
            with self.subTest(name):
                now, quick = (measure('silu_and_mul', KERNELS[name], True, quick_exit=flag) for flag in (False, True))
                self.assertNotIn('raised', now)
                self.assertEqual(read(quick), read(now))
                self.assertEqual((now['marks'].get('quick_exit'), quick['marks'].get('quick_exit')), (None, True))

    def test_the_manifest(self):
        switch = module('remote_executor')._switch
        quick = lambda manifest: switch(manifest, 'quick_exit')
        self.assertEqual([quick({}), quick({'staged': True}), quick({'staged': True, 'quick_exit': True})], [False, False, True])
        for manifest in ({'quick_exit': True}, {'staged': True, 'quick_exit': 'yes'}):
            with self.assertRaises(ValueError):
                quick(manifest)


class ClientTests(unittest.TestCase):
    def test_a_gpu_run_asks_only_with_the_switch(self):
        from .gpu_run import GpuRunner
        for options in ({}, {'quick_exit': True}):
            with self.subTest(options), tempfile.TemporaryDirectory() as directory:
                runner, seen = GpuRunner('http://judge', directory, **options), {}
                with mock.patch.object(runner, 'execute', lambda p, *a, **k: seen.update(p=p) or ({}, {})):
                    runner.request({'k.py': b''}, [], Path(directory) / 'stem')
                manifest = next(i['args'][1] for i in seen['p'].instructions
                                if i.get('op') == 'run' and len(i.get('args') or []) == 3)
                self.assertEqual(manifest.get('quick_exit'), options.get('quick_exit'))

    def test_an_evaluation_asks_only_with_the_switch(self):
        from . import kcoral_evaluator
        for quick in (False, True):
            stub = types.SimpleNamespace(launcher='', staged='', time_baseline=False, quick_exit=quick, parallel_check=False, wrapper='', worker='w',
                                         url='http://judge', expected_lease=lambda digest: 1)
            with self.subTest(quick), tempfile.TemporaryDirectory() as directory, \
                    mock.patch.object(kcoral_evaluator, 'precheck_judge', side_effect=InterruptedError):
                stem = Path(directory) / 'evaluation'
                with self.assertRaises(InterruptedError):
                    kcoral_evaluator.KcoralEvaluator._measure(stub, 'source', stem, {}, {'artifacts': {}, 'artifact_sha256': {}},
                                                              {}, False)
                self.assertEqual('quick_exit' in stem.with_suffix('.request.json').read_text(), quick)


if __name__ == '__main__':
    unittest.main()
