"""The GPU tool shim's path fixes: CPU only.

python3 -m unittest examples.tirx_agent.test_gpu_precheck -v
"""
import importlib.util
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from examples.tirx_agent import run_tool

BASE = run_tool.BASE


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Workspace:
    """A scratch workspace with the seeded tools in .tirx, run with this Python."""

    def __init__(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.root = Path(self.scratch.name) / 'workspace'
        self.root.mkdir()
        subprocess.run(run_tool.write_command(root=str(self.root / '.tirx')), shell=True, check=True)

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def prepare(self, tool, *argv, cwd=None):
        """(exit code, output, request or None) of the shim's --prepare-request."""
        request = self.root / '.tirx/request/request.json'
        request.unlink(missing_ok=True)
        done = subprocess.run([sys.executable, str(self.root / f'.tirx/{tool}.py'), '--prepare-request', *argv],
                              capture_output=True, text=True, cwd=cwd or self.root)
        found = json.loads(request.read_text()) if request.exists() else None
        return done.returncode, done.stdout + done.stderr, found

    def names(self):
        with tarfile.open(self.root / '.tirx/request/inputs.tar') as tar:
            return sorted(tar.getnames())

    def cleanup(self):
        self.scratch.cleanup()


class ShimFrictionTest(unittest.TestCase):
    """Neither fix changes what is graded: they only shape the request the GPU tool runs."""

    def setUp(self):
        self.ws = Workspace()
        self.ws.write('a.py', 'print(1)\n')
        self.ws.write('k.py', 'k = 1\n')

    def tearDown(self):
        self.ws.cleanup()

    def test_an_interpreter_before_the_script_is_left_out(self):
        for interpreter in ('python3', 'python', '/usr/bin/python3.12'):
            code, output, request = self.ws.prepare('kcoral_python', '--send', 'a.py', '--', interpreter, '-u', 'a.py',
                                                    'x')
            self.assertEqual(code, 0, output)
            self.assertEqual(request['arguments'], ['-u', 'a.py', 'x'])
            self.assertEqual(request['notes'], [f"kcoral_python: the arguments after '--' are Python's own: "
                                                f'{interpreter} is left out and they run as `python -u a.py x`'])
        code, output, request = self.ws.prepare('kcoral_python', '--send', 'a.py', '--', 'a.py', 'python3')
        self.assertEqual((code, request['arguments'], request['notes']), (0, ['a.py', 'python3'], []))

    def test_other_run_kernel_paths_run_the_trusted_one(self):
        for path in ('.tirx/run_kernel.py', '/work/.tirx/run_kernel.py', './.tirx/run_kernel.py', 'tk/run_kernel.py'):
            code, output, request = self.ws.prepare('kcoral_compute_sanitizer', '--', '--tool', 'memcheck', 'python',
                                                    path, 'k.py', '--fill', '1')
            self.assertEqual(code, 0, output)
            self.assertEqual(request['arguments'], ['--tool', 'memcheck', 'python', '/workspace/.tirx/run_kernel.py',
                                                    'k.py', '--fill', '1'])
            self.assertEqual(request['notes'], [f'kcoral_compute_sanitizer: {path} runs as /workspace/.tirx/run_kernel.py'])
            self.assertEqual(self.ws.names(), ['k.py'])  # its FILE travels with it, as for a profiler
            code, output, request = self.ws.prepare('kcoral_iket', '--output-dir', 'o', '--', 'profile', '--', 'python',
                                                    path, 'k.py')
            self.assertEqual((code, request['arguments']), (0, ['profile', '--', 'python', '/workspace/.tirx/run_kernel.py',
                                                                'k.py']), output)
        # A script of the model's own named run_kernel.py elsewhere is left as it is.
        self.ws.write('mine/run_kernel.py', 'print(2)\n')
        code, output, request = self.ws.prepare('kcoral_compute_sanitizer', '--send', 'mine/run_kernel.py', '--',
                                                'python', 'run_kernel.py')
        self.assertEqual((code, request['arguments'], request['notes']), (0, ['python', 'run_kernel.py'], []), output)

    def test_profiler_options_right_after_the_separator(self):
        # `-- ncu OPTIONS -- APP` and `-- OPTIONS APP`: the options are ncu's, the application is the run.
        for argv in (['--', 'ncu', '--section', 'X', '--', 'python', '.tirx/run_kernel.py', 'k.py'],
                     ['--', '--section', 'X', 'python', '.tirx/run_kernel.py', 'k.py']):
            code, output, request = self.ws.prepare('kcoral_ncu', '-o', 'r', *argv)
            self.assertEqual(code, 0, output)
            self.assertEqual((request['ncu_args'], request['application']),
                             (['--section', 'X'], ['python', '.tirx/run_kernel.py', 'k.py']))
        # Options and an application ncu tells apart itself are left as they are.
        code, output, request = self.ws.prepare('kcoral_ncu', '-o', 'r', '--', '--set', 'full', './app')
        self.assertEqual((code, request['ncu_args'], request['application']), (0, [], ['--set', 'full', './app']))


class RemoteRunKernelApplicationTest(unittest.TestCase):
    """remote_runner: the sanitizer's and IKET's application /workspace/.tirx/run_kernel.py runs the
    trusted run_kernel.py on the kernel compiled first, as for ncu; any other application is unchanged."""

    def setUp(self):
        self.runner = _module(BASE / 'remote_runner.py', 'remote_runner_under_test')

    def run_tool(self, function, *args):
        captured = {}

        def tool_run(trusted, archive, program, overrides, **kwargs):
            captured.update(program=program, artifacts=kwargs.get('artifacts'))
            return {'returncode': 0}

        compiled = (['/py', '/opt/trusted/run_kernel.py', '--stage', 'run', 'k.py'], Path(tempfile.mkdtemp()), None)
        with mock.patch.object(self.runner, '_tool_run', tool_run), \
                mock.patch.object(self.runner, '_archive_files', return_value={'k.py': b''}), \
                mock.patch.object(self.runner, '_executable', return_value='/x/tool'), \
                mock.patch.object(self.runner, '_run_kernel_application', return_value=compiled) as application:
            getattr(self.runner, function)({}, b'', *args)
        return captured, application

    def test_the_trusted_runner_under_the_sanitizer_and_iket(self):
        captured, application = self.run_tool('compute_sanitizer', ['--tool', 'memcheck', 'python',
                                                                    '/workspace/.tirx/run_kernel.py', 'k.py'], [], {})
        self.assertEqual(captured['program'], ['/x/tool', '--tool', 'memcheck', '/py', '/opt/trusted/run_kernel.py',
                                               '--stage', 'run', 'k.py'])
        self.assertIsNotNone(captured['artifacts'])
        captured, application = self.run_tool('iket', ['profile', '--', 'python', '/workspace/.tirx/run_kernel.py',
                                                       'k.py'], {})
        self.assertEqual(captured['program'], ['/x/tool', '--output-dir', self.runner.IKET_OUTPUT, 'profile', '--', '/py',
                                               '/opt/trusted/run_kernel.py', '--stage', 'run', 'k.py'])
        for function, args in (('compute_sanitizer', (['--tool', 'memcheck', 'python', 'run_kernel.py', 'k.py'], [], {})),
                               ('iket', (['profile', '--', 'python', 'app.py'], {}))):
            captured, application = self.run_tool(function, *args)
            application.assert_not_called()
            self.assertIsNone(captured['artifacts'])

    def test_a_kernel_that_does_not_compile_is_reported(self):
        failed = {'step': 'compile', 'returncode': 3, 'exit_code': 3, 'stdout': 'run_kernel: k did not compile',
                  'stderr': ''}
        with mock.patch.object(self.runner, '_archive_files', return_value={}), \
                mock.patch.object(self.runner, '_executable', return_value='/x/tool'), \
                mock.patch.object(self.runner, '_device_uuid', return_value='u'), \
                mock.patch.object(self.runner, '_tool_run') as tool_run, \
                mock.patch.object(self.runner, '_run_kernel_application', return_value=(None, None, failed)):
            outcome = self.runner.compute_sanitizer({}, b'', ['python', '/workspace/.tirx/run_kernel.py', 'k.py'], [], {})
        tool_run.assert_not_called()
        self.assertEqual((outcome['step'], outcome['returncode'], outcome['files'], outcome['missing']),
                         ('compile', 3, {}, []))


if __name__ == '__main__':
    unittest.main()
