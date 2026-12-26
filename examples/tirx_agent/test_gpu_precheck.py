"""The GPU tools' checks before a GPU run, and the shim's two path fixes: CPU only.

python3 -m unittest examples.tirx_agent.test_gpu_precheck -v

A request certain to fail on the GPU is answered in the sandbox (gpu_precheck.py for the harness tools,
run_kernel.py --check-args for run_kernel) with the GPU's own error and is never sent or counted; a
request the checks cannot decide goes to the GPU as before.
"""
import asyncio
import importlib.util
import io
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
NOT_RUN = 'checked before the GPU run: nothing ran on the GPU and the run was not counted.'


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gpu_precheck():
    shims = str(BASE / 'kcoral_tools/shims')
    if shims not in sys.path:
        sys.path.insert(0, shims)
    import gpu_precheck
    return gpu_precheck


def _empty_tar():
    out = io.BytesIO()
    tarfile.open(fileobj=out, mode='w').close()
    return out.getvalue()


EMPTY_TAR = _empty_tar()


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
        return str(path)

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


# What run_kernel.py takes for a kernel, also where TIRx is installed and it looks for one.
KERNEL = 'class k:\n    params, body, attrs = (), None, None\n'


class ShimFrictionTest(unittest.TestCase):
    """Neither fix changes what is graded: they only shape the request the GPU tool runs."""

    def setUp(self):
        self.ws = Workspace()
        self.ws.write('a.py', 'print(1)\n')
        self.ws.write('k.py', KERNEL)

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
        # Options before and after a second '--' (stored run 1381, episode 11): all of them are ncu's.
        app = ['python', '.tirx/run_kernel.py', 'k.py', '--fill', '1']
        for tool, key, first, second in (('kcoral_ncu', 'ncu_args', ['--section', 'X'], ['-c', '1', '-k', 'regex:g']),
                                         ('kcoral_nsys', 'nsys_args', ['--trace', 'cuda'], ['--sample', 'none'])):
            code, output, request = self.ws.prepare(tool, '--send', 'k.py', '-o', 'r.nsys-rep', '-f', '--', *first, '--',
                                                    *second, '--', *app)
            self.assertEqual(code, 0, output)
            self.assertEqual((request[key], request['application']), (first + second, app))
            self.assertEqual(request['notes'], [f"{tool}: the {tool[7:]} options after '--' were applied: "
                                                + ' '.join(first + second)])
        # A '--' of the application's own stays: it does not follow an option.
        code, output, request = self.ws.prepare('kcoral_ncu', '--send', 'a.py', '-o', 'r', '--', '-c', '1', '--', 'env',
                                                'A=1', '--', 'python', 'a.py', '--', 'x')
        self.assertEqual(code, 0, output)
        self.assertEqual((request['ncu_args'], request['application']),
                         (['-c', '1'], ['env', 'A=1', '--', 'python', 'a.py', '--', 'x']))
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
            prepare = {'compute_sanitizer': 'prepare_sanitizer', 'iket': 'prepare_iket'}[function]
            prepared = getattr(self.runner, prepare)({}, b'', args[0])  # the cpu_only run compiles
            compiles = application.call_count
            getattr(self.runner, function)({}, b'', *args[1:], prepared)
            self.assertEqual(application.call_count, compiles)  # nothing compiles under the lease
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
        python = ['python', '/workspace/.tirx/run_kernel.py', 'k.py']
        with mock.patch.object(self.runner, '_archive_files', return_value={}), \
                mock.patch.object(self.runner, '_executable', return_value='/x/tool'), \
                mock.patch.object(self.runner, '_device_uuid', return_value='u'), \
                mock.patch.object(self.runner, '_tool_run') as tool_run, \
                mock.patch.object(self.runner, '_run_kernel_application', return_value=(None, None, failed)):
            sanitizer = self.runner.compute_sanitizer({}, b'', [], {}, self.runner.prepare_sanitizer({}, b'', python))
            iket = self.runner.iket({}, b'', {}, self.runner.prepare_iket({}, b'', ['profile', '--', *python]))
        tool_run.assert_not_called()
        for outcome in (sanitizer, iket):
            self.assertEqual((outcome['step'], outcome['returncode'], outcome['files'], outcome['missing']),
                             ('compile', 3, {}, []))


class SentPathTest(unittest.TestCase):
    """A sent file named by its absolute path in the sandbox runs from its path on the GPU machine."""

    def setUp(self):
        self.ws = Workspace()
        self.addCleanup(self.ws.cleanup)
        self.script = self.ws.write('dev/bench.py', 'print(1)\n')
        self.data = self.ws.write('dev/data/x.npy', 'x')
        self.shim = _module(BASE / 'kcoral_tools/shims/tool_shim.py', 'shim_under_test')

    def note(self, tool, path, name):
        return f'{tool}: {path} was sent and is /work/{name} on the GPU machine; the command uses that path'

    def test_only_sent_files_are_mapped(self):
        # Stored run 1185, episode 17: `--send PATH -- PATH` failed with "No such file or directory".
        code, output, request = self.ws.prepare('kcoral_python', '--send', self.script, '--', self.script, 'bench.py',
                                                '/opt/other.py', self.script + '.txt', '--input=' + self.script)
        self.assertEqual(code, 0, output)
        self.assertEqual(request['arguments'], ['/work/bench.py', 'bench.py', '/opt/other.py', self.script + '.txt',
                                                '--input=/work/bench.py'])
        self.assertEqual(request['notes'], [self.note('kcoral_python', self.script, 'bench.py')])
        # A directory's files are sent under their paths in it.
        code, output, request = self.ws.prepare('kcoral_ncu', '--send', 'dev', '-o', 'r', '--', 'python', self.script,
                                                self.data)
        self.assertEqual((code, request['application']), (0, ['python', '/work/bench.py', '/work/data/x.npy']), output)
        code, output, request = self.ws.prepare('kcoral_compute_sanitizer', '--send', self.script, '--', '--tool',
                                                'memcheck', 'python', self.script)
        self.assertEqual((code, request['arguments']), (0, ['--tool', 'memcheck', 'python', '/work/bench.py']), output)
        # Not sent: refused as before, and code is never rewritten.
        code, output, request = self.ws.prepare('kcoral_python', '--send', self.data, '--', self.script)
        self.assertEqual((code, request), (1, None))
        text = f'print(open({self.script!r}))'
        code, output, request = self.ws.prepare('kcoral_python', '--send', self.script, '--', '-c', text)
        self.assertEqual((request['arguments'], request['notes']), (['-c', text], []))

    def test_run_kernel_keeps_its_paths(self):
        kernel = self.ws.write('dev/k.py', KERNEL)
        code, output, request = self.ws.prepare('kcoral_compute_sanitizer', '--send', kernel, '--', '--tool', 'memcheck',
                                                'python', '/workspace/.tirx/run_kernel.py', kernel)
        self.assertEqual((request['arguments'][-2:], request['notes']), (['/workspace/.tirx/run_kernel.py', kernel], []))

    def test_the_sanitizer_example_is_accepted(self):
        # The help's own example, on a kernel of this workspace: its launch needs no script of the model's.
        import shlex
        # What run_kernel.py takes for a kernel.
        kernel = self.ws.write('kernel.py', 'class k:\n    params, body, attrs = (), None, None\n')
        shim = _module(BASE / 'kcoral_tools/shims/tool_shim.py', 'tool_shim_example')
        example = shlex.split(shim.EXAMPLES['kcoral_compute_sanitizer'].replace('/workspace/kernel.py', kernel))
        code, output, request = self.ws.prepare('kcoral_compute_sanitizer', *example)
        self.assertEqual(code, 0, output)
        self.assertEqual((request['arguments'], request['notes']),
                         (['--tool', 'memcheck', 'python', '/workspace/.tirx/run_kernel.py', kernel, '--task-case'], []))
        self.assertEqual(self.ws.names(), ['kernel.py'])

    def test_the_controller_maps_as_the_shim_does(self):
        from .gpu_run import harness_request
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode='w') as tar:
            tar.addfile(tarfile.TarInfo('bench.py'), io.BytesIO())
        for send, cwd in (('/workspace/dev/bench.py', '/workspace'), ('bench.py', '/workspace/dev')):
            argv = ['--send', send, '--', '/workspace/dev/bench.py']
            request = harness_request('kcoral_python', argv, cwd, buffer.getvalue())
            self.assertEqual(request['arguments'], ['/work/bench.py'])
            self.assertEqual(request['notes'], [self.note('kcoral_python', '/workspace/dev/bench.py', 'bench.py')])
            # A file that did not come is not named.
            self.assertEqual(harness_request('kcoral_python', argv, cwd)['arguments'], ['/workspace/dev/bench.py'])


class ShimPrecheckTest(unittest.TestCase):
    """gpu_precheck through the shim: each refusal is the GPU's own error and the not-counted line."""

    def setUp(self):
        self.ws = Workspace()
        self.ws.write('kernel.py', 'x = 1\n')
        self.ws.write('a.py', 'import json\nimport kernel\nprint(kernel.x)\n')
        self.ws.write('bad.py', 'print((1)\n')
        self.ws.write('ok.py', 'print(1)\n')

    def tearDown(self):
        self.ws.cleanup()

    def refused(self, tool, *argv):
        code, output, request = self.ws.prepare(tool, *argv)
        self.assertNotEqual(code, 0, output)
        self.assertIsNone(request, output)
        self.assertTrue(output.rstrip().endswith(f'{tool}: {NOT_RUN}'), output)
        return code, output

    def passes(self, tool, *argv):
        code, output, request = self.ws.prepare(tool, *argv)
        self.assertEqual((code, output.strip()), (0, 'request prepared'))
        return request

    def test_a_command_before_the_script_is_named(self):
        code, output = self.refused('kcoral_python', '--send', 'ok.py', '--', 'timeout', '100', 'python', 'ok.py')
        self.assertIn("FileNotFoundError: [Errno 2] No such file or directory: '/work/timeout'\nkcoral_python: the arguments after "
                      "'--' are Python's own, so timeout was taken as the file name of a Python script, not as a command\n", output)
        self.assertEqual(code, 1)

    def test_a_script_that_was_not_sent(self):
        code, output = self.refused('kcoral_python', '--send', 'kernel.py', '--', 'ok.py')
        self.assertIn("FileNotFoundError: [Errno 2] No such file or directory: '/work/ok.py'\n", output)
        self.assertIn('the files sent with --send are in /work, the directory the command runs in, under their own '
                      'names: kernel.py', output)
        self.assertEqual(code, 1)
        self.assertNotIn('not as a command', output)
        code, output = self.refused('kcoral_python', '--send', 'ok.py', '--', '/workspace/ok.py')
        self.assertIn("No such file or directory: '/workspace/ok.py'", output)
        code, output = self.refused('kcoral_python', '--send', 'ok.py', '--', '/tmp/ok.py')
        self.assertIn("No such file or directory: '/tmp/ok.py'", output)
        code, output = self.refused('kcoral_python', '--send', 'ok.py', '--', '/workspace/.tirx/run_kernel.py', 'k.py')
        self.assertIn('kcoral_python: do not run run_kernel.py with kcoral_python. Run it directly: python '
                      '/workspace/.tirx/run_kernel.py FILE ... (it sends the kernel to the GPU itself).', output)
        self.assertNotIn('--send', output)
        code, output = self.refused('kcoral_python', '--send', 'ok.py', '--', 'my_run_kernel.py')
        self.assertNotIn('Run it directly', output)
        self.assertIn('the files sent with --send are in /work', output)
        code, output = self.refused('kcoral_ncu', '-o', 'r', '--', 'python', '.tirx/kcoral_python.py')
        self.assertIn("python: can't open file '/work/.tirx/kcoral_python.py': [Errno 2] No such file or directory",
                      output)
        self.assertIn('kcoral_ncu: no files were sent with --send', output)
        code, output = self.refused('kcoral_compute_sanitizer', '--send', 'kernel.py', '--', '--tool', 'memcheck',
                                    'python', 'rk.py')
        self.assertEqual(code, 2)

    def test_a_shell_script_that_was_not_sent_or_runs_a_workspace_file(self):
        # mla_decode 5501454.412 episode 9: two GPU runs for these two mistakes.
        run_kernel = '/workspace/.tirx/run_kernel.py'
        in_script = ('kcoral_ncu: the GPU machine has no /workspace. kcoral_ncu runs /workspace/.tirx/run_kernel.py there only '
                     'as the command after the options itself (python /workspace/.tirx/run_kernel.py FILE ...), not from a script.')
        ncu = ('--send', 'kernel.py', '--send', 'run.sh', '-o', 'r', '-f', '--', 'bash')
        self.ws.write('run.sh', 'true\n')
        code, output = self.refused('kcoral_ncu', '--send', 'kernel.py', '-o', 'r', '-f', '--', 'bash', '/workspace/other.sh')
        self.assertEqual(code, 127)
        self.assertIn('bash: /workspace/other.sh: No such file or directory\n', output)
        self.assertIn('names: kernel.py', output)
        for text in (f'#!/bin/bash\n# it\'s a run\npython {run_kernel} /workspace/kernel.py --fill 0 \\\n --set "X=(1, 2)" "$@"\n',
                     f'set -e\ncd /workspace && K=1 timeout 300 python {run_kernel} kernel.py 2>&1 | tail -5\n'):
            self.ws.write('run.sh', text)
            code, output = self.refused('kcoral_ncu', *ncu, 'run.sh')
            self.assertEqual(code, 2)
            self.assertIn(f"python: can't open file '{run_kernel}': [Errno 2] No such file or directory\n{in_script}\n", output)
        self.refused('kcoral_ncu', *ncu, '-c', f'python {run_kernel} kernel.py')
        for option in ('+e', '+x', '-o', '--norc'):  # not a script's name
            self.assertEqual(self.ws.prepare('kcoral_ncu', *ncu, option, 'run.sh')[0], 0, option)
        # Whatever else the script does may be worth the run, or make the file.
        for text in ('python run.py\n', f'python {run_kernel} k.py || python kernel.py\n', f'mkdir -p /workspace; python {run_kernel}\n',
                     f'if true; then python {run_kernel}; fi\n', f'python "$R"\npython {run_kernel}\n', f'echo $(python {run_kernel})\n',
                     f'python {run_kernel} "open\n', 'echo hi\n', f'echo "$(python run.py)"; python {run_kernel}\n',
                     f'X="$(python run.py)"; python {run_kernel}\n', f'echo "`python run.py`"; python {run_kernel}\n',
                     f'ls -l /opt; python {run_kernel}\n', f'grep model /proc/cpuinfo; python {run_kernel}\n',
                     f'echo $PATH; python {run_kernel}\n'):
            self.ws.write('run.sh', text)
            with self.subTest(text=text):
                self.assertEqual(self.ws.prepare('kcoral_ncu', *ncu, 'run.sh')[0], 0)

    def test_ncu_that_skips_the_only_launch(self):
        app = ('--', 'python', '/workspace/.tirx/run_kernel.py', 'kernel.py')
        said = 'skips every launch: run_kernel.py without --bench launches the kernel once, so ncu would profile nothing.'
        for options, given in ((('--launch-skip', '40', '--launch-count', '2'), '--launch-skip 40'), (('-s', '1'), '-s 1'),
                               (('--launch-skip=3',), '--launch-skip=3')):
            with self.subTest(options=options), mock.patch.object(gpu_precheck(), 'check_run_kernel', return_value=False):
                request = {'ncu_args': list(options), 'application': list(app[1:])}
                refused = gpu_precheck().check('kcoral_ncu', request, EMPTY_TAR, local={}, cwd='.')
                self.assertEqual(refused.args, (f'{given} {said}', 1))
        for options, more in ((('--launch-skip', '0'), ()), (('--launch-count', '2'), ()), (('--launch-skip', '40'), ('--bench',))):
            with self.subTest(options=options), mock.patch.object(gpu_precheck(), 'check_run_kernel', return_value=False):
                request = {'ncu_args': list(options), 'application': [*app[1:], *more]}
                self.assertIsNone(gpu_precheck().check('kcoral_ncu', request, EMPTY_TAR, local={}, cwd='.'))
        request = {'ncu_args': ['--launch-skip', '40'], 'application': ['python', '-c', 'x = 1']}
        self.assertIsNone(gpu_precheck().check('kcoral_ncu', request, EMPTY_TAR, local={}, cwd='.'))

    def test_a_number_after_bench_is_named(self):
        # mla_decode 5501454.412 episode 0, three times: "unrecognized arguments: 25".
        code, output = self.refused('kcoral_ncu', '--send', 'kernel.py', '-o', 'r', '-f', '--', 'python',
                                    '/workspace/.tirx/run_kernel.py', 'kernel.py', '--task-case', '--bench', '25')
        self.assertIn("unrecognized arguments: 25; --bench takes no number, got '--bench 25'", output)
        self.assertNotIn('was dropped', output)

    def test_a_syntax_error(self):
        if sys.version_info[:2] != _module(BASE / 'kcoral_tools/shims/gpu_precheck.py', 'p').GPU_PYTHON:
            self.skipTest('not the GPU machine\'s Python: the syntax check is skipped')
        code, output = self.refused('kcoral_python', '--send', 'bad.py', '--', 'bad.py')
        self.assertIn('File "bad.py", line 1\n    print((1)\n         ^\nSyntaxError: \'(\' was never closed', output)
        code, output = self.refused('kcoral_python', '--', '-c', 'print((1)')
        self.assertIn('File "<string>", line 1', output)
        code, output = self.refused('kcoral_nsys', '--send', 'bad.py', '-o', 'r.nsys-rep', '--', 'python', 'bad.py')
        self.assertIn("SyntaxError: '(' was never closed", output)

    def test_an_import_of_a_workspace_module_that_was_not_sent(self):
        if sys.version_info[:2] != _module(BASE / 'kcoral_tools/shims/gpu_precheck.py', 'p').GPU_PYTHON:
            self.skipTest('not the GPU machine\'s Python: the import check is skipped')
        code, output = self.refused('kcoral_python', '--send', 'a.py', '--', 'a.py')
        self.assertIn("ModuleNotFoundError: No module named 'kernel'\n"
                      'kcoral_python: a module in the workspace reaches the GPU only when it is sent with --send', output)
        self.refused('kcoral_python', '--send', 'ok.py', '--', '-c', 'import kernel')
        self.passes('kcoral_python', '--send', 'a.py', '--send', 'kernel.py', '--', 'a.py')
        # sys.path.insert of /workspace changes nothing there (no /workspace on the GPU machine).
        self.ws.write('w.py', 'import sys\nsys.path.insert(0, "/workspace")\nimport kernel\n')
        self.refused('kcoral_python', '--send', 'w.py', '--', 'w.py')
        # A sent module the script imports first that does not compile.
        self.ws.write('broken.py', 'def f(:\n')
        self.ws.write('uses.py', 'import json\nimport broken\n')
        code, output = self.refused('kcoral_python', '--send', 'uses.py', '--send', 'broken.py', '--', 'uses.py')
        self.assertIn('File "/work/broken.py", line 1', output)
        self.assertIn('SyntaxError', output)

    def test_options_the_profilers_do_not_have(self):
        code, output = self.refused('kcoral_ncu', '--send', 'ok.py', '-o', 'r', '-m', 'x', '--', 'python', 'ok.py')
        self.assertIn("==ERROR== unrecognised option '-m'. Use --help for further details.", output)
        code, output = self.refused('kcoral_compute_sanitizer', '--send', 'ok.py', '--', '--kind', 'memory', 'python',
                                    'ok.py')
        self.assertIn("unrecognised option '--kind'", output)
        code, output = self.refused('kcoral_compute_sanitizer', '--send', 'ok.py', '--', '--tool', 'memorycheck',
                                    'python', 'ok.py')
        self.assertIn("the argument for option '--tool' is invalid", output)
        self.passes('kcoral_ncu', '--send', 'ok.py', '-o', 'r', '--set', 'full', '-c', '1', '--metrics=a,b', '-k',
                    'regex:g', '--', 'python', 'ok.py')
        self.passes('kcoral_compute_sanitizer', '--send', 'ok.py', '--', '--tool', 'racecheck', '--print-limit', '3',
                    '--error-exitcode=1', 'python', 'ok.py', '--any-option-of-the-script')

    def test_a_profiled_run_kernel_whose_arguments_fail(self):
        code, output = self.refused('kcoral_nsys', '-o', 'r.nsys-rep', '--', 'python', '.tirx/run_kernel.py',
                                    'kernel.py', '--bench', '30')
        self.assertIn('run_kernel.py: error: unrecognized arguments: 30', output)
        try:
            import ml_dtypes  # noqa: F401
            import numpy  # noqa: F401
        except ImportError:
            return
        code, output = self.refused('kcoral_ncu', '-o', 'r', '--', 'python', '/workspace/.tirx/run_kernel.py',
                                    'kernel.py', '--set', 'X=np.zeros(4', '--bench')
        self.assertIn("run_kernel: --set X= 'np.zeros(4': SyntaxError", output)

    def test_a_profiled_run_kernel_takes_the_task_case(self):
        # Asked for, or in place of zeros when its launch is timed or profiled without inputs; ncu's options
        # after the application stay after it.
        precheck = _module(BASE / 'kcoral_tools/shims/gpu_precheck.py', 'gpu_precheck_under_test')
        run = ['python', '/workspace/.tirx/run_kernel.py', 'kernel.py']
        for said, code, takes in ((precheck.TAKES_TASK_CASE + '\n', 0, True), ('', 0, False)):
            done = subprocess.CompletedProcess([], code, said, '')
            for tool, key, profiled in (('kcoral_ncu', 'application', True), ('kcoral_nsys', 'application', True),
                                        ('kcoral_iket', 'arguments', True),
                                        ('kcoral_compute_sanitizer', 'arguments', False)):
                request = {'tool': tool, key: list(run), 'env': []}
                options = {'kcoral_ncu': {'ncu_args': []}, 'kcoral_nsys': {'nsys_args': []}}.get(tool, {})
                if tool == 'kcoral_iket':
                    request[key] = ['profile', '--', *run]
                with mock.patch.object(precheck.subprocess, 'run', return_value=done) as ran, \
                        mock.patch.object(Path, 'is_file', return_value=True), \
                        mock.patch.object(precheck, 'archive_files', return_value={}):
                    self.assertIsNone(precheck.check(tool, {**request, **options}, b'', local={}, cwd='/'), tool)
                self.assertEqual('--profile' in ran.call_args.args[0], profiled, tool)
                self.assertEqual(request[key][-1] == '--task-case', takes, tool)
        kernel = _module(BASE / 'run_kernel.py', 'run_kernel_marker')
        self.assertEqual(precheck.TAKES_TASK_CASE, kernel.TAKES_TASK_CASE)

    def test_the_channel_request_names_the_task_case(self):
        shim = _module(BASE / 'kcoral_tools/shims/tool_shim.py', 'tool_shim_under_test')
        def refusal(tool, request, send, archive):
            request['task_case'] = True
        channel = mock.MagicMock()
        argv = ['tool', '-o', 'r', '--', 'python', '/workspace/.tirx/run_kernel.py', 'k.py', '--', '--set', 'full']
        with mock.patch.object(sys, 'argv', argv), mock.patch.object(shim, 'request_for', return_value=({}, [], [])), \
                mock.patch.multiple(shim, check_output=mock.DEFAULT, pack=mock.DEFAULT, use_sent_paths=mock.DEFAULT,
                                    archive_names=mock.DEFAULT, refusal=refusal), \
                mock.patch.object(shim, 'resolved_environment', side_effect=list), \
                mock.patch.object(sys, 'stderr', io.StringIO()), mock.patch.dict(sys.modules, gpu_channel=channel):
            channel.Unavailable = KeyError
            shim.main('kcoral_ncu')
        self.assertEqual(channel.run.call_args.args[0]['argv'], [
            '-o', 'r', '--', 'python', '/workspace/.tirx/run_kernel.py', '--task-case', 'k.py', '--', '--set', 'full'])

    def test_borderline_requests_go_to_the_gpu(self):
        # Modules the GPU machine may have, imports after other statements or under try, paths outside
        # the workspace, interpreter options the launcher hands to a new interpreter, and -m.
        self.ws.write('b.py', 'import some_module_not_here\nimport kernel\n')
        self.ws.write('c.py', 'import sys\nsys.path.insert(0, "/elsewhere")\nimport kernel\n')
        self.ws.write('d.py', 'try:\n    import kernel\nexcept ImportError:\n    kernel = None\n')
        self.ws.write('e.py', 'def f():\n    import kernel\n')
        for name in ('b.py', 'c.py', 'd.py', 'e.py'):
            self.passes('kcoral_python', '--send', name, '--', name)
        self.passes('kcoral_python', '--send', 'ok.py', '--', '/opt/elsewhere/x.py')
        self.passes('kcoral_python', '--send', 'ok.py', '--', '-X', 'dev', 'missing.py')
        self.passes('kcoral_python', '--send', 'ok.py', '--', '-m', 'missing')
        self.passes('kcoral_python', '--send', 'a.py', '-e', 'PYTHONPATH=/x', '--', 'a.py')
        self.passes('kcoral_ncu', '--send', 'ok.py', '-o', 'r', '--launch-c', '1', '--', 'python', 'ok.py')
        self.passes('kcoral_ncu', '-o', 'r', '--', './app', 'x')
        self.passes('kcoral_python', '--send', '.', '--', 'ok.py')  # a directory's contents, under their names
        # Another Python than the GPU machine's: no syntax or import checks.
        precheck = _module(self.ws.root / '.tirx/gpu_precheck.py', 'gpu_precheck_other_python')
        import io
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode='w') as tar:
            info = tarfile.TarInfo('bad.py')
            info.size = len(b'print((1)\n')
            tar.addfile(info, io.BytesIO(b'print((1)\n'))
        request = {'tool': 'kcoral_python', 'arguments': ['bad.py']}
        self.assertIsNotNone(precheck.check('kcoral_python', request, buffer.getvalue(), local={}, cwd='/tmp')
                             if sys.version_info[:2] == precheck.GPU_PYTHON else True)
        with mock.patch.object(precheck, 'GPU_PYTHON', (2, 7)):
            self.assertIsNone(precheck.check('kcoral_python', request, buffer.getvalue(), local={}, cwd='/tmp'))

    def test_python_target_is_the_launchers(self):
        sys.path.insert(0, str(BASE))
        try:
            launcher = _module(BASE / 'tool_launcher.py', 'tool_launcher_under_test')
        finally:
            sys.path.remove(str(BASE))
        precheck = _module(BASE / 'kcoral_tools/shims/gpu_precheck.py', 'gpu_precheck_under_test')
        for argv in (['a.py'], ['-u', 'a.py', 'x'], ['-c', 'print(1)', 'y'], ['-cprint(1)'], ['-m', 'mod', 'z'],
                     ['-X', 'dev', 'a.py'], ['--', 'a.py'], ['-B', '-s', '-E', 'a.py'], ['-c'], []):
            self.assertEqual(precheck.python_target(argv), launcher.target(argv), argv)


class RunKernelCheckTest(unittest.TestCase):
    """run_kernel.py --check-args: the GPU run's steps on CPU arrays of the declared shapes."""

    def setUp(self):
        try:
            import ml_dtypes  # noqa: F401
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest('numpy or ml_dtypes is not installed here')
        self.kernel = _module(BASE / 'run_kernel.py', 'run_kernel_under_test')
        self.signature = ('k', [('X', (8, 4), 'float32'), ('Y', (8, 4), 'bfloat16'), ('n', None, 'int32')])

    def check(self, *argv, signature=True):
        options = self.kernel.command_line().parse_args(['k.py', *argv])
        return self.kernel.check_arguments(options, signature=self.signature if signature else None)

    def test_a_hexadecimal_fill(self):
        for text, value in (('0x33', 51.), ('0XfF', 255.), ('-0x1', -1.), ('0x20000000000000', 2.**53), ('1e3', 1000.)):
            self.assertEqual(self.kernel.fill_number(text), value)
        self.assertIsNone(self.check('--fill', '0x33'))

    def test_certain_failures(self):
        cases = {
            ('--set', 'X=np.arange(32).reshape(4, 8)'):
                'run_kernel: Parameter X is declared float32[8, 4]; the value given has shape (4, 8)',
            ('--set', 'X=np.zeros((8, 4)) +'): "run_kernel: --set X= 'np.zeros((8, 4)) +': SyntaxError",
            ('--set', 'Z=1'): 'run_kernel: k has no parameter Z; its parameters: X: float32[8, 4], Y: bfloat16[8, 4], n: int32 (a scalar)',
            ('--set', 'X=np.arange(9).reshape(8, 4)'):
                "run_kernel: --set X= 'np.arange(9).reshape(8, 4)': ValueError: cannot reshape array of size 9 into shape (8,4). "
                'The parameter: X: float32[8, 4]',
            ('--set', 'n=np.ones(3)'): 'run_kernel: Parameter n is declared int32, a scalar; got an array of shape (3,)',
            ('--expect', 'n=1'): 'run_kernel: --expect n: not a tensor parameter; they are: X: float32[8, 4], Y: bfloat16[8, 4]',
            ('--expect', 'Y=Z * 2'): "run_kernel: --expect Y= 'Z * 2': NameError: name 'Z' is not defined",
            ('--set', 'X=np.ones((8, 4))', '--expect', 'Y=np.ones((3, 3))'):
                '--expect Y: expected shape (3, 3), output shape (8, 4)',
            ('--show', 'Y[9]'): "run_kernel: --show 'Y[9]': IndexError: index 9 is out of bounds for axis 0 with size 8",
            ('--check',): 'run_kernel: --check and --ctas apply to --cpu runs only',
            ('--fill', 'x'): "run_kernel: --fill takes a number, got 'x'",
            ('--fill', '0x'): "run_kernel: --fill takes a number, got '0x'",
            ('--fill', '0x20000000000001'): 'run_kernel: --fill is read as a 64-bit float, which does not hold '
                                            '0x20000000000001 exactly; its limit for hexadecimal is 2**53',
            ('--reps', '0'): 'run_kernel: --reps must be between 1 and 1000',
        }
        for argv, expected in cases.items():
            refused = self.check(*argv)
            self.assertIsNotNone(refused, argv)
            self.assertIn(expected, refused[0], argv)
            self.assertEqual(refused[1], 2, argv)
        text, code = self.check('--set', 'X=[[1, 2], [3]]')
        self.assertEqual((text.split(':')[0:2], code), (['run_kernel', ' ValueError'], 1))
        self.assertIsNone(self.check('--show', 'X[0, 0:4], X[1, 0:2]'))  # a ragged tuple can be printed
        for expression, expected in {'Y.nothing': 'AttributeError', 'np.nothing(Y)': 'AttributeError', 'Y.reshape(3, 5)': 'ValueError',
                                     'np.abs(Y - X[:3]).max()': 'ValueError', 'Y.max() + other': "NameError: name 'other'",
                                     'float(Y[0, 4])': 'IndexError'}.items():
            for flag, text in (('--show', expression), ('--save-only', 'r=' + expression)):
                with self.subTest(flag=flag, expression=expression):
                    self.assertIn(expected, self.check(flag, text)[0])

    def test_an_expression_that_uses_a_helper_file(self):
        # 24 counted runs of 5498018.801 that used a helper file ended with an error in their arguments: such an expression
        # ended the check, whatever came after it.
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'k.py'
            (Path(directory) / 'helper.py').write_text(
                'import numpy as np\nprint("loaded")\nx = np.ones((8, 4))\ndef small():\n    print("called")\n    return x[:2]\n'
                'def fails():\n    return x[9]\ndef gpu():\n    raise RuntimeError("no CUDA GPUs are available")\n'
                'def file():\n    return open("no_such_file")\ndef leaves():\n    raise SystemExit(0)\n')
            kernel = self.kernel

            def check(*argv):
                options = kernel.command_line().parse_args([str(file), *argv])
                with mock.patch.object(kernel, 'BESIDE', Path(directory)), \
                        mock.patch.object(kernel, 'GPU_PYTHON', sys.version_info[:2]):
                    return kernel.check_arguments(options, signature=self.signature)
            given = ('--set', 'X=helper.x')
            for argv, expected in {
                    ('--set', 'X=helper.small()'):
                        'run_kernel: Parameter X is declared float32[8, 4]; the value given has shape (2, 4)',
                    ('--set', 'X=helper.fails()'): "run_kernel: --set X= 'helper.fails()': IndexError: index 9 is out of",
                    ('--set', 'c=helper.small()', '--set', 'X=c'): 'run_kernel: k has no parameter c; its parameters: X: float32[8, 4], Y: bfloat16[8, 4], n: int32 (a scalar)',
                    (*given, '--expect', 'Z=1'): 'run_kernel: --expect Z: not a tensor parameter; they are: X: float32[8, 4], Y: bfloat16[8, 4]',
                    (*given, '--expect', 'Y=helper.small()'): '--expect Y: expected shape (2, 4), output shape (8, 4)',
                    (*given, '--expect', 'Y=X +'): "run_kernel: --expect Y= 'X +': SyntaxError: invalid syntax",
                    (*given, '--show', 'open("a")', '--show', 'Y[9]'): "run_kernel: --show 'Y[9]': IndexError",
                    (*given, '--save-only', 'Y Z'): "run_kernel: --save-only takes NAME=EXPR, got 'Y Z'",
                    (*given, '--show', 'r = Y[0]'): "run_kernel: --show takes EXPR, without NAME=, got 'r = Y[0]'"}.items():
                with self.subTest(argv=argv):
                    refused = check(*argv)
                    self.assertIsNotNone(refused)
                    self.assertIn(expected, refused[0])
                    self.assertEqual(refused[1], 2)
            for argv in (given, (*given, '--expect', 'Y=helper.x * 2', '--show', 'helper.x + Y'), (*given, '--show', 'Y == X'),
                         ('--set', 'X=helper.gpu()'), ('--set', 'X=helper.file()'), ('--set', 'X=helper.leaves()'),
                         ('--set', 'X=helper.gpu()', '--show', 'X[9]')):
                with self.subTest(argv=argv):
                    self.assertIsNone(check(*argv))
            # What the helper prints is not shown here; the run prints it.
            script = (f'import sys; sys.path.insert(0, {str(BASE)!r}); import run_kernel as k; from pathlib import Path; '
                      f'k.BESIDE = Path({directory!r}); o = k.command_line().parse_args(["k.py", "--set", "X=helper.small()"]); '
                      f'print(k.check_arguments(o, signature={self.signature!r})[1])')
            done = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True)
            self.assertEqual((done.stdout, done.stderr), ('2\n', ''))

    def test_borderline_runs_go_to_the_gpu(self):
        for argv in (('--set', 'X=np.ones((8, 4))', '--expect', 'Y=X * 2', '--atol', '0.1'),
                     ('--set', 'X= np.ones((8, 4))', '--expect', 'Y= \tX * 2'),  # eval drops leading blanks
                     ('--expect', 'Y=X * 2 + n'),  # filled with --fill
                     ('--fill', 'nan', '--expect', 'Y=Y * n'),
                     ('--show', 'Y[0]'),
                     ('--show', 'Y[Y > 0][0]'),  # fails only for some outputs
                     ('--show', 'float(Y.sum()) / float(Y.sum())'),
                     ('--set', "X=np.load('/workspace/x.npy')"),  # reads a file: may differ there
                     ('--set', 'X=np.ones((8, 4)) * time.time()'),
                     ('--bench',), ('--fill', 'nan')):
            self.assertIsNone(self.check(*argv), argv)
        # Without the kernel's signature (FILE does not load here), only the steps before it are checked.
        self.assertIsNone(self.check('--set', 'Z=1', signature=False))
        self.assertIsNotNone(self.check('--set', 'X=np.zeros(3)[4]', signature=False))
        self.assertIsNotNone(self.check('--set', 'Z=(', signature=False))

    def test_what_fails_only_on_a_wrong_output_goes_to_the_gpu(self):
        # Each of these works on the outputs of a correct kernel and fails on others: only the run can tell.
        import numpy as np
        X = np.arange(32, dtype=np.float32).reshape(8, 4)
        given = ('--set', 'X=np.arange(32.).reshape(8, 4)')
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'judge.py').write_text(
                'import numpy as np\nwant = np.arange(32.).reshape(8, 4) * 2\n'
                'def check(Y):\n    assert np.allclose(Y, want)\n    return "good"\n'
                'def raises(Y):\n    if (Y != want).any():\n        raise ValueError("mismatch")\n    return 1\n')
            self.addCleanup(sys.modules.pop, 'judge', None)
            with mock.patch.object(self.kernel, 'BESIDE', Path(directory)), \
                    mock.patch.object(self.kernel, 'GPU_PYTHON', sys.version_info[:2]):
                for expression in ('judge.check(Y)', 'judge.raises(Y)', 'np.flatnonzero((Y == X * 2).all(1))[0]',
                                   '{0.0: "zero", 62.0: "last"}[float(Y[7, 3])]',
                                   'Y[int(Y[7, 3]) - 60]', '1 / (int(Y[0, 1]) + 100)', 'Y[0] if Y.any() else other', 'Y.any() and other'):
                    for flag, text in (('--show', expression), ('--save-only', 'r=' + expression)):
                        with self.subTest(flag=flag, expression=expression):
                            self.assertIsNone(self.check(*given, flag, text))
                            if 'other' in expression:
                                continue
                            use = lambda value: value
                            self.kernel.after_launch(expression, {'X': X, 'Y': X * 2}, flag, use)
                            with self.assertRaises(self.kernel.RunError) as failed:
                                self.kernel.after_launch(expression, {'X': X, 'Y': X * 0 - 100}, flag, use)
                            self.assertTrue(str(failed.exception).startswith(
                                f'after the launch, on the outputs of this run: {flag} {expression!r}: '), failed.exception)

    def test_a_kernel_that_does_not_trace_is_refused_here(self):
        # Blockwise FP8 episodes 0, 3 and 6 spent 14 counted runs on such errors, each after minutes in the queue.
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'k.py'
            def check(source, *argv):
                file.write_text(source)
                return self.kernel.check_arguments(self.kernel.command_line().parse_args([str(file), *argv]))
            stubs = {name: mock.MagicMock() for name in ('tvm_tirx',)}
            with mock.patch.dict(sys.modules, stubs), mock.patch.object(self.kernel, 'GPU_PYTHON', sys.version_info[:2]):
                for argv in ((), ('--show', 'X'), ('--bench',)):
                    text, code = check('def ptr_to(row, col):\n    pass\n\nptr_to([0, 0])\n', *argv)
                    self.assertEqual(code, 1)
                    self.assertTrue(text.startswith('run_kernel: TypeError: '), text)
                    self.assertIn("missing 1 required positional argument: 'col'", text)
                self.assertIn('SyntaxError: ', check('x = (\n')[0])
                # Causal prefill episode 4, turn 75: the line and the caret, as Python prints them.
                text = check('txl = None\ntxl.ptx.st.global.u64(1, 2)\n')[0]
                self.assertIn('run_kernel: SyntaxError: invalid syntax (k.py, line 2)\n'
                              '    txl.ptx.st.global.u64(1, 2)\n               ^^^^^^', text)
                self.assertIn('NameError: ', check('sb0\n')[0])
                self.assertIn('defines 0 kernels', check('x = 1\n')[0])
                # These may differ on the GPU machine: the run goes there.
                for source in ('import no_such_module\n', 'open("no_such_file")\n', 'raise MemoryError\n',
                               'raise RuntimeError("cudaGetDeviceCount")\n', 'raise SystemExit(1)\n',
                               'def f():\n    f()\nf()\n'):
                    self.assertIsNone(check(source), source)
                with mock.patch.object(self.kernel, 'GPU_PYTHON', (3, 0)):
                    self.assertIsNone(check('sb0\n'))

    def test_a_child_out_of_memory_or_killed_lets_the_run_go_ahead(self):
        # An expression past the child's memory cap, or a child killed for any reason, is undecided:
        # no refusal and no text, and the run goes to the GPU with its arguments unchanged.
        import io
        import os
        import signal
        big = ('--set', 'X=np.zeros((8, 4)) + np.ones(1024**3)[:1].sum()')
        with mock.patch.object(self.kernel, 'CHECK_MEMORY', 512 * 1024**2):
            self.assertIsNone(self.check(*big))
        with mock.patch.object(self.kernel, '_check_result', lambda options, signature: os.kill(os.getpid(),
                                                                                                signal.SIGKILL)):
            self.assertIsNone(self.check('--set', 'X=('))
            out = io.StringIO()
            with mock.patch.object(self.kernel, 'channel_run', return_value=0) as channel:
                self.assertEqual(self.kernel.main(['k.py', '--set', 'X=('], stdout=out), 0)
            self.assertEqual(out.getvalue(), '')
            self.assertEqual(channel.call_args[0][0], ['k.py', '--set', 'X=('])
        self.assertLessEqual(self.kernel.CHECK_MEMORY, 8 * 1024**3)

    def test_main_refuses_before_the_channel_and_check_args_only_checks(self):
        import io
        out = io.StringIO()
        with mock.patch.object(self.kernel, 'channel_run') as channel:
            code = self.kernel.main(['k.py', '--set', 'X=('], stdout=out)
        channel.assert_not_called()
        self.assertEqual(code, 2)
        self.assertTrue(out.getvalue().rstrip().endswith(self.kernel.CHECKED), out.getvalue())
        with mock.patch.object(self.kernel, 'channel_run') as channel:
            self.assertEqual(self.kernel.main(['k.py', '--fill', '1', '--check-args'], stdout=io.StringIO()), 0)
        channel.assert_not_called()
        with mock.patch.object(self.kernel, 'channel_run', return_value=0) as channel:
            self.assertEqual(self.kernel.main(['k.py', '--fill', '1'], stdout=io.StringIO()), 0)
        self.assertEqual(channel.call_args[0][0], ['k.py', '--fill', '1'])
        err = io.StringIO()
        with mock.patch.object(sys, 'stderr', err), self.assertRaises(SystemExit):
            self.kernel.main(['k.py', '--bench', '30', '--check-args'])
        self.assertIn(self.kernel.CHECKED, err.getvalue())
        for argv, named in ((['--bench', '11'], "'--bench 11'"), (['--bench=11'], "'--bench=11'"), (['--bench', '--typo'], None),
                            (['--benhc', '11'], None)):
            err = io.StringIO()
            with self.subTest(argv=argv), mock.patch.object(sys, 'stderr', err), self.assertRaises(SystemExit):
                self.kernel.main(['k.py', *argv])
            self.assertEqual('--bench takes no number, got ' + str(named) in err.getvalue(), named is not None, err.getvalue())

    def test_a_cpu_run_checks_the_syntax_before_the_launch(self):
        # mla_decode 5501454.412 episode 8: "O[0,0,:8] O[0,41,:8]" was refused after the whole simulation, twice.
        import io
        for argv, expected in ((['--show', 'O[0, :8] O[1, :8]'], "run_kernel: --show 'O[0, :8] O[1, :8]': SyntaxError"),
                               (['--expect', 'O=1 +'], "run_kernel: --expect O= '1 +': SyntaxError"),
                               (['--save-only', 'a b'], "run_kernel: --save-only takes NAME=EXPR, got 'a b'")):
            out = io.StringIO()
            with self.subTest(argv=argv), mock.patch.object(self.kernel, 'run_kernel') as simulated:
                self.assertEqual(self.kernel.main(['k.py', '--cpu', *argv], stdout=out), 2)
            simulated.assert_not_called()
            self.assertIn(expected, out.getvalue())
            self.assertNotIn('after the launch', out.getvalue())


    def test_a_run_sets_the_earlier_runs_output_aside(self):
        # gqa_varlen_prefill 5498018.531 episode 5 read the arrays of an earlier run as those of a run that had failed,
        # and mla_decode 5501454.412 episode 0 as those of one that did not take place.
        import io
        import numpy as np

        def gpu(sent):  # channel_run: refused before anything is sent, or sent, answered with new arrays
            def channel_run(argv, options, starting):
                if sent:
                    starting()
                    if options.save == str(output):
                        output.write_bytes(b'new')
                return 0 if sent else 2
            return channel_run

        def simulated(path, values, *, starting, **_):  # the inputs are read; the simulation fails
            starting()
            raise RuntimeError('simulator')

        def unready(path, values, *, starting, **_):
            raise self.kernel.RunError('no such parameter')
        with tempfile.TemporaryDirectory() as directory:
            output, mine = Path(directory) / 'run-output.npz', Path(directory) / 'mine.npz'
            previous, link = Path(directory) / 'run-output.previous.npz', Path(directory) / 'link.npz'
            link.symlink_to(output)
            named = "O=np.load('run-output.npz')['O']"
            with mock.patch.object(self.kernel, 'DEFAULT_SAVE', str(output)):
                old, new, moved = 'old', 'new', None  # what the default file is then; moved: only the previous one is there
                for argv, sent, simulate, left in (
                        ([], True, None, new), ([], False, None, moved), (['--save', str(output)], True, None, new),
                        (['--set', 'X=('], True, None, moved), (['--check-args'], True, None, old),
                        (['--save', str(mine)], True, None, old),
                        # What the parser refuses does not take place either, and its corrected repeat still finds what it reads.
                        (['--typo'], True, None, moved), (['--show'], True, None, moved), (['--save'], True, None, moved),
                        (['--typo', '--check-args'], True, None, old), (['--typo', f'--save={mine}'], True, None, old),
                        (['--typo', '--save', str(output)], True, None, moved),
                        (['--inptus', str(output)], True, None, old), (['--typo', '--inputs', str(previous)], True, None, old),
                        (['--help'], True, None, old),
                        # A file whose name only contains the name is another file.
                        (['--inputs', str(Path(directory) / 'my-run-output.npz')], True, None, moved),
                        (['--set', "X=np.load('run-output.npz.npz')['X']"], True, None, new),
                        (['--set', "X=np.load('./run-output.previous.npz')['X']"], False, None, old),
                        (['--inputs', str(output)], False, None, old), (['--inputs', str(previous)], False, None, old),
                        (['--cpu'], None, simulated, moved), (['--cpu', '--inputs', str(link)], None, simulated, moved),
                        (['--cpu', '--set', 'X=('], None, simulated, moved), (['--cpu'], None, unready, moved),
                        (['--cpu', '--expect', named], None, simulated, old),
                        (['--stage', 'run', '--cpu'], None, simulated, old)):
                    np.savez(output, O=np.arange(3))
                    earlier = output.read_bytes()
                    mine.write_bytes(b'saved')
                    previous.write_bytes(b'before')
                    with (self.subTest(argv=argv, sent=sent, simulate=simulate), mock.patch.object(self.kernel, 'channel_run', gpu(sent)),
                          mock.patch.object(self.kernel, 'run_kernel', simulate), mock.patch.object(sys, 'stderr', io.StringIO())):
                        try:
                            self.kernel.main([str(Path(directory) / 'none.py'), *argv], stdout=io.StringIO())
                        except SystemExit:
                            self.assertTrue({'--typo', '--show', '--save', '--inptus', '--help'} & set(argv), argv)
                        self.assertEqual((output.read_bytes() if output.exists() else None, previous.read_bytes(), mine.read_bytes()),
                                         ({old: earlier, new: b'new', moved: None}[left], b'before' if left == old else earlier, b'saved'))
                        if left is moved:  # one more run that fails keeps the last output
                            self.kernel.main([str(Path(directory) / 'none.py'), '--cpu', '--set', 'X=('], stdout=io.StringIO())
                            self.assertEqual((output.exists(), previous.read_bytes()), (False, earlier))

    @mock.patch.object(sys, 'path', [str(BASE), *sys.path])  # endless_iteration.py, which each place of run_kernel.py has
    def test_a_long_compile_error_keeps_its_reason(self):
        text = self.kernel.compile_text
        ir = '\n'.join(f'v_{i} = T.decl_tensor()' for i in range(2000))
        tvm = text('Unresolved call ir.Op(name="tirx.stack_alloca")\n\nError in codegen: cuda\n' + ir)
        self.assertTrue(tvm.startswith('Unresolved call ir.Op(name="tirx.stack_alloca")'), tvm[:80])
        self.assertTrue(tvm.endswith('v_1999 = T.decl_tensor()'))
        self.assertIn('characters left out', tvm)
        self.assertLess(len(tvm), self.kernel.ERROR_CHARS + 100)
        warnings = '\n'.join(f'k.cu({i}): warning #177-D: unused' for i in range(200))
        log = f'NVRTC compilation failed:\n{warnings}\nk.cu(9): error: identifier "v" is undefined\n{warnings}\n\0\n'
        shown = text(log)
        self.assertEqual(shown, 'NVRTC compilation failed:\nk.cu(9): error: identifier "v" is undefined')
        self.assertEqual(text('int x;\n' * 9000 + '\n' + log.replace('NVRTC compilation failed:', 'Compilation error:')),
                         'Compilation error:\nk.cu(9): error: identifier "v" is undefined')
        self.assertIn('warning #177-D: unused', text(log.replace('error:', 'warning:')))
        self.assertEqual(text('short: error: x'), 'short: error: x')
        import io
        for stage in ([], ['--stage', 'run']):  # the run's load can be where NVRTC compiles
            out = io.StringIO()
            with mock.patch.object(self.kernel, '_numpy', side_effect=RuntimeError(log)):
                self.assertEqual(self.kernel.main(['k.py', '--cpu', *stage], stdout=out), 1)
            self.assertIn('RuntimeError: NVRTC compilation failed:\nk.cu(9): error: identifier "v" is undefined\n', out.getvalue())

    def test_imports_that_evaluate_refuses_are_named_and_the_run_goes_ahead(self):
        import io
        from .test_harness_messages import HarnessTool
        with (tempfile.TemporaryDirectory() as directory, mock.patch.object(sys, 'path', [str(BASE), *sys.path]),
              HarnessTool().tool() as tool, mock.patch.dict(sys.modules, harness_check=tool)):
            file = Path(directory) / 'k.py'
            for source, lines in (('import math\nimport tirx_kernels.tirx_lite as txl\n', []),
                                  ('x = (\n', []),
                                  ('import math\nimport numpy as np\n\ndef f():\n    import os\n', [2, 5])):
                file.write_text(source)
                for flags in ([], ['--check-args']):
                    out = io.StringIO()
                    with mock.patch.object(self.kernel, 'channel_run', return_value=0) as channel, \
                            mock.patch.object(self.kernel, 'check_arguments', return_value=None):
                        self.assertEqual(self.kernel.main([str(file), *flags], stdout=out), 0)
                    self.assertEqual(channel.call_count, 0 if flags else 1)
                    text = out.getvalue().splitlines()
                    self.assertEqual(text[:1], [self.kernel.IMPORT_NOTE] if lines else [])
                    self.assertEqual([int(line.split()[1][:-1]) for line in text[1:]], lines)
                    if lines:
                        self.assertIn('line 2: `import numpy as np`: this import is not allowed: imports must be at module '
                                      'level and one of: from tvm_tirx', text[1])
                        self.assertNotIn('violations in the file', out.getvalue())
        self.assertEqual(self.kernel.import_note('no_such_file.py'), '')


class GpuRunnerCheckTest(unittest.TestCase):
    """GpuRunner runs run_kernel's check in the sandbox before a whole-command run."""

    def setUp(self):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:  # the controller environment (kcoral) is not installed here
            self.skipTest(str(error))
        self.gpu_run = gpu_run

    class Sandbox:
        def __init__(self, result):
            self.result, self.commands, self.snapshots = result, [], 0

        async def run(self, command):
            self.commands.append(command)
            return self.result

        async def snapshot(self, path):
            self.snapshots += 1
            raise RuntimeError('stop here')

    def test_a_certain_failure_is_not_sent_or_counted(self):
        kernel = _module(BASE / 'run_kernel.py', 'run_kernel_marker')
        self.assertEqual((self.gpu_run.CHECKED, self.gpu_run.IMPORT_NOTE), (kernel.CHECKED, kernel.IMPORT_NOTE))
        with tempfile.TemporaryDirectory() as directory:
            runner = self.gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=3)
            sandbox = self.Sandbox({'exit_code': 2, 'timed_out': False,
                                    'output': f"run_kernel: --set X= '(': SyntaxError\n{kernel.CHECKED}"})
            result = asyncio.run(runner(sandbox, ['/workspace/k.py', '--set', 'X=(']))
            self.assertEqual((result['exit_code'], runner.used, sandbox.snapshots), (2, 0, 0))
            self.assertIn(kernel.CHECKED, result['output'])
            self.assertEqual(sandbox.commands, ["python /workspace/.tirx/run_kernel.py /workspace/k.py --set 'X=(' "
                                                '--check-args'])
            # Anything else (the check passed, did not finish, or failed otherwise) goes on to the GPU run.
            for other in ({'exit_code': 0, 'output': ''}, {'exit_code': 1, 'output': 'Traceback ...'},
                          {'exit_code': None, 'timed_out': True, 'output': kernel.CHECKED}):
                sandbox = self.Sandbox(other)
                result = asyncio.run(runner(sandbox, ['/workspace/k.py']))
                self.assertEqual(sandbox.snapshots, 1, other)
                self.assertIn('could not read the workspace', result['output'])

    def test_a_run_that_only_misses_a_workspace_file_is_not_counted(self):
        path = '/workspace/.tirx/run_kernel.py'
        missing = f"python: can't open file '{path}': [Errno 2] No such file or directory\n"
        around = '==PROF== Connected to process 29 (/usr/bin/python3.12)\n==ERROR== The application returned an error code (2).\n'
        request = {'export': '/workspace/r', 'ncu_args': ['-s', '40', '--launch-count=2'], 'application': ['bash', 'run.sh']}

        def run(tool, report=None, **outcome):
            async def answer(*_):
                return {'returncode': 2, 'stdout': '', 'stderr': '', **outcome, 'report': report}, {'status': 'COMPLETED'}
            with tempfile.TemporaryDirectory() as directory:
                runner = self.gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=9)
                with mock.patch.object(runner, '_attempts', answer):
                    result, _ = asyncio.run(runner._tool(tool, [], dict(request), b''))
            return runner.used, result

        used, result = run('kcoral_ncu', stderr=around + missing)
        self.assertEqual((used, result['exit_code']), (0, 2))
        self.assertEqual(result['output'], f'kcoral_ncu: {path} does not exist on the GPU machine, which has no /workspace, and '
                         'the command printed nothing else. The run was not counted.\nkcoral_ncu: the GPU machine has no /workspace. '
                         f'kcoral_ncu runs {path} there only as the command after the options itself (python {path} FILE ...), not '
                         'from a script.')
        self.assertEqual(run('kcoral_ncu', stderr='/usr/bin/bash: /workspace/x.sh: No such file or directory')[0], 0)
        # Anything that came back is a result, and counted.
        for tool, outcome in (('kcoral_ncu', {'stderr': missing, 'stdout': '3.1 us'}), ('kcoral_ncu', {'stderr': missing, 'returncode': 0}),
                              ('kcoral_ncu', {'stderr': missing, 'report': b'x'}), ('kcoral_ncu', {'stderr': around}),
                              ('kcoral_python', {'stderr': missing}), ('kcoral_ncu', {'stderr': missing + '==PROF== 3.1 us'}),
                              ('kcoral_ncu', {'stderr': missing, 'timed_out': True})):
            with self.subTest(tool=tool, outcome=outcome):
                used, result = run(tool, **outcome)
                self.assertEqual(used, self.gpu_run.TOOL_COST[tool])
                self.assertNotIn('run was not counted', result['output'])
        # An ncu that profiled nothing names the options that choose its launches.
        none = '==WARNING== No kernels were profiled.\n'
        self.assertIn('kcoral_ncu: NCU produced no report\nkcoral_ncu: ncu profiled no launch. The command chooses which launches it '
                      'profiles: -s 40 --launch-count=2', run('kcoral_ncu', stderr=none, returncode=0)[1]['output'])
        # The last line repeats ncu's own error; that the application failed is none.
        errors = ('==ERROR== Failed to profile "k" in process 29\n==PROF== Trying to shutdown target application\n'
                  '==ERROR== The application returned an error code (9).\n')
        self.assertTrue(run('kcoral_ncu', stderr=errors)[1]['output'].endswith(
            'NCU produced no report\nkcoral_ncu: ncu\'s own error: Failed to profile "k" in process 29'))
        self.assertNotIn('own error', run('kcoral_ncu', stderr=errors.split('\n', 1)[1])[1]['output'])
        self.assertNotIn('own error', run('kcoral_ncu', stderr=errors, report=b'x')[1]['output'])
        request['ncu_args'] = ['--set', 'full']
        self.assertNotIn('ncu profiled no launch', run('kcoral_ncu', stderr=none, returncode=0)[1]['output'])

    def test_the_check_adds_the_task_case(self):
        kernel = _module(BASE / 'run_kernel.py', 'run_kernel_marker')
        self.assertEqual(self.gpu_run.TAKES_TASK_CASE, kernel.TAKES_TASK_CASE)
        async def snapshot(path):
            Path(path).write_bytes(b'')

        ran = []
        async def run(argv, files, file, inputs, save):
            ran.append(argv)
            return {'exit_code': 0, 'timed_out': False, 'truncated': False, 'output': 'ran k once'}, []
        for said, task, added in ((kernel.TAKES_TASK_CASE + '\n', 'silu_and_mul', ['--task-case']), ('', 'silu_and_mul', []),
                                  (kernel.TAKES_TASK_CASE + '\n', None, [])):
            with tempfile.TemporaryDirectory() as directory:
                runner = self.gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=3, task=task)
                sandbox = self.Sandbox({'exit_code': 0, 'timed_out': False, 'output': said})
                sandbox.snapshot = snapshot
                with (mock.patch.object(self.gpu_run, 'selected_files', return_value={}),
                      mock.patch.object(runner, '_run', run)):
                    result = asyncio.run(runner(sandbox, ['/workspace/k.py', '--bench']))
            self.assertEqual((result['output'], ran.pop()), ('ran k once', ['/workspace/k.py', '--bench', *added]))

    def test_the_import_note_leads_the_result_of_the_run(self):
        async def snapshot(path):
            Path(path).write_bytes(b'')

        async def run(argv, files, file, inputs, save):
            return {'exit_code': 0, 'timed_out': False, 'truncated': False, 'output': 'ran k once'}, []
        note = self.gpu_run.IMPORT_NOTE + '\nline 1: `import os`: this import is not allowed'
        for said, output in (('warning\n' + note + '\n', note + '\nran k once'), ('', 'ran k once')):
            with tempfile.TemporaryDirectory() as directory:
                runner = self.gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=3)
                sandbox = self.Sandbox({'exit_code': 0, 'timed_out': False, 'output': said})
                sandbox.snapshot = snapshot
                with (mock.patch.object(self.gpu_run, 'selected_files', return_value={}),
                      mock.patch.object(runner, '_run', run)):
                    self.assertEqual(asyncio.run(runner(sandbox, ['/workspace/k.py']))['output'], output)


if __name__ == '__main__':
    unittest.main()
