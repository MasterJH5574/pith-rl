import asyncio
import subprocess
import tempfile
import unittest
from pathlib import Path

from examples.tirx_agent import run_tool


class RunToolTest(unittest.TestCase):
    def test_off_by_default(self):
        self.assertEqual(run_tool.configure({}, 'base'), (False, 'base'))
        self.assertEqual(run_tool.configure({'run_kernel': False}, 'base'), (False, 'base'))
        with self.assertRaises(ValueError):
            run_tool.configure({'run_kernel': 'yes'}, 'base')

    def test_on_appends_instructions(self):
        enabled, text = run_tool.configure({'run_kernel': True}, 'base')
        self.assertTrue(enabled)
        self.assertEqual(text, 'base\n\n' + run_tool.INSTRUCTIONS)
        for tool in ('kcoral_python.py', 'kcoral_ncu.py', 'kcoral_compute_sanitizer.py', 'run_kernel.py'):
            self.assertIn(tool, text)

    def test_write_command_writes_exact_read_only_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / '.tirx'
            command = run_tool.write_command(root=str(root))
            subprocess.run(command, shell=True, check=True)
            for name, source in run_tool.tool_files().items():
                self.assertEqual((root / name).read_bytes(), source.read_bytes(), name)
                self.assertEqual((root / name).stat().st_mode & 0o777, 0o444)
            # The shims run from there: help without the server option, and the whole-command rule.
            done = subprocess.run(['python3', str(root / 'kcoral_python.py'), '--help'], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertNotIn('--remote', done.stdout.replace('no --remote', ''))
            done = subprocess.run(['python3', str(root / 'kcoral_python.py'), '--send', str(root / 'tool_shim.py'),
                                   '--', 'tool_shim.py'], capture_output=True, text=True)
            self.assertEqual(done.returncode, 2)
            self.assertIn('last command of a run_command', done.stderr)
            done = subprocess.run(['python3', str(root / 'kcoral_ncu.py'), '-o', 'r', '--', 'python', 'x.py'],
                                  capture_output=True, text=True, cwd=directory)
            self.assertIn('last command of a run_command', done.stderr)
            # A second write refuses to replace them.
            self.assertNotEqual(subprocess.run(command, shell=True, capture_output=True).returncode, 0)

    def test_profiler_requests(self):
        import json
        import tarfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / '.tirx'
            subprocess.run(run_tool.write_command(root=str(root)), shell=True, check=True)
            (Path(directory) / 'a.py').write_text('print(1)')
            (Path(directory) / 'k.py').write_text('k = 1')

            def prepare(tool, *argv):
                done = subprocess.run(['python3', str(root / f'{tool}.py'), '--prepare-request', *argv],
                                      capture_output=True, text=True, cwd=directory)
                self.assertEqual(done.returncode, 0, done.stderr)
                request = json.loads((root / 'request/request.json').read_text())
                with tarfile.open(root / 'request/inputs.tar') as tar:
                    return request, sorted(tar.getnames())

            # ncu's own command line after '--' becomes capture options; its report path is the tool's.
            request, names = prepare('kcoral_ncu', '--send', 'a.py', '-o', 'r.ncu-rep', '--', 'ncu', '--set', 'full',
                                     '-k', 'gemm', '-o', 'x', '-f', '--launch-count', '1', 'python', 'a.py')
            self.assertEqual(request['ncu_args'], ['--set', 'full', '-k', 'regex:^gemm', '--launch-count', '1'])
            self.assertEqual(request['application'], ['python', 'a.py'])
            self.assertEqual(len(request['notes']), 2)
            self.assertEqual(names, ['a.py'])
            request, _ = prepare('kcoral_ncu', '-o', 'r', '-f', '-k', 'regex:g.*', '--kernel-name=k_1', '--', 'a.py')
            self.assertEqual(request['ncu_args'], ['-k', 'regex:g.*', '--kernel-name=regex:^k_1'])
            # run_kernel.py as the application: its FILE travels with the request.
            request, names = prepare('kcoral_ncu', '-o', 'r', '-f', '--', 'python', '/workspace/.tirx/run_kernel.py',
                                     'k.py', '--fill', '1')
            self.assertEqual((request['ncu_args'], names), ([], ['k.py']))
            request, names = prepare('kcoral_nsys', '-o', 'r.nsys-rep', '-f', '--', 'nsys', 'profile', '-o', 'x',
                                     '--force-overwrite', 'true', '--stats=true', 'python', 'a.py')
            self.assertEqual((request['nsys_args'], request['application']), (['--stats=true'], ['python', 'a.py']))
            # Argument errors and refusals show a command that works.
            done = subprocess.run(['python3', str(root / 'kcoral_nsys.py'), '--', 'a.py'], capture_output=True,
                                  text=True, cwd=directory)
            self.assertIn('Example:\n  python /workspace/.tirx/kcoral_nsys.py', done.stderr)
            done = subprocess.run(['python3', str(root / 'kcoral_python.py'), '--send', 'a.py', '--', 'a.py'],
                                  capture_output=True, text=True, cwd=directory)
            self.assertIn(f'Run it as:\n  cd {directory} && python /workspace/.tirx/kcoral_python.py --send a.py -- a.py',
                          done.stderr)
            done = subprocess.run(['python3', str(root / 'kcoral_ncu.py'), '--help'], capture_output=True, text=True)
            self.assertIn('Example:\n  python /workspace/.tirx/kcoral_ncu.py', done.stdout)

    def test_seed_raises_when_the_write_fails(self):
        class Failing:
            async def run(self, command):
                return {'exit_code': 1, 'timed_out': False, 'output': 'no'}
        with self.assertRaises(RuntimeError):
            asyncio.run(run_tool.seed(Failing()))

    def test_model_facing_text_is_generic(self):
        # The instructions and the runner's help name no task, entry or evaluator internals.
        shim = (run_tool.BASE / 'kcoral_tools/shims/tool_shim.py').read_text()
        note = shim[shim.index('NOTE = '):shim.index('WHOLE_COMMAND')]
        text = run_tool.INSTRUCTIONS + run_tool.SOURCE.read_text().split('"""')[1] + note
        for word in ('gemm', 'attention', 'swiglu', 'rmsnorm', 'quantize', 'oracle', 'reference', 'judge',
                     'test case', 'evaluate'):
            self.assertNotIn(word, text.lower())


class GpuRunTest(unittest.TestCase):
    def setUp(self):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:  # the controller environment (kcoral) is not installed here
            self.skipTest(str(error))
        self.gpu_run = gpu_run

    def test_intercepts_only_the_whole_command(self):
        intercept, path = self.gpu_run.intercept, run_tool.PATH
        self.assertEqual(intercept(f"python {path} /workspace/k.py --set 'X=np.arange(8).reshape(2, 4)' --bench"),
                         ('run_kernel', ['/workspace/k.py', '--set', 'X=np.arange(8).reshape(2, 4)', '--bench']))
        self.assertEqual(intercept(f'python3 {path} k.py'), ('run_kernel', ['k.py']))
        tools = '/workspace/.tirx/'
        self.assertEqual(intercept(f"python {tools}kcoral_python.py --send a.py -- -c 'import a; print(1)'"),
                         ('kcoral_python', ['--send', 'a.py', '--', '-c', 'import a; print(1)']))
        self.assertEqual(intercept(f'python {tools}kcoral_ncu.py -o r.ncu-rep -- python a.py --help'),
                         ('kcoral_ncu', ['-o', 'r.ncu-rep', '--', 'python', 'a.py', '--help']))
        for command in (f'python {tools}kcoral_python.py --help', f'python {tools}kcoral_python.py -- a.py | tail',
                        f'python {tools}kcoral_python.py --prepare-request -- a.py', f'python {tools}tool_shim.py',
                        f'python {tools}evolution/remote/kcoral_python.py -- a.py', f'python {tools}other.py -- a.py'):
            self.assertIsNone(intercept(command), command)
        for command in (f'cd /workspace && python {path} k.py', f'python {path} k.py | head',
                        f'python {path} k.py > out.txt', f'python {path} k.py --cpu', f'python {path} --help',
                        'python .tirx/other.py k.py', 'python /tmp/.tirx/run_kernel.py k.py',
                        f'python {path} $FILE', 'python other.py k.py', f"python {path} 'unclosed",
                        f'python {path} k.py; ls', f'python {path} k.py\nls'):
            self.assertIsNone(intercept(command), command)

    def test_relative_tool_paths_resolve_from_the_directory(self):
        intercept = self.gpu_run.intercept
        self.assertEqual(intercept('python .tirx/run_kernel.py k.py'), ('run_kernel', ['k.py']))
        self.assertEqual(intercept('python ../.tirx/kcoral_python.py -- a.py', '/workspace/sub'),
                         ('kcoral_python', ['--', 'a.py']))
        self.assertIsNone(intercept('python .tirx/run_kernel.py k.py', '/workspace/sub'))

    def test_split_command(self):
        split, path = self.gpu_run.split_command, run_tool.PATH
        self.assertEqual(split(f'cd /workspace && python {path} k.py 2>&1 | tail -20'),
                         ('cd /workspace', '&&', f'python {path} k.py', ('tail', 20)))
        self.assertEqual(split(f"cat > /workspace/k.py <<'EOF'\nx = 1\nEOF\npython {path} k.py --bench"),
                         ("cat > /workspace/k.py <<'EOF'\nx = 1\nEOF", '\n', f'python {path} k.py --bench', None))
        self.assertEqual(split(f'python {path} k.py | head -n 5'), ('', '\n', f'python {path} k.py', ('head', 5)))
        self.assertEqual(split(f'ls; python {path} k.py 2>&1'), ('ls', ';', f'python {path} k.py', None))
        self.assertEqual(split(f'python {path} k.py | tail'), ('', '\n', f'python {path} k.py', ('tail', 10)))
        for command in (f'python {path} k.py | grep x', f'python {path} k.py > out.txt', f'echo python {path} k.py',
                        f'python {path} k.py && ls', f'&& python {path} k.py'):
            parts = split(command)
            self.assertTrue(parts is None or self.gpu_run.intercept(parts[2]) is None, command)

    def test_output_filter_keeps_the_runs_line(self):
        text = '[GPU runs used: 1 of 40; 39 left]\na\nb\nc'
        self.assertEqual(self.gpu_run.filtered(text, ('tail', 2)), '[GPU runs used: 1 of 40; 39 left]\nb\nc')
        self.assertEqual(self.gpu_run.filtered(text, ('head', 1)), '[GPU runs used: 1 of 40; 39 left]\na')
        self.assertEqual(self.gpu_run.filtered(text, None), text)

    def test_run_kernel_paths_from_a_directory(self):
        absolute = self.gpu_run.absolute_arguments
        self.assertEqual(absolute(['k.py', '--fill', '-1', '--inputs', 'x.npz', '--save=o.npz', '--set', 'X=1'],
                                  '/workspace/a'),
                         ['/workspace/a/k.py', '--fill', '-1', '--inputs', '/workspace/a/x.npz',
                          '--save=/workspace/a/o.npz', '--set', 'X=1'])
        self.assertEqual(absolute(['k.py'], '/workspace'), ['k.py'])

    def test_commands_before_the_tool_run_in_the_sandbox_first(self):
        gpu_run = self.gpu_run

        class Sandbox:
            def __init__(self, cwd, code=0):
                self.cwd, self.code, self.commands = cwd, code, []

            async def run(self, command):
                self.commands.append(command)
                if command.startswith('cat '):
                    return {'exit_code': 0, 'timed_out': False, 'output': self.cwd + '\n' if not self.code else ''}
                return {'exit_code': self.code, 'timed_out': False, 'truncated': False, 'output': 'written\n'}

        class Runner:
            def __init__(self):
                self.calls = []

            async def __call__(self, environment, argv):
                self.calls.append(('run_kernel', argv))
                return {'exit_code': 0, 'timed_out': False, 'truncated': False,
                        'output': '[GPU runs used: 1 of 40; 39 left]\n1\n2\n3'}

            async def tool(self, environment, tool, argv, cwd):
                self.calls.append((tool, argv, cwd))
                return {'exit_code': 0, 'timed_out': False, 'truncated': False, 'output': 'ran'}

        sandbox, runner = Sandbox('/workspace/a'), Runner()
        env = gpu_run.RunnerEnvironment(sandbox, runner)
        result = asyncio.run(env.run(f'cd /workspace/a && python {run_tool.PATH} k.py 2>&1 | tail -1'))
        self.assertEqual(runner.calls, [('run_kernel', ['/workspace/a/k.py'])])
        self.assertEqual(result['output'], 'written\n[GPU runs used: 1 of 40; 39 left]\n3')
        self.assertIn('cd /workspace/a && pwd > ', sandbox.commands[0])
        result = asyncio.run(env.run("cat > t.py <<'EOF'\nprint(1)\nEOF\npython /workspace/.tirx/kcoral_python.py -- t.py"))
        self.assertEqual(runner.calls[-1], ('kcoral_python', ['--', 't.py'], '/workspace/a'))
        # A failing && chain stops before the GPU tool, as the shell would.
        sandbox, runner = Sandbox('/workspace', code=1), Runner()
        env = gpu_run.RunnerEnvironment(sandbox, runner)
        result = asyncio.run(env.run(f'false && python {run_tool.PATH} k.py'))
        self.assertEqual((runner.calls, result['exit_code']), ([], 1))
        # Anything else after the tool goes to the sandbox unchanged (the tool explains the rule there).
        sandbox, runner = Sandbox('/workspace'), Runner()
        env = gpu_run.RunnerEnvironment(sandbox, runner)
        asyncio.run(env.run(f'python {run_tool.PATH} k.py | grep x'))
        self.assertEqual((runner.calls, sandbox.commands), ([], [f'python {run_tool.PATH} k.py | grep x']))

    def test_judge_arguments_map_workspace_paths_and_saving(self):
        args = self.gpu_run.judge_arguments(
            ['/workspace/a/k.py', '--inputs', '/workspace/x.npz', '--save', '/workspace/o.npz',
             '--set', "X=np.load('/workspace/x.npy')"], '/workspace/o.npz')
        self.assertEqual(args, ['/work/a/k.py', '--inputs', '/work/x.npz', '--set', "X=np.load('/work/x.npy')",
                                '--save', self.gpu_run.SAVED])

    def test_profile_counts_as_two_runs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            runner = self.gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=3)
            runner.used = 2
            refused = asyncio.run(runner(None, ['/workspace/k.py', '--profile']))
            self.assertEqual(refused['exit_code'], 2)
            self.assertIn('this run needs 2', refused['output'])
            self.assertEqual(runner.used, 2)

    def test_selected_files(self):
        import io
        import tarfile
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode='w') as tar:
            for name, data in (('./a/k.py', b'k'), ('./a/helper.py', b'h'), ('./a/notes.txt', b'n'),
                               ('./b/other.py', b'o'), ('./x.npz', b'x')):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        files = self.gpu_run.selected_files(buffer.getvalue(), '/workspace/a/k.py', '/workspace/x.npz')
        self.assertEqual(files, {'/workspace/a/k.py': b'k', '/workspace/a/helper.py': b'h', '/workspace/x.npz': b'x'})
        with self.assertRaises(ValueError):
            self.gpu_run.workspace_path('../etc/passwd')


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, run_tool.SOURCE.with_name(f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DETAILS = '''[29] python3.12@127.0.0.1
  gemm_kernel (64, 2, 1)x(256, 1, 1), Context 1, Stream 7, Device 0, CC 10.0
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz         3.99
    Duration                         us        25.25
    Compute (SM) Throughput           %        36.33
    ----------------------- ----------- ------------

    OPT   Memory is more heavily utilized than Compute.

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Registers Per Thread             register/thread             128
    Dynamic Shared Memory Per Block      Kbyte/block          230.40
    Stack Size                                                      
    -------------------------------- --------------- ---------------
  other_kernel (1, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 10.0
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    Duration                         ns      (!) nan
    ----------------------- ----------- ------------
'''

NSYS_STATS = '''Generating SQLite file /work/capture.sqlite from /work/capture.nsys-rep
Processing [/work/capture.sqlite] with [/opt/nvidia/nsight-systems/x/reports/cuda_gpu_kern_sum.py]...

 ** CUDA GPU Kernel Summary (cuda_gpu_kern_sum):

 Time (%)  Total Time (ns)  Instances  Name
 --------  ---------------  ---------  ----
     90.0           100000          4  gemm_kernel
     10.0            11000          1  other_kernel

Processing [/work/capture.sqlite] with [/opt/nvidia/nsight-systems/x/reports/cuda_api_sum.py]...

 ** CUDA API Summary (cuda_api_sum):

 Time (%)  Name
'''


class RemoteRunnerTest(unittest.TestCase):
    def test_profiler_summaries(self):
        runner = _module('remote_runner')
        summary = runner._ncu_summary(DETAILS)
        self.assertEqual(summary.splitlines()[0], '[0] gemm_kernel grid (64, 2, 1) block (256, 1, 1): duration 25.25 us; '
                         'SM throughput 36.33 %; registers/thread 128 register/thread; '
                         'dynamic shared memory/block 230.40 Kbyte/block')
        self.assertIn('[1] other_kernel grid (1, 1, 1) block (128, 1, 1): duration (!) nan ns', summary)
        self.assertIn('nan values', summary)
        self.assertEqual(runner._ncu_summary('==PROF== no report'), '')
        table = runner._nsys_summary(NSYS_STATS)
        self.assertTrue(table.startswith(' Time (%)'))
        self.assertIn('gemm_kernel', table)
        self.assertNotIn('API', table)
        self.assertEqual(runner._application(['bench.py', '-x'])[1:], ['bench.py', '-x'])
        self.assertEqual(runner._application(['./app', 'a.py']), ['./app', 'a.py'])

    def test_profile_failure_shows_the_profiler_error(self):
        import shutil
        import subprocess as sp
        from unittest import mock
        kernel = _module('run_kernel')
        lines = []
        printer = mock.Mock(add=lines.append)
        rows = '"ID","gpu__time_duration.sum"\n"","ns"\n"0",""\n'
        done = sp.CompletedProcess([], 9, stdout='==PROF== Connected\n==ERROR== LaunchFailed\n' + rows, stderr='')
        with mock.patch.object(shutil, 'which', return_value='/x/ncu'), mock.patch.object(sp, 'run', return_value=done):
            kernel.profile(printer, None)
        self.assertEqual(lines, ['profile: unavailable: ==ERROR== LaunchFailed'])

    def test_suspect_ends_get_a_gpu_check(self):
        runner = _module('remote_runner')
        self.assertFalse(runner._suspect({'exit_code': 0, 'stdout': 'ok', 'stderr': ''}))
        self.assertFalse(runner._suspect({'exit_code': 2, 'stdout': 'run_kernel: bad shape', 'stderr': ''}))
        self.assertFalse(runner._suspect({'exit_code': 1, 'stdout': 'run_kernel: ValueError: x', 'stderr': ''}))
        self.assertTrue(runner._suspect({'exit_code': None, 'timed_out': True}))
        self.assertTrue(runner._suspect({'exit_code': -11, 'stdout': '', 'stderr': ''}))
        self.assertTrue(runner._suspect({'exit_code': 1, 'stdout': '', 'stderr': 'CUDA_ERROR_ILLEGAL_ADDRESS'}))


if __name__ == '__main__':
    unittest.main()
