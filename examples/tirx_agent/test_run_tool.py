import asyncio
import base64
import json
import os
import subprocess
import time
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
            (Path(directory) / 'x.py').write_text('print(1)')
            done = subprocess.run(['python3', str(root / 'kcoral_ncu.py'), '--send', 'x.py', '-o', 'r', '--', 'python',
                                   'x.py'], capture_output=True, text=True, cwd=directory)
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
            request, _ = prepare('kcoral_ncu', '--send', 'a.py', '-o', 'r', '-f', '-k', 'regex:g.*', '--kernel-name=k_1',
                                 '--', 'a.py')
            self.assertEqual(request['ncu_args'], ['-k', 'regex:g.*', '--kernel-name=regex:^k_1'])
            # run_kernel.py as the application: its FILE travels with the request.
            request, names = prepare('kcoral_ncu', '-o', 'r', '-f', '--', 'python', '/workspace/.tirx/run_kernel.py',
                                     'k.py', '--fill', '1')
            self.assertEqual((request['ncu_args'], names), ([], ['k.py']))
            request, names = prepare('kcoral_nsys', '--send', 'a.py', '-o', 'r.nsys-rep', '-f', '--', 'nsys', 'profile',
                                     '-o', 'x', '--force-overwrite', 'true', '--stats=true', 'python', 'a.py')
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

    def test_profiled_bench_and_timeout_are_what_runs(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / '.tirx'
            subprocess.run(run_tool.write_command(root=str(root)), shell=True, check=True)
            (Path(directory) / 'k.py').write_text('k = 1')
            dropped = ('kcoral_ncu: --bench was dropped from the run_kernel.py application, so ncu profiles its one '
                       'checked launch. With --bench, ncu also replays and profiles every timed launch, which '
                       'usually runs past the 90 s limit. To keep --bench, give ncu a launch count (-c N).')

            def prepare(tool, *argv):
                done = subprocess.run(['python3', str(root / f'{tool}.py'), '--prepare-request', *argv],
                                      capture_output=True, text=True, cwd=directory)
                self.assertEqual(done.returncode, 0, done.stderr)
                return json.loads((root / 'request/request.json').read_text())

            app = ['python', '/workspace/.tirx/run_kernel.py', 'k.py']
            # Without a launch selection ncu profiles the checked launch: --bench and its --reps are dropped.
            request = prepare('kcoral_ncu', '-o', 'r', '-f', '--', *app, '--bench', '--fill', '1', '--reps', '5')
            self.assertEqual(request['application'], [*app, '--fill', '1'])
            self.assertEqual(request['notes'], [dropped])
            request = prepare('kcoral_ncu', '-o', 'r', '-f', '--', 'ncu', '--set', 'full', *app, '--reps=5', '--bench')
            self.assertEqual(request['application'], app)
            # With one, the model chose the launches: the application is kept.
            for selection in (['-c', '3'], ['--launch-count=3'], ['-s', '2'], ['-c3']):
                request = prepare('kcoral_ncu', '-o', 'r', '-f', *selection, '--', *app, '--bench')
                self.assertEqual(request['application'], [*app, '--bench'], selection)
                self.assertEqual(request['notes'], [], selection)
            # Other applications and nsys are untouched (k.py is sent: the GPU-tool pre-check answers a
            # script that would not reach /work).
            request = prepare('kcoral_ncu', '--send', 'k.py', '-o', 'r', '-f', '--', 'python', 'k.py', '--bench')
            self.assertEqual((request['application'], request['notes']), (['python', 'k.py', '--bench'], []))
            request = prepare('kcoral_nsys', '-o', 'r.nsys-rep', '-f', '--', *app, '--bench')
            self.assertEqual((request['application'], request['notes']), ([*app, '--bench'], []))
            # A --timeout past a run's limit is accepted, and the result says it does not extend the run.
            note = 'kcoral_python: --timeout 1500 does not extend the run: each run is stopped after 90 s on the GPU.'
            self.assertEqual(prepare('kcoral_python', '--send', 'k.py', '--timeout', '1500', '--', 'k.py')['notes'], [note])
            self.assertEqual(prepare('kcoral_python', '--send', 'k.py', '--timeout=1500', '--', 'k.py')['notes'], [note])
            self.assertEqual(prepare('kcoral_python', '--send', 'k.py', '--timeout', '60', '--', 'k.py')['notes'], [])
            self.assertEqual(prepare('kcoral_python', '--send', 'k.py', '--', 'k.py')['notes'], [])  # the default 300
            self.assertEqual(prepare('kcoral_ncu', '--send', 'k.py', '--timeout', '600', '-o', 'r', '-f', '--', 'python', 'k.py')['notes'],
                             ['kcoral_ncu: --timeout 600 does not extend the run: each run is stopped after 90 s on '
                              'the GPU.'])
            # The help describes --timeout as it works here, with argparse's own layout.
            for tool in run_tool.TOOLS:
                done = subprocess.run(['python3', str(root / f'{tool}.py'), '--help'], capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                text = ' '.join(done.stdout.split())
                self.assertIn('--timeout TIMEOUT accepted, 1-3600 (default: 300); it does not extend a run: each run '
                              'is stopped after 90 s on the GPU', text, tool)
                self.assertNotIn('increase only', text, tool)
            # The limit the notes state is the runner's.
            shim = (root / 'tool_shim.py').read_text()
            self.assertIn(f"\nRUN_SECONDS = {_module('remote_runner').RUN_SECONDS}\n", shim)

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

    def test_profiler_programs_prepare_off_the_gpu(self):
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as directory:
            runner = self.gpu_run.GpuRunner('http://127.0.0.1:1', directory)
            for tool, key in (('kcoral_ncu', 'ncu_args'), ('kcoral_nsys', 'nsys_args')):
                request = {'tool': tool, key: ['--x'], 'application': ['python', 'a.py'], 'env': {'A': '1'},
                           'timeout': 300}
                with mock.patch.object(runner, 'execute', return_value=({}, {})) as execute:
                    runner.tool_request(request, b'tar')
                ops = execute.call_args.args[0].instructions
                functions = {op['id']: op for op in ops if op['op'] == 'get_function'}
                runs = [op for op in ops if op['op'] == 'run']
                self.assertEqual(len(runs), 2, tool)
                prepare, capture = (functions[run['fn']['$ref']] for run in runs)
                self.assertEqual((prepare['name'], prepare.get('cpu_only')), ('prepare_profile', True))
                self.assertEqual((capture['name'], capture.get('cpu_only', False)), (tool.split('_')[1], False))
                self.assertEqual(runs[0]['args'][2:], [['python', 'a.py'], tool == 'kcoral_ncu'])
                # The capture gets the request's arguments and the prepared handle, by reference.
                self.assertEqual(runs[1]['args'][2:], [['--x'], ['python', 'a.py'], {'A': '1'}, {'$ref': runs[0]['id']}])
                self.assertEqual(runs[0]['args'][1], runs[1]['args'][1])  # the same uploaded inputs
                self.assertEqual(ops[-1]['value'], {'$ref': runs[1]['id']})
                # Both functions are in the uploaded runner module.
                self.assertTrue(all(f'\ndef {name}(' in runner.module for name in ('prepare_profile', capture['name'])))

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

    def test_the_launch_shim_is_preloaded_under_the_profiler_only(self):
        import inspect
        from unittest import mock
        runner, kernel = _module('remote_runner'), _module('run_kernel')
        # Plain runs (compile, run, Python requests, the sanitizer, nsys) never load it.
        for function in (runner.compile_user, runner.run_user, runner.prepare_python, runner.run_python,
                         runner._command, runner._launch, runner.compute_sanitizer, runner.nsys, kernel.gpu_stage,
                         kernel.bench, kernel.main):
            source = inspect.getsource(function)
            self.assertNotIn('LD_PRELOAD', source, function.__name__)
            self.assertNotIn('launch_shim', source.replace('launch_shim(', ''), function.__name__)
        captured = {}

        def tool_run(trusted, archive, program, overrides, **kwargs):
            captured.update(program=program, overrides=overrides, files=kwargs['files'])
            return {'returncode': 0, 'report': None}

        with mock.patch.object(runner, '_tool_run', tool_run), \
                mock.patch.object(runner, '_launch_shim', return_value=b'ELF'), \
                mock.patch.object(runner, '_archive_files', return_value={'a.py': b''}), \
                mock.patch.object(runner, '_executable', return_value='/x/ncu'), \
                mock.patch.object(runner, '_version', return_value='v'):
            outcome = runner.ncu({}, b'', ['--set', 'full'], ['python', 'a.py'], {'X': '1'})
        self.assertEqual(captured['program'][:2], ['/usr/bin/env', 'LD_PRELOAD=/work/' + runner.SHIM])
        self.assertEqual(captured['program'][2:5], ['/x/ncu', '--config-file', '0'])
        self.assertEqual(captured['files'][runner.SHIM], b'ELF')
        self.assertEqual(captured['overrides'], {'X': '1'})  # set inside the sandbox, never on bwrap
        self.assertTrue(outcome['launch_shim'])
        # The shim changes a launch only when it carries the shared-memory opt-in (mode 2).
        self.assertIn('sharedMemoryMode == 2', kernel.LAUNCH_SHIM)
        self.assertIn('CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES', kernel.LAUNCH_SHIM)

    def test_profilers_compile_before_the_lease(self):
        from unittest import mock
        runner = _module('remote_runner')
        with tempfile.TemporaryDirectory() as directory:
            compiled = Path(directory) / 'compiled'
            compiled.mkdir()
            argv = ['/usr/bin/python3', '/opt/trusted/run_kernel.py', '--stage', 'run']
            # The cpu_only run compiles the application and builds the shim.
            with mock.patch.object(runner, '_run_kernel_application', return_value=(argv, compiled, None)) as built, \
                    mock.patch.object(runner, '_launch_shim', return_value=b'ELF'), \
                    mock.patch.object(runner, '_archive_files', return_value={'k.py': b''}):
                prepared = runner.prepare_profile({}, b'', ['python', 'run_kernel.py', 'k.py'], True)
                self.assertEqual(built.call_args.args[1:], ({'k.py': b''}, ['python', 'run_kernel.py', 'k.py']))
            self.assertEqual({k: v for k, v in prepared.items() if k != 'shim_seconds'},
                             {'program': argv, 'artifacts': str(compiled), 'failed': None, 'shim': b'ELF'})
            # The capture under the lease uses them and compiles nothing itself.
            captured = []

            def tool_run(trusted, archive, program, overrides, **kwargs):
                captured.append((program, kwargs['artifacts'], kwargs['files']))
                return {'returncode': 0, 'report': None}

            unexpected = mock.Mock(side_effect=AssertionError('ran under the lease'))
            with mock.patch.object(runner, '_tool_run', tool_run), \
                    mock.patch.object(runner, '_run_kernel_application', unexpected), \
                    mock.patch.object(runner, '_launch_shim', unexpected), \
                    mock.patch.object(runner, '_archive_files', return_value={'k.py': b''}), \
                    mock.patch.object(runner, '_executable', return_value='/x/ncu'), \
                    mock.patch.object(runner, '_install_root', return_value=None), \
                    mock.patch.object(runner, '_version', return_value='v'):
                outcome = runner.ncu({}, b'', ['--set', 'full'], ['python', 'run_kernel.py', 'k.py'], {}, prepared)
                self.assertEqual(captured[-1][0][-4:], argv)
                self.assertEqual((captured[-1][1], captured[-1][2][runner.SHIM]), (compiled, b'ELF'))
                self.assertTrue(outcome['launch_shim'])
                self.assertFalse(compiled.exists())  # removed after the capture, as before
                compiled.mkdir()
                runner.nsys({}, b'', [], ['python', 'run_kernel.py', 'k.py'], {}, {**prepared, 'shim': None})
                self.assertEqual((captured[-1][0][-4:], captured[-1][1]), (argv, compiled))
                self.assertNotIn(runner.SHIM, captured[-1][2])
                self.assertFalse(compiled.exists())
                # A compile that failed in the cpu_only run is the outcome, with no capture.
                failed = {'step': 'compile', 'returncode': 2, 'stdout': 'bad', 'stderr': ''}
                with mock.patch.object(runner, '_device_uuid', return_value='gpu'):
                    outcome = runner.ncu({}, b'', [], ['python', 'run_kernel.py', 'k.py'], {},
                                         {'program': None, 'artifacts': None, 'failed': failed, 'shim': None,
                                          'shim_seconds': 0.0})
                self.assertEqual((outcome['step'], outcome['report'], len(captured)), ('compile', None, 2))
        # Without the cpu_only run's handle (an older client's request) the capture compiles as before.
        with mock.patch.object(runner, '_run_kernel_application', return_value=(None, None, None)) as built, \
                mock.patch.object(runner, '_launch_shim', return_value=None), \
                mock.patch.object(runner, '_tool_run', return_value={'returncode': 0, 'report': None}), \
                mock.patch.object(runner, '_archive_files', return_value={'a.py': b''}), \
                mock.patch.object(runner, '_executable', return_value='/x/ncu'), \
                mock.patch.object(runner, '_version', return_value='v'):
            runner.ncu({}, b'', [], ['python', 'a.py'], {})
            self.assertEqual(built.call_count, 1)

    def test_the_launch_shim_is_built_once_per_runner_source(self):
        from unittest import mock
        runner = _module('remote_runner')
        calls = []

        class Box:
            def __init__(self, root):
                self.workspace = root

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            def launch(trusted, files, args, **kwargs):
                calls.append(1)
                (Path(directory) / 'box/.shim').mkdir(parents=True, exist_ok=True)
                (Path(directory) / 'box/.shim/launch_shim.so').write_bytes(b'ELF%d' % len(calls))
                return {'exit_code': 0}, Box(Path(directory) / 'box')

            with mock.patch.object(runner, '_launch', launch), \
                    mock.patch.object(tempfile, 'gettempdir', return_value=directory):
                first = runner._launch_shim({'run_kernel.py': 'source one'})
                second = runner._launch_shim({'run_kernel.py': 'source one'})
                other = runner._launch_shim({'run_kernel.py': 'source two'})
        self.assertEqual((first, second, other, len(calls)), (b'ELF1', b'ELF1', b'ELF2', 2))

    def test_suspect_ends_get_a_gpu_check(self):
        runner = _module('remote_runner')
        self.assertFalse(runner._suspect({'exit_code': 0, 'stdout': 'ok', 'stderr': ''}))
        self.assertFalse(runner._suspect({'exit_code': 2, 'stdout': 'run_kernel: bad shape', 'stderr': ''}))
        self.assertFalse(runner._suspect({'exit_code': 1, 'stdout': 'run_kernel: ValueError: x', 'stderr': ''}))
        self.assertTrue(runner._suspect({'exit_code': None, 'timed_out': True}))
        self.assertTrue(runner._suspect({'exit_code': -11, 'stdout': '', 'stderr': ''}))
        self.assertTrue(runner._suspect({'exit_code': 1, 'stdout': '', 'stderr': 'CUDA_ERROR_ILLEGAL_ADDRESS'}))


class ChannelTest(unittest.TestCase):
    """GPU tools inside arbitrary commands: real bash, the seeded tools, the worker's own GpuChannel
    and execute, and GpuRunner.serve with the judge replaced by canned outcomes."""

    def setUp(self):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:  # the controller environment (kcoral) is not installed here
            self.skipTest(str(error))
        from examples.tirx_agent import enroot_worker
        self.gpu_run, self.worker = gpu_run, enroot_worker
        self.scratch = tempfile.TemporaryDirectory()
        self.root = Path(self.scratch.name) / 'workspace'
        self.root.mkdir()
        subprocess.run(run_tool.write_command(root=str(self.root / '.tirx')), shell=True, check=True)
        self.saved_workspace = gpu_run.WORKSPACE
        gpu_run.WORKSPACE = str(self.root)  # this test's stand-in for /workspace

    def tearDown(self):
        self.gpu_run.WORKSPACE = self.saved_workspace
        self.scratch.cleanup()

    def runner(self, limit=40, delay=0.0):
        gpu_run = self.gpu_run
        test = self

        class Runner(gpu_run.GpuRunner):
            def tool_request(self, request, archive):
                time.sleep(delay)
                test.requests.append(request)
                outcome = {'stdout': f"ran {request.get('arguments') or request.get('application')}\n", 'stderr': '',
                           'returncode': 0, 'files': {}, 'missing': []}
                if request['tool'] in ('kcoral_ncu', 'kcoral_nsys'):
                    outcome.update(report=b'REPORT', details='details text', tool_version='test',
                                   summary='[0] k_kernel grid (1, 1, 1) block (32, 1, 1): duration 1.00 us')
                return outcome, {'status': 'COMPLETED'}

            def request(self, files, args, stem):
                test.requests.append({'tool': 'run_kernel', 'files': sorted(files), 'args': args})
                return {'stdout': 'ran k once\n', 'stderr': '', 'exit_code': 0, 'step': 'run'}, {'status': 'COMPLETED'}

        self.requests = []
        return Runner('http://127.0.0.1:1', Path(self.scratch.name) / 'runs', limit=limit)

    def run_command(self, command, runner, timeout=60):
        """One command as the Enroot worker runs it (execute with a GpuChannel), answered by
        `runner.serve` as EnrootEnvironment does; the worker's result."""
        events_r, events_w = os.pipe()
        replies_r, replies_w = os.pipe()
        out = os.fdopen(events_w, 'w')
        channel = self.worker.GpuChannel(self.root, out=out, reply_fd=replies_r)
        env = {**os.environ, 'TIRX_GPU_REQUESTS': str(self.root / '.tirx/requests')}

        def controller():
            with os.fdopen(events_r, 'r') as events, os.fdopen(replies_w, 'w') as replies:
                for line in events:
                    event = json.loads(line)
                    response = asyncio.run(runner.serve(event))
                    replies.write(json.dumps({'method': 'gpu_response', 'id': event['id'], 'response': response}) + '\n')
                    replies.flush()

        import threading
        thread = threading.Thread(target=controller)
        thread.start()
        try:
            result = self.worker.execute(['bash', '-c', f'cd {self.root}\n{command}'], timeout=timeout, limit=64000,
                                         env=env, gpu=channel)
        finally:
            out.close()
            thread.join(30)
            os.close(replies_r)
        result['output'] = result['stdout'].decode() + result['stderr'].decode()
        return result

    def test_pipes_cd_and_chains_from_the_traces(self):
        runner = self.runner()
        (self.root / 'sub').mkdir()
        (self.root / 'sub/a.py').write_text('print(1)')
        result = self.run_command('cd sub && python3 ../.tirx/kcoral_python.py --send a.py -- a.py 2>&1 | tail -n 1 '
                                  '&& ls', runner)
        self.assertEqual(result['exit_code'], 0, result['output'])
        self.assertEqual(result['output'].split(), ["ran", "['a.py']", 'a.py'])
        # ncu with 2>&1 | tail, and nsys in cd ... | tail -15 && ls (the traces' shapes)
        (self.root / 'bench.py').write_text('print(2)')
        result = self.run_command('python3 /dev/null; python3 .tirx/kcoral_ncu.py --send bench.py -o prof/b.ncu-rep -k k '
                                  '-- python bench.py 2>&1 | tail -15', runner)
        self.assertIn('summary of the report:\n[0] k_kernel grid', result['output'])
        self.assertIn(f'report saved to {self.root}/prof/b.ncu-rep', result['output'])
        self.assertEqual((self.root / 'prof/b.ncu-rep').read_bytes(), b'REPORT')
        self.assertEqual((self.root / 'prof/b.ncu-rep.txt').read_text(), 'details text')
        self.assertEqual(self.requests[-1]['ncu_args'], ['-k', 'regex:^k'])
        result = self.run_command(f'cd {self.root} && python3 .tirx/kcoral_nsys.py --send bench.py -o b.nsys-rep '
                                  '-- bench.py | tail -15 && ls', runner)
        self.assertEqual(result['exit_code'], 0, result['output'])
        self.assertIn('b.nsys-rep\n', result['output'])
        self.assertEqual(runner.used, 1 + 2 + 2)

    def test_heredoc_then_tool_and_run_kernel_in_a_script(self):
        runner = self.runner()
        result = self.run_command("cat > t.py <<'EOF'\nprint(2)\nEOF\npython3 .tirx/kcoral_python.py --send t.py -- t.py",
                                  runner)
        self.assertIn("ran ['t.py']", result['output'])
        (self.root / 'k').mkdir()
        (self.root / 'k/kernel.py').write_text('k = 1')
        (self.root / 'k/helper.py').write_text('h = 1')
        (self.root / 'run.sh').write_text('cd k\npython3 ../.tirx/run_kernel.py kernel.py --fill 1 --save out.npz | head -n 2\n')
        result = self.run_command('bash run.sh', runner)
        self.assertEqual(result['exit_code'], 0, result['output'])
        self.assertIn('ran k once', result['output'])
        self.assertEqual(self.requests[-1]['files'], ['k/helper.py', 'k/kernel.py'])
        self.assertEqual(self.requests[-1]['args'][0], '/work/k/kernel.py')

    def test_a_loop_stops_at_the_episode_cap(self):
        runner = self.runner(limit=3)
        result = self.run_command("for i in 1 2 3 4 5; do python3 .tirx/kcoral_python.py -- -c 'print(1)' "
                                  "|| echo stopped $?; done", runner)
        self.assertEqual(runner.used, 3)
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(result['output'].count('not enough GPU runs left in this episode (0 of 3'), 2)
        self.assertEqual(result['output'].count('stopped 2'), 2)

    def test_background_jobs_run_one_at_a_time(self):
        runner = self.runner(delay=0.3)
        result = self.run_command("for i in 1 2 3; do python3 .tirx/kcoral_python.py -- -c 'print(1)' & done; wait",
                                  runner)
        self.assertEqual(result['output'].count('ran '), 3, result['output'])
        self.assertEqual(result['gpu_requests'], 3)

    def test_the_wall_clock_pauses_while_a_request_is_out(self):
        runner = self.runner(delay=3)
        result = self.run_command("python3 .tirx/kcoral_python.py -- -c 'print(1)'; echo after", runner, timeout=2)
        self.assertFalse(result['timed_out'], result['output'])
        self.assertIn('after', result['output'])
        self.assertGreaterEqual(result['gpu_paused_seconds'], 2.5)
        saved, self.worker.GPU_PAUSE_CAP = self.worker.GPU_PAUSE_CAP, 1
        try:  # the pause has a hard cap
            result = self.run_command("python3 .tirx/kcoral_python.py -- -c 'print(1)'; echo after", runner, timeout=2)
        finally:
            self.worker.GPU_PAUSE_CAP = saved
        self.assertTrue(result['timed_out'])

    def test_requests_are_untrusted(self):
        runner = self.runner()
        requests = self.root / '.tirx/requests'
        requests.mkdir(parents=True)
        os.symlink('/etc', requests / 'linked')  # never followed, never answered
        bad = requests / 'bad'
        bad.mkdir()
        (bad / 'request.json').write_text('[1]')
        (bad / 'inputs.tar').write_bytes(b'')
        forged = requests / 'forged'
        forged.mkdir()
        (forged / 'request.json').write_text(json.dumps({'tool': 'kcoral_ncu', 'argv': ['-o', '/etc/x', '--', 'a.py'],
                                                         'cwd': str(self.root)}))
        (forged / 'inputs.tar').write_bytes(b'')
        names = self.worker.gpu_request_names(self.root)
        result = self.run_command('sleep 0.1', runner)  # requests made before a command are not its own
        self.assertEqual((result['gpu_requests'], self.requests), (0, []))
        seen = set()
        found = self.worker.next_gpu_request(self.root, seen)
        self.assertEqual((found[0], found[1], found[3]), ('bad', None, 'request.json is not a JSON object'))
        found = self.worker.next_gpu_request(self.root, seen)
        self.assertEqual(found[0], 'forged')
        self.assertIsNone(self.worker.next_gpu_request(self.root, seen))
        self.assertIn('linked', names)
        event = {'request': found[1], 'inputs': ''}
        reply = asyncio.run(runner.serve(event))
        self.assertIn('outside', reply['output'])
        for request, expected in ((['nope'], 'not a JSON object'),
                                  ({'tool': 'other', 'argv': [], 'cwd': '/'}, 'unknown tool'),
                                  ({'tool': 'kcoral_python', 'argv': 'x', 'cwd': '/'}, 'list of strings'),
                                  ({'tool': 'kcoral_python', 'argv': [], 'cwd': 'rel'}, 'absolute path'),
                                  ({'tool': 'kcoral_python', 'argv': ['-e', 'HOME', '--', 'a.py'], 'cwd': '/'},
                                   'NAME=VALUE'),
                                  ({'tool': 'kcoral_python', 'argv': ['--', 'a.py'], 'cwd': '/'}, None)):
            reply = asyncio.run(runner.serve({'request': request, 'inputs': base64.b64encode(b'x' * 10).decode()
                                              if expected is None else ''}))
            if expected is None:
                self.assertIn('not a tar archive', reply['output'])
            else:
                self.assertIn(expected, reply['output'])
        self.assertEqual(runner.used, 0)

    def test_a_tool_waits_a_bounded_time(self):
        spec_path = self.root / '.tirx/gpu_channel.py'
        import importlib.util
        spec = importlib.util.spec_from_file_location('gpu_channel_test', spec_path)
        channel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(channel)
        started = time.monotonic()
        with self.assertRaises(channel.Unavailable):  # nobody serves: the tool explains, it does not hang
            channel.call({'tool': 'kcoral_python', 'argv': [], 'cwd': '/'}, root=self.root / 'r', accept_seconds=0.3)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(list((self.root / 'r').iterdir()), [])


FAKE_CUDA_H = r'''
typedef int CUresult;
#define CUDA_SUCCESS 0
#define CUDA_ERROR_NOT_FOUND 500
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef enum { CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8 } CUfunction_attribute;
typedef enum { CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4, CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE = 99 } CUlaunchAttributeID;
typedef union { struct { unsigned x, y, z; } clusterDim; int sharedMemoryMode; char pad[64]; } CUlaunchAttributeValue;
typedef struct { CUlaunchAttributeID id; CUlaunchAttributeValue value; } CUlaunchAttribute;
typedef struct {
  unsigned gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
  CUstream hStream; CUlaunchAttribute *attrs; unsigned numAttrs;
} CUlaunchConfig;
'''
# A stand-in driver: records what reaches it.
FAKE_DRIVER = r'''
#include "cuda.h"
const CUlaunchConfig *seen_config; CUlaunchConfig seen; CUlaunchAttribute seen_attrs[8]; CUfunction seen_function;
void **seen_params; int set_calls, set_value, set_attribute, set_result;
CUfunction set_function;
CUresult cuLaunchKernelEx(const CUlaunchConfig *c, CUfunction f, void **p, void **e) {
  seen_config = c; seen = *c; seen_function = f; seen_params = p;
  for (unsigned i = 0; i < c->numAttrs && i < 8; ++i) seen_attrs[i] = c->attrs[i];
  return 0;
}
CUresult cuFuncSetAttribute(CUfunction f, CUfunction_attribute a, int v) {
  set_calls++; set_function = f; set_attribute = a; set_value = v; return set_result;
}
'''


HARNESS = r'''
#include <stdio.h>
#include <stdlib.h>
#include "cuda.h"
extern const CUlaunchConfig *seen_config; extern CUlaunchConfig seen; extern CUlaunchAttribute seen_attrs[8];
extern int set_calls, set_value, set_attribute, set_result; extern CUfunction seen_function; extern void **seen_params;
int main(int argc, char **argv) {
  CUlaunchAttribute attrs[8]; unsigned n = 0;
  set_result = atoi(argv[1]);
  for (int i = 2; i < argc && n < 8; ++i, ++n) {
    if (argv[i][0] == 'c') {
      attrs[n].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
      sscanf(argv[i] + 2, "%u,%u,%u", &attrs[n].value.clusterDim.x, &attrs[n].value.clusterDim.y,
             &attrs[n].value.clusterDim.z);
    } else {
      attrs[n].id = CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE;
      attrs[n].value.sharedMemoryMode = atoi(argv[i] + 2);
    }
  }
  CUlaunchConfig c = {64, 2, 1, 256, 1, 1, 230400, (CUstream)0x1234, attrs, n};
  void *params[2] = {(void *)0x10, (void *)0x20};
  CUresult r = cuLaunchKernelEx(&c, (CUfunction)0xF00, params, 0);
  printf("{\"code\": %d, \"same\": %d, \"grid\": [%u, %u, %u], \"block\": [%u, %u, %u], \"smem\": %u, "
         "\"stream\": %lu, \"function\": %lu, \"params\": %d, \"set\": [%d, %d, %d], \"attrs\": [",
         r, seen_config == &c, seen.gridDimX, seen.gridDimY, seen.gridDimZ, seen.blockDimX, seen.blockDimY,
         seen.blockDimZ, seen.sharedMemBytes, (unsigned long)seen.hStream, (unsigned long)seen_function,
         seen_params == params, set_calls, set_attribute, set_value);
  for (unsigned i = 0; i < seen.numAttrs; ++i)
    printf("%s[%d, %u, %u, %u, %d]", i ? ", " : "", seen_attrs[i].id, seen_attrs[i].value.clusterDim.x,
           seen_attrs[i].value.clusterDim.y, seen_attrs[i].value.clusterDim.z, seen_attrs[i].value.sharedMemoryMode);
  printf("]}\n");
  return 0;
}
'''


class LaunchShimTest(unittest.TestCase):
    """run_kernel.LAUNCH_SHIM preloaded (LD_PRELOAD, as under the profiler) into a program linked to a
    stand-in driver: it moves only the shared-memory opt-in (sharedMemoryMode == 2) to the function
    attribute, with the launch's own byte count, and passes everything else (grid, block, bytes,
    stream, function, parameters, other attributes) through unchanged."""

    def setUp(self):
        import shutil
        compiler = shutil.which('cc') or shutil.which('gcc')
        if compiler is None:
            self.skipTest('no C compiler here')
        self.scratch = tempfile.TemporaryDirectory()
        root = self.root = Path(self.scratch.name)
        (root / 'cuda.h').write_text(FAKE_CUDA_H)
        (root / 'driver.c').write_text(FAKE_DRIVER)
        (root / 'harness.c').write_text(HARNESS)
        (root / 'shim.c').write_text(_module('run_kernel').LAUNCH_SHIM)
        for name in ('driver', 'shim'):
            subprocess.run([compiler, '-shared', '-fPIC', '-O2', f'-I{root}', str(root / f'{name}.c'),
                            '-o', str(root / f'lib{name}.so'), '-ldl'], check=True)
        subprocess.run([compiler, f'-I{root}', str(root / 'harness.c'), f'-L{root}', '-ldriver',
                        f'-Wl,-rpath,{root}', '-o', str(root / 'harness')], check=True)

    def tearDown(self):
        self.scratch.cleanup()

    def launch(self, *attributes, set_result=0, preload=True):
        env = {**os.environ, 'LD_PRELOAD': str(self.root / 'libshim.so')} if preload else dict(os.environ)
        done = subprocess.run([str(self.root / 'harness'), str(set_result), *attributes], capture_output=True,
                              text=True, env=env, check=True)
        return json.loads(done.stdout)

    def test_only_the_opt_in_moves(self):
        launch = self.launch('c:2,1,1', 'm:2')
        self.assertEqual((launch['code'], launch['grid'], launch['block'], launch['smem'], launch['stream'],
                          launch['function'], launch['params']),
                         (0, [64, 2, 1], [256, 1, 1], 230400, 0x1234, 0xF00, 1))
        self.assertEqual([a[:4] for a in launch['attrs']], [[4, 2, 1, 1]])  # the cluster dims pass through
        self.assertEqual(launch['set'], [1, 8, 230400])  # MAX_DYNAMIC_SHARED_SIZE_BYTES = the launch's own bytes

    def test_other_launches_are_untouched(self):
        for attributes in ((), ('c:2,1,1',), ('m:1',), ('m:3',), ('c:1,1,1', 'm:0')):
            launch, direct = self.launch(*attributes), self.launch(*attributes, preload=False)
            self.assertEqual(launch['same'], 1, attributes)  # the very same config reaches the driver
            self.assertEqual(launch['set'][0], 0, attributes)
            self.assertEqual(launch, direct, attributes)  # exactly what the program does without the shim

    def test_a_refused_attribute_leaves_the_launch_as_it_was(self):
        launch = self.launch('m:2', set_result=1)
        self.assertEqual((launch['same'], [a[0] for a in launch['attrs']]), (1, [99]))
        self.assertEqual(launch['code'], 0)


class ExpressionTest(unittest.TestCase):
    """--set, --expect and --show expressions see np, ml_dtypes and the parameters everywhere in the
    expression, also inside a lambda or comprehension, which see only the expression's globals."""

    def setUp(self):
        try:
            import ml_dtypes  # noqa: F401
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest('numpy or ml_dtypes is not installed here')
        self.run_kernel = _module('run_kernel')

    def test_names_are_visible_in_nested_scopes(self):
        evaluate = self.run_kernel.evaluate
        X = evaluate('np.arange(4)', {}, '--set X=')
        self.assertEqual(evaluate('[np.float32(v) * 2 for v in X]', {'X': X}, '--show'), [0, 2, 4, 6])
        self.assertEqual(evaluate('(lambda a: np.sum(a + X))(1)', {'X': X}, '--show'), 10)
        self.assertEqual(evaluate('list(map(lambda v: ml_dtypes.bfloat16(v), X))', {'X': X}, '--show'),
                         [0, 1, 2, 3])
        self.assertEqual(evaluate('len(X)', {'X': X}, '--show'), 4)

    def test_a_parameter_cannot_replace_the_builtins(self):
        self.assertEqual(self.run_kernel.evaluate('len([1, 2])', {'__builtins__': {}}, '--show'), 2)

    def test_errors_name_the_expression(self):
        with self.assertRaises(self.run_kernel.RunError) as caught:
            self.run_kernel.evaluate('[Y for v in range(2)]', {}, '--show')
        self.assertIn("NameError: name 'Y' is not defined", str(caught.exception))

if __name__ == '__main__':
    unittest.main()
