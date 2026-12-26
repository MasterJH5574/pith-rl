import argparse
import asyncio
import base64
import json
import os
import shlex
import subprocess
import sys
import time
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_help_says_gpu_waits_do_not_count_toward_the_command_limit(self):
        # Models read the 220 s per-command limit as covering the GPU tools and wrapped them in `timeout`.
        sentence = "Waiting for a GPU, and the run itself, do not count toward the sandbox's per-command time " \
                   "limit, but they do count toward a `timeout` you put around the command."
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / '.tirx'
            subprocess.run(run_tool.write_command(root=str(root)), shell=True, check=True)
            for tool in run_tool.TOOLS:
                done = subprocess.run(['python3', str(root / f'{tool}.py'), '--help'], capture_output=True, text=True)
                self.assertIn(sentence, ' '.join(done.stdout.split()), tool)
        self.assertIn(sentence, ' '.join(run_tool.SOURCE.read_text().split('"""')[1].split()))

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
        self.assertEqual(absolute(['k.py'], '/workspace'), ['/workspace/k.py'])
        self.assertEqual(absolute(['--ben', '--inp=x.npz', '--', 'k.py'], '/workspace/a'),
                         ['--bench', '--inputs=/workspace/a/x.npz', '/workspace/a/k.py'])
        self.assertEqual(absolute(['--s', 'k.py', '--entry'], '/workspace'), ['--s', '/workspace/k.py', '--entry'])

    def test_every_run_kernel_option_before_and_after_file(self):
        gpu_run, shim = self.gpu_run, self.gpu_run._shim()
        run_kernel = _module('run_kernel')
        given = {'--inputs': 'x.npz', '--save': 'o.npz', '--atol': '-1', '--rtol': '1e-3', '--reps': '5', '--fill': '-1',
                 '--stage': 'run'}
        actions = [action for action in run_kernel.command_line()._actions
                   if action.option_strings and action.option_strings[-1] != '--help']
        self.assertEqual(shim.RUN_KERNEL_VALUED, {action.option_strings[0] for action in actions
                                                  if action.nargs != 0 and action.help != argparse.SUPPRESS
                                                  or action.dest == 'reps'})
        for action in actions:
            option = action.option_strings[0]
            value = given.get(option, 'word')
            for words in ([option],) if action.nargs == 0 else ([option, value], [f'{option}={value}']):
                read = []
                for argv in ([*words, 'k.py'], ['k.py', *words]):
                    with self.subTest(argv=argv):
                        full = gpu_run.absolute_arguments(argv, '/workspace/a')
                        read.append(vars(gpu_run._options(full)))
                        self.assertEqual(read[-1]['file'], '/workspace/a/k.py')
                        self.assertEqual(vars(run_kernel.command_line().parse_args(full)), read[-1])
                        path = '/workspace/a/' + value if option in ('--inputs', '--save') else None
                        if path:
                            self.assertEqual(read[-1][action.dest], path)
                self.assertEqual(read[0], read[1])
        for option in ('--save', '--inputs'):  # without its value
            with self.assertRaisesRegex(ValueError, f'argument {option}: expected one argument'):
                gpu_run._options(gpu_run.absolute_arguments(['k.py', option, '--bench'], '/workspace'))
        with self.assertRaisesRegex(ValueError, 'the following arguments are required: file'):
            gpu_run._options(['--entry', 'k'])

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

    def program(self, request, directory):
        """[(function name, cpu_only)] of the runs of a tool request's program, its runs and its returns."""
        from unittest import mock
        runner = self.gpu_run.GpuRunner('http://127.0.0.1:1', directory)
        with mock.patch.object(runner, 'execute', return_value=({}, {})) as execute:
            runner.tool_request(request, b'tar')
        ops = execute.call_args.args[0].instructions
        functions = {op['id']: op for op in ops if op['op'] == 'get_function'}
        runs = [op for op in ops if op['op'] == 'run']
        placed = [(functions[run['fn']['$ref']]['name'], functions[run['fn']['$ref']].get('cpu_only', False))
                  for run in runs]
        self.assertTrue(all(f'\ndef {name}(' in runner.module for name, _ in placed), placed)
        return placed, runs, ops

    def test_sanitizer_and_iket_programs_compile_off_the_gpu(self):
        arguments = ['--', 'python', '/workspace/.tirx/run_kernel.py', 'k.py']
        with tempfile.TemporaryDirectory() as directory:
            for tool, name, prepare, rest in (
                    ('kcoral_compute_sanitizer', 'compute_sanitizer', 'prepare_sanitizer', [['log'], {'A': '1'}]),
                    ('kcoral_iket', 'iket', 'prepare_iket', [{'A': '1'}])):
                placed, runs, ops = self.program({'tool': tool, 'arguments': arguments, 'fetch': ['log'],
                                                  'env': {'A': '1'}, 'timeout': 300}, directory)
                self.assertEqual(placed, [(prepare, True), (name, False)])
                self.assertEqual(runs[0]['args'][2:], [arguments])
                self.assertEqual(runs[1]['args'][2:], [*rest, {'$ref': runs[0]['id']}])
                self.assertEqual(runs[0]['args'][1], runs[1]['args'][1])  # the same uploaded inputs
                self.assertEqual([(op['key'], op['value']) for op in ops if op['op'] == 'return'],
                                 [('run', {'$ref': runs[1]['id']})])

    def test_a_profile_is_rendered_off_the_gpu_after_its_capture_is_returned(self):
        with tempfile.TemporaryDirectory() as directory:
            for tool, key in (('kcoral_ncu', 'ncu_args'), ('kcoral_nsys', 'nsys_args')):
                placed, runs, ops = self.program({'tool': tool, key: [], 'application': ['python', 'a.py']}, directory)
                self.assertEqual(placed, [('prepare_profile', True), (tool.split('_')[1], False), ('render_profile', True)])
                self.assertEqual(runs[2]['args'][1], {'$ref': runs[0]['id']})  # the handle the capture filled
                # Nothing takes the lease again between the capture's return and the rendering.
                self.assertEqual(ops[-4:], [runs[1], {'op': 'return', 'key': 'run', 'value': {'$ref': runs[1]['id']}},
                                            runs[2], {'op': 'return', 'key': 'rendered', 'value': {'$ref': runs[2]['id']}}])

    def test_a_rendering_kcoral_stopped_leaves_the_capture(self):
        merge = self.gpu_run.rendered_outcome
        run = {'report': b'R', 'returncode': 0, 'tool_version': 'v'}
        done = {'status': 'COMPLETED', 'error': None}
        self.assertEqual(merge({'run': run, 'rendered': {'details': 'd', 'summary': 's'}}, done),
                         {**run, 'details': 'd', 'summary': 's'})
        for kind in ('gpu_access', 'unavailable'):
            service = {'status': 'FAILED', 'error': {'kind': kind, 'message': 'x', 'instruction_op': 'run'}}
            self.assertEqual(merge({'run': run}, service), run)
            self.assertEqual((service['status'], service['error'], service['render_error']['kind']),
                             ('COMPLETED', None, kind))
        # A GPU error, a failure before the capture's return, or one at another instruction fails the request.
        for results, error in (({'run': run}, {'kind': 'engine', 'instruction_op': 'run'}),
                               ({'run': run}, {'kind': 'runtime', 'instruction_op': 'run'}),
                               ({'run': run}, {'kind': 'gpu_access', 'instruction_op': 'return'}),
                               ({}, {'kind': 'gpu_access', 'instruction_op': 'run'})):
            service = {'status': 'FAILED', 'error': error}
            self.assertEqual(merge(results, service), results.get('run', {}))
            self.assertEqual((service['status'], service['error']), ('FAILED', error))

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
                self.assertEqual(len(runs), 3, tool)
                prepare, capture, _ = (functions[run['fn']['$ref']] for run in runs)
                self.assertEqual((prepare['name'], prepare.get('cpu_only')), ('prepare_profile', True))
                self.assertEqual((capture['name'], capture.get('cpu_only', False)), (tool.split('_')[1], False))
                self.assertEqual(runs[0]['args'][2:], [['python', 'a.py'], tool == 'kcoral_ncu'])
                # The capture gets the request's arguments and the prepared handle, by reference.
                self.assertEqual(runs[1]['args'][2:], [['--x'], ['python', 'a.py'], {'A': '1'}, {'$ref': runs[0]['id']}])
                self.assertEqual(runs[0]['args'][1], runs[1]['args'][1])  # the same uploaded inputs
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

ROW = '''    sm__cycles_elapsed.avg                                                          cycle     68904.39
'''
CHOSEN = f'''[29] python3.12@127.0.0.1
  gemm_swiglu_kernel (128, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 10.0
    Section: Command line profiler metrics
    ------------------------------------------------------------------------- ----------- ------------
    Metric Name                                                               Metric Unit Metric Value
    ------------------------------------------------------------------------- ----------- ------------
{ROW}    smsp__average_warps_issue_stalled_fixed_latency_per_issue_active.ratio                     (!) n/a
    ------------------------------------------------------------------------- ----------- ------------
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
        # SwiGLU episode 17's report of chosen metrics, whose summary said that no section was measured.
        chosen = runner._ncu_summary(CHOSEN)
        self.assertEqual(chosen, '[0] gemm_swiglu_kernel grid (128, 1, 1) block (128, 1, 1): sm__cycles_elapsed.avg '
                         '68904.39 cycle; smsp__average_warps_issue_stalled_fixed_latency_per_issue_active.ratio (!) n/a')
        many = CHOSEN.replace(ROW, ''.join(ROW.replace('elapsed.avg', f'elapse{n:02}.a') for n in range(20)))
        self.assertIn('; 9 more metrics in the text form', runner._ncu_summary(many))
        # Beside the default sections, the chosen metrics are added; another section alone is shown as it is.
        both = DETAILS.split('    OPT ')[0] + CHOSEN.split('\n', 2)[2]
        self.assertRegex(runner._ncu_summary(both), 'duration 25.25 us; .*; sm__cycles_elapsed.avg 68904.39 cycle')
        self.assertIn(': sm__cycles_elapsed.avg 68904.39 cycle',
                      runner._ncu_summary(CHOSEN.replace('Command line profiler metrics', 'Another Section')))
        self.assertTrue(runner._ncu_summary('\n'.join(CHOSEN.splitlines()[:2])).endswith(
            ': no table of metric values for this launch in the text form'))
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
            prepared = runner.prepare_profile({}, b'', ['python', 'a.py'], True)
            outcome = runner.ncu({}, b'', ['--set', 'full'], ['python', 'a.py'], {'X': '1'}, prepared)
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
                    mock.patch.object(runner, '_executable', return_value='/x/ncu'), \
                    mock.patch.object(runner, '_version', return_value='v'), \
                    mock.patch.object(runner, '_archive_files', return_value={'k.py': b''}):
                prepared = runner.prepare_profile({}, b'', ['python', 'run_kernel.py', 'k.py'], True)
                self.assertEqual(built.call_args.args[1:], ({'k.py': b''}, ['python', 'run_kernel.py', 'k.py']))
            self.assertEqual({k: v for k, v in prepared.items() if k != 'shim_seconds'},
                             {'program': argv, 'artifacts': str(compiled), 'failed': None, 'shim': b'ELF',
                              'tool_version': 'v'})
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
                    mock.patch.object(runner, '_version', unexpected):
                outcome = runner.ncu({}, b'', ['--set', 'full'], ['python', 'run_kernel.py', 'k.py'], {}, prepared)
                self.assertEqual(captured[-1][0][-4:], argv)
                self.assertEqual((captured[-1][1], captured[-1][2][runner.SHIM]), (str(compiled), b'ELF'))
                self.assertEqual(outcome['tool_version'], 'v')
                self.assertTrue(outcome['launch_shim'])
                self.assertFalse(compiled.exists())  # removed after the capture, as before
                compiled.mkdir()
                runner.nsys({}, b'', [], ['python', 'run_kernel.py', 'k.py'], {}, {**prepared, 'shim': None})
                self.assertEqual((captured[-1][0][-4:], captured[-1][1]), (argv, str(compiled)))
                self.assertNotIn(runner.SHIM, captured[-1][2])
                self.assertFalse(compiled.exists())
                # A compile that failed in the cpu_only run is the outcome, with no capture.
                failed = {'step': 'compile', 'returncode': 2, 'stdout': 'bad', 'stderr': ''}
                with mock.patch.object(runner, '_device_uuid', return_value='gpu'):
                    outcome = runner.ncu({}, b'', [], ['python', 'run_kernel.py', 'k.py'], {},
                                         {'program': None, 'artifacts': None, 'failed': failed, 'shim': None,
                                          'shim_seconds': 0.0})
                self.assertEqual((outcome['step'], outcome['report'], len(captured)), ('compile', None, 2))

    def test_the_report_is_rendered_after_the_capture(self):
        from unittest import mock
        runner = _module('remote_runner')
        handle = {'program': None, 'artifacts': None, 'failed': None, 'shim': None, 'shim_seconds': 0.0,
                  'tool_version': 'v'}
        box = mock.Mock()
        unexpected = mock.Mock(side_effect=AssertionError('rendered under the lease'))
        for kind, capture, text, summary, argument in (
                ('ncu', runner.ncu, DETAILS, runner._ncu_summary(DETAILS), '--import'),
                ('nsys', runner.nsys, NSYS_STATS, runner._nsys_summary(NSYS_STATS), 'stats')):
            with self.subTest(kind), mock.patch.object(runner, '_archive_files', return_value={}), \
                    mock.patch.object(runner, '_profiler', return_value=('/x/' + kind, ('/tree',))):
                def captured():
                    prepared = dict(handle)
                    with mock.patch.object(runner, '_launch', unexpected), mock.patch.object(
                            runner, '_tool_run', return_value={'returncode': 0, 'report': b'REPORT', 'stdout': ''}):
                        outcome = capture({}, b'', [], ['python', 'a.py'], {}, prepared)
                    self.assertEqual((outcome['report'], outcome['tool_version']), (b'REPORT', 'v'))
                    self.assertNotIn('details', outcome)
                    return prepared
                done = {'exit_code': 0, 'timed_out': False, 'stdout': text, 'stderr': ''}
                with mock.patch.object(runner, '_launch', return_value=(done, box)) as launch:
                    rendered = runner.render_profile({}, captured())
                self.assertEqual((rendered['details'], rendered['summary']), (text, summary))
                self.assertIs(launch.call_args.kwargs['gpu'], False)
                self.assertEqual(launch.call_args.kwargs['binds'], ('/tree',))
                self.assertEqual(launch.call_args.kwargs['program'][:2], ['/x/' + kind, argument])
                self.assertEqual(launch.call_args.args[1], {f'capture.{kind}-rep': b'REPORT'})
                # A rendering that times out, fails or raises returns no text form, and never raises.
                for result in ({'return_value': ({**done, 'exit_code': None, 'timed_out': True}, box)},
                               {'return_value': ({**done, 'exit_code': 1}, box)},
                               {'side_effect': OSError('No space left on device')}):
                    with mock.patch.object(runner, '_launch', **result):
                        rendered = runner.render_profile({}, captured())
                    self.assertFalse({'details', 'summary'} & set(rendered))
                    self.assertIn('render_error', rendered)
        self.assertFalse({'details', 'render_error'} & set(runner.render_profile({}, dict(handle))))  # no report

    def test_an_oversized_ncu_report_is_rendered_but_not_returned(self):
        from unittest import mock
        runner = _module('remote_runner')
        runner.REPORT_LIMIT = 4
        prepared = {'program': None, 'artifacts': None, 'failed': None, 'shim': None, 'shim_seconds': 0.0,
                    'tool_version': 'v'}
        with mock.patch.object(runner, '_archive_files', return_value={}), \
                mock.patch.object(runner, '_executable', return_value='/x/ncu'), \
                mock.patch.object(runner, '_tool_run', return_value={'returncode': 0, 'report': b'REPORT'}):
            outcome = runner.ncu({}, b'', [], ['python', 'a.py'], {}, prepared)
        self.assertIsNone(outcome['report'])
        self.assertIn('the report exceeds', outcome['report_error'])
        self.assertEqual(prepared['render']['report'], b'REPORT')

    def test_the_version_is_asked_without_the_gpu(self):
        from unittest import mock
        runner = _module('remote_runner')
        done = {'exit_code': 0, 'timed_out': False, 'stdout': 'NVIDIA (R) Nsight\nVersion 1\n', 'stderr': ''}
        with mock.patch.object(runner, '_launch', return_value=(done, mock.Mock())) as launch:
            self.assertEqual(runner._version({}, '/x/ncu'), 'NVIDIA (R) Nsight Version 1')
        self.assertIs(launch.call_args.kwargs['gpu'], False)
        with mock.patch.object(runner, '_launch', side_effect=OSError('x')):
            self.assertEqual(runner._version({}, '/x/ncu'), 'unknown (OSError)')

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

    def test_file_after_the_options_of_a_run(self):
        (self.root / 'a').mkdir()
        (self.root / 'a/k.py').write_text('kernel = 1\n')
        runner = self.runner()
        for words in (['--entry', 'k', '--sho', '1 + 1', '--save', 'o.npz', 'k.py'],
                      ['--profile', '--save=o.npz', 'k.py']):
            result = self.run_command('cd a && python3 ../.tirx/run_kernel.py ' + shlex.join(words), runner)
            self.assertIn('ran k once', result['output'])
            self.assertEqual(self.requests[-1]['files'], ['a/k.py'])
        self.assertEqual(runner.used, 1 + 2)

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

    def test_every_run_sets_the_earlier_runs_output_aside(self):
        output, previous = self.root / 'run-output.npz', self.root / 'run-output.previous.npz'
        tool = self.root / '.tirx/run_kernel.py'
        tool.chmod(0o644)
        tool.write_text(tool.read_text().replace("DEFAULT_SAVE = '/workspace/", f"DEFAULT_SAVE = '{self.root}/"))
        (self.root / 'kernel.py').write_text('k = 1')
        runner, completed = self.runner(limit=4), {'status': 'COMPLETED'}
        ran = {'stdout': 'ran k once\n', 'stderr': '', 'exit_code': 0, 'step': 'run'}
        failed = {'stdout': '', 'stderr': 'no such name\n', 'exit_code': 3, 'step': 'compile'}

        def answered(*answer):
            def request(files, args, stem):
                if answer[0] is None:
                    raise OSError('refused')
                return dict(answer[0]), completed
            return mock.patch.object(runner, 'request', request)
        with mock.patch.object(self.gpu_run.RUN_KERNEL, 'DEFAULT_SAVE', str(output)):
            for name, answer, flags, limit, files in (
                    ('saves', {**ran, 'arrays': base64.b64encode(b'new').decode()}, '', 4, (b'new', b'last')),
                    ('saves nothing', ran, '', 4, (None, b'last')), ('does not compile', failed, '', 4, (None, b'last')),
                    ('unavailable', {'step': 'unavailable', 'error': 'x'}, '', 4, (None, b'last')),
                    ('unreachable', None, '', 4, (None, b'last')), ('no runs left', ran, '', 0, (None, b'last')),
                    ('mistyped', ran, '--fil 1 --typo', 4, (None, b'last'))):
                output.write_bytes(b'last')
                previous.write_bytes(b'before')
                runner.limit = limit
                with self.subTest(name), answered(answer):
                    result = self.run_command(f'python3 .tirx/run_kernel.py kernel.py {flags}', runner)
                    self.assertEqual(tuple(path.read_bytes() if path.exists() else None for path in (output, previous)), files,
                                     result['output'])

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

    def test_other_forms_of_profiler_and_sanitizer_options_from_real_episodes(self):
        from examples.tirx_agent import gpu_run
        run = ['python', '/workspace/.tirx/run_kernel.py', 'kernel.py', '--fill', '1']

        def ncu(*options, application=run):
            request = gpu_run.harness_request('kcoral_ncu', ['-o', 'p.ncu-rep', '-f', *options, '--', *application],
                                              '/workspace')
            self.assertIsInstance(request, dict, request)
            return request['ncu_args'], request['application'], request['notes']

        names = ['gpu__time_duration.sum', 'sm__cycles_elapsed.avg']
        joined = ['--metrics', ','.join(names)]
        self.assertEqual(ncu('-e', names[0], '-e', names[1]), (joined, run, [
            'kcoral_ncu: the metrics given with -e were passed as --metrics NAME,NAME; -e sets an environment variable.']))
        stalled = 'smsp__average_warps_issue_stalled_*'
        self.assertEqual(ncu('-e', names[0], '-e', stalled)[0], ['--metrics', f'{names[0]},{stalled}'])
        self.assertEqual(ncu('--metrics', names[0], '--metrics', names[1]), (joined, run, [
            'kcoral_ncu: the --metrics options were joined into one, --metrics NAME,NAME; ncu takes it once.']))
        self.assertEqual(ncu('--launch-count', '1', '-m', ','.join(names)), (['--launch-count', '1', *joined], run, [
            'kcoral_ncu: the metrics given with -m were passed as --metrics NAME,NAME; ncu has no -m.']))
        self.assertEqual(ncu('-c', '1', '-s', 'SpeedOfLight', '-s', 'Occupancy'), (
            ['-c', '1', '--section', 'SpeedOfLight', '--section', 'Occupancy'], run,
            ["kcoral_ncu: -s was read as --section for SpeedOfLight, Occupancy; ncu's -s is --launch-skip."]))
        self.assertEqual(ncu(application=[*run, '--', '--set', 'full']), (['--set', 'full'], run, [
            "kcoral_ncu: the ncu options after the application were applied: --set full. Put them before '--'."]))
        # The forms ncu takes stay as given, without a note, and so does what cannot be placed.
        for options in (['-s', '2', '-c', '1'], ['--metrics', joined[1]], ['--metrics', 'group:x,y'], ['-m', 'full']):
            self.assertEqual(ncu(*options), (options, run, []))
        for application in (['python', 'a.py', '--', '--set', 'full'], [*run, '--', '--bogus', 'full'],
                            [*run, '--', '-e', 'A=1']):
            self.assertEqual(ncu(application=application), ([], application, []))
        request = gpu_run.harness_request('kcoral_ncu', ['-o', 'p', '-e', 'a__b=1', '-e', 'A=x.y', '--', *run], '/workspace')
        self.assertEqual((request['ncu_args'], request['env'], request['notes']), ([], {'a__b': '1', 'A': 'x.y'}, []))
        self.assertIn('give the variable as NAME=VALUE',
                      gpu_run.harness_request('kcoral_ncu', ['-o', 'p', '-e', 'a__b', '--', *run], '/workspace'))

        def sanitizer(*arguments):
            request = gpu_run.harness_request('kcoral_compute_sanitizer', ['--', *arguments], '/workspace')
            return request['arguments'], request['notes']

        options = ['--tool', 'memcheck', '--error-exitcode', '9']
        self.assertEqual(sanitizer(*options, '/work/san_all.py', '--n', '3'), (
            [*options, 'python', '/work/san_all.py', '--n', '3'],
            ['kcoral_compute_sanitizer: the application was run as `python /work/san_all.py`.']))
        for given in ([*options, 'python', '/work/san_all.py'], ['--log-file', 'x.py', 'python', 'a.py'],
                      [*options, './app'], ['--bogus', 'a.py'], ['--help']):
            self.assertEqual(sanitizer(*given), (given, []))

    def test_the_controllers_environment_never_reaches_a_request(self):
        from examples.tirx_agent import gpu_run
        # Wherever the option stands: the shim moves a profiler's options after '--' before it.
        app = ['--', 'python', 'a.py']
        with mock.patch.dict('os.environ', {'CONTROLLER_ONLY': 'secret'}):
            for tool, argv in (('kcoral_python', ['-e', 'CONTROLLER_ONLY', '--', 'a.py']),
                               ('kcoral_python', ['-eCONTROLLER_ONLY', '--', 'a.py']),
                               ('kcoral_ncu', ['-o', 'r', '--env=CONTROLLER_ONLY', *app]),
                               ('kcoral_ncu', ['-o', 'r', '-fe', 'CONTROLLER_ONLY', *app]),
                               ('kcoral_ncu', ['-o', 'r', '--', 'ncu', '-e', 'CONTROLLER_ONLY', *app[1:]]),
                               ('kcoral_nsys', ['-o', 'r', '--', 'nsys', 'profile', '-e', 'CONTROLLER_ONLY', *app[1:]]),
                               ('kcoral_compute_sanitizer', ['-e', 'CONTROLLER_ONLY', *app])):
                with self.subTest(argv=argv):
                    refused = gpu_run.harness_request(tool, argv, '/workspace')
                    self.assertIsInstance(refused, str)
                    self.assertIn('-e CONTROLLER_ONLY: give the variable as NAME=VALUE', refused)
                    self.assertNotIn('secret', refused)
            request = gpu_run.harness_request('kcoral_ncu', ['-o', 'r', '-e', 'A=1', *app], '/workspace')
            self.assertEqual(request['env'], {'A': '1'})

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
  CUlaunchAttribute attrs[8] = {{0}}; unsigned n = 0;  /* all of a value is printed, also what its kind leaves unset */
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


class CancelTest(unittest.TestCase):
    """A GPU tool stopped by the model's own `timeout` (r ep7 t119, ep11 t130; xl ep1 t75, ep16 t79): the
    shim withdraws its request, the worker passes the withdrawal on, and the controller (the real
    EnrootEnvironment._answer and GpuRunner.execute, the judge replaced) drops a request still waiting for
    a slot, uncounted. One already sent runs, counts, and its output lands in the request's result.txt,
    which the stopped tool names. While it waits the tool says the wait is not counted against the
    command's limit, and its place in the slot queue."""

    def setUp(self):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:  # the controller environment (kcoral) is not installed here
            self.skipTest(str(error))
        from examples.tirx_agent import enroot_worker, kcoral_evaluator
        self.gpu_run, self.worker, self.evaluator = gpu_run, enroot_worker, kcoral_evaluator
        self.scratch = tempfile.TemporaryDirectory()
        self.root = Path(self.scratch.name) / 'workspace'
        self.root.mkdir()
        self.runtime = Path(self.scratch.name) / 'runtime'
        self.runtime.mkdir()
        subprocess.run(run_tool.write_command(root=str(self.root / '.tirx')), shell=True, check=True)
        self.saved_workspace = gpu_run.WORKSPACE
        gpu_run.WORKSPACE = str(self.root)
        self.held = []

    def tearDown(self):
        for handle in self.held:
            handle.close()
        self.gpu_run.WORKSPACE = self.saved_workspace
        self.scratch.cleanup()

    def hold_every_slot(self):
        import fcntl
        for index in range(self.evaluator.KCORAL_MAX_IN_FLIGHT):
            handle = open(self.runtime / f'kcoral-slot-{index}.lock', 'a')
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.held.append(handle)

    def runner(self, seconds_on_gpu=0.0):
        import contextlib
        import dataclasses
        from unittest import mock
        gpu_run, test = self.gpu_run, self
        self.submitted = []

        @dataclasses.dataclass
        class Result:
            results: dict
            status: str = 'COMPLETED'
            queue_ms: float = 0.0
            lease_wait_ms: float = 0.0

        def execute_or_busy(client, program, timeout_seconds, timing=None):
            test.submitted.append(time.time())
            time.sleep(seconds_on_gpu)
            return Result({'run': {'stdout': 'ran on the GPU\n', 'stderr': '', 'returncode': 0, 'files': {},
                                   'missing': []}})

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class Runner(gpu_run.GpuRunner):
            def tool_request(self, request, archive):
                return self.execute(None, 60, 5.0)

        for patch in (mock.patch.object(gpu_run, 'check_judge', return_value={}),
                      mock.patch.object(gpu_run, 'execute_or_busy', execute_or_busy),
                      mock.patch('kcoral.client.Client', Client),
                      mock.patch.dict(os.environ, {'TIRX_RL_RUNTIME': str(self.runtime)})):
            patch.start()
            self.addCleanup(patch.stop)
        return Runner('http://127.0.0.1:1', Path(self.scratch.name) / 'runs', limit=40)

    def run_command(self, command, runner, timeout=60):
        """One command as the Enroot worker runs it, answered by EnrootEnvironment._answer with
        runner.serve in an event loop of its own; the worker's result."""
        import threading
        import types
        from examples.tirx_agent.enroot_environment import EnrootEnvironment
        events_r, events_w = os.pipe()
        replies_r, replies_w = os.pipe()
        out = os.fdopen(events_w, 'w')
        channel = self.worker.GpuChannel(self.root, out=out, reply_fd=replies_r)
        env = {**os.environ, 'TIRX_GPU_REQUESTS': str(self.root / '.tirx/requests'), 'TIRX_GPU_CANCEL_SECONDS': '1'}

        async def controller():
            loop = asyncio.get_running_loop()
            reader = asyncio.StreamReader()
            await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(events_r, 'rb'))
            transport, protocol = await loop.connect_write_pipe(
                lambda: asyncio.StreamReaderProtocol(asyncio.StreamReader()), os.fdopen(replies_w, 'wb'))
            sandbox = EnrootEnvironment.__new__(EnrootEnvironment)
            sandbox.proc = types.SimpleNamespace(stdout=reader, returncode=None,
                                                 stdin=asyncio.StreamWriter(transport, protocol, None, loop))
            while True:
                pending, sandbox._pending_line = getattr(sandbox, '_pending_line', None), None
                line = await (pending if pending is not None else reader.readline())
                if not line:
                    break
                await sandbox._answer(json.loads(line), runner.serve)
            transport.close()

        thread = threading.Thread(target=lambda: asyncio.run(controller()))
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

    def test_the_waiting_tool_says_when_the_service_does_not_answer(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('gpu_channel_text',
            Path(__file__).resolve().parents[2] / 'setup/tirx-b200/kcoral_tools/shims/gpu_channel.py')
        channel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(channel)
        lines, shown = [], None
        with mock.patch.object(channel, '_show_wait', lines.append):
            for status in ({'state': 'queued', 'position': 2}, {'state': 'unanswered', 'tries': 3}, {'state': 'unanswered', 'tries': 3},
                           {'state': 'other'}, {'state': 'unanswered', 'tries': 6}, {'state': 'answers'}):
                (self.root / 'status.json').write_text(json.dumps(status))
                shown = channel._status(self.root, 'run_kernel', shown)
        failed = '[run_kernel: the GPU service does not answer or takes no requests: {} tries in a row have failed so far]'
        self.assertEqual(lines, ['[run_kernel: queued for a GPU slot, position 2]', failed.format(3), failed.format(6),
                                 '[run_kernel: the GPU service takes requests again; waiting for a GPU]'])

    def test_a_request_stopped_while_it_waits_for_a_slot_is_withdrawn(self):
        runner = self.runner()
        self.hold_every_slot()
        result = self.run_command("export TIRX_GPU_COMMAND_PID=$$; timeout 2 python3 .tirx/kcoral_python.py -- "
                                  "-c 'print(1)'; echo rc=$?", runner)
        output = result['output']
        # Before the run's own output, which is on stdout too: a command's stderr is shown after all of it.
        self.assertTrue(result['stdout'].startswith(b'[kcoral_python: waiting for a GPU]\n'), result['stdout'])
        self.assertIn('[kcoral_python: queued for a GPU slot, position 1]', output)
        self.assertIn('kcoral_python: stopped by SIGTERM before the run reached the GPU; nothing ran and the run '
                      'was not counted.', output)
        self.assertIn('rc=124', output)
        self.assertEqual((runner.used, self.submitted), (0, []))
        self.assertEqual(list((self.root / '.tirx/requests').iterdir()), [])
        record = json.loads(next((Path(self.scratch.name) / 'runs').glob('gpu-run-*.json')).read_text())
        self.assertTrue(record['cancelled'])
        # Nothing of ours is left in the queue, and the next request runs as usual.
        self.assertEqual([t for t in os.listdir(self.runtime / 'kcoral-tickets') if not t.startswith('.')], [])
        for handle in self.held:
            handle.close()
        self.held = []
        result = self.run_command("python3 .tirx/kcoral_python.py -- -c 'print(1)'", runner)
        self.assertIn('ran on the GPU', result['output'])
        self.assertEqual(runner.used, 1)

    def test_a_request_that_was_sent_and_lost_may_have_run(self):
        from unittest import mock
        runner, evaluator = self.runner(), self.evaluator

        def lost(client, program, timeout_seconds, timing=None):
            self.submitted.append(time.time())
            raise evaluator.EvaluationInfrastructureError(evaluator.JUDGE_DISCONNECTED)
        tool = "python3 .tirx/kcoral_python.py -- -c 'print(1)'; echo rc=$?"
        with mock.patch.object(self.gpu_run, 'execute_or_busy', lost), \
                mock.patch.object(self.gpu_run, 'judge_ready', return_value=False):
            stopped = self.run_command('timeout 2 ' + tool, runner)['output']
            with mock.patch.object(self.gpu_run, 'judge_wait_seconds', return_value=0), \
                    mock.patch.object(self.gpu_run, 'RETRY_SECONDS', .01):
                ended = self.run_command(tool, runner)['output']
        self.assertIn('kcoral_python: stopped by SIGTERM after the connection to the GPU service was lost. It is not known '
                      'whether the run took place; it gave no result and was not counted.', stopped)
        self.assertIn('rc=124', stopped)
        self.assertIn('kcoral_python: the GPU service was unavailable (kcoral connection lost before a response; retry); the request '
                      'had been sent, so it is not known whether it ran. It gave no result and the run was not counted. Try again '
                      'later.', ended)
        self.assertNotIn('nothing ran', stopped + ended)
        self.assertEqual((runner.used, len(self.submitted)), (0, 2))

    def test_the_wait_lines_stay_out_of_a_pipe_or_file_of_the_command(self):
        result = self.run_command("export TIRX_GPU_COMMAND_PID=$$; python3 .tirx/kcoral_python.py -- -c 'print(1)' > o; "
                                  "python3 .tirx/kcoral_python.py -- -c 'print(1)' | head -n 2; echo; cat o", self.runner())
        wait = '[kcoral_python: waiting for a GPU]\n'
        out = [f'[GPU runs used: {n} of 40; {40 - n} left]\nran on the GPU\n' for n in (1, 2)]
        self.assertEqual((result['stdout'].decode().replace('\n\n', '\n'), result['stderr']),
                         (wait * 2 + out[1] + out[0], b''))

    def test_a_request_already_sent_runs_counts_and_leaves_its_output(self):
        runner = self.runner(seconds_on_gpu=3.0)
        result = self.run_command("timeout 1 python3 .tirx/kcoral_python.py -- -c 'print(1)'; echo rc=$?", runner)
        output = result['output']
        self.assertIn('rc=124', output)
        self.assertEqual((runner.used, len(self.submitted)), (1, 1))
        [directory] = list((self.root / '.tirx/requests').iterdir())
        self.assertIn(f'kcoral_python: stopped by SIGTERM after the run was sent to the GPU. The run continues and '
                      f'counts; its output will be written to {directory}/result.txt', output)
        text = (directory / 'result.txt').read_text()
        self.assertIn('[GPU runs used: 1 of 40; 39 left]', text)
        self.assertIn('ran on the GPU', text)

    def test_the_worker_never_forwards_a_request_withdrawn_before_it_was_taken(self):
        import io
        requests = self.root / '.tirx/requests'
        requests.mkdir()
        channel = self.worker.GpuChannel(self.root, out=io.StringIO(), reply_fd=0)
        directory = requests / '1-abc'
        directory.mkdir()
        (directory / 'request.json').write_text(json.dumps({'tool': 'kcoral_python', 'argv': [], 'cwd': '/'}))
        (directory / 'inputs.tar').write_bytes(b'')
        (directory / 'cancel').write_text('')
        channel.poll()
        self.assertEqual((channel.out.getvalue(), channel.outstanding, channel.count), ('', None, 0))
        self.assertTrue(json.loads((directory / 'response.json').read_text())['cancelled'])

    def test_result_text_names_files_that_were_not_saved(self):
        text = self.worker.result_text({'output': 'kcoral_ncu: summary', 'files': [{'path': '/workspace/p.ncu-rep'}]})
        self.assertEqual(text, 'kcoral_ncu: summary\nNot saved, because the command was stopped before this result '
                               'arrived: /workspace/p.ncu-rep\n')


class LimitTest(unittest.TestCase):
    """A script that a limit of a GPU run ends keeps what it printed, and the tool says which limit it was and
    that the queue is not it (a gemm_swiglu episode ran into the CPU-time limit nine times and read each,
    without output and with the queue lines last, as a queue problem)."""

    def tool(self, outcome, tool='kcoral_python'):
        import asyncio
        from unittest import mock
        from .gpu_run import GpuRunner
        with tempfile.TemporaryDirectory() as directory:
            runner = GpuRunner('http://judge', directory)
            done = ({'files': {}, 'missing': [], 'stderr': '', **outcome}, {'status': 'COMPLETED'})
            with mock.patch.object(runner, 'tool_request', return_value=done):
                result, _ = asyncio.run(runner._tool(tool, ['--', 'a.py'], {'tool': tool, 'export': '/workspace/p'}, b''))
        return result['exit_code'], result['output']

    def test_each_limit_is_named(self):
        from . import gpu_run
        runner = _module('remote_runner')
        self.assertEqual((gpu_run.RUN_SECONDS, gpu_run.CPU_SECONDS, gpu_run.CPU_KILL_SECONDS),
                         (runner.RUN_SECONDS, runner.CPU_SECONDS, runner.CPU_KILL_SECONDS))
        self.assertIn(f'or {runner.COMPILE_SECONDS} s of wall-clock time', gpu_run.COMPILE_STOPPED)
        head = '[GPU runs used: 1 of 40; 39 left]\n'
        self.assertEqual(self.tool({'stdout': 'step 1\n', 'returncode': 152, 'timed_out': False}), (
            152, head + 'step 1\nkcoral_python: exit 152: the script itself used 90 s of CPU time, the full limit of '
            'one process in a GPU run, and was stopped. CPU time adds up all threads and includes the imports and any '
            'thread that spins while it waits for the GPU. Time in the queue is not counted. The output above is what '
            'it had printed by then.'))
        self.assertEqual(self.tool({'stdout': '', 'returncode': 124, 'timed_out': True}), (
            124, head + 'kcoral_python: exit 124: the script itself ran for 90 s, the full time limit of a GPU run '
            '(wall-clock time on the GPU machine), and was stopped. Time in the queue is not counted. It had printed '
            'nothing by then.'))
        code, text = self.tool({'stdout': '', 'returncode': -9, 'timed_out': False, 'wall_seconds': 41.2})
        self.assertEqual(code, 137)
        self.assertIn('exit 137: the script was killed (SIGKILL) after 41 s. A GPU run is limited to 90 s of '
                      'wall-clock time and 90 s of CPU time per process', text)
        self.assertIn('exit 124: the tool with the program it ran itself ran',
                      self.tool({'stdout': '', 'returncode': 124, 'timed_out': True}, 'kcoral_compute_sanitizer')[1])
        self.assertNotIn('exit', self.tool({'stdout': 'x', 'returncode': 1, 'timed_out': False})[1])

    def test_a_stopped_compile_does_not_read_as_a_hung_kernel(self):
        import types
        from .gpu_run import GpuRunner
        start = ('the compile was stopped at its time limit (90 s of CPU time or 120 s of wall-clock time); the '
                 'kernel was not launched. This says nothing about whether the kernel is correct. ')
        text = (start + "evaluate compiles the task's kernel, once its CPU checks have passed, with a longer limit: at "
                'least 600 s of CPU time. Time in the queue is not counted.')
        for end in ({'exit_code': 152}, {'exit_code': None, 'timed_out': True}):
            shown, code = GpuRunner.describe(types.SimpleNamespace(limit=40), {'step': 'compile', 'stdout': '', **end},
                                             {'status': 'COMPLETED'}, 1)
            self.assertEqual((shown.split('\n', 1)[1], code), ('run_kernel: ' + text, 1))
            for entry in (['--entry', 'probe'], ['--entry=probe']):  # a test kernel, which evaluate does not compile
                shown, _ = GpuRunner.describe(types.SimpleNamespace(limit=40), {'step': 'compile', 'stdout': '', **end},
                                              {'status': 'COMPLETED'}, 1, ['probe.py', *entry])
                self.assertEqual(shown.split('\n', 1)[1], 'run_kernel: ' + start + 'Time in the queue is not counted.')
        self.assertIn('kcoral_compute_sanitizer: ' + text, self.tool(
            {'step': 'compile', 'stdout': '', 'returncode': 152, 'timed_out': False}, 'kcoral_compute_sanitizer')[1])

    def test_the_first_device_error_of_the_sanitizer_is_shown(self):
        # Causal prefill episode 4, turns 99-104: 32 device errors, then more host text than the shown end holds.
        block = ('========= Unknown Error\n=========     at micro_kernel+0x530\n=========     by thread ({lane},0,0) in block '
                 '(0,0,0)\n=========     Saved host backtrace up to driver entry point at kernel launch time\n'
                 '=========         Host Frame: tvm::runtime [0x59574] in libtvm_runtime_cuda.so\n=========\n')
        shared = ('========= Invalid __shared__ read of size 4 bytes\n=========     at k_kernel+0x1ff0\n=========     by thread '
                  '(0,0,0) in block (27,0,0)\n=========     Access to 0x99fff7c0 is out of bounds\n=========     Saved host '
                  'backtrace up to driver entry point at kernel launch time\n')
        api = ('========= Program hit cudaErrorLaunchFailure (error 719) due to "unspecified launch failure" on CUDA API call '
               'to cudaStreamSynchronize.\n=========     Saved host backtrace up to driver entry point at error\n')
        scan = _module('remote_runner')._device_errors
        launch = ''.join(block.format(lane=lane) for lane in range(32))
        found = scan((launch + api * 900).encode())
        self.assertEqual(found['device_errors'], {'kind': 'Unknown Error', 'at': 'micro_kernel+0x530', 'more': [], 'total': 32, 'unprinted': 0,
                                                  'by': 'thread (0,0,0) in block (0,0,0)', 'same': 32, 'threads': 32})
        shown = self.tool({'stdout': (launch + api * 900)[-65536:], 'returncode': 1, 'timed_out': False, **found},
                          'kcoral_compute_sanitizer')[1]
        text = ('kcoral_compute_sanitizer: the first device error in its output: Unknown Error at micro_kernel+0x530, by thread '
                '(0,0,0) in block (0,0,0). It printed this error at this place 32 times, for 32 threads; device errors printed: '
                '32. The kernel is compiled without line information, so the place is a byte of the machine code, not a line of '
                'the file.')
        self.assertLess(shown.index(text), shown.index('========= Program hit'))
        shown = self.tool({'stdout': shared, 'returncode': 1, 'timed_out': False, **scan((shared + launch).encode())},
                          'kcoral_compute_sanitizer')[1]
        self.assertIn('Invalid __shared__ read of size 4 bytes at k_kernel+0x1ff0, by thread (0,0,0) in block (27,0,0); Access to '
                      '0x99fff7c0 is out of bounds. It printed this error at this place 1 time, for 1 thread; device errors '
                      'printed: 33. The kernel', shown)
        # A run of 251 errors: the sanitizer prints the first 100.
        limited = launch + ('========= ERROR SUMMARY: 251 errors\n========= ERROR SUMMARY: 151 errors were not printed. Use '
                            '--print-limit option to adjust the number of printed errors\n')
        shown = self.tool({'stdout': limited, 'returncode': 1, 'timed_out': False, **scan(limited.encode())},
                          'kcoral_compute_sanitizer')[1]
        self.assertIn('device errors printed: 32. It reached its print limit: 151 more errors were not printed. The kernel', shown)
        self.assertEqual(scan(api.encode()), {})
        self.assertEqual(scan(b'========= ERROR SUMMARY: 0 errors\n'), {})

    def test_a_simulator_error_reads_as_in_numsim(self):
        import types
        error = type('NumSimExecutionError', (RuntimeError,), {})('raw text')
        checks = types.SimpleNamespace(simulator_error=lambda text, error, kernel: f'stopped at kernel.py:1 `{kernel.source}`\n' + text,
                                       checked_kernel=lambda source, path: types.SimpleNamespace(source=source, file=Path(path).name),
                                       file_named=lambda text, file: text.replace('kernel.py', file))
        with mock.patch.dict(sys.modules, {'harness_check': checks}), tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'x.py'
            path.write_text('a = 1')
            self.assertEqual(_module('run_kernel').explained(error, path), 'stopped at x.py:1 `a = 1`\nraw text')
        with mock.patch.dict(sys.modules, {'harness_check': None}):  # the GPU side
            self.assertIs(_module('run_kernel').explained(error, 'x.py'), error)

    def test_a_stopped_compile_says_where_it_was(self):
        # Causal prefill episodes 3, 7, 8, 11 and 14: the limit without a place, some at an unpacking that never ends.
        import types
        from .gpu_run import GpuRunner
        note = 'run_kernel: compile: loading p.py, which traces its kernels, had taken {} s and was at p.py:{} `g(*b)`\n'
        place = ' At its last report, loading p.py, which traces its kernels, had taken 80 s and was at p.py:9 `g(*b)`.'
        notes = note.format(10, 3) + note.format(80, 9)
        describe = lambda outcome: GpuRunner.describe(types.SimpleNamespace(limit=40), {'step': 'compile', **outcome},  # noqa: E731
                                                      {'status': 'COMPLETED'}, 1)[0]
        for end in ({'exit_code': 152}, {'exit_code': None, 'timed_out': True}):
            shown = describe({'stdout': '', 'stderr': notes, **end})
            self.assertTrue(shown.endswith('Time in the queue is not counted.' + place), shown)
            self.assertNotIn('10 s', shown)
        shown = describe({'stdout': 'run_kernel: k did not compile', 'stderr': notes, 'exit_code': 3})
        self.assertNotIn('run_kernel: compile:', shown)
        self.assertNotIn('stderr', shown)
        self.assertIn(place, self.tool({'step': 'compile', 'stdout': '', 'stderr': notes, 'returncode': 152,
                                        'timed_out': False}, 'kcoral_compute_sanitizer')[1])

    def test_the_compile_notes_the_line_a_slow_load_has_reached(self):
        code = """
import sys
sys.path.insert(0, {directory!r})
import run_kernel as r
r.LOADING_SECONDS = 0.3
def load(path, entry=None):
    exec(compile(open(path).read(), path, 'exec'), {{}})
    return 'k', None
r.load = load
print(r.noted_load({path!r}))
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'slow.py'
            path.write_text('import time\ndef spin():\n    end = time.monotonic() + 1\n    while time.monotonic() < end:\n'
                            '        pass  # here\nspin()\n')
            done = subprocess.run([sys.executable, '-c', code.format(directory=str(Path(_module('run_kernel').__file__).parent),
                                                                     path=str(path))], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.stdout, "('k', None)\n", done.stderr)
        first, *_, last = done.stderr.splitlines()
        self.assertRegex(first, r'^run_kernel: compile: loading slow\.py, which traces its kernels, had taken 0 s and was at '
                                r'slow\.py:[45] `(while|pass)')
        self.assertRegex(last, r'^run_kernel: compile: slow\.py was loaded after 1 s and its kernel was being compiled$')

    def test_a_kernel_and_its_helpers_run_from_their_text_not_from_cached_bytecode(self):
        # Python takes cached bytecode for a source of the same size and whole-second mtime.
        code = """
import importlib.util, json, os, sys, traceback, types
sys.path.insert(0, {directory!r})
sys.modules['tvm_tirx'] = types.ModuleType('tvm_tirx')
import run_kernel as r
from pathlib import Path
path = Path({path!r})
if {loader!r} == 'run_kernel':
    entry, func = r.load(path)
    r.BESIDE = path.parent
    print(r.evaluate('mine.VALUE', {{}}, '--show'))
else:
    spec = importlib.util.spec_from_file_location('precompile', {precompile!r})
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    p.TOOLS = r.shared()
    func = p.kernels(p.load(str(path)))[0]
    print(sys.modules['mine'].VALUE)
print(func.params, func.body, func.where)
try:
    func.fail()
except ZeroDivisionError as error:
    print([[f.filename, f.lineno, f.line] for f in traceback.extract_tb(error.__traceback__)][1:])
"""
        kernel = ('import mine\nfrom part.inner import SMALL\nimport sys\nclass K:\n    params, body, attrs = {0}, (mine.VALUE, SMALL), 0\n'
                  '    where = [sys._getframe().f_code.co_filename, sys._getframe().f_lineno]\n    def fail():\n        mine.fail({0})\n'
                  'k = K\ndel K\n')
        helper = 'VALUE = {0}\ndef fail(x):\n    return x / 0  # {0}\n'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(os.path.realpath(directory))
            (root / 'part').mkdir()
            files = {root / 'kernel.py': kernel, root / 'mine.py': helper, root / 'part/__init__.py': '# {0}\n',
                     root / 'part/inner.py': 'SMALL = {0}\n'}
            for value in (2, 8):
                for path, text in files.items():
                    path.write_text(text.format(value))
                    os.utime(path, (1_000_000_000, 1_000_000_000))
                    if value == 2:
                        import py_compile
                        py_compile.compile(str(path), doraise=True)
            stale = subprocess.run([sys.executable, '-c', 'import mine; print(mine.VALUE)'], cwd=root, capture_output=True, text=True)
            self.assertEqual(stale.stdout, '2\n')  # what plain Python does
            source = Path(_module('run_kernel').__file__)
            for loader in ('run_kernel', 'precompile'):
                with self.subTest(loader=loader):
                    done = subprocess.run([sys.executable, '-c', code.format(
                        directory=str(source.parent), path=str(root / 'kernel.py'), loader=loader,
                        precompile=str(source.with_name('precompile.py')))], cwd=root, capture_output=True, text=True, timeout=60)
                    self.assertEqual(done.stdout.splitlines(), [
                        '8', f"8 (8, 8) ['{root}/kernel.py', 6]",
                        str([[f'{root}/kernel.py', 8, 'mine.fail(8)'], [f'{root}/mine.py', 3, 'return x / 0  # 8']])], done.stderr)

    def test_a_slow_load_names_the_kernels_largest_expression(self):
        # On the GPU machine there is no harness_check.py, and in the sandbox the shared file is sitecustomize.py. --cpu shows
        # each line, and so has it in one of them only.
        code = """
import sys
sys.path.insert(0, {directory!r})
import run_kernel as r
e = r.shared()
assert e.__name__ == {module!r}, e
r.LOADING_SECONDS = 0.3
e.checked_expression = lambda frame: (e.EXPRESSION_NODES + 1, None)
def load(path, entry=None):
    exec(compile(open(path).read(), path, 'exec'), {{}})
    return 'k', None
r.load = load
r.noted_load({path!r}, prefix={prefix!r})
"""
        fact = '; the largest expression of the kernel has more than 2,000,000 operations once written out. A common cause is'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'slow.py'
            path.write_text('import time\nend = time.monotonic() + 1\nwhile time.monotonic() < end:\n    pass\n')
            files, sandbox = run_tool.tool_files(), Path(directory) / 'sandbox'
            (sandbox / 'python').mkdir(parents=True)
            for name in ('run_kernel.py', 'python/sitecustomize.py'):
                (sandbox / name).write_bytes(files[name].read_bytes())
            for prefix, module, where in (('run_kernel: compile: ', 'endless_iteration', files['run_kernel.py'].parent),
                                          ('run_kernel: ', 'sitecustomize', sandbox)):
                done = subprocess.run([sys.executable, '-c', code.format(
                    directory=str(where), path=str(path), prefix=prefix, module=module)], capture_output=True, text=True,
                    timeout=60, env={**os.environ, 'PYTHONPATH': str(sandbox / 'python')} if where == sandbox else None)
                loading = [line for line in done.stderr.splitlines() if 'loading slow.py' in line]
                self.assertGreater(len(loading), 1, done.stderr)
                self.assertEqual([fact in line for line in loading],
                                 [prefix == 'run_kernel: compile: ' or not i for i in range(len(loading))])
                self.assertFalse(loading[0].endswith('.'))

    def test_a_call_of_a_kernel_object_names_the_cause(self):
        launcher = _module('tool_launcher')
        directory = str(Path(launcher.__file__).parent)
        for library, script, noted in ((True, 'Kernel()()', True), (False, 'Kernel()()', False), (True, 'None()', False)):
            code = (f'import sys, types; sys.path.insert(0, {directory!r}); import tool_launcher as l; l.wait_for_go = lambda: None; '
                    + ("sys.modules['tirx_kernels.tirx_lite.entry'] = types.ModuleType('entry'); " if library else '')
                    + f'l.main(["-c", "class Kernel: pass\\n{script}"])')
            done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
            with self.subTest(library=library, script=script):
                self.assertEqual(done.returncode, 1)
                last = done.stderr.rstrip().splitlines()[-1]
                self.assertEqual(last == launcher.KERNEL_NOT_COMPILED, noted, done.stderr)
                self.assertIn("' object is not callable\n", done.stderr)

    def test_output_before_the_cpu_limit_arrives(self):
        """The launcher's script under the sandbox's own prlimit, its environment from _tool_env."""
        import resource
        import signal
        runner = _module('remote_runner')
        directory = str(Path(_module('tool_launcher').__file__).parent)
        self.assertEqual(runner._tool_env({'PYTHONUNBUFFERED': '', 'X': '1'}),
                         {'PYTHONUNBUFFERED': '', 'X': '1', 'KCORAL_DIR': '/work'})
        code = (f'import sys; sys.path.insert(0, {directory!r}); import tool_launcher as l; '
                f'l.run(["-c", "print(1.5); print(\'half\', end=\'\')\\nwhile True: pass"])')
        for overrides, printed in ((runner._tool_env({}), b'1.5\nhalf'), ({}, b'')):
            env = {k: v for k, v in os.environ.items() if k != 'PYTHONUNBUFFERED'} | overrides
            done = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, timeout=60,
                                  preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CPU, (1, 2)))
            self.assertEqual((done.returncode, done.stdout), (-signal.SIGXCPU, printed))


class LateWithdrawalTest(unittest.TestCase):
    def test_a_withdrawal_that_crosses_the_reply_is_not_the_commands_result(self):
        # The tool is stopped as its reply goes out: the worker's gpu_cancel then follows the handler's
        # end, and the command's own result comes after it.
        import base64
        import types
        from examples.tirx_agent.enroot_environment import EnrootEnvironment
        sent = []

        async def request():
            reader = asyncio.StreamReader()

            def write(data):
                message = json.loads(data)
                sent.append(message['method'])
                lines = {'run': [{'event': 'gpu_request', 'id': '1-a'}],
                         'gpu_response': [{'event': 'gpu_cancel', 'id': '1-a'},
                                          {'exit_code': 0, 'stdout': base64.b64encode(b'done').decode()}]}
                for line in lines[message['method']]:
                    reader.feed_data((json.dumps(line) + '\n').encode())

            async def drain():
                pass

            async def gpu(event, control):
                return {'exit_code': 0, 'output': ''}

            sandbox = EnrootEnvironment.__new__(EnrootEnvironment)
            sandbox.timing, sandbox.timeout = {}, 5
            sandbox.proc = types.SimpleNamespace(stdout=reader, returncode=None,
                                                 stdin=types.SimpleNamespace(write=write, drain=drain))
            return await sandbox.request('run', gpu=gpu, command='true')

        self.assertEqual(asyncio.run(request()), {'exit_code': 0, 'stdout': b'done'})
        self.assertEqual(sent, ['run', 'gpu_response'])


class DeviceInitTest(unittest.TestCase):
    """A GPU that does not initialise before the request's code runs is the service's failure: the launcher
    reports it as the first line after go, remote_runner ends the request as device_unavailable, and the
    controller sends it once more and, failing again, refunds it with its own message. The compile step's
    Torch warning about cudaGetDeviceCount (Error 304; that sandbox has no GPU by design) is left out of a
    compile error, where r ep7 read it as a broken GPU (gpu-run-012, -020)."""

    WARNING = ('/home/benchsrv/projects/kcoral/.venv/lib/python3.12/site-packages/torch/cuda/__init__.py:241: '
               'UserWarning: CUDA initialization: Unexpected error from cudaGetDeviceCount(). Did you run some '
               'cuda functions before calling NumCudaDevices() that might have already set an error? Error 304: '
               'OS call failed or operation not supported on this OS (Triggered internally at '
               '/__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)\n'
               '  return torch._C._cuda_getDeviceCount() > 0\n')

    def test_the_launcher_reports_the_device_before_the_request_runs(self):
        import contextlib
        import io
        launcher, runner = _module('tool_launcher'), _module('remote_runner')
        self.assertEqual((launcher.DEVICE_LINE, launcher.DEVICE_FAILED), (runner.DEVICE_LINE, runner.DEVICE_FAILED))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertIsNone(launcher.checked_device(lambda: None))
            code = launcher.checked_device(lambda: 'cuInit returned CUDA_ERROR_OPERATING_SYSTEM (304)')
        self.assertEqual(code, launcher.DEVICE_FAILED)
        self.assertEqual(out.getvalue(), 'tirx-device-check ok\n'
                         'tirx-device-check failed cuInit returned CUDA_ERROR_OPERATING_SYSTEM (304)\n')
        # wait_for_go runs the check after go, before it returns to run the request.
        import inspect
        source = inspect.getsource(launcher.wait_for_go)
        self.assertLess(source.index("line.strip() != 'go'"), source.index('checked_device()'))

    def test_only_the_first_line_with_the_launchers_exit_is_a_device_failure(self):
        runner = _module('remote_runner')
        failed = b'tirx-device-check failed cuInit returned CUDA_ERROR_OPERATING_SYSTEM (304)\n'
        self.assertEqual(runner.device_failure(88, failed),
                         ('cuInit returned CUDA_ERROR_OPERATING_SYSTEM (304)', b''))
        self.assertEqual(runner.device_failure(0, b'tirx-device-check ok\nran k once\n'), (None, b'ran k once\n'))
        # The request's own output cannot claim it: it never comes first, and the exit code must match.
        self.assertEqual(runner.device_failure(88, b'tirx-device-check ok\n' + failed), (None, failed))
        self.assertEqual(runner.device_failure(1, failed)[0], None)
        self.assertEqual(runner.device_failure(88, b'no check line\n'), (None, b'no check line\n'))

    def started(self, code, seconds=20, tool='run_kernel'):
        """remote_runner._start of a process that runs `code`, with wait_for_go of the real launcher at hand."""
        import subprocess
        import sys
        from unittest import mock
        runner = _module('remote_runner')
        prepared = runner._Prepared()
        self.addCleanup(prepared.close)
        head = f'import sys, time; sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / 'setup/tirx-b200')!r}); from tool_launcher import wait_for_go\n'
        prepared.proc = subprocess.Popen([sys.executable, '-B', '-c', head + code], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with mock.patch.object(runner, 'READY_SECONDS', seconds):
            runner._start(prepared, time.monotonic(), tool, 'the kernel was launched')
        return prepared

    def test_what_an_expression_prints_does_not_hide_that_the_run_is_ready(self):
        launcher, runner = _module('tool_launcher'), _module('remote_runner')
        self.assertEqual((launcher.READY, launcher.PREPARING), (runner.READY, runner.PREPARING))
        go = 'sys.exit(wait_for_go(()))'
        for printed, kept in (('', b''), ('print("a"); print("ready {}")\n', b'a\nready {}\n'),
                              ('print("no newline", end="")\n', b'no newline\n'),
                              ('print("tirx-ready {x}")\n', b'tirx-ready {x}\n'),
                              ('print("x" * 300000)\n', b'x' * 300000 + b'\n')):
            with self.subTest(printed=printed):
                prepared = self.started(printed + go)
                self.assertIsNone(prepared.result)
                self.assertEqual(prepared.ready['failed'], {})
                self.assertEqual(prepared.stdout, kept)
                prepared.proc.communicate()  # the request ended: no go
                self.assertEqual(prepared.proc.returncode, launcher.NOT_READY)

    def test_a_run_that_was_never_ready_does_not_end_as_a_success(self):
        note = 'run_kernel: the run ended before the kernel was launched\n'
        result = self.started('print("mine", end=""); sys.exit(0)').result
        self.assertEqual((result['exit_code'], result['stdout'], result['timed_out']), (1, 'mine\n' + note, False))
        result = self.started('print("run_kernel: refused"); sys.exit(2)').result
        self.assertEqual((result['exit_code'], result['stdout']), (2, 'run_kernel: refused\n'))
        # Out of time in the model's expression, and in our own imports, which is no run of the model's.
        result = self.started('print("mine", flush=True); time.sleep(60)', seconds=2).result
        self.assertEqual((result['exit_code'], result['stdout']),
                         (1, 'mine\nrun_kernel: stopped at its time limit before the kernel was launched\n'))
        result = self.started('print("tirx-preparing", flush=True); time.sleep(60)', seconds=2).result
        self.assertEqual((result['step'], result['error']), ('unavailable', 'the run was not ready in time'))

    def test_run_user_ends_a_device_failure_before_any_gpu_work(self):
        from unittest import mock
        runner = _module('remote_runner')

        class Proc:
            def __init__(self, out, code):
                self.out, self.returncode = out, code
                self.stdin = mock.Mock()

            def communicate(self, timeout=None):
                return self.out, b'warning\n'

            def poll(self):
                return self.returncode

        for out, code, step in ((b'tirx-device-check failed cuInit returned 304\n', 88, 'device_unavailable'),
                                (b'tirx-device-check ok\nran k once\n', 0, 'run')):
            prepared = runner._Prepared()
            prepared.proc, prepared.compile = Proc(out, code), {'exit_code': 0}
            with self.subTest(step=step), tempfile.TemporaryDirectory() as directory, \
                    mock.patch.object(tempfile, 'gettempdir', return_value=directory), \
                    mock.patch.object(runner, '_device_uuid', return_value='u'), \
                    mock.patch.object(runner, '_canary', side_effect=AssertionError('no canary')):
                prepared.box = mock.Mock(workspace=Path(directory) / 'box')
                result = runner.run_user(prepared, {}, {}, [])
                self.assertEqual(result['step'], step)
                if step == 'run':
                    self.assertEqual(result['stdout'], 'ran k once\n')
                else:
                    self.assertEqual(result['error'], 'the GPU did not initialise before the run: cuInit returned 304')
                    self.assertNotIn('stdout', result)

    def test_phase_marks_are_recorded_and_decide_nothing(self):
        import shutil
        import sys
        from unittest import mock
        launcher = _module('tool_launcher')
        for name in ('remote_runner', 'remote_executor'):  # each uploaded alone, so each has its copy
            reader = _module(name)
            self.assertEqual('/work/' + '/'.join(reader.MARKS), launcher.MARKS)
            with tempfile.TemporaryDirectory() as directory:
                box = mock.Mock(workspace=Path(directory))
                private = Path(directory) / '.kcoral'
                now = time.monotonic()
                self.assertEqual(reader._sandbox_marks(box, now), [])  # no file
                self.assertEqual(reader._sandbox_marks(None, now), [])
                private.mkdir()
                with mock.patch.object(launcher, 'MARKS', str(private / 'tirx-marks')):
                    launcher.mark('go')
                    launcher.mark('case 2')
                self.assertEqual([n for n, _ in reader._sandbox_marks(box, now)], ['go', 'case 2'])
                good = (private / 'tirx-marks').read_text()
                (private / 'tirx-marks').write_bytes(b'\xff\x00junk\ngo nan\ngo -1.0\ngo 5\nGO 1.0\ngo 1.0\n'
                                                     b'go 99999999999.0\n' + good.encode() + b'x' * 100000)
                self.assertEqual([n for n, _ in reader._sandbox_marks(box, now)], ['go', 'case 2'])
                # Not a regular file, or a way out of the sandbox's directory: nothing, and no wait.
                (private / 'tirx-marks').rename(Path(directory) / 'elsewhere')
                (private / 'tirx-marks').symlink_to(Path(directory) / 'elsewhere')
                self.assertEqual(reader._sandbox_marks(box, now), [])
                (private / 'tirx-marks').unlink()
                os.mkfifo(private / 'tirx-marks')
                self.assertEqual(reader._sandbox_marks(box, now), [])
                with mock.patch.object(launcher, 'MARKS', str(private / 'tirx-marks')):
                    launcher.mark('go')  # returns
                shutil.rmtree(private)
                (Path(directory) / 'outside').mkdir()
                (Path(directory) / 'outside/tirx-marks').write_text(good)
                private.symlink_to(Path(directory) / 'outside')
                self.assertEqual(reader._sandbox_marks(box, now), [])
        launcher.mark('go')  # no /work here: nothing happens

        # The same tool run with marks, garbage and none: the outcomes differ in their marks only.
        runner = _module('remote_runner')
        outcomes = []
        for text in ('app_start %.4f\n', 'garbage! %.4f\n', None):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / '.kcoral').mkdir()
                # Written by the program itself, so the mark falls inside the run on a slow machine too.
                write = (f'open({str(Path(directory) / ".kcoral/tirx-marks")!r}, "w").write('
                         f'{text!r} % time.monotonic()); ' if text else '')
                program = [sys.executable, '-c', f'import sys, time; {write}print("ran"); sys.exit(1)']
                box = mock.Mock(workspace=Path(directory))
                with mock.patch.object(runner, '_command', return_value=(box, program, dict(os.environ))), \
                        mock.patch.object(runner, '_check_gpu', return_value=None), \
                        mock.patch.object(runner, '_device_uuid', return_value='u'):
                    outcome = runner._tool_run({}, b'', program, {}, collect=lambda workspace: {'files': {}}, files={})
            marks = outcome.pop('marks')
            outcome.pop('wall_seconds')
            outcomes.append(outcome)
            self.assertLessEqual(marks['run'][0], marks['go'])
            self.assertTrue(marks['go'] <= marks['exit'] <= marks['reaped'] <= marks['collected'] <= marks['run'][1])
            self.assertNotIn('canaries', marks)
            self.assertEqual([name for name, _ in marks['phases']], ['app_start'] if text and text.startswith('app_start') else [])
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(outcomes[0], outcomes[2])

    def test_every_gpu_check_is_marked_with_its_reason(self):
        from unittest import mock
        runner = _module('remote_runner')
        passed = {'exit_code': 0, 'stdout': 'canary ok\n', 'stderr': '', 'timed_out': False}
        for end, reason in (({'exit_code': None, 'timed_out': True}, 'timeout'),
                            ({'exit_code': 86, 'launch_deadline': {'outcome': 'exceeded'}}, 'launch deadline'),
                            ({'exit_code': -11}, 'exit -11'), ({'exit_code': 255}, 'exit 255'),
                            ({'exit_code': 1, 'stdout': 'x', 'stderr': 'CUDA_ERROR_LAUNCH_FAILED'},
                             "exit 1 with 'CUDA_ERROR'"),
                            ({'exit_code': 1, 'stdout': 'x', 'stderr': ''}, None), ({'exit_code': 0}, None)):
            marks = {}
            with self.subTest(end=end), mock.patch.object(runner, '_launch', return_value=(passed, mock.Mock())):
                result = runner._after({}, dict(end), marks)
            self.assertEqual('canary' in result, reason is not None)
            self.assertEqual([c['reason'] for c in marks.get('canaries', [])], [reason] if reason else [])
            self.assertTrue(all(c['start'] <= c['end'] for c in marks.get('canaries', [])))

    def runner(self, outcomes):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:  # the controller environment (kcoral) is not installed here
            self.skipTest(str(error))
        calls = []

        class Runner(gpu_run.GpuRunner):
            def request(self, files, args, stem):
                calls.append('run_kernel')
                return outcomes.pop(0), {'status': 'COMPLETED'}

            def tool_request(self, request, archive):
                calls.append(request['tool'])
                outcome = outcomes.pop(0)
                return {**outcome, 'returncode': outcome.get('returncode', 0)}, {'status': 'COMPLETED'}

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return gpu_run, Runner('http://127.0.0.1:1', Path(directory.name) / 'runs', limit=5), calls

    def test_a_device_failure_is_retried_once_then_not_counted(self):
        failed = {'step': 'device_unavailable', 'error': 'the GPU did not initialise before the run: cuInit'}
        ran = {'stdout': 'ran k once\n', 'stderr': '', 'exit_code': 0, 'step': 'run'}
        gpu_run, runner, calls = self.runner([failed, dict(failed)])
        result, writes = asyncio.run(runner._run(['/workspace/k.py'], {'/workspace/k.py': b'k'}, '/workspace/k.py',
                                                 None, '/workspace/run-output.npz'))
        self.assertEqual((calls, runner.used, writes), (['run_kernel', 'run_kernel'], 0, []))
        self.assertEqual(result['output'], 'run_kernel: the GPU service failed before running your command; this '
                                           'run was not counted. Try again later.')
        self.assertEqual(result['exit_code'], 1)
        record = json.loads((runner.directory / 'gpu-run-001.json').read_text())
        self.assertEqual(len(record['device_failures']), 1)
        gpu_run, runner, calls = self.runner([dict(failed), ran])
        result, _ = asyncio.run(runner._run(['/workspace/k.py'], {'/workspace/k.py': b'k'}, '/workspace/k.py',
                                            None, '/workspace/run-output.npz'))
        self.assertEqual((len(calls), runner.used), (2, 1))
        self.assertIn('ran k once', result['output'])
        # A harness tool request the same way.
        gpu_run, runner, calls = self.runner([dict(failed), dict(failed)])
        result, _ = asyncio.run(runner._tool('kcoral_python', ['--', 'a.py'], {'tool': 'kcoral_python'}, b''))
        self.assertEqual((calls, runner.used), (['kcoral_python'] * 2, 0))
        self.assertTrue(result['output'].startswith('kcoral_python: the GPU service failed before running'))

    def test_kernel_errors_stay_the_models(self):
        # A launch failure after the device initialised is the kernel's: counted, its error shown.
        launch = {'stdout': 'run_kernel: CUDA error: an illegal memory access was encountered\n',
                  'stderr': 'CUDA_ERROR_ILLEGAL_ADDRESS\n', 'exit_code': 1, 'step': 'run'}
        gpu_run, runner, calls = self.runner([launch])
        result, _ = asyncio.run(runner._run(['/workspace/k.py'], {'/workspace/k.py': b'k'}, '/workspace/k.py',
                                            None, '/workspace/run-output.npz'))
        self.assertEqual((calls, runner.used, result['exit_code']), (['run_kernel'], 1, 1))
        self.assertIn('CUDA_ERROR_ILLEGAL_ADDRESS', result['output'])

    def test_the_compile_steps_cuda_warning_is_left_out(self):
        compile_error = {'exit_code': 1, 'step': 'compile', 'timed_out': False,
                         'stdout': 'run_kernel: ValueError: no ptx instruction matches these operands\n',
                         'stderr': self.WARNING}
        gpu_run, runner, _ = self.runner([])
        text, code = runner.describe(compile_error, {'status': 'COMPLETED'}, 1)
        self.assertEqual(code, 1)
        self.assertIn('no ptx instruction matches', text)
        self.assertNotIn('304', text)
        self.assertNotIn('stderr', text)
        # Other compile stderr stays, and so does the warning in a run with the GPU.
        text, _ = runner.describe({**compile_error, 'stderr': self.WARNING + 'Traceback: boom\n'},
                                  {'status': 'COMPLETED'}, 1)
        self.assertIn('stderr (last lines):\nTraceback: boom', text)
        self.assertNotIn('304', text)
        text, _ = runner.describe({**compile_error, 'step': 'run'}, {'status': 'COMPLETED'}, 1)
        self.assertIn('Error 304', text)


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

    def test_a_python_file_beside_the_kernel_is_available_by_name(self):
        # GDN verify episode 18: --expect 'S=refcalc.ref(...)' and __import__("refcalc") both failed, though
        # refcalc.py was sent with the kernel.
        np, kernel = __import__('numpy'), self.run_kernel
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'refcalc.py').write_text('import refmore\ndef ref(q):\n    return q * refmore.TWO\n')
            (Path(directory) / 'refmore.py').write_text('TWO = 2\n')
            (Path(directory) / 'X.py').write_text('raise ValueError("a parameter comes first")\n')
            self.addCleanup(lambda: [sys.modules.pop(name, None) for name in ('refcalc', 'refmore')])
            values, path = {'X': np.arange(3)}, list(sys.path)
            with self.assertRaisesRegex(kernel.RunError, "name 'refcalc' is not defined"):
                kernel.evaluate('refcalc.ref(X)', values, '--expect')
            kernel.BESIDE = Path(directory)
            for text in ('refcalc.ref(X)', '[refcalc.ref(x) for x in X]', '__import__("refcalc").ref(X)'):
                self.assertEqual(list(kernel.evaluate(text, values, '--expect')), [0, 2, 4])
            self.assertEqual(list(kernel._check_expression('refcalc.ref(X)', values, '--expect')), [0, 2, 4])
            with self.assertRaises(kernel._Undecided):  # it may read files: the GPU run decides
                kernel._check_expression('__import__("refcalc").ref(X)', values, '--expect')
            with self.assertRaisesRegex(kernel.RunError, "name 'other' is not defined"):
                kernel._check_expression('other.ref(X)', values, '--expect')
            self.assertEqual(sys.path, path)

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

    def launched(self, params, argv, kernel):
        """What the run stage prints for a launch of kernel({name: host array}), which returns what it wrote."""
        import io
        from unittest import mock
        run_kernel = self.run_kernel

        def gpu_stage(options, entry, params, host, values, printer):
            shapes = {name: (shape, dtype) for name, shape, dtype in params}
            after = {name: run_kernel.from_storage(*shapes[name], value).copy() for name, value in host.items()
                     if shapes[name][0] is not None}
            after.update({name: value.astype(after[name].dtype) for name, value in kernel(after).items()})
            return None, [], after, list(after)
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'kernel.json').write_text(json.dumps({'entry': 'k', 'parameters': params}))
            out = io.StringIO()
            with mock.patch.object(run_kernel, 'gpu_stage', gpu_stage):
                code = run_kernel.main(['k.py', '--stage', 'run', '--compiled', directory, '--save', directory + '/s.npz',
                                        *[arg.replace('DIR', directory) for arg in argv]], stdout=out)
        self.assertEqual(code, 0, out.getvalue())
        return out.getvalue()

    def test_a_profiled_run_imports_the_runtime_without_torch(self):
        """Under a profiler the runtime's imports hold the GPU; only --bench and a launch with a deadline need Torch."""
        from unittest import mock
        runtime = {'torch.py': '', 'tvm_ffi.py': "try:\n    import torch\nexcept ImportError:\n    torch = None\n"
                                                 "def load_module(path):\n    return 'module'\n",
                   'tvm_tirx/__init__.py': "import tvm_ffi\nclass Device:\n    device_name = 'B200'\n    def sync(self):\n        pass\n"
                                           "def cuda(index):\n    return Device()\n",
                   'tvm_tirx/codegen.py': 'def Executable(module):\n    return lambda *args: None\n'}
        code = (f'import sys; sys.path[:0] = [{str(run_tool.BASE)!r}, "."]\nimport run_kernel\nfrom types import SimpleNamespace as O\n'
                'before, bench = sys.argv[1] == "yes", sys.argv[2] == "yes"\n'
                'if before:\n    import torch\n'
                'marks = []; run_kernel._mark = marks.append\n'
                'run_kernel.gpu_stage(O(compiled=".", bench=bench, task_case=False, fill=0), "k", [], {}, {}, run_kernel.Printer())\n'
                'import tvm_ffi\nprint(tvm_ffi.torch is not None, "torch" in sys.modules, marks[:2])\nimport torch\n')
        with tempfile.TemporaryDirectory() as directory:
            for name, text in runtime.items():
                (Path(directory) / name).parent.mkdir(exist_ok=True)
                (Path(directory) / name).write_text(text)
            for before, bench, deadline, has in (('no', 'no', '', False), ('no', 'yes', '', True), ('yes', 'no', '', True)):
                environment = {**os.environ, 'TIRX_LAUNCH_DEADLINE_SECONDS': deadline}
                done = subprocess.run([sys.executable, '-c', code, before, bench], cwd=directory, env=environment,
                                      capture_output=True, text=True)
                self.assertEqual(done.stdout, f"{has} {has} ['imported', 'buffers_ready']\n", done.stderr)
            # On the task case, a profiler's application only reads the values kept before the lease: the oracles import Torch.
            (Path(directory) / 'public_case.py').write_text('import torch\n')
            (Path(directory) / 'kernel.json').write_text('{"entry": "k", "parameters": []}')
            done = subprocess.run([sys.executable, '-c', (
                f'import sys; sys.path[:0] = [".", {str(run_tool.BASE)!r}]\nimport run_kernel\n'
                'run_kernel.keep_task_case(".", [], {})\n'
                'code = run_kernel.main(["--stage", "run", "--compiled", ".", "k.py", "--task-case", "--save", "o.npz"])\n'
                'print(code, "torch" in sys.modules, "public_case" in sys.modules)\n')], cwd=directory,
                env={**os.environ, 'TIRX_LAUNCH_DEADLINE_SECONDS': ''}, capture_output=True, text=True)
            self.assertIn('ran on the task case', done.stdout, done.stderr)
            self.assertEqual(done.stdout.splitlines()[-1], '0 False False', done.stderr)
        with mock.patch.dict(sys.modules):
            sys.modules.pop('torch', None)
            with self.assertRaises(ZeroDivisionError), self.run_kernel.without_torch():
                self.assertIsNone(sys.modules['torch'])
                1 / 0
            self.assertNotIn('torch', sys.modules)  # an error inside does not leave Torch blocked

    def test_expect_reads_the_parameters_as_the_kernel_received_them(self):
        import numpy as np
        copy, twice = (lambda a: {'Y': a['X']}), (lambda a: {'Y': a['X'] * 2})
        for dtype in ('bfloat16', 'float8_e4m3fn', 'float8_e5m2', 'float16', 'float32', 'float64'):
            params = [('X', (4,), dtype), ('Y', (4,), dtype)]
            text = self.launched(params, ['--set', 'X=np.full((4,), 1.003)', '--expect', 'Y=X', '--show', '(Y != X).sum()'],
                                 copy)
            self.assertIn('expect Y: MATCH: 0 of 4', text, dtype)
            self.assertIn('(Y != X).sum() =\n0', text, dtype)
            # A wrong kernel still differs, also from a parameter the launch changed.
            wrong = self.launched(params, ['--set', 'X=np.full((4,), 1.003)', '--expect', 'Y=X'], twice)
            self.assertIn('expect Y: MISMATCH: 4 of 4', wrong, dtype)
            inplace = [('X', (4,), dtype)]
            argv = ['--set', 'X=np.full((4,), 1.003)', '--expect', 'X=2 * X']
            self.assertIn('MATCH: 0 of 4', self.launched(inplace, argv, lambda a: {'X': a['X'] * 2}), dtype)
            self.assertIn('MISMATCH: 4 of 4', self.launched(inplace, argv, lambda a: {'X': a['X']}), dtype)
        narrow = [('X', (4,), 'bfloat16'), ('Y', (4,), 'bfloat16')]
        self.assertIn(' MATCH', self.launched(narrow, ['--fill', '1.003', '--expect', 'Y=X'], copy))
        self.assertIn(' MATCH', self.launched(narrow, ['--set', 'X=np.full(4, 0x3f81, np.uint16)', '--raw', 'X',
                                                       '--expect', 'Y=X', '--expect', 'X=[1.0078125] * 4'], copy))
        with tempfile.TemporaryDirectory() as directory:
            np.savez(directory + '/i.npz', X=np.full(4, 1.003))
            np.save(directory + '/i.npy', np.full(4, 1.003))
            self.assertIn(' MATCH', self.launched(narrow, ['--inputs', directory + '/i.npz', '--expect', 'Y=X'], copy))
            self.assertIn(' MATCH', self.launched(narrow, ['--set', f"X=np.load('{directory}/i.npy')", '--expect', 'Y=X'],
                                                  copy))

    def test_expect_says_where_a_difference_is_no_number(self):
        nan, inf, size = float('nan'), float('inf'), '1 of 4 elements'

        def line(actual, expected):
            text = self.launched([('Y', (4,), 'float32')], ['--fill', '0', '--expect', f'Y={expected}'],
                                 lambda a: {'Y': __import__('numpy').array(actual, 'float32')})
            return next(row for row in text.splitlines() if row.startswith('expect Y: '))[len('expect Y: '):]
        head = '{}: {} of 4 elements differ (atol=0.0, rtol=0.0); '
        self.assertEqual(line([1, 2, 3, 4], '[1, 2, 3, 6]'), head.format('MISMATCH', 1) + 'max |actual-expected| = 2')
        self.assertEqual(line([nan] * 4, '[np.nan] * 4'), head.format('MATCH', 0) + 'both are NaN at 4 of 4 elements')
        self.assertEqual(line([nan, inf, 3, 4], '[np.nan, np.inf, 3, 4]'), head.format('MATCH', 0)
                         + f'max |actual-expected| = 0; both are NaN at {size}; both are the same infinity at {size}')
        self.assertEqual(line([nan, inf, inf, 4], '[1, -np.inf, np.nan, 4]'), head.format('MISMATCH', 3)
                         + 'max |actual-expected| = 0; one is NaN or infinite and the other differs at 3 of 4 elements')

    def test_the_check_before_a_run_covers_expect_and_save_only_together(self):
        params = [('X', (4,), 'bfloat16'), ('Y', (4,), 'bfloat16')]

        def check(*argv):
            options = self.run_kernel.command_line().parse_args(['k.py', *argv])
            return self.run_kernel.check_arguments(options, signature=('k', params))
        given = ['--set', 'X=np.full((4,), 1.003)']
        self.assertIsNone(check(*given, '--expect', 'Y=X', '--save-only', 'half=Y[:2]'))
        self.assertIsNone(check('--fill', '2', '--expect', 'Y=X', '--save-only', 'Y'))  # X comes from --fill
        for bad in (['--expect', 'Y=nope', '--save-only', 'Y'], ['--expect', 'Y=X', '--save-only', 'half=nope']):
            text, code = check(*given, *bad)
            self.assertEqual(code, 2)
            self.assertIn("name 'nope' is not defined", text)
        self.assertIn('expected shape (3,), output shape (4,)', check(*given, '--save-only', 'Y', '--expect', 'Y=X[:3]')[0])
        text = self.launched(params, [*given, '--expect', 'Y=X', '--save-only', 'half=Y[:2]'], lambda a: {'Y': a['X']})
        self.assertIn('expect Y: MATCH: 0 of 4', text)
        self.assertIn('(half; narrow floats as float32)', text)

    def test_integers_and_scalars_before_the_launch(self):
        import numpy as np
        before = self.run_kernel.before_launch
        params = [('X', (4,), 'uint8'), ('n', None, 'float32'), ('m', None, 'int32'), ('Z', (2 ** 40,), 'float32')]
        # Only what the expressions name is converted: Z would not fit in memory.
        found = before(['Y=X * 300 + n'], params, {'X': np.arange(4), 'n': 1.1}, 0.0, [])
        self.assertEqual(set(found), {'X', 'n'})
        self.assertEqual((found['X'].dtype, (found['X'] * 300).tolist()), (np.int64, [0, 300, 600, 900]))
        self.assertEqual(found['n'], np.float32(1.1))
        for given, dtype in ((np.arange(4, dtype=np.uint8), np.uint8), (np.arange(4, dtype=np.int32), np.int32),
                             (np.full(4, 1.7), np.int64)):
            found = before(['X'], params, {'X': given}, 0.0, [])['X']
            self.assertEqual((found.dtype, found.tolist()), (dtype, given.astype(np.uint8).tolist()))
        self.assertEqual(before(['X + m'], params, {}, float('nan'), [])['X'].tolist(), [0] * 4)
        kinds = [('M', (4,), 'bool'), ('I', (4,), 'int4'), ('u', None, 'uint64')]
        found = before(['X[M] & I << u'], kinds, {'M': [True, False] * 2, 'I': np.arange(-2, 2), 'u': 5}, 0.0, [])
        self.assertEqual((found['M'].dtype, found['M'].tolist()), (np.bool_, [True, False] * 2))
        self.assertEqual((found['I'] & 3).tolist(), [2, 3, 0, 1])
        self.assertEqual((type(found['u']), found['u']), (int, 5))
        # FP8 codes in a uint8 parameter, given as int64 or as FP8 values (stored calls 1741 and 477), and a scalar.
        import ml_dtypes
        codes = "Y=X.view(ml_dtypes.float8_e4m3fn).astype('float64')"
        for given in (200 - np.arange(4), np.array([200.5, 199, 198, 197])):
            found = before([codes], params, {'X': given}, 0.0, [])['X']
            self.assertEqual((found.dtype, found.tolist()), (np.uint8, [200, 199, 198, 197]))
        self.assertEqual(float(before(['Y=float(X)'], params, {'X': np.float32(1.5)}, 0.0, [])['X']), 1.0)
        # Only a parameter whose own bytes are read is narrow: an exponent beside it does not wrap.
        scaled = [('X', (4,), 'uint8'), ('E', (4,), 'uint8'), ('F', (4,), 'float8_e4m3fn'), ('S', (4,), 'float32')]
        evaluate = self.run_kernel.evaluate
        text = "X.view(ml_dtypes.float8_e4m3fn).astype(float) * 2.0 ** (E - 127)"
        found = before(['Y=' + text], scaled, {'X': np.full(4, 0x38), 'E': np.full(4, 125)}, 0.0, [])
        self.assertEqual(evaluate(text, found, 'expect').tolist(), [0.25] * 4)
        # Codes given with --raw: read as bits they stay codes, else they are the values the kernel sees.
        codes = {'F': np.full(4, 0x38, np.uint8), 'S': np.full(4, 0x3f800000, np.uint32)}
        for text, value in (('F.view(ml_dtypes.float8_e4m3fn).astype(float)', 1), ('S.view(np.float32) * 2', 2),
                            ('F.astype(np.uint8).view(ml_dtypes.float8_e4m3fn).astype(float)', 1), ('S >> 23', 127),
                            ('F * 2', 2)):
            found = before(['Y=' + text], scaled, codes, 0.0, ['F', 'S'])
            self.assertEqual(evaluate(text, found, 'expect').tolist(), [value] * 4, text)
        # Narrow floats are float32 to an expression, so also where it reads their bits (stored call 434).
        text = "(X.view(np.uint32) >> 16).astype(np.uint16).view(ml_dtypes.bfloat16).astype(float)"
        for given in (np.full(4, 1.003), np.full(4, 1.003, ml_dtypes.bfloat16)):
            found = before(['Y=' + text], [('X', (4,), 'bfloat16')], {'X': given}, 0.0, [])
            self.assertEqual(evaluate(text, found, 'expect').tolist(), [1.0] * 4)
        # Conversion that changes no value leaves the types, so also the expression's precision, as given.
        floats = [('X', (4,), 'float32'), ('Y', (4,), 'bfloat16')]
        for given, dtype in ((np.arange(4), np.int64), (np.arange(4) / 2, np.float64), (np.full(4, 1.1), np.float64)):
            found = before(['X'], floats, {'X': given}, 0.0, [])['X']
            self.assertEqual((found.dtype, found.tolist()), (dtype, given.astype(np.float32).tolist()))
        self.assertEqual(before(['u'], kinds, {'u': -1}, 0.0, [])['u'], 2 ** 64 - 1)
        raw = np.arange(4, dtype=np.float32)  # passed as it is: a launch in NumSim may write into it
        found = before(['X'], [('X', (4,), 'float32')], {'X': raw}, 0.0, ['X'])['X']
        raw += 1
        self.assertEqual(found.tolist(), [0, 1, 2, 3])


class RawInputTest(unittest.TestCase):
    """--inputs arrays whose .npz lost their ml_dtypes type: |V2 is bfloat16, anything else is refused."""

    def setUp(self):
        try:
            import ml_dtypes
            import numpy as np
        except ImportError:
            self.skipTest('numpy or ml_dtypes is not installed here')
        self.np, self.ml = np, ml_dtypes
        self.kernel = _module('run_kernel')

    def loaded(self, **arrays):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'x.npz'
            self.np.savez(path, **arrays)
            with self.np.load(path) as archive:
                return {key: archive[key] for key in archive.files}

    def test_bf16_arrays_keep_their_bits_and_read_as_values(self):
        np, bf16 = self.np, self.ml.bfloat16
        bits = np.arange(2**16, dtype='uint16').reshape(256, 256)
        X = self.loaded(X=bits.view(bf16))['X']
        self.assertEqual(X.dtype.str, '|V2')  # what np.savez makes of bfloat16
        stored = self.kernel.to_storage('X', (256, 256), 'bfloat16', X, False)
        self.assertEqual((stored.dtype, stored.tobytes()), (np.dtype('uint16'), bits.tobytes()))
        host = self.kernel.device_value('X', (256, 256), 'bfloat16', X, False)
        self.assertEqual((host.dtype, host.tobytes()), (np.dtype(bf16), bits.tobytes()))
        values = self.loaded(X=np.array([1.5, -2.0], dtype=bf16))
        self.assertEqual(self.kernel.widened(values['X']).tolist(), [1.5, -2.0])
        self.assertEqual(self.kernel.evaluate('X * 2', values, '--set Y=').tolist(), [3.0, -4.0])
        self.assertEqual(self.kernel.to_storage('X', (2,), 'bfloat16', values['X'], True).dtype, np.dtype('uint16'))

    def test_shape_and_other_types_are_refused_with_the_reason(self):
        np, bf16, refused = self.np, self.ml.bfloat16, self.kernel.RunError
        X = self.loaded(X=np.ones((4, 8), dtype=bf16))['X']
        with self.assertRaisesRegex(refused, r'declared bfloat16\[8, 4\]; the value given has shape \(4, 8\)'):
            self.kernel.to_storage('X', (8, 4), 'bfloat16', X, False)
        with self.assertRaisesRegex(refused, r'declared float32; the array given has dtype \|V2'):
            self.kernel.to_storage('X', (4, 8), 'float32', X, False)
        fp8 = self.loaded(X=np.ones(4, dtype=self.ml.float8_e4m3fn))['X']
        with self.assertRaisesRegex(refused, r'dtype \|V1, 1-byte elements .* --raw X'):
            self.kernel.to_storage('X', (4,), 'float8_e4m3fn', fp8, False)
        self.assertEqual(self.kernel.to_storage('X', (4,), 'float8_e4m3fn', fp8, True).tolist(), [0x38] * 4)
        self.assertEqual(self.kernel.widened(fp8).tolist(), [0x38] * 4)  # with --raw, prints show the bytes
        pair = np.zeros(4, dtype=[('a', 'u1'), ('b', 'u1')])
        for bad, shown in ((pair, 'V2'), (np.array(['a', 'b', 'c', 'd']), '<U1')):
            with self.subTest(dtype=bad.dtype), self.assertRaisesRegex(refused, shown):
                self.kernel.to_storage('X', (4,), 'bfloat16', bad, False)

    def test_the_check_before_a_run_accepts_them(self):
        np = self.np
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'x.npz'
            np.savez(path, X=np.ones((4, 8), dtype=self.ml.bfloat16))
            options = self.kernel.command_line().parse_args(['k.py', '--inputs', str(path), '--expect', 'Y=X * 2'])
            check = lambda dtype: self.kernel.check_arguments(options, signature=(
                'k', [('X', (4, 8), dtype), ('Y', (4, 8), 'bfloat16')]))
            self.assertIsNone(check('bfloat16'))
            self.assertIn('declared float32; the array given has dtype |V2', check('float32')[0])


if __name__ == '__main__':
    unittest.main()
