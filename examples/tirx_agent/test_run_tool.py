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
            self.assertIn('whole command', done.stderr)
            done = subprocess.run(['python3', str(root / 'kcoral_ncu.py'), '-o', 'r', '--', 'python', 'x.py'],
                                  capture_output=True, text=True, cwd=directory)
            self.assertIn('whole command', done.stderr)
            # A second write refuses to replace them.
            self.assertNotEqual(subprocess.run(command, shell=True, capture_output=True).returncode, 0)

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
                        f'python {path} $FILE', 'python other.py k.py', f"python {path} 'unclosed",
                        f'python {path} k.py; ls', f'python {path} k.py\nls'):
            self.assertIsNone(intercept(command), command)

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


class RemoteRunnerTest(unittest.TestCase):
    def test_suspect_ends_get_a_gpu_check(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('remote_runner', run_tool.SOURCE.with_name('remote_runner.py'))
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        self.assertFalse(runner._suspect({'exit_code': 0, 'stdout': 'ok', 'stderr': ''}))
        self.assertFalse(runner._suspect({'exit_code': 2, 'stdout': 'run_kernel: bad shape', 'stderr': ''}))
        self.assertFalse(runner._suspect({'exit_code': 1, 'stdout': 'run_kernel: ValueError: x', 'stderr': ''}))
        self.assertTrue(runner._suspect({'exit_code': None, 'timed_out': True}))
        self.assertTrue(runner._suspect({'exit_code': -11, 'stdout': '', 'stderr': ''}))
        self.assertTrue(runner._suspect({'exit_code': 1, 'stdout': '', 'stderr': 'CUDA_ERROR_ILLEGAL_ADDRESS'}))


if __name__ == '__main__':
    unittest.main()
