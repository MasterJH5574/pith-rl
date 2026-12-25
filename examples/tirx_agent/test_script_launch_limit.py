"""The time limit of one launch in the model's own Python scripts on the judge (tool_launcher.LaunchLimit), with a stub of the
CUDA driver: launches run one after the other on its one stream, for as long as the script says."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SETUP = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'


def module(name):
    spec = importlib.util.spec_from_file_location(name + '_limit_test', SETUP / f'{name}.py')
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


# The launcher with stubs of the libraries and the driver; the launch limit is LIMIT seconds.
STUB = '''import ctypes, sys, time, types
sys.path.insert(0, {setup!r})
import tool_launcher as tool
free_at, done, made = 0.0, {{}}, [0]
class Cuda:
    def cuEventCreate(self, event, flags):
        made[0] += 1
        event._obj.value = made[0]
        return 0
    def cuEventRecord(self, event, stream):
        done[event.value] = max(free_at, time.monotonic())
        return 0
    def cuEventQuery(self, event):
        return 0 if time.monotonic() >= done[event.value] else 600
    def cuCtxGetCurrent(self, context):
        context._obj.value = 1
        return 0
    def cuCtxSetCurrent(self, context):
        return 0
def work(seconds):
    global free_at
    free_at = max(free_at, time.monotonic()) + seconds
def sync():
    time.sleep(max(0, free_at - time.monotonic()))
class Executable:
    """A kernel."""
    def __call__(self, seconds, fails=False):
        if fails:
            raise ValueError('refused')
        work(seconds)
        return 'launched'
codegen = types.ModuleType('tvm_tirx.codegen')
codegen.Executable = Executable
sys.modules['tvm_tirx.codegen'] = codegen
sys.modules['script'] = sys.modules['__main__']
load = ctypes.CDLL
ctypes.CDLL = lambda name, *rest: Cuda() if name == 'libcuda.so.1' else load(name, *rest)
tool.wait_for_go = lambda: None
sys.exit(tool.main(sys.argv[1:]))
'''
START = 'from script import *\nimport os\nk = Executable()\n'


class LimitTests(unittest.TestCase):
    def script(self, text, limit='0.6'):
        with tempfile.TemporaryDirectory() as directory:
            launcher, script = Path(directory, 'launcher.py'), Path(directory, 'script.py')
            launcher.write_text(STUB.format(setup=str(SETUP)))
            script.write_text(START + text)
            env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
            env.pop('TIRX_SCRIPT_LAUNCH_SECONDS', None)
            started = time.monotonic()
            done = subprocess.run([sys.executable, str(launcher), str(script)], capture_output=True, text=True, timeout=60,
                                  env={**env, **({'TIRX_SCRIPT_LAUNCH_SECONDS': limit} if limit else {})})
            return done, time.monotonic() - started

    def test_a_launch_that_does_not_end_is_stopped(self):
        for text in ('print("before")\nk(1000)\nsync()\nprint("after")\n',
                     'print("before")\nfor _ in range(30):\n    k(.01)\nk(1000)\nk(.01)\nsync()\n',  # in the middle of others
                     'print("before")\nk(1000)\nwhile True:\n    k(.001)\n'):  # the script goes on
            with self.subTest(text):
                done, seconds = self.script(text)
                self.assertEqual((done.returncode, done.stdout), (86, 'before\n'))
                found = module('remote_runner').launch_deadline({'exit_code': 86, 'stderr': done.stderr}, .6, seconds)
                self.assertEqual((found['outcome'], found['limit_seconds']), ('exceeded', .6))
                self.assertLess(found['waited_seconds'], 1.5)

    def test_launches_that_end_are_not(self):
        for text in ('for _ in range(150):\n    k(.01)\nsync()\n',              # 1.5 s queued at once
                     'for _ in range(60):\n    k(.02)\n    sync()\n',
                     'for _ in range(4):\n    k(.4)\nsync()\n',
                     'work(1.5)\nk(.1)\nsync()\n', 'k(.1)\nwork(1.5)\nsync()\n',  # other work, before and after a launch
                     'k(.1)\ntime.sleep(1.5)\n',
                     'for _ in range(20000):\n    k(0)\nsync()\n'):
            with self.subTest(text):
                done, _ = self.script(text + 'print("end")\n')
                self.assertEqual((done.returncode, done.stdout, done.stderr), (0, 'end\n', ''))

    def test_the_script_sees_nothing_of_it(self):
        done, _ = self.script('print(k(0), Executable.__call__.__name__, os.environ.get("TIRX_SCRIPT_LAUNCH_SECONDS"))\n'
                              'try:\n    k(0, fails=True)\nexcept ValueError as error:\n    print(error)\nk(1000)\n')
        self.assertEqual(done.stdout, 'launched __call__ None\nrefused\n')
        without, seconds = self.script('k(1.5)\nsync()\nprint("end")\n', limit=None)
        self.assertEqual((without.returncode, without.stdout), (0, 'end\n'))

    def test_an_event_that_fails_changes_nothing(self):
        for name in ('cuEventCreate', 'cuEventRecord'):
            done, _ = self.script(f'Cuda.{name} = lambda *_: 201\nprint(k(.1))\nsync()\n')
            self.assertEqual((done.returncode, done.stdout, done.stderr), (0, 'launched\n', ''))

    def test_events_are_used_again(self):
        done, _ = self.script('for _ in range(20):\n    k(0)\n    time.sleep(.12)\nprint(made[0] <= 8)\n')
        self.assertEqual(done.stdout, 'True\n')


class RequestTests(unittest.TestCase):
    def test_the_same_names_on_both_sides(self):
        launcher, runner = module('tool_launcher'), module('remote_runner')
        self.assertEqual(launcher.LAUNCH_LIMIT_ENV, runner.LAUNCH_LIMIT_ENV)
        self.assertEqual(runner.DEADLINE_EXITS[launcher.DEADLINE_EXCEEDED], 'exceeded')
        self.assertEqual(launcher.DEADLINE_LINE, runner.DEADLINE_LINE)

    def test_the_sandbox_gets_the_limit_only_when_asked(self):
        runner = module('remote_runner')
        for options, expected in (((), None), ((None, False), None), ((None, True), '10')):
            command = mock.Mock(side_effect=InterruptedError)
            with mock.patch.object(runner, '_archive_files', return_value={}), mock.patch.object(runner, '_command', command), \
                    self.assertRaises(InterruptedError):
                runner.prepare_python({}, b'', ['a.py'], {}, *options)
            self.assertEqual(command.call_args.kwargs['env_extra'].get(runner.LAUNCH_LIMIT_ENV), expected)

    def test_a_breach_is_known_to_the_judge_and_the_gpu_is_checked(self):
        runner = module('remote_runner')
        line = 'tirx-run-launch-deadline outcome=exceeded waited=10.1 limit=10\n'
        for deadline, since, breach in ((10, 12, True), (None, 12, False), (10, 3, False)):
            prepared = runner._Prepared()
            prepared.deadline = deadline
            prepared.proc = mock.Mock(returncode=86, communicate=lambda timeout=None: (b'tirx-device-check ok\nx\n', line.encode()))
            prepared.box = mock.Mock(workspace=Path('/nonexistent'))
            clock, canary = iter([0.0, 0.0, float(since)] + [float(since)] * 20), mock.Mock(return_value={'ok': True})
            with mock.patch.object(runner, '_check_gpu', return_value=None), mock.patch.object(runner, '_canary', canary), \
                    mock.patch.object(runner, '_device_uuid', return_value='u'), \
                    mock.patch.object(runner, '_sandbox_marks', return_value=[]), \
                    mock.patch.object(runner, '_time', mock.Mock(monotonic=lambda: next(clock))):
                result = runner.run_python(prepared, {})
            with self.subTest(deadline=deadline, since=since):
                self.assertEqual('launch_deadline' in result, breach)
                self.assertEqual(canary.called, breach)

    def test_what_the_model_reads(self):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:
            self.skipTest(str(error))
        import asyncio
        outcome = {'exit_code': 86, 'returncode': 86, 'timed_out': False, 'stdout': 'first\n', 'wall_seconds': 12.0,
                   'stderr': 'a warning\n\ntirx-run-launch-deadline outcome=exceeded waited=10.1 limit=10\n',
                   'launch_deadline': {'outcome': 'exceeded', 'waited_seconds': 10.1, 'limit_seconds': 10.0}, 'files': {}}
        with tempfile.TemporaryDirectory() as directory:
            runner = gpu_run.GpuRunner('http://127.0.0.1:1', directory)
            with mock.patch.object(runner, 'tool_request', return_value=(outcome, {'status': 'COMPLETED'})):
                import io
                import tarfile
                archive = io.BytesIO()
                tarfile.open(fileobj=archive, mode='w').close()
                request = {'tool': 'kcoral_python', 'arguments': ['a.py']}
                result, _ = asyncio.run(runner._tool('kcoral_python', ['a.py'], request, archive.getvalue()))
        self.assertEqual(result['exit_code'], 124)
        self.assertEqual(result['output'], '[GPU runs used: 1 of 40; 39 left]\nfirst\na warning\n'
                         'kcoral_python: exit 124: the script was stopped: one kernel launch in it had run on the GPU for 10 s, '
                         'the full time limit of one launch. The output above is what it had printed by then.')

    def test_the_client_asks_unless_launch_deadline_is_off(self):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:
            self.skipTest(str(error))
        for options, sent in (({}, [None, True]), ({'launch_deadline': False}, [])):
            with tempfile.TemporaryDirectory() as directory:
                runner, seen = gpu_run.GpuRunner('http://127.0.0.1:1', directory, **options), []
                with mock.patch.object(runner, 'execute', lambda p, *args: seen.append(p)):
                    runner.tool_request({'tool': 'kcoral_python', 'arguments': ['a.py']}, b'tar')
                prepare = next(i for i in seen[0].instructions if i.get('op') == 'run')
                self.assertEqual(prepare['args'][4:], sent)


if __name__ == '__main__':
    unittest.main()
