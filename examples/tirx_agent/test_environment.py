"""Infrastructure failures must not consume further model turns or become rewards."""
import asyncio
import io
import json
import tempfile
import unittest
import subprocess
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from .environment import DockerEnvironment, SandboxInfrastructureError, sandbox_runtime
from .checked_evaluator import CheckedEvaluator
from .core import bounded_process, run_episode
from .test_core import Tokenizer, Sample


def response(code=0, output='', timed_out=False):
    return dict(exit_code=code, output=output, timed_out=timed_out, truncated=False)


class InfrastructureTests(unittest.IsolatedAsyncioTestCase):
    def test_unknown_backend_never_falls_back_to_host(self):
        with patch.dict(os.environ, {'TIRX_SANDBOX_BACKEND': 'host'}):
            with self.assertRaises(SandboxInfrastructureError):
                sandbox_runtime()

    def test_unvalidated_enroot_runtime_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'runtime.json'
            config.write_text('{"validated": false, "runtime_id": "probe-only"}')
            with patch.dict(os.environ, {'TIRX_SANDBOX_BACKEND': 'enroot', 'TIRX_ENROOT_CONFIG': str(config)}):
                with self.assertRaises(SandboxInfrastructureError):
                    sandbox_runtime()

    def test_missing_enroot_runtime_is_infrastructure_failure(self):
        with patch.dict(os.environ, {'TIRX_SANDBOX_BACKEND': 'enroot', 'TIRX_ENROOT_CONFIG': '/missing/tirx-runtime.json'}):
            with self.assertRaises(SandboxInfrastructureError):
                sandbox_runtime()

    def test_enroot_task_image_mismatch_is_rejected(self):
        from .enroot_environment import EnrootEnvironment
        runtime = {'validated': True, 'runtime_id': 'test', 'tasks': {'gemm': {'source_image': 'other'}}}
        with self.assertRaises(SandboxInfrastructureError):
            EnrootEnvironment('expected', task='gemm', runtime=runtime)

    def test_enroot_sandbox_cpus_follow_runtime_and_are_bounded(self):
        from .enroot_environment import EnrootEnvironment
        prepared = {'source_image': 'img', 'rootfs': '/rootfs'}
        runtime = {'validated': True, 'runtime_id': 'test', 'tasks': {'gemm': prepared},
                   'task_files': {'gemm': {'/opt/a': {}}}}
        self.assertEqual(EnrootEnvironment('img', task='gemm', runtime=runtime).cpus, 2)
        self.assertEqual(EnrootEnvironment('img', task='gemm', runtime={**runtime, 'sandbox_cpus': 8}).cpus, 8)
        for unsupported in (1, 3, 16):
            with self.assertRaises(SandboxInfrastructureError):
                EnrootEnvironment('img', task='gemm', runtime={**runtime, 'sandbox_cpus': unsupported})

    async def test_enroot_sandbox_cpus_reach_step_and_worker(self):
        from .enroot_environment import EnrootEnvironment
        with tempfile.TemporaryDirectory() as directory:
            runtime = {'validated': True, 'runtime_id': 'test', 'python': 'python', 'sandbox_cpus': 6,
                       'state_directory': directory,
                       'task_files': {'gemm': {'/opt/a': {}}},
                       'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/rootfs'}}}
            env = EnrootEnvironment('img', task='gemm', runtime=runtime)
            with patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), \
                    patch('asyncio.create_subprocess_exec', new=AsyncMock(side_effect=RuntimeError('stop'))) as spawn:
                with self.assertRaises(RuntimeError):
                    await env.__aenter__()
            argv = spawn.call_args.args
            self.assertIn('--cpus-per-task=6', argv)
            self.assertEqual(argv[argv.index('--cpus') + 1], '6')

    def placement_runtime(self, state, slots=(2, 2)):
        return {'validated': True, 'runtime_id': 'test', 'python': 'python', 'sandbox_cpus': 4, 'backend': 'enroot',
                'state_directory': state,
                'task_files': {'gemm': {'/opt/a': {}}},
                'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/tmp/rootfs', 'node': 'n0'}},
                'placement': {'nodes': [
                    {'node': node, 'slots': count, 'state_directory': state} for node, count in zip(('n0', 'n1'), slots)]}}

    async def test_sandboxes_spread_over_nodes_by_free_slots(self):
        from . import environment
        from .enroot_environment import EnrootEnvironment
        with tempfile.TemporaryDirectory() as local, patch.dict(environment._ACTIVE, clear=True):
            runtime = self.placement_runtime(local)
            chosen = [environment.acquire_node(runtime)['node'] for _ in range(5)]
            # Alternate while both have room, then the least oversubscribed (n0 on a tie).
            self.assertEqual(chosen, ['n0', 'n1', 'n0', 'n1', 'n0'])
            environment.release_node('n0')
            environment.release_node('n0')
            self.assertEqual(environment.acquire_node(runtime)['node'], 'n0')
            self.assertEqual(environment._ACTIVE, {'n0': 2, 'n1': 2})
            # One listed node, or a node without slots, keeps the unplaced executor as before.
            single = {**runtime, 'placement': {'nodes': runtime['placement']['nodes'][:1]}}
            self.assertIsInstance(environment.make_environment('img', task='gemm', runtime=single), EnrootEnvironment)
            idle = self.placement_runtime(local, slots=(24, 0))
            self.assertIsInstance(environment.make_environment('img', task='gemm', runtime=idle), EnrootEnvironment)
            self.assertIsInstance(environment.make_environment('img', task='gemm', runtime=runtime),
                                  environment.PlacedEnvironment)

    async def test_one_node_other_than_this_one_takes_every_sandbox(self):
        from . import environment
        with tempfile.TemporaryDirectory() as local, patch.dict(environment._ACTIVE, clear=True):
            runtime = self.placement_runtime(local, slots=(0, 24))
            listed = {**runtime, 'placement': {'nodes': runtime['placement']['nodes'][1:]}}
            for each in (runtime, listed):
                env = environment.make_environment('img', task='gemm', runtime=each)
                self.assertIsInstance(env, environment.PlacedEnvironment)
                with patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), \
                        patch('asyncio.create_subprocess_exec', new=AsyncMock(side_effect=RuntimeError('stop'))) as spawn:
                    with self.assertRaises(RuntimeError):
                        await env.__aenter__()
                self.assertIn('--nodelist=n1', spawn.call_args.args)
            self.assertEqual([environment.acquire_node(runtime)['node'] for _ in range(30)], ['n1'] * 30)
            with self.assertRaises(SandboxInfrastructureError):
                environment.acquire_node(self.placement_runtime(local, slots=(0, 0)))

    def test_the_state_directory_is_made_and_removed_on_the_steps_node(self):
        from .enroot_environment import STATE_COMMAND
        with tempfile.TemporaryDirectory() as root:
            for stderr_here in (False, True):  # another node's /tmp, or this process's own
                state = Path(root) / 'run' / 'workers' / 'tirx-enroot-x' / 'sandbox'
                if stderr_here:
                    state.parent.mkdir(parents=True)
                    (state.parent / 'worker.stderr').write_text('kept')
                done = subprocess.run(['/bin/sh', '-c', STATE_COMMAND, str(state), '/bin/sh', '-c',
                                       'mkdir "$1/workspace"; stat -c %a "$1"; cat; exit 7', 'worker', str(state)],
                                      input='rpc', capture_output=True, text=True)
                self.assertEqual((done.returncode, done.stdout, done.stderr), (7, '700\nrpc', ''))
                self.assertEqual([p.name for p in (Path(root) / 'run' / 'workers').rglob('*')],
                                 ['tirx-enroot-x', 'worker.stderr'] if stderr_here else [])
            blocked = subprocess.run(['/bin/sh', '-c', STATE_COMMAND, '/proc/none/sandbox', 'echo', 'ran'],
                                     capture_output=True, text=True)
            self.assertEqual((blocked.returncode, blocked.stdout), (1, ''))

    async def test_placed_sandbox_runs_on_its_node_with_that_nodes_state(self):
        from . import environment
        with tempfile.TemporaryDirectory() as local, tempfile.TemporaryDirectory() as logs, patch.dict(environment._ACTIVE, clear=True):
            runtime = self.placement_runtime(local)
            environment.acquire_node(runtime)  # n0 is busier, so the next sandbox goes to n1
            env = environment.make_environment('img', task='gemm', runtime=runtime, log_dir=Path(logs) / 'commands')
            with patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), \
                    patch('asyncio.create_subprocess_exec', new=AsyncMock(side_effect=RuntimeError('stop'))) as spawn:
                with self.assertRaises(RuntimeError):
                    await env.__aenter__()
            argv = spawn.call_args.args
            self.assertIn('--nodelist=n1', argv)
            self.assertTrue(argv[argv.index('--state') + 1].startswith(local))
            self.assertEqual(argv[argv.index('--rootfs') + 1], '/tmp/rootfs')
            self.assertEqual(json.loads((Path(logs) / 'commands' / 'placement.json').read_text())['node'], 'n1')
            self.assertEqual(env.timing['sandbox_node'], 'n1')
            # A failed start returns its slot; the validated runtime itself is untouched.
            self.assertEqual(environment._ACTIVE, {'n0': 1, 'n1': 0})
            self.assertEqual(runtime['tasks']['gemm']['node'], 'n0')
            self.assertEqual(runtime['state_directory'], local)

    async def test_placed_sandbox_releases_its_slot_on_exit(self):
        from . import environment
        with tempfile.TemporaryDirectory() as local, patch.dict(environment._ACTIVE, clear=True):
            env = environment.make_environment('img', task='gemm', runtime=self.placement_runtime(local))
            with patch('examples.tirx_agent.enroot_environment.EnrootEnvironment.__aenter__', new=AsyncMock()), \
                    patch('examples.tirx_agent.enroot_environment.EnrootEnvironment.__aexit__', new=AsyncMock()), \
                    patch('examples.tirx_agent.enroot_environment.EnrootEnvironment.run',
                          new=AsyncMock(return_value=response())):
                async with env as entered:
                    self.assertIs(entered, env)
                    self.assertEqual(environment._ACTIVE, {'n0': 1})
                    self.assertEqual((await env.run('true'))['exit_code'], 0)
            self.assertEqual(environment._ACTIVE, {'n0': 0})

    async def test_judge_build_is_placed_like_any_sandbox(self):
        from . import environment
        from .judge_build import build_judge_artifacts
        with tempfile.TemporaryDirectory() as local, patch.dict(environment._ACTIVE, clear=True):
            runtime = self.placement_runtime(local)
            prepare = AsyncMock(return_value={'exit_code': 0})
            with patch('examples.tirx_agent.enroot_environment.EnrootEnvironment.__aenter__', new=AsyncMock()), \
                    patch('examples.tirx_agent.enroot_environment.EnrootEnvironment.__aexit__', new=AsyncMock()), \
                    patch('examples.tirx_agent.enroot_environment.EnrootEnvironment.judge_prepare', new=prepare), \
                    patch.object(environment, 'acquire_node', wraps=environment.acquire_node) as acquire:
                self.assertEqual(await build_judge_artifacts(runtime, 'img', 'gemm', {}, 'gemm_worker.py'),
                                 {'exit_code': 0})
            acquire.assert_called_once()
            self.assertEqual(environment._ACTIVE, {'n0': 0})

    async def test_enroot_worker_loss_never_grades_or_calls_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluator = CheckedEvaluator(Path(directory), 'image', 'http://unused',
                execution_runtime={'backend': 'enroot'})
            evaluator.gpu = AsyncMock()
            environment = AsyncMock()
            environment.__aenter__.side_effect = SandboxInfrastructureError('worker lost')
            with patch('examples.tirx_agent.checked_evaluator.make_environment', return_value=environment):
                with self.assertRaises(SandboxInfrastructureError):
                    await evaluator('source', {})
            evaluator.gpu.assert_not_called()

    async def test_daemon_loss_interrupts_command(self):
        env= DockerEnvironment('unused')
        with patch('examples.tirx_agent.environment.bounded_process',new=AsyncMock(side_effect=[
                response(1,'Cannot connect to the Docker daemon'), response(1,'daemon unavailable')])) as process:
            with self.assertRaises(SandboxInfrastructureError):await env.run('echo test')
        self.assertEqual(process.await_count,2)
        self.assertEqual(process.call_args.args[0][1],'inspect')

    async def test_model_output_cannot_fake_outage(self):
        env=DockerEnvironment('unused');failed=response(1,'Cannot connect to the Docker daemon')
        with patch('examples.tirx_agent.environment.bounded_process',new=AsyncMock(side_effect=[failed,response(output='true\n')])):
            self.assertEqual(await env.run('command that fails'),failed)

    async def test_dead_container_is_not_a_missing_kernel(self):
        env=DockerEnvironment('unused')
        for status in (response(1,'No such container'),response(output='false\n'),response(timed_out=True)):
            with self.subTest(status=status), patch('examples.tirx_agent.environment.bounded_process',new=AsyncMock(side_effect=[response(1),status])):
                with self.assertRaises(SandboxInfrastructureError):await env.artifact()

    async def test_real_missing_kernel_keeps_original_feedback(self):
        with patch('examples.tirx_agent.environment.bounded_process',new=AsyncMock(side_effect=[response(66,'No such file'),response(output='true\n')])):
            with self.assertRaises(FileNotFoundError):await DockerEnvironment('unused').artifact()

    async def test_a_sandbox_that_does_not_start_is_not_the_models_time(self):
        from . import enroot_environment, episode_clock
        from .judge_build import build_judge_artifacts
        with tempfile.TemporaryDirectory() as directory:
            runtime = {'validated': True, 'backend': 'enroot', 'runtime_id': 'test', 'sandbox_cpus': 4, 'python': 'python3',
                       'state_directory': directory, 'task_files': {'gemm': {'/opt/a': {}}},
                       'tasks': {'gemm': {'source_image': 'img', 'rootfs': directory}}}

            async def late(*command, **options):
                now[0] += 1800.
                return await start('sh', '-c', 'echo "Unable to create step" >&2', **options)
            start, now = asyncio.create_subprocess_exec, [1000.]
            clock = episode_clock.EpisodeClock(5400, now=lambda: now[0])
            token = episode_clock.CLOCK.set(clock)
            try:
                with patch.dict(os.environ, SLURM_JOB_ID='7'), patch.object(asyncio, 'create_subprocess_exec', late), \
                        patch.object(enroot_environment.time, 'time', lambda: now[0]):
                    for i, enter in enumerate((
                            lambda: enroot_environment.EnrootEnvironment('img', task='gemm', runtime=runtime).__aenter__(),
                            lambda: build_judge_artifacts(runtime, 'img', 'gemm', {}, 'gemm_worker.py'),
                            lambda: CheckedEvaluator(Path(directory), 'img', 'url', execution_runtime=runtime)('x', {})), 1):
                        with self.assertRaisesRegex(SandboxInfrastructureError, 'Unable to create step'):
                            await enter()
                        self.assertEqual(dict(clock.waits), {'sandbox_queue': 1800. * i})
            finally:
                episode_clock.CLOCK.reset(token)
            self.assertEqual(clock.model_seconds(), 0.)
            timing = json.loads((Path(directory) / 'preflight-001.timing.json').read_text())
            self.assertEqual(timing['durations']['failed_start'], 1800.)

    async def test_only_a_regular_kernel_file_is_read(self):
        """The sandboxes' own shell command on real files: anything else is no kernel, at once."""
        from . import enroot_worker
        from .core import read_kernel
        from .enroot_environment import EnrootEnvironment
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            live = subprocess.Popen(['sleep', '60'])  # its pagemap reads without end; /proc/self is a process that ended
            self.addCleanup(live.wait)
            self.addCleanup(live.kill)
            (root / 'other.py').write_text('source\n')
            os.mkfifo(root / 'pipe')
            kernel = root / 'kernel.py'
            argv = [part.replace('/workspace', directory) for part in enroot_worker.ARTIFACT_ARGV]
            self.assertEqual(argv[2].count(str(kernel)), 1)

            async def request(method):
                return enroot_worker.execute(argv, timeout=5, limit=1_000_000)

            async def docker(command, **options):
                self.assertEqual(command[-3:], enroot_worker.ARTIFACT_ARGV)
                return await bounded_process(argv, **{**options, 'timeout': 5})
            sandbox = DockerEnvironment('unused')
            sandbox.require_running = AsyncMock()
            enroot = SimpleNamespace(request=request)
            enroot.artifact = lambda: EnrootEnvironment.artifact(enroot)
            made = {'file': lambda: kernel.write_text('source\n'), 'link to a file': lambda: kernel.symlink_to('other.py'),
                    'pipe': lambda: os.mkfifo(kernel), 'link to a pipe': lambda: kernel.symlink_to('pipe'),
                    'device': lambda: kernel.symlink_to('/dev/zero'), 'directory': kernel.mkdir,
                    'unreadable': lambda: (kernel.write_text('source\n'), kernel.chmod(0)),
                    **{f'link to {path}': lambda path=path: kernel.symlink_to(path)
                       for path in ('/proc/self/mem', '/proc/self/attr/exec', '/proc/self/pagemap',
                                    f'/proc/{live.pid}/pagemap')},
                    'dangling link': lambda: kernel.symlink_to('none'), 'nothing': lambda: None}
            for name, make in made.items():
                make()
                expected = ('source\n', None) if name in ('file', 'link to a file') else (None, 'missing')
                with self.subTest(name), patch('examples.tirx_agent.environment.bounded_process', docker):
                    for environment in (enroot, sandbox):
                        started = time.monotonic()
                        self.assertEqual(await read_kernel(environment), expected)
                        self.assertLess(time.monotonic() - started, 4)
                if name == 'directory':
                    kernel.rmdir()
                else:
                    kernel.unlink(missing_ok=True)
            # cat's own failure is the file's. One that is killed or not there may be ours, and so may the
            # entry script's exit 1, before the shell.
            kernel.write_text('source\n')
            shell = list(argv)
            argv[2] = shell[2].replace('cat "$p"', '(exit 1)')
            self.assertNotEqual(argv, shell)
            self.assertEqual(await read_kernel(enroot), (None, 'missing'))
            for command, code in (([*shell[:2], shell[2].replace('cat "$p"', "sh -c 'kill -9 $$'")], 137),
                                  ([*shell[:2], shell[2].replace('cat "$p"', 'no-such-program')], 127),
                                  ([*shell[:2], shell[2].replace('readlink -f', "sh -c 'kill -9 $$'")], 137),
                                  ([sys.executable, '-c', 'raise OSError', *shell], 1)):
                argv[:] = command
                for environment in (enroot, sandbox):
                    with self.subTest(command), patch('examples.tirx_agent.environment.bounded_process', docker):
                        self.assertEqual(await read_kernel(environment), (None, 'read_failed'))
                        with self.assertRaisesRegex(RuntimeError, f'exit {code}$'):
                            await environment.artifact()
        self.assertIn('argv, limit = ARTIFACT_ARGV, 1_000_000', Path(enroot_worker.__file__).read_text())
        self.assertEqual(enroot_worker.ARTIFACT_SECONDS, 60)
        self.assertEqual(enroot_worker.REQUEST_SECONDS['artifact'], enroot_worker.ARTIFACT_SECONDS)
        self.assertIn('seconds = min(args.timeout, REQUEST_SECONDS.get(method, args.timeout))',
                      Path(enroot_worker.__file__).read_text())
        self.assertIn('argv, timeout=seconds, limit=limit,', Path(enroot_worker.__file__).read_text())

    async def test_command_timeout_in_live_sandbox_remains_feedback(self):
        timeout=response(124,timed_out=True)
        with patch('examples.tirx_agent.environment.bounded_process',new=AsyncMock(side_effect=[timeout,response(output='true\n')])):
            self.assertEqual(await DockerEnvironment('unused').run('slow command'),timeout)

    async def test_successful_command_avoids_extra_roundtrip(self):
        with patch('examples.tirx_agent.environment.bounded_process',new=AsyncMock(return_value=response(output='ok'))) as process:
            self.assertEqual((await DockerEnvironment('unused').run('echo ok'))['output'],'ok')
            self.assertEqual(process.await_count,1)

    async def test_unavailable_cpu_sandbox_never_grades_or_calls_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            evaluator=CheckedEvaluator(Path(d),'image','http://unused')
            evaluator.gpu=AsyncMock()
            with patch('examples.tirx_agent.checked_evaluator.subprocess.run',return_value=subprocess.CompletedProcess([],125,'','Cannot connect to the Docker daemon')):
                with self.assertRaises(SandboxInfrastructureError):await evaluator('source',{})
            evaluator.gpu.assert_not_called()
            self.assertIn('Cannot connect',(Path(d)/'preflight-001.stderr').read_text())

    async def test_episode_stops_after_first_infrastructure_failure(self):
        tok=Tokenizer();sample=Sample()
        ids=tok.encode('{"name":"run_command","arguments":{"command":"echo test"}}')
        infer=AsyncMock(return_value={'meta_info':{'output_token_logprobs':[[-.1,i,None] for i in ids], 'finish_reason':{'type':'stop'}}})
        env=SimpleNamespace(run=AsyncMock(side_effect=SandboxInfrastructureError('daemon gone')))
        judge=AsyncMock()
        with self.assertRaises(SandboxInfrastructureError):
            await run_episode(SimpleNamespace(),sample,tok,infer,env,judge,max_turns=10)
        self.assertEqual(infer.await_count,1)
        judge.assert_not_called()
        self.assertEqual(len(sample.metadata['tirx_events']),1)


class FakeSandbox:
    """A sandbox that fails to start with `start_error`, writing srun's stderr as the real one's
    exit does, or starts and fails its run with `run_error`."""

    def __init__(self, log_dir, start_error=None, run_error=None, stderr='', node='node-a'):
        self.log_dir, self.start_error, self.run_error = Path(log_dir), start_error, run_error
        self.stderr, self.node, self.exited = stderr, node, False

    async def __aenter__(self):
        if self.start_error:
            await self.__aexit__(None, None, None)
            raise self.start_error
        return self

    async def __aexit__(self, *_):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / 'worker.stderr').write_text(self.stderr)
        self.exited = True

    async def run(self, command):
        if self.run_error:
            raise self.run_error
        return response(output=command)


def readiness_timeout():
    """What EnrootEnvironment raises when its worker never reports ready."""
    try:
        try:
            raise asyncio.TimeoutError()
        except asyncio.TimeoutError as error:
            raise SandboxInfrastructureError('Enroot worker RPC failed') from error
    except SandboxInfrastructureError as error:
        return error


PENDING = ('srun: Cancelled pending job step with signal 15\n'
           'srun: error: Unable to create step for job 1: Job/step already completing or completed\n')


class SandboxFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_sandbox_that_fails_to_start_is_retried_once_fresh(self):
        from .environment import SandboxTracker, open_sandbox
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d, 'episode', 'commands')
            made = [FakeSandbox(logs, start_error=readiness_timeout(), stderr=PENDING), FakeSandbox(logs)]
            tracker = SandboxTracker()
            async with open_sandbox(lambda: made.pop(0), logs, tracker, retries=1) as env:
                self.assertEqual((await env.run('echo'))['output'], 'echo')
                self.assertEqual(tracker.call, 'run')
            self.assertTrue(tracker.entered and tracker.env.exited and not made)
            [attempt] = tracker.attempts
            self.assertTrue(attempt['step_pending'] and attempt['timed_out'] and not attempt['started'])
            self.assertEqual(attempt['call'], 'start')
            self.assertIn('never started on node-a', attempt['summary'])
            # The failed attempt's evidence stays beside the live sandbox's logs.
            self.assertIn('Cancelled pending', Path(d, 'episode', 'commands-failed1', 'worker.stderr').read_text())
            self.assertEqual(Path(attempt['worker_stderr']).parent.name, 'commands-failed1')

    async def test_without_retries_a_start_failure_raises_at_once(self):
        from .environment import SandboxTracker, open_sandbox
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d, 'commands')
            made = [FakeSandbox(logs, start_error=readiness_timeout(), stderr=PENDING), FakeSandbox(logs)]
            tracker = SandboxTracker()
            with self.assertRaises(SandboxInfrastructureError) as caught:
                async with open_sandbox(lambda: made.pop(0), logs, tracker):
                    self.fail('never entered')
            self.assertEqual(len(made), 1)
            evidence = tracker.evidence(caught.exception, logs)
            self.assertTrue(evidence['step_pending'])
            self.assertEqual(evidence['error_chain'][0], 'SandboxInfrastructureError: Enroot worker RPC failed')
            self.assertTrue(evidence['error_chain'][1].startswith('TimeoutError'))

    async def test_a_worker_that_exits_at_start_is_not_a_pending_step(self):
        from .environment import SandboxTracker, open_sandbox
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d, 'commands')
            error = SandboxInfrastructureError('Enroot worker exited: enroot-mount failed')
            made = [FakeSandbox(logs, start_error=error, stderr='enroot-mount failed\n') for _ in range(2)]
            tracker = SandboxTracker()
            with self.assertRaises(SandboxInfrastructureError) as caught:
                async with open_sandbox(lambda: made.pop(0), logs, tracker, retries=1):
                    pass
            evidence = tracker.evidence(caught.exception, logs)
            self.assertFalse(evidence['step_pending'] or evidence['timed_out'])
            self.assertEqual(len(tracker.attempts), 1)
            self.assertIn('did not start on node-a', evidence['summary'])

    async def test_a_failure_inside_a_started_sandbox_names_its_call(self):
        from .environment import SandboxTracker, open_sandbox
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d, 'commands')
            sandbox = FakeSandbox(logs, run_error=SandboxInfrastructureError('Enroot worker disconnected'))
            tracker = SandboxTracker()
            with self.assertRaises(SandboxInfrastructureError) as caught:
                async with open_sandbox(lambda: sandbox, logs, tracker, retries=1) as env:
                    await env.run('make')
            self.assertTrue(sandbox.exited)
            evidence = tracker.evidence(caught.exception, logs)
            self.assertEqual((evidence['call'], evidence['node'], evidence['started']), ('run', 'node-a', True))
            self.assertFalse(evidence['step_pending'])

    async def test_a_pending_evaluation_sandbox_is_read_from_its_own_log(self):
        from .environment import SandboxTracker, open_sandbox
        with tempfile.TemporaryDirectory() as d:
            logs, evaluations = Path(d, 'commands'), Path(d, 'evaluations')
            gate = evaluations / 'preflight-001.sandbox'
            gate.mkdir(parents=True)
            (gate / 'worker.stderr').write_text(PENDING)
            tracker = SandboxTracker()
            async with open_sandbox(lambda: FakeSandbox(logs), logs, tracker):
                tracker.call = 'evaluate'
            evidence = tracker.evidence(readiness_timeout(), logs, side_root=evaluations)
            self.assertTrue(evidence['step_pending'] and evidence['started'])
            self.assertEqual(evidence['call'], 'evaluate')
            self.assertIn('for evaluate never started', evidence['summary'])

    async def test_candidate_driven_failures_are_not_retried(self):
        from .environment import SandboxTracker, open_sandbox, candidate_driven
        error = SandboxInfrastructureError('Workspace snapshot failed or exceeded 64 MiB')
        self.assertTrue(candidate_driven(error))
        self.assertFalse(candidate_driven(SandboxInfrastructureError('Enroot worker RPC failed')))
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d, 'commands')
            made = [FakeSandbox(logs, start_error=error), FakeSandbox(logs)]
            with self.assertRaises(SandboxInfrastructureError):
                async with open_sandbox(lambda: made.pop(0), logs, SandboxTracker(), retries=1):
                    pass
            self.assertEqual(len(made), 1)

    def test_a_persistent_sandbox_failure_excludes_except_where_it_must_stop(self):
        from .generate import SANDBOX_RETRIES, excludes_sandbox_failure, sandbox_failure_cause
        self.assertEqual(SANDBOX_RETRIES, 1)
        infrastructure = SandboxInfrastructureError('Enroot worker RPC failed')
        self.assertTrue(excludes_sandbox_failure(infrastructure, evaluation=False))
        self.assertFalse(excludes_sandbox_failure(infrastructure, evaluation=True))
        snapshot = SandboxInfrastructureError('Workspace snapshot failed or exceeded 64 MiB')
        self.assertFalse(excludes_sandbox_failure(snapshot, evaluation=False))
        cause = sandbox_failure_cause({'call': 'start', 'summary': 'Sandbox step never started on n'})
        self.assertEqual((cause['failure_kind'], cause['stage']), ('sandbox_infrastructure', 'start'))


class InterruptedEpisodeTests(unittest.IsolatedAsyncioTestCase):
    """An episode a run stop or cancel ends in flight is dumped by generate's finally (2026-12-09:
    5231244.846 episodes 7 and 8 read as completed without a reward); its trace says so."""

    def sample(self):
        status = SimpleNamespace(COMPLETED='completed', ABORTED='aborted')
        return SimpleNamespace(Status=status, status=status.COMPLETED, metadata={})

    def test_an_exception_or_a_cancel_marks_the_sample_aborted(self):
        from .generate import mark_interrupted
        sample = self.sample()
        mark_interrupted(sample, None)  # generate returned: unchanged
        self.assertEqual((sample.status, sample.metadata), ('completed', {}))
        mark_interrupted(sample, asyncio.CancelledError())
        self.assertEqual(sample.status, 'aborted')
        self.assertEqual(sample.metadata['tirx_interrupted']['reason'], 'cancelled')
        sample = self.sample()
        mark_interrupted(sample, RuntimeError("{'kind': 'runtime', 'message': 'judge failed'}"))
        self.assertEqual(sample.metadata['tirx_interrupted'],
                         {'reason': 'error', 'error': "RuntimeError: {'kind': 'runtime', 'message': 'judge failed'}"})

    async def test_a_cancelled_task_reaches_the_finally_with_its_cancel(self):
        # generate's own pattern: the finally reads the propagating exception, and one a caller
        # handles around the call is not the episode's.
        import sys
        from .generate import mark_interrupted
        started = asyncio.Event()

        async def episode(sample):
            outside = sys.exc_info()[1]
            try:
                started.set()
                await asyncio.sleep(60)
            finally:
                ending = sys.exc_info()[1]
                mark_interrupted(sample, None if ending is outside else ending)

        cancelled = self.sample()
        task = asyncio.create_task(episode(cancelled))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(cancelled.metadata['tirx_interrupted']['reason'], 'cancelled')

        async def finished(sample):
            outside = sys.exc_info()[1]
            try:
                return sample
            finally:
                ending = sys.exc_info()[1]
                mark_interrupted(sample, None if ending is outside else ending)
        try:
            raise ValueError('handled by the caller')
        except ValueError:
            done = await finished(self.sample())
        self.assertEqual((done.status, done.metadata), ('completed', {}))


class SnapshotTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_workspace_too_large_to_snapshot_skips_the_snapshot(self):
        from .generate import snapshot_workspace
        with tempfile.TemporaryDirectory() as d:
            metadata = {}
            env = SimpleNamespace(snapshot=AsyncMock(
                side_effect=SandboxInfrastructureError('Workspace snapshot failed or exceeded 64 MiB')))
            with patch('sys.stdout', new=io.StringIO()):
                await snapshot_workspace(env, Path(d), metadata)
            self.assertIn('64 MiB', metadata['tirx_snapshot_skipped'])
            env.snapshot = AsyncMock(side_effect=SandboxInfrastructureError('Enroot worker disconnected'))
            with self.assertRaises(SandboxInfrastructureError):
                await snapshot_workspace(env, Path(d), {})
            env.snapshot = AsyncMock()
            metadata = {}
            await snapshot_workspace(env, Path(d), metadata)
            env.snapshot.assert_awaited_once_with(Path(d) / 'workspace-first.tar')
            self.assertEqual(metadata, {})
