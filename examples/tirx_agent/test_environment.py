"""Infrastructure failures must not consume further model turns or become rewards."""
import json
import tempfile
import unittest
import subprocess
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from .environment import DockerEnvironment, SandboxInfrastructureError, sandbox_runtime
from .checked_evaluator import CheckedEvaluator
from .core import run_episode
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
        runtime = {'validated': True, 'runtime_id': 'test', 'tasks': {'gemm': prepared}}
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
                       'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/rootfs'}}}
            env = EnrootEnvironment('img', task='gemm', runtime=runtime)
            with patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), \
                    patch('asyncio.create_subprocess_exec', new=AsyncMock(side_effect=RuntimeError('stop'))) as spawn:
                with self.assertRaises(RuntimeError):
                    await env.__aenter__()
            argv = spawn.call_args.args
            self.assertIn('--cpus-per-task=6', argv)
            self.assertEqual(argv[argv.index('--cpus') + 1], '6')

    def placement_runtime(self, local, shared, slots=(2, 2)):
        return {'validated': True, 'runtime_id': 'test', 'python': 'python', 'sandbox_cpus': 4, 'backend': 'enroot',
                'state_directory': local,
                'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/tmp/rootfs', 'node': 'n0'}},
                'placement': {'nodes': [
                    {'node': 'n0', 'slots': slots[0], 'state_directory': local},
                    {'node': 'n1', 'slots': slots[1], 'state_directory': shared, 'shared_state': True}]}}

    async def test_sandboxes_spread_over_nodes_by_free_slots(self):
        from . import environment
        from .enroot_environment import EnrootEnvironment
        with tempfile.TemporaryDirectory() as local, tempfile.TemporaryDirectory() as shared, \
                patch.dict(environment._ACTIVE, clear=True):
            runtime = self.placement_runtime(local, shared)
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
            idle = self.placement_runtime(local, shared, slots=(24, 0))
            self.assertIsInstance(environment.make_environment('img', task='gemm', runtime=idle), EnrootEnvironment)
            self.assertIsInstance(environment.make_environment('img', task='gemm', runtime=runtime),
                                  environment.PlacedEnvironment)

    async def test_unwritable_shared_state_falls_back_to_the_other_node(self):
        from . import environment
        with tempfile.TemporaryDirectory() as local, patch.dict(environment._ACTIVE, clear=True):
            runtime = self.placement_runtime(local, '/proc/no-such-state', slots=(1, 4))
            self.assertEqual(environment.acquire_node(runtime)['node'], 'n0')
            self.assertEqual(environment._ACTIVE, {'n0': 1, 'n1': 0})
            only = {**runtime, 'placement': {'nodes': runtime['placement']['nodes'][1:]}}
            with self.assertRaises(SandboxInfrastructureError):
                environment.acquire_node(only)

    async def test_placed_sandbox_runs_on_its_node_with_that_nodes_state(self):
        from . import environment
        with tempfile.TemporaryDirectory() as local, tempfile.TemporaryDirectory() as shared, \
                tempfile.TemporaryDirectory() as logs, patch.dict(environment._ACTIVE, clear=True):
            runtime = self.placement_runtime(local, shared)
            environment.acquire_node(runtime)  # n0 is busier, so the next sandbox goes to n1
            env = environment.make_environment('img', task='gemm', runtime=runtime, log_dir=Path(logs) / 'commands')
            with patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), \
                    patch('asyncio.create_subprocess_exec', new=AsyncMock(side_effect=RuntimeError('stop'))) as spawn:
                with self.assertRaises(RuntimeError):
                    await env.__aenter__()
            argv = spawn.call_args.args
            self.assertIn('--nodelist=n1', argv)
            self.assertTrue(argv[argv.index('--state') + 1].startswith(shared))
            self.assertEqual(argv[argv.index('--rootfs') + 1], '/tmp/rootfs')
            self.assertEqual(json.loads((Path(logs) / 'commands' / 'placement.json').read_text())['node'], 'n1')
            self.assertEqual(env.timing['sandbox_node'], 'n1')
            # A failed start returns its slot; the validated runtime itself is untouched.
            self.assertEqual(environment._ACTIVE, {'n0': 1, 'n1': 0})
            self.assertEqual(runtime['tasks']['gemm']['node'], 'n0')
            self.assertEqual(runtime['state_directory'], local)

    async def test_placed_sandbox_releases_its_slot_on_exit(self):
        from . import environment
        with tempfile.TemporaryDirectory() as local, tempfile.TemporaryDirectory() as shared, \
                patch.dict(environment._ACTIVE, clear=True):
            env = environment.make_environment('img', task='gemm', runtime=self.placement_runtime(local, shared))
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
        with tempfile.TemporaryDirectory() as local, tempfile.TemporaryDirectory() as shared, \
                patch.dict(environment._ACTIVE, clear=True):
            runtime = self.placement_runtime(local, shared)
            prepare = AsyncMock(return_value={'exit_code': 0})
            with patch('examples.tirx_agent.enroot_environment.EnrootEnvironment.__aenter__', new=AsyncMock()), \
                    patch('examples.tirx_agent.enroot_environment.EnrootEnvironment.__aexit__', new=AsyncMock()), \
                    patch('examples.tirx_agent.enroot_environment.EnrootEnvironment.judge_prepare', new=prepare), \
                    patch.object(environment, 'acquire_node', wraps=environment.acquire_node) as acquire:
                self.assertEqual(await build_judge_artifacts(runtime, 'img', 'gemm', {}, 'b200_worker.py'),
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
        with patch('examples.tirx_agent.environment.bounded_process',new=AsyncMock(side_effect=[response(1,'No such file'),response(output='true\n')])):
            with self.assertRaises(FileNotFoundError):await DockerEnvironment('unused').artifact()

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
