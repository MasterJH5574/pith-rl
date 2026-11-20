"""Infrastructure failures must not consume further model turns or become rewards."""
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
