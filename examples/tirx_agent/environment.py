"""Disposable Docker or validated Enroot environments; no host-shell fallback."""

import uuid
import asyncio
import json
import os
import subprocess
from pathlib import Path

from .core import bounded_process


class SandboxInfrastructureError(RuntimeError):
    """The sandbox is unavailable, so the episode cannot safely continue."""


def sandbox_runtime():
    backend = os.environ.get('TIRX_SANDBOX_BACKEND', 'docker')
    if backend == 'docker':
        return {'backend': 'docker'}
    if backend != 'enroot':
        raise SandboxInfrastructureError(f'Unknown sandbox backend: {backend}')
    try:
        runtime = json.loads(Path(os.environ['TIRX_ENROOT_CONFIG']).read_text())
    except (KeyError, OSError, ValueError) as error:
        raise SandboxInfrastructureError('Enroot runtime configuration is missing or invalid') from error
    if not runtime.get('validated') or not runtime.get('runtime_id'):
        raise SandboxInfrastructureError('Enroot runtime promotion checks have not passed')
    return runtime | {'backend': 'enroot'}


def make_environment(image, *, task, runtime=None, **kwargs):
    runtime = runtime if runtime is not None else sandbox_runtime()
    if runtime['backend'] == 'docker':
        return DockerEnvironment(image, **kwargs)
    if runtime['backend'] != 'enroot':
        raise SandboxInfrastructureError(f"Unknown sandbox backend: {runtime['backend']}")
    from .enroot_environment import EnrootEnvironment
    return EnrootEnvironment(image, task=task, runtime=runtime, **kwargs)


class DockerEnvironment:
    def __init__(self, image, network="none", *, log_dir=None, memory="2g",
                 workspace_size="256m", command_timeout=30):
        self.image, self.network = image, network
        self.name = "tirx-rl-" + uuid.uuid4().hex
        self.log_dir = Path(log_dir) if log_dir else None
        self.command_count = 0
        self.memory, self.workspace_size = memory, workspace_size
        self.command_timeout = command_timeout
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    async def __aenter__(self):
        result = await bounded_process([
            "docker", "run", "--pull=never", "-d", "--name", self.name,
            "--runtime=runc", "--network", self.network, "--user", "65534:65534",
            "-e", "NVIDIA_VISIBLE_DEVICES=void", "-e", "CUDA_VISIBLE_DEVICES=",
            "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--read-only", "--pids-limit=128", "--memory=" + self.memory, "--cpus=2",
            "--tmpfs", "/workspace:rw,exec,size=" + self.workspace_size + ",mode=1777",
            "--tmpfs", "/tmp:rw,exec,size=" + self.workspace_size + ",mode=1777",
            "-e", "HOME=/workspace", "-w", "/workspace",
            "--entrypoint", "/bin/sh", self.image, "-c", "sleep infinity",
        ], timeout=60)
        if result["exit_code"] != 0 or result["timed_out"]:
            await self.__aexit__(None, None, None)
            raise SandboxInfrastructureError(f"Could not start sandbox: {result}")
        return self

    async def require_running(self):
        # Inspect outside the candidate shell. Its stdout/exit code cannot
        # impersonate a daemon failure or a healthy container.
        status = await bounded_process([
            'docker', 'inspect', '--format', '{{.State.Running}}', self.name,
        ], timeout=15)
        if status['timed_out'] or status['exit_code'] or status['output'].strip() != 'true':
            raise SandboxInfrastructureError(f'Sandbox stopped or unavailable: {status}')

    async def __aexit__(self, *_):
        await bounded_process(["docker", "rm", "-f", self.name], timeout=15)

    async def run(self, command):
        # Container-side timeout kills the command, not merely the Docker client.
        # Image must provide GNU timeout. No per-call model-controlled limits.
        self.command_count += 1
        output_path = None
        if self.log_dir:
            stem = self.log_dir / f"command-{self.command_count:03d}"
            stem.with_suffix(".sh").write_text(command)
            output_path = stem.with_suffix(".log")
        result = await bounded_process([
            "docker", "exec", self.name, "timeout", "-k", "2", str(self.command_timeout),
            "/bin/sh", "-c", command,
        ], timeout=self.command_timeout + 5, output_path=output_path)
        if result['exit_code'] or result['timed_out']:
            await self.require_running()
        return result

    async def artifact(self):
        result = await bounded_process([
            "docker", "exec", self.name, "timeout", "-k", "2", "5",
            "cat", "/workspace/kernel.py",
        ], timeout=10, limit=1_000_000)
        if result['exit_code'] or result['timed_out']:
            await self.require_running()
        if result["timed_out"] or result["exit_code"] == 124:
            raise RuntimeError("Artifact read timed out.")
        if result["exit_code"] != 0:
            raise FileNotFoundError("kernel.py")
        if result["truncated"]:
            raise RuntimeError("Artifact exceeds prototype's 1 MB limit.")
        return result["output"]

    async def snapshot(self, destination):
        with Path(destination).open('wb') as stream:
            await asyncio.to_thread(subprocess.run, ['docker', 'exec', self.name, 'tar',
                '--exclude=./cargo', '--exclude=./.cache', '-C', '/workspace', '-cf', '-', '.'],
                stdout=stream, check=True, timeout=120)
