"""Disposable Docker or validated Enroot environments; no host-shell fallback."""

import uuid
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import threading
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
    if len(placement_nodes(runtime)) > 1:
        return PlacedEnvironment(image, task=task, runtime=runtime, **kwargs)
    return EnrootEnvironment(image, task=task, runtime=runtime, **kwargs)


# Sandbox placement over several nodes of the allocation. The run's executor.json may carry
# placement.nodes, written by cluster_one_step_pithtrain.sh: one entry per node with its Slurm node
# name, its slots (how many 4-CPU, 16 GB sandbox steps its share of the allocation holds next to
# the GPU step) and the state directory its workers use. Each node runs sandboxes from its own
# verified node-local extraction of the same image, at the same path (localize_rootfs.py). The
# validated executor itself is unchanged: a placed sandbox is an EnrootEnvironment whose task entry
# names the chosen node (srun --nodelist) and whose state directory that node can see.
#
# Every sandbox (an episode's tool sandbox, a CPU gate, a judge build) goes to the node with the
# most free slots, the first listed on a tie, so long-lived tool sandboxes alternate between nodes
# and short-lived ones fill whichever has room. Slots only steer the choice; Slurm still enforces
# each node's CPUs and memory, and srun waits when a node is full. All episodes of a run share one
# process (slime's rollout worker), so a process-wide count is the whole run's.
_PLACEMENT_LOCK = threading.Lock()
_ACTIVE = {}


def placement_nodes(runtime):
    return [node for node in (runtime.get('placement') or {}).get('nodes', []) if node.get('slots', 0) > 0]


def _state_writable(node):
    """A shared state directory may sit on storage whose quota is full; an episode must not fail on
    a mkdir that the other node would have served. Node-local directories are not probed."""
    if not node.get('shared_state'):
        return True
    try:
        Path(node['state_directory']).mkdir(parents=True, exist_ok=True)
        shutil.rmtree(tempfile.mkdtemp(prefix='probe-', dir=node['state_directory']))
        return True
    except OSError:
        return False


def acquire_node(runtime):
    """Count one more sandbox on the node with the most free slots and return its entry."""
    nodes = placement_nodes(runtime)
    if not nodes:
        raise SandboxInfrastructureError('Sandbox placement lists no node with slots')
    excluded = set()
    while True:
        with _PLACEMENT_LOCK:
            candidates = [node for node in nodes if node['node'] not in excluded]
            if not candidates:
                raise SandboxInfrastructureError('No sandbox node has a writable state directory')
            chosen = max(candidates, key=lambda node: node['slots'] - _ACTIVE.get(node['node'], 0))
            _ACTIVE[chosen['node']] = _ACTIVE.get(chosen['node'], 0) + 1
        if _state_writable(chosen):
            return chosen
        release_node(chosen['node'])
        excluded.add(chosen['node'])


def release_node(name):
    with _PLACEMENT_LOCK:
        _ACTIVE[name] -= 1


def placed_runtime(runtime, task, node):
    """The runtime one sandbox on `node` uses: same validated executor, that node and its state."""
    prepared = dict(runtime['tasks'][task], node=node['node'])
    if node.get('rootfs'):
        prepared['rootfs'] = node['rootfs']
    return {**runtime, 'state_directory': node['state_directory'],
            'tasks': {**runtime['tasks'], task: prepared}}


class PlacedEnvironment:
    """An EnrootEnvironment on the node acquire_node chooses when it is entered."""

    def __init__(self, image, *, task, runtime, log_dir=None, **kwargs):
        from .enroot_environment import EnrootEnvironment
        # Fail on a bad runtime or image now, as an unplaced environment does.
        EnrootEnvironment(image, task=task, runtime=runtime, **kwargs)
        self.image, self.task, self.runtime = image, task, runtime
        self.log_dir, self.kwargs = log_dir, kwargs
        self.env = None
        self.node = None

    def __getattr__(self, name):
        env = self.__dict__.get('env')
        if env is None:
            raise AttributeError(name)
        return getattr(env, name)

    async def __aenter__(self):
        from .enroot_environment import EnrootEnvironment
        node = acquire_node(self.runtime)
        try:
            self.env = EnrootEnvironment(self.image, task=self.task, runtime=placed_runtime(self.runtime, self.task, node),
                                         log_dir=self.log_dir, **self.kwargs)
            self.node = node['node']
            self.env.timing['sandbox_node'] = self.node
            if self.log_dir:
                Path(self.log_dir, 'placement.json').write_text(json.dumps(
                    {'node': self.node, 'state_directory': node['state_directory']}))
            await self.env.__aenter__()
        except BaseException:
            release_node(node['node'])
            raise
        return self

    async def __aexit__(self, *exc):
        try:
            return await self.env.__aexit__(*exc)
        finally:
            release_node(self.node)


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
