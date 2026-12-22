"""Disposable Docker or validated Enroot environments; no host-shell fallback."""

import uuid
import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .core import bounded_process


class SandboxInfrastructureError(RuntimeError):
    """The sandbox is unavailable, so the episode cannot safely continue."""


# A sandbox failure whose cause the episode's own workspace can produce. It must never exclude an
# episode (an escape from its grade): its caller handles it (generate.py records a skipped
# workspace snapshot and goes on), and anywhere else it stops the run. A CPU gate whose output
# overflows is not a sandbox failure at all: checked_evaluator reports the candidate ungraded.
CANDIDATE_DRIVEN_FAILURES = ('Workspace snapshot failed or exceeded 64 MiB',)
# What srun writes when the sandbox's step never left the allocation's queue (no free CPUs or
# memory for it), and what it writes when that pending step is cancelled.
STEP_PENDING_MARKERS = ('Cancelled pending job step', 'step creation temporarily disabled',
                        'Requested nodes are busy')
# The sandbox methods whose failures name the call that failed.
SANDBOX_CALLS = ('run', 'artifact', 'snapshot', 'request', 'judge_prepare')


def candidate_driven(error):
    return str(error).startswith(CANDIDATE_DRIVEN_FAILURES)


def error_chain(error):
    """Each exception behind `error`, outermost first: its type and message."""
    chain, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        chain.append(f'{type(error).__name__}: {error}'[:1000])
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return chain


class SandboxTracker:
    """An episode's sandbox and the last call made to it, kept for the failure record.

    open_sandbox fills it; wrap() returns the sandbox with each SANDBOX_CALLS method noting its
    name in `call` before it runs. The caller sets `call` itself for work done in other sandboxes
    (an evaluation's CPU gate or judge build)."""

    def __init__(self):
        self.env, self.call, self.entered, self.attempts = None, None, False, []

    def wrap(self, env):
        tracker = self

        class Tracked:
            def __getattr__(self, name):
                attribute = getattr(env, name)
                if name not in SANDBOX_CALLS or not callable(attribute):
                    return attribute

                async def call(*args, **kwargs):
                    tracker.call = name
                    return await attribute(*args, **kwargs)
                return call
        return Tracked()

    def evidence(self, error, log_dir=None, side_root=None):
        """The record of a failure of this sandbox: the error and its cause chain, the node, the
        call, and whether the sandbox's srun step ever started. Read after the sandbox has exited,
        which copies the worker's stderr into its log directory. For a failure in another sandbox
        beside it (an evaluation), side_root is where those sandboxes log; the newest worker
        stderr there tells whether that one's step ever started."""
        env = self.env
        inner = getattr(env, '__dict__', {}).get('env') or env
        timing = getattr(inner, 'timing', None) or {}
        node = (getattr(env, '__dict__', {}).get('node') or timing.get('sandbox_node')
                or (getattr(inner, 'prepared', None) or {}).get('node'))
        log_dir = log_dir or getattr(env, 'log_dir', None) or getattr(inner, 'log_dir', None)
        source = Path(log_dir, 'worker.stderr') if log_dir else None
        if side_root is not None:
            logs = sorted(Path(side_root).rglob('worker.stderr'), key=lambda path: path.stat().st_mtime)
            source = logs[-1] if logs else None
        stderr = source.read_text(errors='replace')[-2500:] if source and source.exists() else ''
        started = self.entered
        pending = ((not started or side_root is not None)
                   and any(marker in stderr for marker in STEP_PENDING_MARKERS))
        chain = error_chain(error)
        where = f' on {node}' if node else ''
        if pending and started:
            summary = (f'Sandbox step for {self.call} never started: srun still waited for free CPUs or '
                       f'memory in the allocation when the readiness wait ended ({error})')
        elif pending:
            summary = (f'Sandbox step never started{where}: srun still waited for free CPUs or memory in the '
                       f'allocation when the readiness wait ended ({error})')
        elif not started:
            summary = f'Sandbox did not start{where}: {error}'
        else:
            summary = f'Sandbox call {self.call}{where} failed: {error}'
        return {'failure_kind': 'sandbox_infrastructure', 'summary': summary, 'error': str(error),
                'error_type': type(error).__name__, 'error_chain': chain, 'call': self.call if started else 'start',
                'node': node, 'started': started, 'step_pending': pending,
                'timed_out': any(item.startswith(('TimeoutError', 'CancelledError')) for item in chain[1:]),
                'worker_stderr_tail': stderr, 'worker_stderr': str(source) if source else None,
                'start_attempts': list(self.attempts), 'time': time.time()}


@contextlib.asynccontextmanager
async def open_sandbox(factory, log_dir, tracker, retries=0):
    """Enter the sandbox `factory()` makes; on SandboxInfrastructureError while it starts, try a
    fresh one up to `retries` more times. A failed attempt's log directory is kept beside the
    next one's as <log_dir>-failed<n>, and its evidence in tracker.attempts. Yields the tracked
    sandbox (SandboxTracker.wrap)."""
    log_dir = Path(log_dir)
    for attempt in range(retries + 1):
        tracker.env, tracker.call, tracker.entered = factory(), 'start', False
        try:
            env = await tracker.env.__aenter__()
        except SandboxInfrastructureError as error:
            if attempt == retries or candidate_driven(error):
                raise
            record = tracker.evidence(error, log_dir)
            failed = log_dir.with_name(f'{log_dir.name}-failed{attempt + 1}')
            if log_dir.exists():
                log_dir.rename(failed)
                record['worker_stderr'] = str(failed / 'worker.stderr')
            tracker.attempts.append(record)
            print(f'{log_dir.parent.name}: {record["summary"]}; starting a fresh sandbox '
                  f'(retry {attempt + 1} of {retries})', flush=True)
            continue
        tracker.entered = True
        break
    failure = None
    try:
        yield tracker.wrap(env)
    except BaseException as error:
        failure = error
        raise
    finally:
        await tracker.env.__aexit__(type(failure) if failure else None, failure,
                                    failure.__traceback__ if failure else None)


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


def make_environment(image, *, task, runtime=None, shape=None, **kwargs):
    """A sandbox of the task; shape names a non-default shape of a registry task (Enroot only)."""
    runtime = runtime if runtime is not None else sandbox_runtime()
    if runtime['backend'] == 'docker':
        kwargs.pop('step_seconds', None)  # a Docker container has no Slurm step
        if kwargs.pop('start_guide', False):
            raise SandboxInfrastructureError('Start-kernel episodes need the Enroot backend')
        if shape is not None:
            raise SandboxInfrastructureError('Non-default task shapes need the Enroot backend')
        return DockerEnvironment(image, **kwargs)
    if shape is not None:
        kwargs['shape'] = shape
    if runtime['backend'] != 'enroot':
        raise SandboxInfrastructureError(f"Unknown sandbox backend: {runtime['backend']}")
    from .enroot_environment import EnrootEnvironment
    if len(placement_nodes(runtime)) > 1:
        return PlacedEnvironment(image, task=task, runtime=runtime, **kwargs)
    return EnrootEnvironment(image, task=task, runtime=runtime, **kwargs)


# Sandbox placement over several nodes of the allocation. The run's executor.json may carry
# placement.nodes, written by cluster_one_step_pithtrain.sh: one entry per node with its Slurm node
# name, its slots (how many sandbox steps its share of the allocation holds next to the GPU step;
# a slot is one sandbox of any size: a tool sandbox at sandbox_cpus and 32 GB, a judge
# build at sandbox_cpus and 16 GB, a CPU gate at gate_cpus and 32 GB) and the state directory its workers use. Each node runs sandboxes from its own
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
        from .enroot_worker import ARTIFACT_ARGV, ARTIFACT_MISSING
        result = await bounded_process([
            "docker", "exec", self.name, "timeout", "-k", "2", "5",
            *ARTIFACT_ARGV,
        ], timeout=10, limit=1_000_000)
        if result['exit_code'] or result['timed_out']:
            await self.require_running()
        if result["timed_out"] or result["exit_code"] == 124:
            raise RuntimeError("Artifact read failed: timed out")
        if result["exit_code"] == ARTIFACT_MISSING:
            raise FileNotFoundError("kernel.py")
        if result["exit_code"]:
            raise RuntimeError(f"Artifact read failed: exit {result['exit_code']}")
        if result["truncated"]:
            raise RuntimeError("Artifact exceeds prototype's 1 MB limit.")
        return result["output"]

    async def snapshot(self, destination):
        with Path(destination).open('wb') as stream:
            await asyncio.to_thread(subprocess.run, ['docker', 'exec', self.name, 'tar',
                '--exclude=./cargo', '--exclude=./.cache', '-C', '/workspace', '-cf', '-', '.'],
                stdout=stream, check=True, timeout=120)
