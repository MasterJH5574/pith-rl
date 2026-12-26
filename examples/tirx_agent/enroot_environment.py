"""Docker-free execution through a dedicated, memory-bounded Slurm worker."""
import asyncio
import base64
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from . import episode_clock
from .environment import SandboxInfrastructureError

# CUDA libraries on a sandbox's private read-only loader path (LD_LIBRARY_PATH); the worker links
# them from the rootfs. libcuda.so.1 is NVIDIA's stub driver, never cuda/compat's real one, and no
# GPU device exists. Tool commands get the runtime, NVRTC and nvJitLink. The judge's prepare step
# compiles for sm_100a and only needs libcuda and libcudart to load; with only those two, NVRTC
# and its builtins resolve exactly as in the judge, which byte-identical builds confirm.
CUDA_HOME = '/usr/local/cuda-13.4'  # the image's toolkit (release.json cuda.version)
JUDGE_LOADER = {'libcuda.so.1': f'{CUDA_HOME}/lib64/stubs/libcuda.so',
                'libcudart.so.13': f'{CUDA_HOME}/lib64/libcudart.so.13'}
TOOL_LOADER = JUDGE_LOADER | {'libnvrtc.so.13': f'{CUDA_HOME}/lib64/libnvrtc.so.13',
                              'libnvJitLink.so.13': f'{CUDA_HOME}/lib64/libnvJitLink.so.13'}


def size_bytes(value):
    value = str(value).lower()
    if value[-1] in 'kmg':
        return int(value[:-1]) * {'k': 1024, 'm': 1024**2, 'g': 1024**3}[value[-1]]
    return int(value)


def numsim_layer(runtime, task):
    """The NumSim layer built for the rollout nodes' CPU beside the image (prebuild_numsim_layer.py):
    {'cache': directory, 'manifest_sha256': pin} from the layer.json that the runtime's numsim_layer
    or TIRX_NUMSIM_LAYER names, or None. A layer of another image is refused; the worker seeds from
    it only on a node with its CPU identity and otherwise builds cold."""
    path = runtime.get('numsim_layer') or os.environ.get('TIRX_NUMSIM_LAYER')
    if not path:
        return None
    record = json.loads(Path(path).read_text())
    image = runtime['tasks'][task]['source_image']
    if record.get('format') != 1 or record.get('image_sha256') != image:
        raise SandboxInfrastructureError(f'NumSim layer {path} is not for image {image}')
    return {'cache': str(Path(path).parent / record['cache']), 'manifest_sha256': record['manifest_sha256']}


# A sandbox step's default Slurm time limit (minutes): enough for a CPU gate or a judge build, and for an
# episode's tool sandbox whose life is shorter.
STEP_MINUTES = 240
# Time a sandbox step keeps beyond the seconds it must outlive: its start, the final evaluation's
# reads and the step's teardown.
STEP_MARGIN_SECONDS = 1800
# Runs the worker (the arguments) with a state directory ($0) made on the step's own node, so the node needs
# no storage shared with this process. Only mountpoints and small files lie in it: candidate files are in the
# worker's private tmpfs. The shell is outside the worker's mount namespace, so removing the directory cannot
# reach what the worker mounted there. On another node the parent goes too; here it holds the worker's stderr.
STATE_COMMAND = ('mkdir -p -m 700 -- "$0" || exit 1; "$@"; status=$?; rm -rf -- "$0"; '
                 'rmdir --ignore-fail-on-non-empty -- "${0%/*}"; exit "$status"')


def step_minutes(seconds):
    """The step's --time: STEP_MINUTES, or the minutes covering seconds plus STEP_MARGIN_SECONDS when
    that is longer. Only a longer limit: the allocation's own time limit still bounds every step."""
    if seconds is None:
        return STEP_MINUTES
    return max(STEP_MINUTES, -(-int(seconds + STEP_MARGIN_SECONDS) // 60))


class EnrootEnvironment:
    def __init__(self, image, *, task, runtime, log_dir=None, memory='16g',
                 workspace_size='4g', command_timeout=600, shape=None, step_seconds=None,
                 start_kernel=None, check_reuse=False, start_steps=None):
        if not runtime.get('validated') or not runtime.get('runtime_id'):
            raise SandboxInfrastructureError('Enroot task runtime has not passed promotion checks')
        if task not in runtime['tasks']:
            raise SandboxInfrastructureError(f'The Enroot task runtime does not carry task {task}')
        if not runtime.get('task_files', {}).get(task):
            raise SandboxInfrastructureError(f'The Enroot task runtime does not pin the files of task {task}; '
                                             're-validate and re-promote it')
        # A non-default shape of a registry task (task_registry.Shape; None for the default shape):
        # its sandboxes mount the executor's shape_files pins and see the task file narrowed to it.
        self.shape = shape
        if shape is not None and not runtime.get('shape_files', {}).get(task, {}).get(shape):
            raise SandboxInfrastructureError(f'The Enroot task runtime does not pin the files of shape {shape} of '
                                             f'task {task}; re-validate and re-promote it')
        self.check_reuse = check_reuse  # an episode's tool sandbox only (harness_check.CHECK_REUSE)
        self.start_steps = start_steps  # {'path', 'sha256'} of the start kernel's step record (start_steps.py)
        self.start_kernel = start_kernel  # the start kernel's sha256 in a start-kernel episode's tool sandbox
        prepared = runtime['tasks'][task]
        if prepared['source_image'] != image:
            raise SandboxInfrastructureError('Enroot rootfs and pinned task image disagree')
        self.runtime, self.prepared, self.task = runtime, prepared, task
        # Hardware threads per sandbox: its own Slurm step and the worker's fixed affinity.
        # Only wall time depends on it; limits, checks and verdicts do not.
        self.cpus = int(runtime.get('sandbox_cpus', 2))
        if self.cpus not in (2, 4, 6, 8):
            raise SandboxInfrastructureError('Unsupported sandbox CPU count: ' + str(self.cpus))
        self.memory, self.workspace_size = size_bytes(memory), size_bytes(workspace_size)
        self.timeout = command_timeout
        # The Slurm step's time limit (minutes): STEP_MINUTES, or longer for a sandbox that must outlive
        # step_seconds (an episode's tool sandbox: its real-time cap plus a deferred re-measure; step_minutes).
        self.step_minutes = step_minutes(step_seconds)
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.command_count = 0
        # The last run's CPU seconds and the limits it ran under (wall clock and per-process CPU
        # time, both self.timeout), for core.run_episode's notes; never part of the run's result.
        self.last_run = None
        # Wall-clock marks (time.time()) for timing logs; never part of any report.
        self.timing = {}
        self.ready = None
        self.proc = None
        self.state = None
        self.stderr_file = None

    async def __aenter__(self):
        self.timing['sandbox_enter_start'] = time.time()
        allocation = os.environ.get('SLURM_JOB_ID')
        if not allocation:
            raise SandboxInfrastructureError('Enroot requires the authorized Slurm allocation')
        # On this host: the worker's stderr, which srun writes here. The sandbox's own directory is
        # self.state / 'sandbox', at that path on the node of its step (STATE_COMMAND).
        state_parent = Path(self.runtime['state_directory'])
        state_parent.mkdir(parents=True, exist_ok=True)
        self.state = Path(tempfile.mkdtemp(prefix='tirx-enroot-', dir=state_parent))
        self.stderr_file = (self.state / 'worker.stderr').open('wb')
        worker = Path(__file__).with_name('enroot_worker.py').resolve()
        cmd = ['srun', '--jobid=' + allocation, '--exact',
               '--nodes=1', '--ntasks=1', f'--cpus-per-task={self.cpus}', '--cpu-bind=cores', '--gres=none',
               '--mem=' + str((self.memory + 1024**2 - 1) // 1024**2), f'--time={self.step_minutes}',
               '--job-name=pith-rl/tirx-enroot', '--input=0',
               '/bin/sh', '-c', STATE_COMMAND, str(self.state / 'sandbox'),
               'unshare', '--user', '--map-root-user', '--mount', '--pid', '--mount-proc', '--fork', '--kill-child',
               self.runtime['python'], str(worker), '--enroot', self.runtime.get('enroot', '/usr/bin/enroot'),
               '--rootfs', self.prepared['rootfs'], '--state', str(self.state / 'sandbox'),
               '--memory', str(self.memory), '--workspace-size', str(self.workspace_size),
               '--timeout', str(self.timeout), '--task', self.task, '--cpus', str(self.cpus),
               '--loader', json.dumps(TOOL_LOADER),
               # The executor's pins of this task's specification files; the worker checks and mounts them.
               '--task-files', json.dumps(self.runtime['shape_files'][self.task][self.shape] if self.shape
                                          else self.runtime.get('task_files', {}).get(self.task, {})),
               # The executor's pins of the CPU gate's files (none: the image's copies).
               '--gate-files', json.dumps(self.runtime.get('gate_files', {})),
               # The executor's pinned masks of this task (task_registry.task_masks); the worker covers them.
               '--masks', json.dumps(self.runtime.get('task_masks', {}).get(self.task, []))]
        if self.shape:
            cmd += ['--shape', self.shape]
        if self.start_kernel:
            cmd += ['--start-kernel', self.start_kernel]
        if self.check_reuse:
            cmd.append('--check-reuse')
            if self.start_steps:
                cmd += ['--start-steps', self.start_steps['path'], self.start_steps['sha256']]
        # The worker seeds every workspace with the image's prebuilt NumSim cache; a validation
        # runtime may set numsim_prebuilt: false to compare against cold builds.
        if self.runtime.get('numsim_prebuilt', True) is False:
            cmd.append('--cold-numsim')
        elif layer := numsim_layer(self.runtime, self.task):
            cmd += ['--numsim-layer', layer['cache'], '--numsim-layer-sha256', layer['manifest_sha256']]
        if self.prepared.get('node'):
            cmd.insert(cmd.index('/bin/sh'), '--nodelist=' + self.prepared['node'])
        # Reserve distinct CPUs: overlapping workers otherwise compete with each
        # other and the trainer while compiling the native safety checker.
        launch_env = dict(os.environ)
        launch_env.pop('SLURM_OVERLAP', None)
        try:
            self.proc = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=self.stderr_file, limit=96 * 1024**2,
                env=launch_env)
            # srun waits while the allocation lacks free CPUs or memory for this step; with twenty
            # concurrent episodes that wait is scheduling, not a dead worker.
            ready = await self._read(1800)
            if not ready.get('ready'):
                raise SandboxInfrastructureError(f'Enroot worker did not become ready: {ready}')
            self.ready = ready
            self.timing['ready'] = time.time()
            if 'started' in ready:
                self.timing['worker_started'] = ready['started']
                # srun --exact pending for free CPUs of the shared allocation: not the model's time.
                episode_clock.exclude('sandbox_queue', ready['started'] - self.timing['sandbox_enter_start'])
            return self
        except BaseException:
            await self.__aexit__(None, None, None)
            self.timing['start_failed'] = time.time()
            episode_clock.exclude('sandbox_queue', self.timing['start_failed'] - self.timing['sandbox_enter_start'])
            raise

    async def _read(self, timeout):
        try:
            # A line already being read (by _answer, while a GPU request was out) is this read's line.
            pending, self._pending_line = getattr(self, '_pending_line', None), None
            line = await asyncio.wait_for(pending if pending is not None else self.proc.stdout.readline(), timeout)
            if not line:
                detail = (self.state / 'worker.stderr').read_text(errors='replace')[-2500:]
                raise SandboxInfrastructureError('Enroot worker exited: ' + detail)
            return json.loads(line)
        except (asyncio.TimeoutError, ValueError) as error:
            raise SandboxInfrastructureError('Enroot worker RPC failed') from error

    # A `run` may reach the GPU tools' channel (enroot_worker.GpuChannel): the GPU tools in the command
    # send requests, which come here as events before the result and go to the `gpu` handler
    # (gpu_run.GpuRunner.serve), one at a time; each reply goes back on the worker's stdin.
    gpu_channel = True

    async def request(self, method, gpu=None, **kwargs):
        if not self.proc or self.proc.returncode is not None:
            raise SandboxInfrastructureError('Enroot worker is unavailable')
        try:
            self.proc.stdin.write((json.dumps({'method': method, **kwargs}) + '\n').encode())
            await self.proc.stdin.drain()
            self.timing['request_sent'] = time.time()
            while True:
                result = await self._read(self.timeout + 30)
                if result.get('event') == 'gpu_cancel':
                    continue  # its request was answered as the tool was stopped: nothing to withdraw
                if result.get('event') != 'gpu_request':
                    break
                await self._answer(result, gpu)
            self.timing['result_received'] = time.time()
        except (BrokenPipeError, ConnectionResetError) as error:
            raise SandboxInfrastructureError('Enroot worker disconnected') from error
        if result.get('infrastructure_error'):
            raise SandboxInfrastructureError(result['infrastructure_error'])
        result['stdout'] = base64.b64decode(result['stdout'], validate=True)
        return result

    async def _answer(self, event, gpu):
        """Reply to one GPU-tool request from the running command; the reply always goes back, so the
        worker's RPC stays in step even when the handler fails. While the handler runs, the worker may
        send the request's withdrawal (gpu_cancel: the tool was stopped), which sets the handler's
        RequestControl, and the handler may send the request's queue place back (gpu_status)."""
        loop, name = asyncio.get_running_loop(), event.get('id')

        def status(value):  # from the request's thread
            line = (json.dumps({'method': 'gpu_status', 'id': name, 'status': value}) + '\n').encode()
            loop.call_soon_threadsafe(self._write_status, line)

        async def handle():
            if gpu is None:
                raise RuntimeError('GPU tools are not available in this command')
            from .gpu_run import RequestControl
            control.append(RequestControl(status))
            return await gpu(event, control[0])

        control = []
        task = asyncio.ensure_future(handle())
        try:
            await self._serve_request(task, name, control)
        finally:
            if not task.done():
                task.cancel()
        try:
            response = task.result()
        except Exception as error:  # the tool prints it; the command goes on
            response = {'exit_code': 1, 'output': f'GPU request failed: {type(error).__name__}: {error}'}
        self.proc.stdin.write((json.dumps({'method': 'gpu_response', 'id': name,
                                           'response': response}) + '\n').encode())
        await self.proc.stdin.drain()

    async def _serve_request(self, task, name, control):
        """Until the handler `task` finishes: take the worker's lines, each the request's withdrawal."""
        while not task.done():
            reading = getattr(self, '_pending_line', None)
            if reading is None:
                reading = self._pending_line = asyncio.ensure_future(self.proc.stdout.readline())
            await asyncio.wait({task, reading}, return_when=asyncio.FIRST_COMPLETED)
            if not reading.done() or not reading.result():
                if reading.done():  # the worker is gone: the reply cannot go back, as before
                    await asyncio.wait({task})
                continue
            self._pending_line = None
            try:
                message = json.loads(reading.result())
            except ValueError:
                message = None
            if not (isinstance(message, dict) and message.get('event') == 'gpu_cancel' and message.get('id') == name):
                raise SandboxInfrastructureError('Unexpected worker message during a GPU request')
            if control:
                control[0].cancelled.set()

    def _write_status(self, line):
        """Send a request's status line to the worker (gpu_status); a closed pipe drops it."""
        try:
            if self.proc is not None and self.proc.returncode is None:
                self.proc.stdin.write(line)
        except (BrokenPipeError, ConnectionResetError, RuntimeError):
            pass

    async def run(self, command, gpu=None):
        """Run a command; with `gpu` (an async handler of one GPU-tool request), GPU tools inside it
        reach the GPU through the worker's channel."""
        self.command_count += 1
        self.last_run = None
        if gpu is not None:
            result = await self.request('run', gpu=gpu, command=command, gpu_channel=True)
        else:
            result = await self.request('run', command=command)
        cpu = result.get('worker_cpu_seconds')
        if isinstance(cpu, dict):
            self.last_run = {'cpu_seconds': round(cpu.get('user', 0) + cpu.get('system', 0), 3),
                             'time_limit_seconds': self.timeout}
            # Processes the sandbox's memory limit killed during the command (enroot_worker.oom_kills).
            if isinstance(result.get('oom_kills'), int):
                self.last_run.update(oom_kills=result['oom_kills'], memory_limit_bytes=self.memory)
            # Processes the per-process CPU-time limit killed (enroot_worker.CpuLimitWatch).
            if isinstance(result.get('cpu_limit_kills'), int):
                self.last_run['cpu_limit_kills'] = result['cpu_limit_kills']
            # The per-process CPU-time limit the worker set (enroot_worker.cpu_time_limit); absent,
            # it is the wall-clock limit.
            if isinstance(result.get('cpu_time_limit'), int):
                self.last_run['cpu_time_limit_seconds'] = result['cpu_time_limit']
            # How much a cut output printed (stdout and stderr) and the per-stream capture limit.
            if result.get('truncated') and isinstance(result.get('stdout_bytes'), int):
                self.last_run.update(output_bytes=result['stdout_bytes'] + result.get('stderr_bytes', 0),
                                     output_limit_bytes=result.get('stdout_limit'))
            if isinstance(result.get('wall_seconds'), (int, float)):
                self.last_run['wall_seconds'] = result['wall_seconds']
            # The background processes that were stopped when the command ended (enroot_worker.COMMAND_END).
            if isinstance(result.get('ended_processes'), int):
                self.last_run['ended_processes'] = result['ended_processes']
        output = result['stdout'].decode(errors='replace') + result['stderr']
        if self.log_dir:
            stem = self.log_dir / f'command-{self.command_count:03d}'
            stem.with_suffix('.sh').write_text(command)
            stem.with_suffix('.log').write_text(output)
        return {key: result[key] for key in ('exit_code', 'timed_out', 'truncated')} | {'output': output}

    async def artifact(self):
        from .enroot_worker import ARTIFACT_MISSING
        result = await self.request('artifact')
        if result['timed_out']:
            raise RuntimeError('Artifact read failed: timed out')
        if result['exit_code'] == ARTIFACT_MISSING:
            raise FileNotFoundError('kernel.py')
        if result['exit_code']:
            raise RuntimeError(f"Artifact read failed: exit {result['exit_code']}")
        if result['truncated']:
            raise RuntimeError('Artifact exceeds prototype\'s 1 MB limit')
        return result['stdout'].decode()

    async def load_check(self, source):
        """load_check.py's answer on these bytes in this running sandbox, as the CPU gate's stdout; None when it gave
        none, and the gate decides. It needs no Slurm step: it uses this sandbox's CPUs and memory."""
        try:
            result = await self.request('load_check', source=source)
        except SandboxInfrastructureError as error:
            print(f'load check failed, the CPU gate decides: {error}', flush=True)
            return None
        if result['exit_code'] or result['timed_out'] or result['truncated']:
            return None
        return result['stdout'].decode(errors='replace')

    async def judge_prepare(self, files, entry, *, large_compile=False):
        """The judge's prepare step on these trusted files, in a fresh sandbox of this worker.

        Returns its exit code, output, CPU and wall seconds, and the exported artifacts as bytes.
        """
        result = await self.request('judge_prepare', files=files, entry=entry,
                                    large_compile=large_compile, loader=JUDGE_LOADER)
        artifacts = {name: base64.b64decode(data, validate=True) for name, data in result.pop('artifacts').items()}
        result['stdout'] = result['stdout'].decode(errors='replace')
        return result | {'artifacts': artifacts}

    async def snapshot(self, destination):
        result = await self.request('snapshot')
        if result['exit_code'] or result['timed_out'] or result['truncated']:
            raise SandboxInfrastructureError('Workspace snapshot failed or exceeded 64 MiB')
        Path(destination).write_bytes(result['stdout'])

    async def __aexit__(self, *_):
        if self.proc and self.proc.returncode is None:
            try:
                self.proc.stdin.write(b'{"method":"close"}\n')
                await self.proc.stdin.drain()
                await asyncio.wait_for(self.proc.wait(), 10)
            except (asyncio.TimeoutError, BrokenPipeError, ConnectionResetError):
                # Terminating srun cancels its own step; never cancel an array
                # or another user's step. Slurm owns descendant cleanup.
                self.proc.terminate()
                try:
                    await asyncio.wait_for(self.proc.wait(), 15)
                except asyncio.TimeoutError:
                    self.proc.kill()
                    await self.proc.wait()
        if self.stderr_file:
            self.stderr_file.close()
        if self.state:
            if self.log_dir:
                shutil.copyfile(self.state / 'worker.stderr', self.log_dir / 'worker.stderr')
            shutil.rmtree(self.state)
