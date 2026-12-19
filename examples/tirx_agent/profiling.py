"""Read-only Nsight Compute observations for already verified kernel snapshots."""
import asyncio
import csv
import hashlib
import io
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from kcoral.client import Client, Program
from kcoral.errors import KCoralError
from .kcoral_evaluator import BASE, BUSY_RETRIES, DEVICES, KCORAL_HEADERS, EvaluationInfrastructureError, judge_slot, record_busy


METRICS = (
    'gpu__time_duration.sum',
    'sm__throughput.avg.pct_of_peak_sustained_elapsed',
    'dram__throughput.avg.pct_of_peak_sustained_elapsed',
    'sm__warps_active.avg.pct_of_peak_sustained_active',
    'launch__registers_per_thread',
    'launch__shared_mem_per_block',
    'launch__block_size',
    'launch__grid_size',
)


def execute_profile(files, metrics):
    # Uploaded as a standalone trusted module. No model-controlled shell or paths.
    import hashlib
    import os
    import pathlib
    import shutil
    import subprocess
    import sys
    import torch
    import tvm_tirx as tvm
    import tvm_tirx.base

    def own_gpu_index():
        # The NVML index of this worker's GPU (kcoral binds /dev/nvidia<its minor>), as
        # remote_executor._own_gpu_index: 0 when NVML lists one GPU or cannot count them.
        import ctypes
        library = None
        for name in ('libnvidia-ml.so.1', 'libnvidia-ml.so'):
            try:
                library = ctypes.CDLL(name)
                if library.nvmlInit_v2() == 0:
                    break
            except (AttributeError, OSError):
                pass
            library = None
        count = ctypes.c_uint(0)
        if library is None or library.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0 or count.value <= 1:
            return 0
        from kcoral.support import cuda as nvml
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        wanted = nvml.uuid_key(visible) if ',' not in visible else None
        found = [i for i in range(count.value) if wanted is not None and nvml.uuid_key(nvml.device_uuid(i)) == wanted]
        if len(found) != 1:
            raise RuntimeError(f'The profiled GPU (CUDA_VISIBLE_DEVICES={visible!r}) is not one of '
                               f'the {count.value} GPUs NVML lists')
        return found[0]
    from kcoral.support.sandbox import Sandbox
    allowed = {'profile_worker.py', 'kernel.py', 'factory_contract.py',
               'exploration_contract.py', 'zoo_reference.py'}
    if set(files) != allowed:
        raise ValueError('Unexpected profiling upload')
    ncu = shutil.which('ncu')
    if not ncu:
        raise RuntimeError('Nsight Compute unavailable')
    box = Sandbox((pathlib.Path(tvm.__file__).parent.parent,
                   pathlib.Path(tvm.base._LOADED_LIBS['tvm_tirx_compiler']._name).resolve().parent))
    try:
        trusted = box.root / 'trusted'
        trusted.mkdir()
        for name, source in files.items():
            (trusted / name).write_text(source)
        program = ('/usr/bin/prlimit', '--as=34359738368', '--cpu=180:185', '--',
                   ncu, '--csv', '--page', 'raw', '--profile-from-start', 'off',
                   '--launch-count', '1', '--metrics', ','.join(metrics),
                   sys.executable, '/opt/trusted/profile_worker.py')
        command = box.command(own_gpu_index(), program=program)
        command[1:1] = ['--uid', '65534', '--gid', '65534']
        end = len(command) - 1 - command[::-1].index('--remount-ro')
        command[end:end] = ['--ro-bind', str(trusted), '/opt/trusted']
        env = {k: os.environ[k] for k in ('PATH', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES') if k in os.environ}
        # NUMPY_MADVISE_HUGEPAGE=0 as in remote_executor.SANDBOX_ENV: no huge-page faults that compact.
        env.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', NUMPY_MADVISE_HUGEPAGE='0', HOME='/work')
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=210)
        return {'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr,
                'device_uuid': str(torch.cuda.get_device_properties(0).uuid),
                'source_hashes': {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()}}
    finally:
        box.close()


def parse_metrics(stdout):
    lines = stdout.splitlines()
    start = next((i for i, line in enumerate(lines) if '"Metric Name"' in line and '"Metric Value"' in line), None)
    if start is None:
        start = next((i for i, line in enumerate(lines) if line.startswith('"ID",') and all(name in line for name in METRICS)), None)
        if start is None:
            raise EvaluationInfrastructureError('Profiler produced no metric table')
        rows = list(csv.DictReader(io.StringIO('\n'.join(lines[start:]))))
        if len(rows) != 2:
            raise EvaluationInfrastructureError('Expected units plus exactly one profiled launch')
        units, row = rows
        return {name: {'value': row[name], 'unit': units[name], 'kernel': row['Kernel Name']}
                for name in METRICS}
    metrics = {}
    for row in csv.DictReader(io.StringIO('\n'.join(lines[start:]))):
        name = row.get('Metric Name')
        if name in METRICS:
            metrics[name] = {'value': row['Metric Value'], 'unit': row.get('Metric Unit', ''),
                             'kernel': row.get('Kernel Name', '')}
    if set(metrics) != set(METRICS):
        raise EvaluationInfrastructureError('Missing profiler metrics: ' + str(set(METRICS) - set(metrics)))
    return metrics


class GPUProfiler:
    def __init__(self, directory, url='http://127.0.0.1:8901', devices=DEVICES):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        # Profiles are observations, not rewards: any of the judge's GPUs (one server each).
        self.url, self.devices = url, tuple(devices)
        self.cache = {}

    async def __call__(self, source, verified_report):
        digest = hashlib.sha256(source.encode()).hexdigest()
        if not verified_report.get('correct') or not verified_report.get('eligible', True) or verified_report.get('sha256') != digest:
            raise ValueError('Only independently verified exact source may be profiled')
        if digest not in self.cache:
            self.cache[digest] = await asyncio.to_thread(self._profile, source, digest)
        return self.cache[digest]

    def _profile(self, source, digest):
        import inspect
        files = {name: (BASE / name).read_text() for name in (
            'profile_worker.py', 'factory_contract.py', 'exploration_contract.py', 'zoo_reference.py')}
        files['kernel.py'] = source
        program = Program()
        module = program.upload(kind='module', source=inspect.getsource(execute_profile))
        function = program.get_function(module=module, name='execute_profile')
        program.return_(key='profile', value=program.run(fn=function, args=[files, list(METRICS)]))
        stem = self.directory / digest
        stem.with_suffix('.request.json').write_text(json.dumps(program.instructions))
        started = time.monotonic()
        timing = {'request_written': time.time(), 'busy_retries': BUSY_RETRIES.get()}
        # kcoral's exclusive GPU lease isolates the profiled launch; the server queues it.
        with judge_slot(self.url, timing, devices=self.devices, reward=False) as (gpu, url, _), \
                Client(url, headers=KCORAL_HEADERS) as client:
            try:
                result = client.execute(program, timeout_seconds=240, gpu_count=1, output_limit_bytes=2000000)
            except KCoralError as error:
                if getattr(error, 'status_code', None) == 503:
                    record_busy(stem.with_suffix('.busy.json'), error, timing)
                raise
            timing['execute_returned'] = time.time()
        stem.with_suffix('.service.json').write_text(json.dumps({**asdict(result), 'client_timing': timing}, indent=2))
        if result.status != 'COMPLETED':
            raise EvaluationInfrastructureError(str(result.error))
        envelope = result.results['profile']
        for stream in ('stdout', 'stderr'):
            stem.with_suffix('.' + stream).write_text(envelope[stream])
        hashes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()}
        if envelope['device_uuid'] != gpu or envelope['source_hashes'] != hashes:
            raise EvaluationInfrastructureError('Profiling identity mismatch')
        if envelope['exit_code']:
            raise EvaluationInfrastructureError('Profiler failed: ' + envelope['stderr'][-3000:] + envelope['stdout'][-1000:])
        marker = json.dumps({'profile_source_sha256': digest})
        if marker not in envelope['stdout']:
            raise EvaluationInfrastructureError('Profile target did not complete')
        report = {'sha256': digest, 'metrics': parse_metrics(envelope['stdout']),
                  'elapsed_seconds_including_wait': time.monotonic() - started,
                  'note': 'Single-launch hardware counters; profiler duration is not the grading latency. Interpret against this exact candidate only.'}
        stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
        return report
