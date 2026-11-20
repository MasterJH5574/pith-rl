"""Trusted kcoral adapter with a fresh nested sandbox for each candidate."""
import asyncio
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from kcoral.client import Client, Program

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'

class EvaluationInfrastructureError(RuntimeError):
    pass


WORKER_KILLED = {'gpu_worker_cpu_limit', 'gpu_worker_killed'}
WORKER_KILL_RETRIES = 2
# kcoral has eight worker slots shared by all tenants and one FIFO GPU lease. Our request
# holds the lease only for its measure step (compilation runs cpu_only), but it occupies a
# worker throughout; unbounded concurrency from our episodes would starve other tenants, and
# the kcoral side recommends two to three of ours in flight.
KCORAL_MAX_IN_FLIGHT = 3


@contextmanager
def kcoral_slot(poll_seconds=0.5):
    """Hold one of KCORAL_MAX_IN_FLIGHT cross-process slots around one kcoral request.

    The slots are flock'd files $TIRX_RL_RUNTIME/kcoral-slot-{0,1,2}.lock (required), shared by
    every process of ours that submits to the judge.
    """
    directory = os.environ['TIRX_RL_RUNTIME']
    while True:
        for index in range(KCORAL_MAX_IN_FLIGHT):
            handle = open(os.path.join(directory, f'kcoral-slot-{index}.lock'), 'a')
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                yield index
            finally:
                handle.close()  # closing the descriptor releases the lock
            return
        time.sleep(poll_seconds)


def judge_wait_seconds():
    """Bounded retry window for a busy-rejected submission; PITH_TIRX_JUDGE_WAIT_SECONDS overrides 900."""
    value = int(os.environ.get('PITH_TIRX_JUDGE_WAIT_SECONDS', '900'))
    if value <= 0:
        raise ValueError('PITH_TIRX_JUDGE_WAIT_SECONDS must be positive')
    return value


def check_judge(client):
    """Validate the service target and runtime; never wait for an idle judge.

    Every GPU instruction holds kcoral's exclusive GPU lease (the only path to the
    B200), so concurrent requests cannot overlap our timed GPU work. The server
    queues a busy submission itself.
    """
    health = client.health()
    if health.get('target', {}).get('arch') != 'sm_100a':
        raise EvaluationInfrastructureError('Unexpected service target')
    if health.get('versions', {}).get('tvm_tirx') != '0.1.0':
        raise EvaluationInfrastructureError('Expected the calibrated TIRx 0.1.0 service')
    return health


class KcoralEvaluator:
    def __init__(self, output_dir, *, url='http://127.0.0.1:8901', expected_device_uuid='aff76307-71d5-37df-fd90-83fe611b5e73', size=128, task='gemm'):
        self.directory = Path(output_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.url = url
        self.expected_device_uuid = expected_device_uuid
        if size not in (128, 1024) or (task == 'attention' and size != 128):
            raise ValueError('GEMM supports size 128 or 1024; attention has fixed sequence length 128')
        self.count = 0
        self.lock = asyncio.Lock()
        self.wrapper = (BASE/'remote_executor.py').read_text()
        names = ['gpu_timing.py', 'factory_contract.py', 'exploration_contract.py', 'zoo_reference.py']
        if task == 'gemm':
            self.task_id = f'gemm_bf16_b200_open_nt_{size}_stable_harness_v9'
            self.worker = 'b200_worker.py' if size == 128 else 'factory_worker.py'
            self.reference_name = 'native_reference.py' if size == 128 else 'zoo_reference.py'
            names += ['b200_worker.py', 'native_reference.py']
        elif task == 'attention':
            self.task_id = 'attention_bf16_b200_causal_window_128_64_17_stable_harness_v6'
            self.worker = 'attention_worker.py'
            self.reference_name = 'attention_reference.py'
            names += ['attention_worker.py', 'attention_reference.py']
        else:
            raise ValueError('Unknown task: ' + task)
        self.files = {name: (BASE/name).read_text() for name in names}
        if task == 'gemm' and size == 1024:
            self.files['factory_worker.py'] = ('import json\nfrom b200_worker import main\n'
                                              'print(json.dumps(main(size=1024)))\n')
        self.files['harness_benchmark_common.py'] = (BASE/'upstream/benchmark_common.py').read_text()
        trusted = self.directory/'trusted'
        trusted.mkdir()
        for name, source in {**self.files, 'remote_executor.py':self.wrapper}.items():
            (trusted/name).write_text(source)
        self.hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in self.files.items()}
        (trusted/'sha256.json').write_text(json.dumps(self.hashes,indent=2))

    async def __call__(self, source, metadata, *, large_compile=False):
        if metadata.get('task_id') != self.task_id:
            raise EvaluationInfrastructureError('Unknown trusted task_id')
        async with self.lock:
            self.count += 1
            stem = self.directory/f'evaluation-{self.count:03d}'
            stem.with_suffix('.py').write_text(source)
            return await asyncio.to_thread(self._evaluate, source, stem, large_compile)

    def _evaluate(self, source, stem, large_compile=False):
        # A worker killed by its CPU-time limit reports no verdict. The same bytes have
        # passed in seconds and then been killed at ~100 s on the shared B200 host, so
        # repeat the identical request a bounded number of times. Never retry on a
        # verdict or a measured speed; every attempt keeps its own evidence files.
        kills = []
        for attempt in range(WORKER_KILL_RETRIES + 1):
            attempt_stem = stem if attempt == 0 else stem.with_name(f'{stem.name}-retry{attempt}')
            report = self._evaluate_once(source, attempt_stem, large_compile)
            if report.get('failure_kind') not in WORKER_KILLED or attempt == WORKER_KILL_RETRIES:
                break
            kills.append({'exit_code': report.get('exit_code'), 'failure_kind': report['failure_kind'],
                          'worker_step': report.get('worker_step'),
                          'worker_cpu_seconds': report.get('worker_cpu_seconds'),
                          'host_pressure_suspected': report.get('host_pressure_suspected'),
                          'service_request_id': report.get('service_request_id')})
        if kills:
            report['worker_kill_retries'] = kills
        return report

    def _evaluate_once(self, source, stem, large_compile=False):
        # One program, two runs in the same worker and request workspace. kcoral releases the
        # GPU lease around the cpu_only prepare run (compile and CPU-side checks); the measure
        # run holds it to load, test and time, and returns the prepare verdict if there is one.
        files={**self.files,'kernel.py':source}
        p=Program()
        m=p.upload(kind='module', source=self.wrapper)
        prepare=p.get_function(module=m,name='prepare_isolated',cpu_only=True)
        measure=p.get_function(module=m,name='measure_isolated')
        prepared=p.run(fn=prepare,args=[files,self.worker,large_compile])
        r=p.run(fn=measure,args=[files,self.worker,prepared])
        p.return_(key='evaluation',value=r)
        (stem.with_suffix('.request.json')).write_text(json.dumps(p.instructions,indent=2))
        with kcoral_slot(), Client(self.url) as client:
            health = check_judge(client)
            result=client.execute(p,timeout_seconds=895 if large_compile else 600,output_limit_bytes=2000000)
        stem.with_suffix('.service.json').write_text(json.dumps({'health':health,'result':asdict(result)},indent=2))
        if result.status!='COMPLETED':
            raise EvaluationInfrastructureError(str(result.error))
        envelope=result.results['evaluation']
        stem.with_suffix('.stdout').write_text(envelope['stdout'])
        stem.with_suffix('.stderr').write_text(envelope['stderr'])
        expected_hashes={**self.hashes,'kernel.py':hashlib.sha256(source.encode()).hexdigest()}
        if envelope.get('source_hashes') != expected_hashes:
            raise EvaluationInfrastructureError('Uploaded evaluator/source identity mismatch')
        if envelope.get('device_uuid') != self.expected_device_uuid:
            raise EvaluationInfrastructureError('Service used an unexpected physical GPU')
        cpu = envelope.get('worker_cpu_seconds')
        if envelope['exit_code'] in (-24, 152, -9, 137):
            # SIGXCPU (soft limit) or SIGKILL (hard limit), directly or via bubblewrap.
            # Neither can establish a kernel defect.
            report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': 'gpu_worker_cpu_limit' if envelope['exit_code'] in (-24, 152) else 'gpu_worker_killed',
                      'stage': 'gpu_worker', 'worker_step': envelope.get('worker_step'),
                      'sha256': expected_hashes['kernel.py'], 'task_id': self.task_id,
                      'reference_sha256': self.hashes[self.reference_name],
                      'exit_code': envelope['exit_code'],
                      'worker_cpu_seconds': cpu,
                      # Direct reclaim during other tenants' memory spikes is charged as
                      # system time; such kills are host pressure, not candidate work.
                      'host_pressure_suspected': bool(cpu) and cpu.get('system', 0) > cpu.get('user', 0),
                      'error': 'The isolated evaluation worker exhausted its CPU allowance before reporting a numerical verdict.',
                      'next_step': 'Inspect the size of the emitted program. For large literal loop expansions, try a documented device loop and run evaluate again.'}
        elif envelope['exit_code']:
            # CUDA can abort the fresh worker before it serializes its report.
            # These specific memory faults are actionable candidate feedback;
            # unknown worker failures remain infrastructure errors.
            if not any(error in envelope['stderr'] for error in
                       ('cudaErrorMisalignedAddress', 'cudaErrorIllegalAddress')):
                raise EvaluationInfrastructureError(f"Isolated worker exit {envelope['exit_code']}: {envelope['stderr'][-4000:]}")
            report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': 'gpu_runtime_error', 'stage': 'gpu_execution',
                      'sha256': expected_hashes['kernel.py'], 'task_id': self.task_id,
                      'reference_sha256': self.hashes[self.reference_name],
                      'error': envelope['stderr'][-4000:], 'exit_code': envelope['exit_code'],
                      'next_step': 'Inspect pointer bounds and alignment of emitted memory instructions, including vectorized accesses and shared-memory row strides. CPU logical-access checks do not establish hardware vector alignment.'}
        else:
            report=json.loads(envelope['stdout'])
        if report.get('sha256') != hashlib.sha256(source.encode()).hexdigest():
            raise EvaluationInfrastructureError('Candidate/report hash mismatch')
        if report.get('reference_sha256') != self.hashes[self.reference_name] or report.get('task_id') != self.task_id:
            raise EvaluationInfrastructureError('Trusted reference/task identity mismatch')
        # Health metadata can be cached by a long-lived server while workers
        # import upgraded packages. Check the actual worker report immediately.
        version=report.get('compiler_version')
        if version not in (None, '0.1.0') or (report.get('correct') and version != '0.1.0'):
            raise EvaluationInfrastructureError(f'Worker compiler changed: expected 0.1.0, got {version}')
        report['service_request_id']=result.request_id
        report['service_instance_id']=health['instance_id']
        report['isolation']=envelope['isolation']
        report['trusted_source_hashes']=envelope.get('source_hashes',{})
        report['device_uuid']=envelope.get('device_uuid')
        report.setdefault('worker_cpu_seconds', cpu)
        # Per step: exit code, user/system CPU and wall seconds; and the request's GPU lease.
        report['worker_steps']=envelope.get('steps')
        report['worker_marks']=envelope.get('marks')
        report['service_lease_ms']={'wait':getattr(result,'lease_wait_ms',None),'held':getattr(result,'lease_held_ms',None)}
        for name,code in report.pop('generated_code',{}).items():
            if name not in {'reference_cuda','candidate_cuda','reference_ptx','candidate_ptx'}:
                raise EvaluationInfrastructureError('Unexpected code label')
            stem.with_name(stem.name+'-'+name).with_suffix('.txt').write_text(code)
        stem.with_suffix('.json').write_text(json.dumps(report,indent=2))
        return report
