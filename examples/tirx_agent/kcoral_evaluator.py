"""Trusted kcoral adapter with a fresh nested sandbox for each candidate."""
import asyncio
from contextlib import contextmanager
import contextvars
import errno
import fcntl
import hashlib
import json
import os
import socket
import threading
import time
from dataclasses import asdict
from pathlib import Path

from kcoral.client import Client, Program
from kcoral.errors import KCoralError

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'

class EvaluationInfrastructureError(RuntimeError):
    pass


WORKER_KILLED = {'gpu_worker_cpu_limit', 'gpu_worker_killed'}
WORKER_KILL_RETRIES = 2
# kcoral has eight worker slots shared by all clients and one GPU lease. Our request holds the
# lease only for its measure step (compilation runs cpu_only), but it occupies a worker
# throughout. A request that finds no free slot waits up to worker_wait_timeout_seconds (1800 s)
# and then fails with 503, which we resubmit. The server reuses workers
# (--max-requests-per-worker 64), so the pool stays full; six in flight leaves two slots for the
# other clients.
KCORAL_MAX_IN_FLIGHT = 6
# The judge server takes GPU-lease turns by client (--lease-policy fair); name ours.
KCORAL_HEADERS = {'X-KCoral-Client': 'tirx-rl'}


# generate()'s busy-retry loop publishes its retry count here; asyncio.to_thread copies the
# context, so the evaluation thread records it in client_timing.
BUSY_RETRIES = contextvars.ContextVar('kcoral_busy_retries', default=0)


def record_busy(path, error, timing):
    """Best-effort evidence for a 503: no service result exists, so nothing else is written."""
    try:
        path.write_text(json.dumps({'status_code': 503, 'busy_at': time.time(),
            'request_id': getattr(error, 'request_id', None), 'kind': getattr(error, 'kind', None),
            'message': getattr(error, 'message', str(error)), 'client_timing': timing}, indent=2))
    except OSError:
        pass  # a full quota must not replace the busy condition with a crash


def execute_or_busy(client, program, timeout_seconds, busy_path=None, timing=None):
    """client.execute, with a 503 (no worker slot freed within the server's
    worker_wait_timeout; nothing ran, so resubmitting is safe) reported as the busy
    condition generate() retries until its deadline. With busy_path, a 503 leaves a
    .busy.json record first."""
    try:
        return client.execute(program, timeout_seconds=timeout_seconds, output_limit_bytes=2000000)
    except KCoralError as error:
        if getattr(error, 'status_code', None) == 503:
            if busy_path is not None:
                record_busy(busy_path, error, timing)
            raise EvaluationInfrastructureError('kcoral is busy; retry when idle') from error
        raise


def _try_slot(directory):
    """Lock a free slot file without waiting; return (index, handle) or None."""
    for index in range(KCORAL_MAX_IN_FLIGHT):
        handle = open(os.path.join(directory, f'kcoral-slot-{index}.lock'), 'a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            continue
        return index, handle
    return None


def _enqueue(tickets):
    """Create and flock this waiter's ticket; return (name, handle).

    The name orders the queue: wall-clock nanoseconds (shared across hosts up to clock skew),
    then host, pid and thread to break ties. The ticket is locked under a hidden name and then
    renamed, so no peer can see it unlocked and mistake it for a dead waiter's.
    """
    os.makedirs(tickets, exist_ok=True)
    name = f'{time.time_ns():020d}-{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}'
    hidden = os.path.join(tickets, '.' + name)
    handle = open(hidden, 'w')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        os.rename(hidden, os.path.join(tickets, name))
    except BaseException:
        handle.close()
        try:
            os.unlink(hidden)
        except OSError:
            pass
        raise
    return name, handle


def _older_live_ticket(tickets, name):
    """Whether a live waiter queued before `name`. Tickets whose flock can be taken belong to
    dead processes (the kernel released their lock) and are removed."""
    for other in sorted(os.listdir(tickets)):
        if other >= name:
            return False
        if other.startswith('.'):
            continue
        path = os.path.join(tickets, other)
        try:
            handle = open(path, 'r+')  # writable for flock emulation on network filesystems; never creates
        except FileNotFoundError:
            continue  # its owner took a slot meanwhile
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        else:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        finally:
            handle.close()
    return False


@contextmanager
def kcoral_slot(poll_seconds=0.5, timing=None):
    """Hold one of KCORAL_MAX_IN_FLIGHT cross-process slots around one kcoral request.

    The slots are flock'd files $TIRX_RL_RUNTIME/kcoral-slot-{0..5}.lock (required), shared by
    every process of ours that submits to the judge. Waiters are served first come, first
    served: each holds a flock'd ticket in $TIRX_RL_RUNTIME/kcoral-tickets/, and only the
    oldest live ticket may take a free slot, so a follow-on request queues behind older ones.

    If the ticket cannot be created (for example ENOSPC/EDQUOT on a full quota), the waiter
    falls back to unordered polling for a slot rather than failing the evaluation.

    `timing`, when given, receives wall-clock (epoch) slot_wait_start and slot_acquired, the
    slot index, the number of tickets ahead at enqueue, and the queue mode.
    """
    timing = {} if timing is None else timing
    directory = os.environ['TIRX_RL_RUNTIME']
    tickets = os.path.join(directory, 'kcoral-tickets')
    timing['slot_wait_start'] = time.time()
    ticket = None
    try:
        name, ticket = _enqueue(tickets)
    except OSError as error:
        timing['queue'] = f'unordered ({errno.errorcode.get(error.errno, error.errno)})'
    else:
        timing['queue'] = 'fifo'
        timing['queue_position'] = sum(1 for other in os.listdir(tickets)
                                       if not other.startswith('.') and other < name)
    try:
        while True:
            if ticket is None or not _older_live_ticket(tickets, name):
                taken = _try_slot(directory)
                if taken:
                    break
            time.sleep(poll_seconds)
    finally:
        if ticket is not None:
            try:
                os.unlink(os.path.join(tickets, name))
            except OSError:
                pass
            ticket.close()
    index, handle = taken
    timing['slot_acquired'] = time.time()
    timing['slot_index'] = index
    try:
        yield index
    finally:
        handle.close()  # closing the descriptor releases the lock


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
        # Wall-clock (epoch) client timestamps; the slot wait is otherwise invisible in traces.
        timing = {'request_written': time.time(), 'busy_retries': BUSY_RETRIES.get()}
        with kcoral_slot(timing=timing), Client(self.url, headers=KCORAL_HEADERS) as client:
            health = check_judge(client)
            timing['health_checked'] = time.time()
            result=execute_or_busy(client,p,timeout_seconds=895 if large_compile else 600,
                                   busy_path=stem.with_suffix('.busy.json'),timing=timing)
            timing['execute_returned'] = time.time()
        stem.with_suffix('.service.json').write_text(json.dumps({'health':health,'result':asdict(result),'client_timing':timing},indent=2))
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
