"""Trusted kcoral adapter: our sandboxed build, then the judge's sandboxed GPU step.

Each evaluation first runs the trusted worker's ``prepare`` step on our CPUs, in a
fresh sandbox laid out as the judge's (judge_build.py). A verdict from it (source
contract, compile error) is the evaluation's answer with no judge request. Otherwise
one kcoral program uploads the exported libraries as files, then the module, and one
GPU run of ``measure_isolated`` loads, tests and times them in a fresh bwrap. The three
final rechecks of a kernel share one such program, with one measure run each.
"""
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

from .environment import sandbox_runtime
from .judge_build import build_judge_artifacts, describe

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
BUILD_ISOLATION = ('fresh sandbox on our CPUs as the judge lays it out: UID 65534, no GPU device or '
                   'network, readonly runtime and sources')
# Recent builds kept per evaluator (about 0.5 MB each): enough for an incumbent's rechecks.
BUILD_CACHE_SIZE = 8
# The judge worker's exit codes for SIGXCPU (soft limit) or SIGKILL (hard limit), directly or
# via a wrapper. Neither can establish a kernel defect.
KILLED_EXIT_CODES = {-24: 'gpu_worker_cpu_limit', 152: 'gpu_worker_cpu_limit',
                     -9: 'gpu_worker_killed', 137: 'gpu_worker_killed'}

class EvaluationInfrastructureError(RuntimeError):
    pass


WORKER_KILLED = {'gpu_worker_cpu_limit', 'gpu_worker_killed'}
WORKER_KILL_RETRIES = 2
# kcoral has eight worker slots shared by all clients and one GPU lease. Our request holds the
# lease only for its measure step (we compile before submitting), but it occupies a worker
# throughout. A request that finds no free slot waits up to worker_wait_timeout_seconds (1800 s)
# and then fails with 503, which we resubmit. The server reuses workers
# (--max-requests-per-worker 64), so the pool stays full; six in flight leaves two slots for the
# other clients.
KCORAL_MAX_IN_FLIGHT = 6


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


def default_image(runtime, task):
    """The pinned task image for this sandbox backend."""
    if runtime['backend'] == 'enroot':
        return runtime['tasks'][task]['source_image']
    return json.loads((BASE / 'runtime.json').read_text())['images'][task]


def trusted_files(task, size=128):
    """The judge's trusted sources for one task: task id, worker entry, reference name, files."""
    names = ['gpu_timing.py', 'factory_contract.py', 'exploration_contract.py', 'zoo_reference.py']
    if task == 'gemm':
        task_id = f'gemm_bf16_b200_open_nt_{size}_stable_harness_v9'
        worker = 'b200_worker.py' if size == 128 else 'factory_worker.py'
        reference_name = 'native_reference.py' if size == 128 else 'zoo_reference.py'
        names += ['b200_worker.py', 'native_reference.py']
    elif task == 'attention':
        task_id = 'attention_bf16_b200_causal_window_128_64_17_stable_harness_v6'
        worker = 'attention_worker.py'
        reference_name = 'attention_reference.py'
        names += ['attention_worker.py', 'attention_reference.py']
    else:
        raise ValueError('Unknown task: ' + task)
    files = {name: (BASE/name).read_text() for name in names}
    if task == 'gemm' and size == 1024:
        files['factory_worker.py'] = ('import json\nfrom b200_worker import main\n'
                                      'print(json.dumps(main(size=1024)))\n')
    files['harness_benchmark_common.py'] = (BASE/'upstream/benchmark_common.py').read_text()
    return task_id, worker, reference_name, files


class KcoralEvaluator:
    def __init__(self, output_dir, *, url='http://127.0.0.1:8901', expected_device_uuid='aff76307-71d5-37df-fd90-83fe611b5e73', size=128, task='gemm',
                 execution_runtime=None, image=None):
        self.directory = Path(output_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.url = url
        self.expected_device_uuid = expected_device_uuid
        if size not in (128, 1024) or (task == 'attention' and size != 128):
            raise ValueError('GEMM supports size 128 or 1024; attention has fixed sequence length 128')
        self.count = 0
        self.lock = asyncio.Lock()
        self.wrapper = (BASE/'remote_executor.py').read_text()
        self.task_id, self.worker, self.reference_name, self.files = trusted_files(task, size)
        trusted = self.directory/'trusted'
        trusted.mkdir()
        for name, source in {**self.files, 'remote_executor.py':self.wrapper}.items():
            (trusted/name).write_text(source)
        self.hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in self.files.items()}
        (trusted/'sha256.json').write_text(json.dumps(self.hashes,indent=2))
        # Where our build runs: the same sandbox backend and pinned image as the CPU gate.
        self.task = task
        self.execution_runtime = execution_runtime if execution_runtime is not None else sandbox_runtime()
        self.image = image if image is not None else default_image(self.execution_runtime, task)
        # Builds of identical trusted bytes are reproducible (byte-identical libraries), so the
        # three final rechecks of one kernel share one build.
        self.builds = {}

    # final_evaluation may pass repeats=3 and receive the rechecks as a list.
    batches_rechecks = True

    async def __call__(self, source, metadata, *, large_compile=False, repeats=1):
        """One evaluation, or with repeats > 1 a list of up to `repeats` independent checks of
        the same bytes, in slot order (see _evaluate_batch)."""
        if metadata.get('task_id') != self.task_id:
            raise EvaluationInfrastructureError('Unknown trusted task_id')
        async with self.lock:
            stems = []
            for _ in range(repeats):
                self.count += 1
                stems.append(self.directory/f'evaluation-{self.count:03d}')
                stems[-1].with_suffix('.py').write_text(source)
            if repeats == 1:
                return await self._evaluate(source, stems[0], large_compile)
            if large_compile:
                # Three large-budget measures need not fit one request's 900 s cap; keep
                # separate requests there.
                return [await self._evaluate(source, stem, large_compile) for stem in stems]
            return await self._evaluate_batch(source, stems, large_compile)

    async def _evaluate_batch(self, source, stems, large_compile=False):
        """The rechecks of one kernel as one judge request: one shared build, then one kcoral
        program that runs measure_isolated once per recheck, back to back under one GPU lease,
        each in its own fresh bwrap with the unchanged worker, timing and checks. Each recheck
        keeps its own stem and report, tagged with service_batch {index, size}.

        Reports are returned in slot order and stop after the first failing verdict: that is
        where final_evaluation stops. A recheck killed by the CPU limit is retried alone, as
        _evaluate does, before later slots are read; if it stays killed, final_evaluation's own
        slot retries follow. A build verdict or kill applies to every slot, so only the first
        slot's report is returned.
        """
        prepared = await self._prepare(source, stems[0], large_compile)
        if isinstance(prepared, dict):
            return [await self._evaluate(source, stems[0], large_compile, first=prepared)]
        files, build, prepare_step = prepared
        for stem in stems[1:]:
            stem.with_suffix('.build.json').write_text(json.dumps({'reused_from': stems[0].name}, indent=2))
        result, health = await asyncio.to_thread(self._submit, stems, files, build, large_compile)
        reports = []
        for index, stem in enumerate(stems):
            report = self._report(source, stem, files, build, prepare_step, result, health,
                                  key=f'evaluation-{index}', batch={'index': index, 'size': len(stems)})
            if report.get('failure_kind') in WORKER_KILLED:
                report = await self._evaluate(source, stem, large_compile, first=report)
            reports.append(report)
            if report.get('failure_kind') not in WORKER_KILLED and not (report.get('correct') and report.get('eligible')):
                break
        return reports

    async def _evaluate(self, source, stem, large_compile=False, first=None):
        # A worker killed by its CPU-time limit reports no verdict. The same bytes have
        # passed in seconds and then been killed at ~100 s on the shared B200 host, so
        # repeat the identical request a bounded number of times. Never retry on a
        # verdict or a measured speed; every attempt keeps its own evidence files.
        # `first`, when given, is attempt 0's report, already obtained (from a batch).
        kills = []
        for attempt in range(WORKER_KILL_RETRIES + 1):
            attempt_stem = stem if attempt == 0 else stem.with_name(f'{stem.name}-retry{attempt}')
            if attempt == 0 and first is not None:
                report = first
            else:
                report = await self._evaluate_once(source, attempt_stem, large_compile)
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

    async def _build(self, files, stem, large_compile):
        """Our run of the worker's prepare step; reused for identical trusted bytes."""
        key = hashlib.sha256(json.dumps([sorted(files.items()), self.worker, large_compile]).encode()).hexdigest()
        if key in self.builds:
            build, original = self.builds[key]
            stem.with_suffix('.build.json').write_text(json.dumps({'reused_from': original}, indent=2))
            return build | {'reused_from': original}
        build = await build_judge_artifacts(self.execution_runtime, self.image, self.task, files, self.worker,
                                            large_compile=large_compile, log_dir=stem.with_suffix('.build'))
        stem.with_suffix('.build.json').write_text(json.dumps(describe(build), indent=2, default=str))
        if build['timed_out']:
            raise EvaluationInfrastructureError('Trusted build exceeded its wall-clock budget')
        expected = {'prepare.json', 'candidate.so'} | ({'reference.so'} if self.worker != 'attention_worker.py' else set())
        build['ready'] = False
        if build['exit_code'] == 0:
            try:
                build['ready'] = json.loads(build['stdout']) == {'prepared': True}
            except ValueError:
                raise EvaluationInfrastructureError('Trusted build returned no report') from None
            if build['ready'] and set(build['artifacts']) != expected:
                raise EvaluationInfrastructureError('Trusted build exported an unexpected artifact set')
        if build['exit_code'] == 0:
            self.builds[key] = build, stem.name
            while len(self.builds) > BUILD_CACHE_SIZE:
                self.builds.pop(next(iter(self.builds)))
        return build

    def _killed(self, source, exit_code, cpu, step):
        expected_hash = hashlib.sha256(source.encode()).hexdigest()
        return {'correct': False, 'eligible': False, 'numerically_correct': None,
                'failure_kind': KILLED_EXIT_CODES[exit_code], 'stage': 'gpu_worker', 'worker_step': step,
                'sha256': expected_hash, 'task_id': self.task_id,
                'reference_sha256': self.hashes[self.reference_name],
                'exit_code': exit_code, 'worker_cpu_seconds': cpu,
                # Direct reclaim during other tenants' memory spikes is charged as
                # system time; such kills are host pressure, not candidate work.
                'host_pressure_suspected': bool(cpu) and cpu.get('system', 0) > cpu.get('user', 0),
                'error': 'The isolated evaluation worker exhausted its CPU allowance before reporting a numerical verdict.',
                'next_step': 'Inspect the size of the emitted program. For large literal loop expansions, try a documented device loop and run evaluate again.'}

    async def _evaluate_once(self, source, stem, large_compile=False):
        prepared = await self._prepare(source, stem, large_compile)
        if isinstance(prepared, dict):
            return prepared
        files, build, prepare_step = prepared
        return await asyncio.to_thread(self._measure, source, stem, files, build, prepare_step, large_compile)

    async def _prepare(self, source, stem, large_compile=False):
        """Our build: the final report when it needs no judge request (a verdict or a kill),
        else (files, build, prepare_step) for the measure step."""
        files={**self.files,'kernel.py':source}
        expected_hashes={**self.hashes,'kernel.py':hashlib.sha256(source.encode()).hexdigest()}
        build = await self._build(files, stem, large_compile)
        if build['source_hashes'] != expected_hashes:
            raise EvaluationInfrastructureError('Built evaluator/source identity mismatch')
        prepare_step = {'exit_code': build['exit_code'], 'worker_cpu_seconds': build.get('worker_cpu_seconds'),
                        'wall_seconds': build.get('wall_seconds'), 'host': 'local',
                        'reused_from': build.get('reused_from')}
        if build['exit_code'] in KILLED_EXIT_CODES:
            report = self._killed(source, build['exit_code'], build.get('worker_cpu_seconds'), 'prepare')
            report['worker_steps'] = {'prepare': prepare_step}
            stem.with_suffix('.json').write_text(json.dumps(report,indent=2))
            return report
        if build['exit_code']:
            # No GPU in this sandbox, so no CUDA fault can be candidate feedback here.
            raise EvaluationInfrastructureError(f"Trusted build exit {build['exit_code']}: {build['stderr'][-4000:]}")
        if not build['ready']:
            # The worker's own verdict before any GPU work (source contract, compile error).
            # It leaves the GPU's identity fields empty; no judge request is made.
            report = json.loads(build['stdout'])
            report = self._check_identity(report, source)
            report.update(service_request_id=None, service_instance_id=None, device_uuid=None,
                          isolation=BUILD_ISOLATION, trusted_source_hashes=build['source_hashes'],
                          worker_steps={'prepare': prepare_step})
            report.setdefault('worker_cpu_seconds', build.get('worker_cpu_seconds'))
            stem.with_suffix('.json').write_text(json.dumps(report,indent=2))
            return report
        return files, build, prepare_step

    def _measure(self, source, stem, files, build, prepare_step, large_compile):
        result, health = self._submit([stem], files, build, large_compile)
        return self._report(source, stem, files, build, prepare_step, result, health, key='evaluation')

    def _submit(self, stems, files, build, large_compile):
        """One judge request measuring the build once per stem. The request (and a 503 record) is
        written under the first stem; each stem gets its own service record."""
        # File uploads release the GPU lease; the module upload takes it, so the request waits
        # once in kcoral's FIFO and then holds the lease only to load, test and time. Several
        # measure runs follow each other under that one lease, each in a fresh bwrap.
        p=Program()
        for name, data in sorted(build['artifacts'].items()):
            p.upload_file(blob=data, path='prepared/'+name)
        m=p.upload(kind='module', source=self.wrapper)
        f=p.get_function(module=m,name='measure_isolated')
        manifest={'artifact_sha256':build['artifact_sha256'],'large_compile':large_compile}
        for index in range(len(stems)):
            r=p.run(fn=f,args=[files,self.worker,manifest])
            p.return_(key='evaluation' if len(stems) == 1 else f'evaluation-{index}',value=r)
        (stems[0].with_suffix('.request.json')).write_text(json.dumps(p.instructions,indent=2))
        # Wall-clock (epoch) client timestamps; the slot wait is otherwise invisible in traces.
        timing = {'request_written': time.time(), 'busy_retries': BUSY_RETRIES.get()}
        with kcoral_slot(timing=timing), Client(self.url) as client:
            health = check_judge(client)
            timing['health_checked'] = time.time()
            # Each measure run is bounded by its 120 s (875 s) sandbox timeout; batches are
            # never large-budget, so three runs fit the 600 s request.
            result=execute_or_busy(client,p,timeout_seconds=895 if large_compile else 600,
                                   busy_path=stems[0].with_suffix('.busy.json'),timing=timing)
            timing['execute_returned'] = time.time()
        record={'health':health,'result':asdict(result),'client_timing':timing}
        if len(stems) == 1:
            stems[0].with_suffix('.service.json').write_text(json.dumps(record,indent=2))
        for index, stem in enumerate(stems if len(stems) > 1 else ()):
            # Each recheck's record carries only its own run's result, plus the batch's stems.
            results={k:v for k,v in (record['result'].get('results') or {}).items() if k==f'evaluation-{index}'}
            own={**record,'result':{**record['result'],'results':results},
                 'batch':{'index':index,'stems':[s.name for s in stems]}}
            stem.with_suffix('.service.json').write_text(json.dumps(own,indent=2))
        if result.status!='COMPLETED':
            raise EvaluationInfrastructureError(str(result.error))
        return result, health

    def _report(self, source, stem, files, build, prepare_step, result, health, *, key, batch=None):
        """One measure run's report from its envelope in the request result."""
        envelope=result.results[key]
        stem.with_suffix('.stdout').write_text(envelope['stdout'])
        stem.with_suffix('.stderr').write_text(envelope['stderr'])
        expected_hashes={**self.hashes,'kernel.py':hashlib.sha256(source.encode()).hexdigest()}
        if envelope.get('source_hashes') != expected_hashes:
            raise EvaluationInfrastructureError('Uploaded evaluator/source identity mismatch')
        if envelope.get('artifact_sha256') != build['artifact_sha256']:
            raise EvaluationInfrastructureError('Judge measured different libraries than we built')
        if envelope.get('device_uuid') != self.expected_device_uuid:
            raise EvaluationInfrastructureError('Service used an unexpected physical GPU')
        cpu = envelope.get('worker_cpu_seconds')
        if envelope['exit_code'] in KILLED_EXIT_CODES:
            report = self._killed(source, envelope['exit_code'], cpu, envelope.get('worker_step'))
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
        report = self._check_identity(report, source)
        report['service_request_id']=result.request_id
        report['service_instance_id']=health['instance_id']
        if batch is not None:
            # Which measure run of the shared request this recheck is.
            report['service_batch']=batch
        report['isolation']=envelope['isolation']
        report['trusted_source_hashes']=envelope.get('source_hashes',{})
        report['device_uuid']=envelope.get('device_uuid')
        report.setdefault('worker_cpu_seconds', cpu)
        # Per step: exit code, user/system CPU and wall seconds; and the request's GPU lease.
        report['worker_steps']={'prepare': prepare_step,
                                'measure': {k: envelope.get(k) for k in ('exit_code', 'worker_cpu_seconds', 'wall_seconds')}}
        report['worker_marks']=envelope.get('marks')
        report['service_lease_ms']={'wait':getattr(result,'lease_wait_ms',None),'held':getattr(result,'lease_held_ms',None)}
        for name,code in report.pop('generated_code',{}).items():
            if name not in {'reference_cuda','candidate_cuda','reference_ptx','candidate_ptx'}:
                raise EvaluationInfrastructureError('Unexpected code label')
            stem.with_name(stem.name+'-'+name).with_suffix('.txt').write_text(code)
        stem.with_suffix('.json').write_text(json.dumps(report,indent=2))
        return report

    def _check_identity(self, report, source):
        if report.get('sha256') != hashlib.sha256(source.encode()).hexdigest():
            raise EvaluationInfrastructureError('Candidate/report hash mismatch')
        if report.get('reference_sha256') != self.hashes[self.reference_name] or report.get('task_id') != self.task_id:
            raise EvaluationInfrastructureError('Trusted reference/task identity mismatch')
        # Health metadata can be cached by a long-lived server while workers
        # import upgraded packages. Check the actual worker report immediately.
        version=report.get('compiler_version')
        if version not in (None, '0.1.0') or (report.get('correct') and version != '0.1.0'):
            raise EvaluationInfrastructureError(f'Worker compiler changed: expected 0.1.0, got {version}')
        return report
