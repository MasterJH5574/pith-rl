"""Trusted kcoral adapter: our sandboxed build, then the judge's sandboxed GPU step.

Each evaluation first runs the trusted worker's ``prepare`` step on our CPUs, in a
fresh sandbox laid out as the judge's (judge_build.py). A verdict from it (source
contract, compile error) is the evaluation's answer with no judge request. Otherwise
one kcoral program uploads the exported libraries as files, then the module, and measures
them in a fresh bwrap: a cpu_only run of ``prepare_measure`` verifies them and starts the
sandbox, whose launcher imports the runtime without the GPU lease, and a GPU run of
``measure_prepared`` loads, tests and times them.
"""
import asyncio
from contextlib import contextmanager
import contextvars
import errno
import fcntl
import hashlib
import inspect
import json
import os
import re
import socket
import threading
import time
from dataclasses import asdict
from pathlib import Path

from kcoral.client import Client, Program
from kcoral.errors import KCoralError, TransportError

from .environment import sandbox_runtime
from .judge_build import build_judge_artifacts, describe
from .performance_reward import BASELINE_DRIFT_ROLLOUT, baseline_drift
from . import task_registry
from .task_registry import get_task

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
BUILD_ISOLATION = ('fresh sandbox on our CPUs as the judge lays it out: UID 65534, no GPU device or '
                   'network, readonly runtime and sources')
# Recent builds kept per evaluator (about 0.5 MB each): enough for an incumbent's rechecks.
BUILD_CACHE_SIZE = 8
# The judge worker's exit codes for SIGXCPU (soft limit) or SIGKILL (hard limit), directly or
# via a wrapper. Neither can establish a kernel defect.
KILLED_EXIT_CODES = {-24: 'gpu_worker_cpu_limit', 152: 'gpu_worker_cpu_limit',
                     -9: 'gpu_worker_killed', 137: 'gpu_worker_killed'}

def judge_timed_out(error):
    """Whether the judge's sandboxed measurement ran past the request's time limit. kcoral reports it
    as an engine error, but it is what a kernel that never finishes on the GPU (e.g. a deadlock)
    looks like, not a service outage: one candidate's outcome, so it must not stop the run."""
    kind = error.get('kind') if isinstance(error, dict) else getattr(error, 'kind', None)
    message = error.get('message') if isinstance(error, dict) else getattr(error, 'message', None)
    return kind == 'engine' and str(message or '').startswith('TimeoutExpired')


class EvaluationInfrastructureError(RuntimeError):
    """The judge or our evaluation stack failed; no verdict about the kernel exists. Its text is
    the condition (one of RETRYABLE_JUDGE_ERRORS when a resubmission is safe); `detail`, when
    given, is what kcoral returned, for the logs only."""
    def __init__(self, message, detail=None):
        super().__init__(message)
        self.detail = detail


JUDGE_BUSY = 'kcoral is busy; retry when idle'
JUDGE_DISCONNECTED = 'kcoral connection lost before a response; retry'
# HTTP 504 or 499: the request ran past kcoral's limit (or the proxy gave up) before any result.
JUDGE_EXECUTION_TIMEOUT = 'kcoral execution timed out before a verdict; retry'
# HTTP 502: the proxy in front of kcoral had no answer from it (e.g. a restart).
JUDGE_UNAVAILABLE = 'kcoral unavailable behind its proxy; retry'
# The service's own cleanup check failed after the program: a stalled (D state) process of the
# host, not the candidate, which runs and is reaped inside its own sandbox.
JUDGE_LEFTOVER = 'kcoral program left background processes running; retry'
# The GPU lease could not be taken or was lost (another tenant held it).
JUDGE_LEASE = 'kcoral GPU lease unavailable; retry'
# A measurement timeout that the evidence cannot attribute to the kernel or to the judge: one
# more identical request decides (timeout_attribution, KcoralEvaluator._timed_out).
JUDGE_TIMEOUT_UNCONFIRMED = 'kcoral measurement timed out; retry once to attribute it'
# A measurement timeout attributed to the judge: kcoral was stalled, not the kernel.
JUDGE_STALLED = 'kcoral stalled during the measurement; retry'
# A measurement timeout that came with kcoral's timeout_evidence, which settled neither way
# (timeout_verdict 'unknown'): one more identical request decides, as for JUDGE_TIMEOUT_UNCONFIRMED.
JUDGE_TIMEOUT_UNCLEAR = 'kcoral measurement timed out with inconclusive evidence; retry once to attribute it'
# Still unattributed after that retry: never shown, never retried; the sample is dropped as an
# infrastructure failure.
JUDGE_TIMEOUT_UNATTRIBUTED = 'kcoral measurement timeout stayed unattributed after a retry; dropping the sample'
# The judge's own measurement of the trusted baseline drifted from its calibration, so none of
# its timings can be scored or shown (performance_reward.baseline_drift).
JUDGE_BASELINE_DRIFT = "kcoral's baseline timing drifted from its calibration; retry"
# Conditions where the judge returned no verdict about the kernel, so resubmitting the identical
# request is safe: no verdict or trusted timing was observed, so a retry cannot pick a better
# outcome. generate.evaluate_with_retries resubmits them with backoff; once its attempts are
# spent the error stands and the sample is dropped as an infrastructure failure.
RETRYABLE_JUDGE_ERRORS = frozenset({JUDGE_BUSY, JUDGE_DISCONNECTED, JUDGE_EXECUTION_TIMEOUT, JUDGE_UNAVAILABLE,
                                    JUDGE_LEFTOVER, JUDGE_LEASE, JUDGE_TIMEOUT_UNCONFIRMED, JUDGE_STALLED,
                                    JUDGE_BASELINE_DRIFT, JUDGE_TIMEOUT_UNCLEAR})
# HTTP statuses with no verdict. 503 (no worker slot) is JUDGE_BUSY, with its own record.
NO_VERDICT_STATUSES = {499: JUDGE_EXECUTION_TIMEOUT, 502: JUDGE_UNAVAILABLE, 504: JUDGE_EXECUTION_TIMEOUT}
LEFTOVER_PATTERN = re.compile(r'background process', re.IGNORECASE)
LEASE_PATTERN = re.compile(r'\blease\b.*\b(busy|unavailable|held|timed out|timeout|expired|lost)\b'
                           r'|\b(busy|unavailable|timed out|timeout|expired|lost)\b.*\blease\b', re.IGNORECASE)


def no_verdict_condition(message, status_code=None):
    """The RETRYABLE_JUDGE_ERRORS condition of a kcoral failure (an HTTP error or a failed program's
    error), or None when it is not a known no-verdict condition."""
    if status_code in NO_VERDICT_STATUSES:
        return NO_VERDICT_STATUSES[status_code]
    text = str(message or '')
    if LEFTOVER_PATTERN.search(text):
        return JUDGE_LEFTOVER
    if LEASE_PATTERN.search(text):
        return JUDGE_LEASE
    return None


# The worker's wall budget for one measure from 'go' (remote_executor._budget), and kcoral's limit
# for our whole request (KcoralEvaluator._measure), without and with a large compile.
MEASURE_BUDGET_SECONDS = {False: 120, True: 875}
REQUEST_SECONDS = {False: 600, True: 895}
# Room in a request's limit beyond the measure budget that makes a request timeout the judge's:
# the prepare step (remote_executor.READY_TIMEOUT) and the uploads fit well inside it.
REQUEST_MARGIN_SECONDS = 300


def timeout_attribution(kind, *, large_compile, lease_held_ms=None, evidence=None):
    """timeout_verdict's attribution: 'judge', 'kernel' (only with kcoral's evidence) or 'unknown'."""
    return timeout_verdict(kind, large_compile=large_compile, lease_held_ms=lease_held_ms,
                           evidence=evidence)['attribution']


def timeout_verdict(kind, *, large_compile, lease_held_ms=None, evidence=None):
    """Who a timeout belongs to: {'attribution', 'cause', 'reasons', ...}.

    'judge' when a timeout cannot be the kernel's own run; then, only when kcoral returned its
    timeout_evidence, evidence_verdict's 'judge', 'kernel' or 'unknown'; without evidence,
    'unknown' as before.

    kind 'request' is kcoral's HTTP 504/499: the whole request ran past its limit. kind 'measure'
    is the worker's TimeoutExpired: the sandboxed measure ran past its budget. The worker stops a
    kernel that never finishes once its budget from 'go' is spent (the lease wait is not counted)
    and reports TimeoutExpired, so a request that times out with room for that budget and the
    prepare step to spare (600 s against 120 s) lost its time to the judge: the slot queue, the
    lease wait or a stalled host. With little room (a large compile: 895 s against 875 s), and for
    the worker's own timeout, the kernel can only be the cause if the request held the GPU lease
    for at least the budget; a shorter lease_held_ms, when kcoral reports one, rules it out."""
    budget = MEASURE_BUDGET_SECONDS[bool(large_compile)]
    if kind == 'request' and REQUEST_SECONDS[bool(large_compile)] - budget >= REQUEST_MARGIN_SECONDS:
        return {'attribution': 'judge', 'cause': None,
                'reasons': [f'request limit leaves room for the {budget} s measure budget']}
    if lease_held_ms is None and isinstance(evidence, dict):
        lease_held_ms = evidence.get('lease_held_ms')
    if _is_number(lease_held_ms) and lease_held_ms < budget * 1000:
        return {'attribution': 'judge', 'cause': None,
                'reasons': [f'GPU lease held {lease_held_ms:.0f} ms, under the {budget} s budget']}
    if evidence is None:
        return {'attribution': 'unknown', 'cause': None, 'reasons': ['no timeout evidence']}
    return evidence_verdict(evidence)


# Attribution of a timeout from kcoral's timeout_evidence (evidence_verdict). Host pressure past
# these limits means the host, not the kernel, stalled the measure. avg10 is the share of the
# last 10 s (in %) in which every non-idle task was stalled on the resource ('full'); a host
# running normally sits at 0 to a few %, and the 2026-11 writeback incident that put kcoral's
# processes into D state ran far above 10.
IO_FULL_AVG10_LIMIT = 10.0
MEMORY_FULL_AVG10_LIMIT = 10.0
# Pages under writeback (/proc/meminfo Writeback, kB): 1 GiB in flight is a host flushing far
# more than a measure ever writes.
WRITEBACK_KB_LIMIT = 1 << 20
# kcoral's phase when it collected the evidence: anything but 'running' is the judge's own time
# (queued, waiting for the lease, preparing the sandbox, or tearing it down after the program).
KCORAL_JUDGE_PHASES = frozenset({'queued', 'waiting_lease', 'preparing', 'tearing_down'})
# Our measure harness's phase lines (measure_launcher.Progress), in the file the request names
# as its progress_file (remote_executor.PROGRESS_FILE) and returned in output_tail.
PROGRESS_FILE = 'tirx-progress/phases.log'
PHASE_MARKER = 'TIRX_PHASE'


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_phase_markers(text):
    """The harness's phase records in `text`, in order; other and malformed lines are skipped."""
    markers = []
    for line in str(text or '').splitlines():
        if not line.startswith(PHASE_MARKER + ' '):
            continue
        try:
            record = json.loads(line[len(PHASE_MARKER) + 1:])
        except ValueError:
            continue
        if isinstance(record, dict) and isinstance(record.get('phase'), str):
            markers.append(record)
    return markers


def timeout_evidence(*sources):
    """kcoral's timeout_evidence from the first source carrying it (an exception, a result or a
    dict), or None: the kcoral of the day returns none. A malformed value is returned as is."""
    for source in sources:
        if isinstance(source, dict):
            if source.get('timeout_evidence') is not None:
                return source['timeout_evidence']
        elif source is not None:
            value = getattr(source, 'timeout_evidence', None)
            if value is not None:
                return value
    return None


# remote_executor's own evidence for a measure that ran past its budget (remote_executor.
# _with_evidence): JSON after this tag in the TimeoutExpired text kcoral reports.
EVIDENCE_TAG = '[tirx-timeout-evidence]'


def executor_evidence(error):
    """The evidence remote_executor attached to a measure timeout (a kcoral error dict, object or
    text), or None. A tag whose JSON does not decode (e.g. a truncated message) returns the raw
    text, which evidence_verdict treats as malformed."""
    message = error.get('message') if isinstance(error, dict) else getattr(error, 'message', None)
    text = str(message if message is not None else error or '')
    at = text.find(EVIDENCE_TAG)
    if at < 0:
        return None
    rest = text[at + len(EVIDENCE_TAG):].lstrip()
    try:
        found, _ = json.JSONDecoder().raw_decode(rest)
    except ValueError:
        return rest[:200]
    return found


def _avg10(host, resource, kind='full'):
    """avg10 of /proc/pressure/<resource>'s some or full line, from kcoral's host block:
    {resource: {kind: {'avg10': x}}}, {resource: {kind: x}} or {resource: {kind + '_avg10': x}}."""
    block = host.get(resource) if isinstance(host, dict) else None
    if not isinstance(block, dict):
        return None
    value = block.get(kind)
    if isinstance(value, dict):
        value = value.get('avg10')
    if value is None:
        value = block.get(kind + '_avg10')
    return float(value) if _is_number(value) else None


def _kilobytes(host, name):
    """A /proc/meminfo field in kB from kcoral's host block (a number, or text like '12 kB')."""
    if not isinstance(host, dict):
        return None
    meminfo = host.get('meminfo') if isinstance(host.get('meminfo'), dict) else {}
    value = next((v for v in (host.get(name), meminfo.get(name), host.get(name.lower() + '_kb')) if v is not None), None)
    if isinstance(value, str):
        match = re.match(r'\s*(\d+)', value)
        value = int(match[1]) if match else None
    return value if _is_number(value) else None


def harness_state(markers):
    """Where our measure harness was from its phase lines: the phases reached, and from its
    watchdog line (written shortly before the budget ran out, if the measure still ran) the call
    in progress (load, launch, sync or timing), its target (candidate, reference, baseline or
    other), whether the GPU stream had pending work and the main thread's scheduler state."""
    reached = []
    for marker in markers:
        if marker['phase'] not in reached:
            reached.append(marker['phase'])
    watchdog = next((m for m in reversed(markers) if m['phase'] == 'watchdog'), None)
    state = {'reached': reached, 'watchdog': watchdog is not None}
    if watchdog is not None:
        busy = watchdog.get('stream_busy')
        state.update(call=watchdog.get('call'), target=watchdog.get('target'),
                     stream_busy=busy if isinstance(busy, bool) else None,
                     main_state=watchdog.get('main_state'), main_wchan=watchdog.get('main_wchan'))
    return state


def _harness_markers(evidence):
    tail = evidence.get('output_tail')
    if isinstance(tail, str):
        return parse_phase_markers(tail)
    if not isinstance(tail, dict):
        return []
    # Our progress file first; the program's stdout and stderr carry no phase lines today.
    for key in ('progress_file', 'progress', 'stdout', 'stderr'):
        found = parse_phase_markers(tail.get(key)) if isinstance(tail.get(key), str) else []
        if found:
            return found
    return []


def _hang_cause(harness):
    """'gpu' or 'cpu' when the harness's watchdog saw the candidate's own code still running at
    the budget, else None. GPU-side: inside a launch, sync or timing of the candidate with its
    stream busy (or, in a sync or timing call, unknown). CPU-side: inside the candidate library's
    load, or inside a launch of it with no GPU work pending."""
    if not harness.get('watchdog') or harness.get('target') != 'candidate':
        return None
    call, busy = harness.get('call'), harness.get('stream_busy')
    if call == 'load':
        return 'cpu'
    if call == 'launch':
        return 'gpu' if busy else 'cpu' if busy is False else None
    if call in ('sync', 'timing'):
        return None if busy is False else 'gpu'
    return None


def evidence_verdict(evidence):
    """Attribute a timeout from kcoral's timeout_evidence; {'attribution', 'cause', 'reasons',
    'harness', 'host'}.

    judge: a process of the program's tree in D state (or our harness's main thread, from its
    watchdog line); host io or memory pressure 'full' avg10 past IO_FULL_AVG10_LIMIT or
    MEMORY_FULL_AVG10_LIMIT, or Writeback past WRITEBACK_KB_LIMIT; or kcoral's phase other than
    'running' (KCORAL_JUDGE_PHASES).
    kernel: none of those, with the tree's states and both pressures readable, kcoral 'running',
    and our watchdog saw the candidate's own code still running (_hang_cause: 'gpu' when its
    kernel kept the stream busy, 'cpu' when its code never handed work to the GPU).
    unknown: anything else, including malformed or partial evidence."""
    verdict = {'attribution': 'unknown', 'cause': None, 'reasons': []}
    if not isinstance(evidence, dict):
        verdict['reasons'].append('malformed timeout evidence')
        return verdict
    reasons = verdict['reasons']
    pids = evidence.get('pids')
    pids_ok = isinstance(pids, list) and all(isinstance(p, dict) and isinstance(p.get('state'), str) for p in pids)
    stuck = [p for p in pids if p['state'] == 'D'] if pids_ok else []
    host = evidence.get('host')
    pressure = {'io_full_avg10': _avg10(host, 'io'), 'memory_full_avg10': _avg10(host, 'memory'),
                'writeback_kb': _kilobytes(host, 'Writeback'), 'dirty_kb': _kilobytes(host, 'Dirty')}
    harness = harness_state(_harness_markers(evidence))
    phase = evidence.get('phase')
    verdict.update(harness=harness, host=pressure, kcoral_phase=phase)
    judge = []
    if stuck:
        judge.append('D state: ' + ', '.join(f"{p.get('comm')}[{p.get('pid')}] in {p.get('wchan')}" for p in stuck[:5]))
    if harness.get('main_state') == 'D':
        judge.append(f"harness main thread in D state ({harness.get('main_wchan')})")
    for key, limit in (('io_full_avg10', IO_FULL_AVG10_LIMIT), ('memory_full_avg10', MEMORY_FULL_AVG10_LIMIT),
                       ('writeback_kb', WRITEBACK_KB_LIMIT)):
        if pressure[key] is not None and pressure[key] > limit:
            judge.append(f'host {key} {pressure[key]:g} > {limit:g}')
    if phase in KCORAL_JUDGE_PHASES:
        judge.append(f'kcoral phase {phase}')
    if judge:
        verdict.update(attribution='judge', reasons=judge)
        return verdict
    if not pids_ok:
        reasons.append('process states missing or malformed')
    if pressure['io_full_avg10'] is None or pressure['memory_full_avg10'] is None:
        reasons.append('host pressure missing or malformed')
    if phase != 'running':
        reasons.append(f'kcoral phase {phase!r}')
    cause = _hang_cause(harness)
    if cause is None:
        reasons.append('the harness did not show the candidate still running' if harness['watchdog']
                       else 'no harness watchdog line')
    if not reasons:
        verdict.update(attribution='kernel', cause=cause,
                       reasons=[f"candidate {harness.get('call')} still running "
                                f"(stream busy: {harness.get('stream_busy')}); no D state, normal pressure"])
    return verdict


# How generate.evaluate_with_retries' current evaluation has gone so far: the number of its earlier
# attempts that ended in JUDGE_TIMEOUT_UNCONFIRMED. None outside that loop (a script calling the
# evaluator directly), where a measurement timeout is the candidate's outcome as before.
UNCONFIRMED_TIMEOUTS = contextvars.ContextVar('kcoral_unconfirmed_timeouts', default=None)
# How many of those came with kcoral's timeout_evidence (JUDGE_TIMEOUT_UNCLEAR): after one, an
# evaluation is attributed only from evidence, and what stays unclear is dropped.
UNCLEAR_TIMEOUTS = contextvars.ContextVar('kcoral_unclear_timeouts', default=0)


# An exception while the worker runs the candidate (failure_kind 'execution') is classified by its
# text. CUDA errors that a kernel causes by how it runs are its failure (gpu_execution_error).
KERNEL_CUDA_ERRORS = (
    'cudaErrorIllegalAddress', 'illegal memory access', 'cudaErrorMisalignedAddress', 'misaligned address',
    'cudaErrorLaunchFailure', 'unspecified launch failure', 'cudaErrorInvalidConfiguration',
    'invalid configuration argument', 'cudaErrorLaunchOutOfResources', 'too many resources requested',
    'cudaErrorIllegalInstruction', 'illegal instruction', 'cudaErrorHardwareStackError', 'hardware stack error',
    'cudaErrorInvalidPc', 'invalid program counter', 'cudaErrorAssert', 'device-side assert',
    'cudaErrorLaunchTimeout', 'launch timed out', 'cudaErrorInvalidAddressSpace')
# Failures of the GPU or its driver, which no kernel causes, leave it ungraded (gpu_environment_error).
# The worker allocates every buffer itself, so running out of device memory is the environment too.
ENVIRONMENT_CUDA_ERRORS = (
    'cudaErrorECCUncorrectable', 'uncorrectable ECC error', 'cudaErrorDevicesUnavailable', 'busy or unavailable',
    'cudaErrorNoDevice', 'no CUDA-capable device', 'cudaErrorInsufficientDriver', 'driver version is insufficient',
    'cudaErrorSystemDriverMismatch', 'cudaErrorSystemNotReady', 'system not yet initialized',
    'cudaErrorMemoryAllocation', 'out of memory', 'cudaErrorDeviceUninitialized', 'fallen off the bus')
# Other CUDA errors are run once more (execution_verdict); an error that names no CUDA error came
# from the evaluator's own code and leaves the candidate ungraded (gpu_evaluator_error).


def execution_kind(error):
    """The failure_kind of an exception raised while running the candidate on the GPU, or None when
    only a second run can tell (another CUDA error)."""
    text = str(error or '')
    if any(name in text for name in ENVIRONMENT_CUDA_ERRORS):
        return 'gpu_environment_error'
    if any(name in text for name in KERNEL_CUDA_ERRORS):
        return 'gpu_execution_error'
    return None if re.search(r'cuda', text, re.IGNORECASE) else 'gpu_evaluator_error'


def same_error(first, second):
    """Whether two error texts are the same error, ignoring addresses and other numbers."""
    def normal(text):
        return re.sub(r'0x[0-9a-fA-F]+|\d+', '#', str(text or '')).strip()
    return normal(first) == normal(second)


WORKER_KILLED = {'gpu_worker_cpu_limit', 'gpu_worker_killed'}
WORKER_KILL_RETRIES = 2
# kcoral has eight worker slots shared by all clients and one GPU lease. Our request holds the
# lease only for its measure step (we compile before submitting), but it occupies a worker
# throughout. A request that finds no free slot waits up to worker_wait_timeout_seconds (1800 s)
# and then fails with 503, which we resubmit. The server reuses workers
# (--max-requests-per-worker 64), so the pool stays full; six in flight leaves two slots for the
# other clients.
KCORAL_MAX_IN_FLIGHT = 6
# The judge server takes GPU-lease turns by client (--lease-policy fair); name ours.
KCORAL_HEADERS = {'X-KCoral-Client': 'tirx-rl'}


# The judge measures in two runs of one request: prepare_measure (cpu_only: verify the uploads,
# start the sandbox and import) and measure_prepared (holds the GPU lease: test and time).
# False restores the single GPU run of measure_isolated, with the same sandbox and result.
SPLIT_MEASURE = True
LAUNCHER = 'measure_launcher.py'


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


def record_no_verdict(path, error, condition, timing):
    """Best-effort evidence for another HTTP error with no verdict (NO_VERDICT_STATUSES or a
    no_verdict_condition message), with any lease timing kcoral attached."""
    try:
        path.write_text(json.dumps({'status_code': getattr(error, 'status_code', None), 'failed_at': time.time(),
            'condition': condition, 'request_id': getattr(error, 'request_id', None),
            'kind': getattr(error, 'kind', None), 'message': getattr(error, 'message', str(error)),
            'lease_ms': {'wait': getattr(error, 'lease_wait_ms', None), 'held': getattr(error, 'lease_held_ms', None)},
            'client_timing': timing}, indent=2))
    except OSError:
        pass  # evidence is best-effort; the retry condition must survive a full quota


def accepts_progress_file(client):
    """Whether this kcoral client takes a request's progress_file (named in its signature)."""
    try:
        return 'progress_file' in inspect.signature(client.execute).parameters
    except (TypeError, ValueError):
        return False


def execute_or_busy(client, program, timeout_seconds, busy_path=None, timing=None, progress_file=None):
    """client.execute, with a 503 (no worker slot freed within the server's
    worker_wait_timeout; nothing ran, so resubmitting is safe) reported as the busy
    condition generate.evaluate_with_retries retries. Other HTTP errors that carry no verdict
    (no_verdict_condition: 504/499 execution timed out, 502, leftover background processes, an
    unavailable lease) raise their own retryable condition, with kcoral's text as the detail.
    With busy_path, a 503 leaves a .busy.json record first, the others a .noverdict.json.
    progress_file, when given, names the harness's progress file for kcoral's timeout evidence."""
    extra = {'progress_file': progress_file} if progress_file else {}
    try:
        return client.execute(program, timeout_seconds=timeout_seconds, output_limit_bytes=2000000, **extra)
    except TransportError as error:
        # First, in case the client's TransportError is a KCoralError: a dropped connection must
        # never fall into the HTTP branch below and be re-raised without a retry.
        # The connection dropped before any response (e.g. the server or the SSH tunnel reset
        # it). No result reached us, so this is the same no-outcome condition as a 503.
        if busy_path is not None:
            path = busy_path.with_suffix('').with_suffix('.disconnected.json')
            try:
                path.write_text(json.dumps({'disconnected_at': time.time(), 'error': str(error),
                                            'client_timing': timing}, indent=2))
            except OSError:
                pass  # evidence is best-effort; the retry condition must survive a full quota
        raise EvaluationInfrastructureError(JUDGE_DISCONNECTED, detail=str(error)) from error
    except KCoralError as error:
        status = getattr(error, 'status_code', None)
        if status == 503:
            if busy_path is not None:
                record_busy(busy_path, error, timing)
            raise EvaluationInfrastructureError(JUDGE_BUSY, detail=str(error)) from error
        condition = no_verdict_condition(getattr(error, 'message', str(error)), status)
        if condition is None:
            raise
        if busy_path is not None:
            record_no_verdict(busy_path.with_suffix('').with_suffix('.noverdict.json'), error, condition, timing)
        raise EvaluationInfrastructureError(condition, detail=str(error)) from error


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


def baseline_drift_limit():
    """Relative drift of the judge's measured baseline from its calibration past which an
    evaluation's timings are refused; PITH_TIRX_BASELINE_DRIFT overrides 0.10 (rollouts)."""
    value = float(os.environ.get('PITH_TIRX_BASELINE_DRIFT', str(BASELINE_DRIFT_ROLLOUT)))
    if not 0 < value < 1:
        raise ValueError('PITH_TIRX_BASELINE_DRIFT must be a fraction between 0 and 1')
    return value


def judge_healthy(client):
    """Whether the judge answers its health check now with the expected target and runtime."""
    try:
        health = check_judge(client)
    except (EvaluationInfrastructureError, KCoralError, TransportError, OSError):
        return False
    return health.get('status', 'ok') == 'ok'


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
    image = get_task(task).sandbox['image']
    if runtime['backend'] == 'enroot':
        return runtime['tasks'][image]['source_image']
    return json.loads((BASE / 'runtime.json').read_text())['images'][image]


def trusted_files(task, size=None):
    """The judge's trusted sources for one task: task id, worker entry, reference name, files."""
    return task_registry.trusted_files(task, size)


class KcoralEvaluator:
    def __init__(self, output_dir, *, url='http://127.0.0.1:8901', expected_device_uuid='aff76307-71d5-37df-fd90-83fe611b5e73', size=None, task='gemm',
                 execution_runtime=None, image=None, baseline_drift=None):
        self.directory = Path(output_dir)
        # The relative baseline drift past which a judge's timings are refused (JUDGE_BASELINE_DRIFT):
        # baseline_drift_limit() for rollouts; calibration passes its tighter limit.
        self.baseline_drift = baseline_drift_limit() if baseline_drift is None else baseline_drift
        self.directory.mkdir(parents=True, exist_ok=True)
        self.url = url
        self.expected_device_uuid = expected_device_uuid
        # The task's shape: its judge entry, reference and exported artifacts (task_registry).
        self.shape = get_task(task).shape(size)
        self.count = 0
        self.lock = asyncio.Lock()
        self.wrapper = (BASE/'remote_executor.py').read_text()
        # Runs the worker's measure step on the judge in the split measure; not part of our build.
        self.launcher = (BASE/LAUNCHER).read_text()
        self.task_id, self.worker, self.reference_name, self.files = trusted_files(task, size)
        trusted = self.directory/'trusted'
        trusted.mkdir()
        for name, source in {**self.files, 'remote_executor.py':self.wrapper, LAUNCHER:self.launcher}.items():
            (trusted/name).write_text(source)
        self.hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in self.files.items()}
        (trusted/'sha256.json').write_text(json.dumps(self.hashes,indent=2))
        # Where our build runs: the same sandbox backend and pinned image as the CPU gate.
        self.task = task
        self.execution_runtime = execution_runtime if execution_runtime is not None else sandbox_runtime()
        self.image = image if image is not None else default_image(self.execution_runtime, task)
        # Builds of identical trusted bytes are reproducible (byte-identical libraries), so the
        # three final rechecks of one kernel share one build; each still has its own judge request.
        self.builds = {}

    async def __call__(self, source, metadata, *, large_compile=False):
        if metadata.get('task_id') != self.task_id:
            raise EvaluationInfrastructureError('Unknown trusted task_id')
        async with self.lock:
            self.count += 1
            stem = self.directory/f'evaluation-{self.count:03d}'
            stem.with_suffix('.py').write_text(source)
            return await self._evaluate(source, stem, large_compile)

    async def _evaluate(self, source, stem, large_compile=False):
        # A worker killed by its CPU-time limit reports no verdict. The same bytes have
        # passed in seconds and then been killed at ~100 s on the shared B200 host, so
        # repeat the identical request a bounded number of times. Never retry on a
        # verdict or a measured speed; every attempt keeps its own evidence files.
        kills = []
        for attempt in range(WORKER_KILL_RETRIES + 1):
            attempt_stem = stem if attempt == 0 else stem.with_name(f'{stem.name}-retry{attempt}')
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
        if report.get('failure_kind') == 'execution':
            report = await self._execution_verdict(report, source, stem, large_compile)
        if (UNCONFIRMED_TIMEOUTS.get() or 0) and report.get('failure_kind') != 'gpu_timeout':
            if UNCLEAR_TIMEOUTS.get():
                # With kcoral's evidence an unattributed timeout is never shown: still unclear
                # after this retry, so the sample is dropped.
                rerun = {'failure_kind': report.get('failure_kind'), 'correct': report.get('correct'),
                         'service_request_id': report.get('service_request_id')}
                try:
                    stem.with_suffix('.timeout.json').write_text(json.dumps(
                        {'timeout': None, 'attribution': 'unknown', 'outcome': JUDGE_TIMEOUT_UNATTRIBUTED,
                         'unconfirmed_before': UNCONFIRMED_TIMEOUTS.get(), 'unclear_before': UNCLEAR_TIMEOUTS.get(),
                         'timeout_rerun': rerun}, indent=2, default=str))
                except OSError:
                    pass  # evidence is best-effort
                raise EvaluationInfrastructureError(JUDGE_TIMEOUT_UNATTRIBUTED, detail=(
                    f"an earlier attempt timed out with inconclusive evidence; this one ended {rerun['failure_kind']}"))
            # An earlier attempt of this evaluation timed out with no attribution to the judge, and
            # this one reached another outcome: a kernel that hangs only sometimes. As in
            # _execution_verdict, an outcome a second run does not reproduce stays ungraded; a
            # retry never turns it into a pass or a failure.
            report = self._gpu_timeout(source, stem, report.get('service_request_id'),
                                       report.get('service_instance_id'),
                                       timeout_rerun={'failure_kind': report.get('failure_kind'),
                                                      'correct': report.get('correct'),
                                                      'latency_ms': report.get('latency_ms'),
                                                      'service_request_id': report.get('service_request_id')})
        return report

    def _gpu_timeout(self, source, stem, request_id, instance_id, **extra):
        """The kernel's ungraded gpu_timeout report (performance_reward.failure_credit: no numerical
        verdict was reached). The model sees core.GPU_TIMEOUT for it, or, with a timeout_cause
        from kcoral's evidence ('gpu' or 'cpu') and gpu_time_limit_seconds, core.GPU_TIMEOUT_CAUSES."""
        report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                  'failure_kind': 'gpu_timeout', 'stage': 'gpu_execution',
                  'sha256': hashlib.sha256(source.encode()).hexdigest(), 'task_id': self.task_id,
                  'reference_sha256': self.hashes[self.reference_name],
                  'service_request_id': request_id, 'service_instance_id': instance_id,
                  'error': 'The GPU evaluation did not finish within its time limit; no numerical verdict '
                           'was reached.', **extra}
        stem.with_suffix('.json').write_text(json.dumps(report,indent=2))
        return report

    async def _execution_verdict(self, report, source, stem, large_compile):
        """Classify an exception raised while running the candidate (execution_kind). An error only
        a second run can attribute is run once more: the same error again is the kernel's; anything
        else (another outcome, or a pass) leaves it ungraded, so neither a GPU fault nor a kernel
        that fails only sometimes is graded on one run."""
        kind = execution_kind(report.get('error'))
        if kind is None:
            again = await self._evaluate_once(source, stem.with_name(f'{stem.name}-rerun'), large_compile)
            same = again.get('failure_kind') == 'execution' and same_error(report.get('error'), again.get('error'))
            kind = 'gpu_execution_error' if same else 'gpu_execution_unconfirmed'
            report['execution_rerun'] = {'failure_kind': again.get('failure_kind'),
                                         'error': str(again.get('error') or '')[-500:],
                                         'service_request_id': again.get('service_request_id')}
        report.update(failure_kind=kind, stage='gpu_execution')
        stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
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
        expected = set(self.shape.artifacts)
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
                'error': 'The isolated evaluation worker exhausted its CPU allowance before reporting a numerical verdict.'}

    async def _evaluate_once(self, source, stem, large_compile=False):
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
        return await asyncio.to_thread(self._measure, source, stem, files, build, prepare_step, large_compile)

    def _measure(self, source, stem, files, build, prepare_step, large_compile):
        # File uploads release the GPU lease and the module upload takes it. In the split measure
        # the cpu_only prepare run releases it again while the sandbox starts and imports, and the
        # measure run takes it back to load, test and time, so the lease is held for GPU work.
        split = SPLIT_MEASURE
        judge_files = {**files, LAUNCHER: self.launcher} if split else files
        manifest = {'artifact_sha256':build['artifact_sha256'],'large_compile':large_compile}
        p=Program()
        for name, data in sorted(build['artifacts'].items()):
            p.upload_file(blob=data, path='prepared/'+name)
        m=p.upload(kind='module', source=self.wrapper)
        if split:
            prepare=p.get_function(module=m,name='prepare_measure',cpu_only=True)
            measure=p.get_function(module=m,name='measure_prepared')
            r=p.run(fn=measure,args=[p.run(fn=prepare,args=[judge_files,self.worker,manifest])])
        else:
            r=p.run(fn=p.get_function(module=m,name='measure_isolated'),args=[judge_files,self.worker,manifest])
        p.return_(key='evaluation',value=r)
        (stem.with_suffix('.request.json')).write_text(json.dumps(p.instructions,indent=2))
        # Wall-clock (epoch) client timestamps; the slot wait is otherwise invisible in traces.
        timing = {'request_written': time.time(), 'busy_retries': BUSY_RETRIES.get()}
        with kcoral_slot(timing=timing), Client(self.url, headers=KCORAL_HEADERS) as client:
            try:
                health = check_judge(client)
            except TransportError as error:  # e.g. the server is restarting
                raise EvaluationInfrastructureError(JUDGE_DISCONNECTED, detail=str(error)) from error
            timing['health_checked'] = time.time()
            # kcoral returns the tail of our harness's progress file with a timeout once it takes one.
            progress_file = PROGRESS_FILE if split and accepts_progress_file(client) else None
            timing['progress_file'] = progress_file
            try:
                result=execute_or_busy(client,p,timeout_seconds=REQUEST_SECONDS[bool(large_compile)],
                                       busy_path=stem.with_suffix('.busy.json'),timing=timing,
                                       progress_file=progress_file)
            except EvaluationInfrastructureError as error:
                if str(error) != JUDGE_EXECUTION_TIMEOUT:
                    raise
                timing['execute_returned'] = time.time()
                cause = error.__cause__
                return self._timed_out(client, 'request', source, stem, large_compile, health, timing,
                                       request_id=getattr(cause, 'request_id', None),
                                       lease_held_ms=getattr(cause, 'lease_held_ms', None), detail=error.detail,
                                       evidence=timeout_evidence(cause))
            timing['execute_returned'] = time.time()
            stem.with_suffix('.service.json').write_text(json.dumps({'health':health,'result':asdict(result),'client_timing':timing},indent=2))
            if result.status!='COMPLETED' and judge_timed_out(result.error):
                return self._timed_out(client, 'measure', source, stem, large_compile, health, timing,
                                       request_id=result.request_id,
                                       lease_held_ms=getattr(result, 'lease_held_ms', None), detail=str(result.error),
                                       evidence=self._measure_evidence(result))
        if result.status!='COMPLETED':
            condition = no_verdict_condition(result.error)
            if condition is None:
                raise EvaluationInfrastructureError(str(result.error))
            raise EvaluationInfrastructureError(condition, detail=str(result.error))
        envelope=result.results['evaluation']
        stem.with_suffix('.stdout').write_text(envelope['stdout'])
        stem.with_suffix('.stderr').write_text(envelope['stderr'])
        expected_hashes={**self.hashes,'kernel.py':hashlib.sha256(source.encode()).hexdigest()}
        if envelope.get('source_hashes') != {k:hashlib.sha256(v.encode()).hexdigest() for k,v in judge_files.items()}:
            raise EvaluationInfrastructureError('Uploaded evaluator/source identity mismatch')
        if envelope.get('artifact_sha256') != build['artifact_sha256']:
            raise EvaluationInfrastructureError('Judge measured different libraries than we built')
        if envelope.get('device_uuid') != self.expected_device_uuid:
            raise EvaluationInfrastructureError('Service used an unexpected physical GPU')
        cpu = envelope.get('worker_cpu_seconds')
        if envelope['exit_code'] in KILLED_EXIT_CODES:
            report = self._killed(source, envelope['exit_code'], cpu, envelope.get('worker_step'))
        elif envelope['exit_code']:
            # CUDA can abort the fresh worker before it serializes its report. A CUDA error the
            # kernel causes is its failure, a GPU or driver failure leaves it ungraded
            # (execution_kind); any other worker failure remains an infrastructure error.
            kind = execution_kind(envelope['stderr'])
            if kind not in ('gpu_execution_error', 'gpu_environment_error'):
                raise EvaluationInfrastructureError(f"Isolated worker exit {envelope['exit_code']}: {envelope['stderr'][-4000:]}")
            report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': 'gpu_runtime_error' if kind == 'gpu_execution_error' else kind,
                      'stage': 'gpu_execution', 'sha256': expected_hashes['kernel.py'], 'task_id': self.task_id,
                      'reference_sha256': self.hashes[self.reference_name],
                      'error': envelope['stderr'][-4000:], 'exit_code': envelope['exit_code']}
        else:
            report=json.loads(envelope['stdout'])
        report = self._check_identity(report, source)
        report['service_request_id']=result.request_id
        report['service_instance_id']=health['instance_id']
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
        drift = baseline_drift(self.task_id, report, self.baseline_drift)
        if drift is not None and drift['exceeded']:
            # The judge's timings are off: never scored, never shown; retried, else the sample drops.
            report['baseline_drift'] = drift
            stem.with_suffix('.drift.json').write_text(json.dumps(report,indent=2))
            raise EvaluationInfrastructureError(JUDGE_BASELINE_DRIFT, detail=(
                f"baseline {drift['baseline_ms']:.6g} ms against the calibrated {drift['expected_ms']:.6g} ms "
                f"({drift['relative']:+.1%}; limit {drift['limit']:.0%}); request {result.request_id}"))
        stem.with_suffix('.json').write_text(json.dumps(report,indent=2))
        return report

    @staticmethod
    def _measure_evidence(result):
        """A measure timeout's evidence: remote_executor's, collected before its kill, else any
        timeout_evidence kcoral attached."""
        found = executor_evidence(result.error)
        return found if found is not None else timeout_evidence(result, result.error)

    def _timed_out(self, client, kind, source, stem, large_compile, health, timing, *, request_id, lease_held_ms,
                   detail, evidence=None):
        """A request (HTTP 504/499) or measurement (TimeoutExpired) that timed out, with the slot and
        the client still held. Never reported as the kernel's outcome when the judge stalled:

        - attributed to the judge (timeout_attribution): JUDGE_STALLED, retried, never shown;
        - unattributed, first time in this evaluation: JUDGE_TIMEOUT_UNCONFIRMED, retried once;
        - unattributed again: the kernel's outcome (gpu_timeout, whose message is unchanged) only
          if the judge passes a health check now; otherwise JUDGE_STALLED;
        - any other outcome after an unattributed timeout is also gpu_timeout (_evaluate): a kernel
          that hangs only sometimes stays ungraded.

        Outside generate.evaluate_with_retries (UNCONFIRMED_TIMEOUTS unset) nothing can retry, so a
        measurement timeout is the kernel's outcome as before and a request timeout stays an
        infrastructure error.

        With kcoral's timeout_evidence (timeout_verdict), in this attempt or an earlier one
        (UNCLEAR_TIMEOUTS), nothing unattributed is ever shown:
        - attributed to the kernel: gpu_timeout with its timeout_cause, shown as a definite message;
        - unknown, first time: JUDGE_TIMEOUT_UNCLEAR, retried once;
        - unknown again, or outside the retry loop: JUDGE_TIMEOUT_UNATTRIBUTED, the sample dropped.
        Every timeout leaves a .timeout.json with the evidence, the verdict and the outcome."""
        unconfirmed = UNCONFIRMED_TIMEOUTS.get()
        unclear = UNCLEAR_TIMEOUTS.get() or 0
        verdict = timeout_verdict(kind, large_compile=large_compile, lease_held_ms=lease_held_ms, evidence=evidence)
        attribution = verdict['attribution']
        record = {'timeout': kind, 'attribution': attribution, 'request_id': request_id,
                  'lease_held_ms': lease_held_ms, 'detail': detail, 'unconfirmed_before': unconfirmed,
                  'client_timing': timing, 'evidence_present': evidence is not None}
        if evidence is not None or unclear:
            record.update(unclear_before=unclear, verdict=verdict, timeout_evidence=evidence)

        def keep(outcome, **extra):
            try:
                stem.with_suffix('.timeout.json').write_text(json.dumps({**record, 'outcome': outcome, **extra},
                                                                        indent=2, default=str))
            except OSError:
                pass  # evidence is best-effort

        if attribution == 'judge':
            keep(JUDGE_STALLED)
            raise EvaluationInfrastructureError(JUDGE_STALLED, detail=f'{kind} timeout: {detail}')
        if attribution == 'kernel':
            keep('gpu_timeout', timeout_cause=verdict['cause'])
            return self._gpu_timeout(source, stem, request_id, health['instance_id'], timeout_cause=verdict['cause'],
                                     gpu_time_limit_seconds=MEASURE_BUDGET_SECONDS[bool(large_compile)],
                                     timeout_reasons=verdict['reasons'])
        if evidence is not None or unclear:
            if unconfirmed == 0:
                keep(JUDGE_TIMEOUT_UNCLEAR)
                raise EvaluationInfrastructureError(JUDGE_TIMEOUT_UNCLEAR, detail=(
                    f"{kind} timeout: {'; '.join(verdict['reasons'])}: {detail}"))
            keep(JUDGE_TIMEOUT_UNATTRIBUTED)
            raise EvaluationInfrastructureError(JUDGE_TIMEOUT_UNATTRIBUTED, detail=(
                f"{kind} timeout: {'; '.join(verdict['reasons'])}: {detail}"))
        if unconfirmed is None:
            if kind == 'request':
                keep(JUDGE_EXECUTION_TIMEOUT)
                raise EvaluationInfrastructureError(JUDGE_EXECUTION_TIMEOUT, detail=detail)
        elif unconfirmed == 0:
            keep(JUDGE_TIMEOUT_UNCONFIRMED)
            raise EvaluationInfrastructureError(JUDGE_TIMEOUT_UNCONFIRMED, detail=f'{kind} timeout: {detail}')
        elif not judge_healthy(client):
            keep(JUDGE_STALLED, health='failed')
            raise EvaluationInfrastructureError(JUDGE_STALLED, detail=f'{kind} timeout again and the judge '
                                                f'failed its health check: {detail}')
        keep('gpu_timeout')
        return self._gpu_timeout(source, stem, request_id, health['instance_id'])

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
