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
import json
import math
import os
import re
import socket
import sys
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from statistics import median

from kcoral.client import Client, Program
from kcoral.errors import KCoralError, TransportError

from . import episode_clock
from .deferred_remeasure import DEFERRED, cpu_limit_unconfirmed, infra_failure
from .environment import sandbox_runtime
from .judge_build import build_judge_artifacts, describe
from .performance_reward import COMPILER, DEVICE
from . import task_registry
from .task_registry import get_task

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
BUILD_ISOLATION = ('fresh sandbox on our CPUs as the judge lays it out: UID 65534, no GPU device or '
                   'network, readonly runtime and sources')
# Recent builds kept per evaluator (about 0.5 MB each): enough for the kernels a model evaluates again.
BUILD_CACHE_SIZE = 8
# The judge worker's exit codes for SIGXCPU (soft limit) or SIGKILL (hard limit), directly or
# via a wrapper. Neither can establish a kernel defect.
KILLED_EXIT_CODES = {-24: 'gpu_worker_cpu_limit', 152: 'gpu_worker_cpu_limit',
                     -9: 'gpu_worker_killed', 137: 'gpu_worker_killed'}


# What the model reads of a build that spent its CPU-time limit: the fact and the general cause.
BUILD_UNFINISHED = ('Compiling the kernel did not finish within {limit} s of CPU time. A common cause is a Python value '
                    'rebuilt from itself several times per step: each use repeats the whole earlier expression, so '
                    'the generated source grows exponentially. A value stored in a TIR variable is not repeated.')


def build_cpu_limit_reached(build, large_compile):
    """Whether our build of the candidate was killed at its CPU-time limit (judge_build.PREPARE_CPU).
    It runs on our CPUs without a GPU, and CPU time does not stretch with host load as wall time
    does, so the same bytes reach it again: _build keeps the outcome rather than spend the budget
    on each retry. A kill below the limit (the memory cgroup's) is not kept."""
    from .judge_build import PREPARE_CPU
    cpu = build.get('worker_cpu_seconds') or {}
    used = cpu.get('user', 0) + cpu.get('system', 0)
    return build.get('exit_code') in KILLED_EXIT_CODES and used >= PREPARE_CPU[large_compile][1] - 1


def judge_timed_out(error):
    """Whether the judge's sandboxed measurement ran past the request's time limit. kcoral reports it
    as an engine error, but it is what a kernel that never finishes on the GPU (e.g. a deadlock)
    looks like, not a service outage: one candidate's outcome, so it must not stop the run."""
    kind = error.get('kind') if isinstance(error, dict) else getattr(error, 'kind', None)
    message = error.get('message') if isinstance(error, dict) else getattr(error, 'message', None)
    return kind == 'engine' and str(message or '').startswith('TimeoutExpired')


def timeout_detail(error):
    """The measure's last phase and sandbox CPU split that remote_executor puts in the text of a
    timed-out measure ('measure: last phase ...'), or None from an older executor. The phase part
    comes from the sandbox's own output, so the detail runs to the LAST "' timed out after N seconds":
    subprocess.TimeoutExpired appends that after the executor's text, and a quote in a phase line cannot
    end it early."""
    message = error.get('message') if isinstance(error, dict) else getattr(error, 'message', None)
    found = re.search(r"Command '(measure: .*)' timed out after [\d.]+ seconds", str(message or ''), re.S)
    return found.group(1) if found else None


# The executor's CPU split in a timeout_detail. Everything before its LAST occurrence is the phase line,
# which the sandbox writes and so can forge; everything after it is the executor's own suffix.
_TIMEOUT_CPU = re.compile(r'; sandbox cpu user ([\d.]+) s system ([\d.]+) s')
# The executor's evidence suffix (remote_executor._pressure_text): only '; key number' pairs.
_EVIDENCE_SUFFIX = re.compile(r'(?:; [a-z_]+ [0-9.]+)*')


def timeout_parts(detail):
    """(phase text, {'user', 'system'} CPU seconds, evidence suffix) of a timeout_detail, split at the
    last CPU split (_TIMEOUT_CPU), so a phase line that imitates the CPU split or the evidence changes
    neither; None when the detail is not one."""
    text = str(detail or '')
    prefix = 'measure: last phase '
    found = list(_TIMEOUT_CPU.finditer(text)) if text.startswith(prefix) else []
    if not found:
        return None
    last = found[-1]
    return (text[len(prefix):last.start()], {'user': float(last.group(1)), 'system': float(last.group(2))},
            text[last.end():])


def timeout_evidence(detail):
    """The memory-pressure evidence remote_executor appends to a timeout_detail ('; minflt N; vmstat_<name>
    N; ...', remote_executor._pressure_text), as the memory_pressure of a measure envelope; None when absent
    or when the suffix after the executor's CPU split is anything else."""
    parts = timeout_parts(detail)
    if parts is None or not _EVIDENCE_SUFFIX.fullmatch(parts[2]):
        return None
    found = {}
    for key, value in re.findall(r'; ([a-z_]+) ([0-9.]+)', parts[2]):
        number = float(value) if '.' in value else int(value)
        for prefix, suffix, part in (('vmstat_', '', 'vmstat'), ('psi_', '_us', 'psi_us'),
                                     ('cgroup_psi_', '_us', 'cgroup_psi_us'), ('cgroup_events_', '', 'cgroup_events'),
                                     ('cgroup_memory_', '', 'cgroup_memory')):
            if key.startswith(prefix) and key.endswith(suffix):
                found.setdefault(part, {})[key[len(prefix):len(key) - len(suffix)]] = number
                break
        else:
            if key in ('minflt', 'majflt', 'window_seconds'):
                found[key] = number
    if 'minflt' not in found:
        return None
    if found['minflt'] > 0:
        found['system_us_per_fault'] = round(parts[1]['system'] * 1e6 / found['minflt'], 3)
    return found


def timeout_phase(detail):
    """The last measure phase named in a timeout_detail ('candidate_run case 1'), or None when it names
    none or there is no detail."""
    parts = timeout_parts(detail)
    return parts[0] if parts is not None and parts[0] not in ('', 'none') else None


class EvaluationInfrastructureError(RuntimeError):
    pass


# A worker that ended well (exit 0) and printed no report that can be read (printed_report): no verdict or timing was
# seen. It costs that evaluation alone: the identical request is repeated once, and then the candidate stays ungraded.
UNREADABLE = 'gpu_worker_unreadable'
UNREADABLE_RETRIES = 1
# So many kernels left so are a broken worker, which stops the run (note_unreadable, note_readable): else every episode
# would end ungraded without anyone noticing.
UNREADABLE_KERNELS = 3
# The phase of an unreadable build report. The kernel's own Python runs in that step, so, as in the measure's candidate_*
# phases, the kernel may be what spoiled it: not measured again at the episode's end (deferred_remeasure.deferrable).
BUILD_PHASE = 'candidate_build'
REPORT_FIELDS = {'task_id', 'sha256', 'reference_sha256', 'compiler_version', 'correct', 'eligible',
                 'numerically_correct', 'failure_kind'}


def printed_report(text):
    """The report a finished worker printed, or None when it cannot be read as a whole one: every report has
    REPORT_FIELDS, and one without a failure_kind is a pass, or a timing alone, with its times. Whose it is
    (_check_identity) is another question: a whole report of another source or device is not unreadable."""
    try:
        report = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(report, dict) or not REPORT_FIELDS <= set(report):
        return None
    if not isinstance(report['correct'], bool) or not isinstance(report['eligible'], bool):
        return None
    if report['failure_kind'] is not None:
        return report if isinstance(report['failure_kind'], str) and not report['correct'] else None
    passed = report['correct'] and report['eligible'] and report['numerically_correct'] is True
    latency, samples = report.get('latency_ms'), report.get('candidate_samples_ms')
    timed = isinstance(latency, float) and math.isfinite(latency) and isinstance(samples, list) and samples
    return report if timed and (passed or report.get('timing_only') is True) else None


PREPARED = {'prepared': True}


def build_report(text):
    """What a finished build printed: PREPARED, or the report of a kernel that failed there; None: unreadable."""
    try:
        if json.loads(text) == PREPARED:
            return PREPARED
    except (ValueError, RecursionError):
        return None
    report = printed_report(text)
    return report if report is not None and report['failure_kind'] is not None else None


_unreadable_kernels = []  # the kernels counted since the last report that was read, in this run's process


def note_unreadable(report, episode, repeated):
    """Count a kernel left without a readable report; raise at UNREADABLE_KERNELS of them. The kernel may have spoiled a
    report of a candidate_* phase itself, so an episode adds at most one of those: its variants of one kernel alone
    never stop a run, and a broken build step still does, through as many episodes."""
    own = episode if str(report.get('phase') or '').startswith('candidate_') else None
    if any(k['sha256'] == report['sha256'] or own is not None and k['episode'] == own for k in _unreadable_kernels):
        return
    _unreadable_kernels.append({'sha256': report['sha256'], 'step': report['worker_step'], 'episode': own,
                                'repeated': repeated})
    if len(_unreadable_kernels) >= UNREADABLE_KERNELS:
        kernels = ', '.join(f"{k['sha256'][:12]} ({k['step']} step, {'also when' if k['repeated'] else 'not'} repeated)"
                            for k in _unreadable_kernels)
        raise EvaluationInfrastructureError(
            f'{len(_unreadable_kernels)} different kernels got no readable report, and no later report of the same step '
            f'was readable; the evaluation worker is likely broken: {kernels}')


def note_readable(step):
    """A report of this step was read. A build's says that builds work; a measure's needs a build, so it says both."""
    _unreadable_kernels[:] = [k for k in _unreadable_kernels if step == 'prepare' and k['step'] != 'prepare']


JUDGE_BUSY = 'kcoral is busy; retry when idle'
JUDGE_DISCONNECTED = 'kcoral connection lost before a response; retry'
# Conditions where the judge returned no result, so resubmitting the identical request is
# safe: no verdict or timing was observed, so a retry cannot pick a better outcome.
RETRYABLE_JUDGE_ERRORS = frozenset({JUDGE_BUSY, JUDGE_DISCONNECTED})


def judge_teardown_failed(error):
    """Whether kcoral failed a request after the program had completed, because its worker left
    processes running or exited nonzero at teardown (kcoral runtime/worker.py turns COMPLETED into
    FAILED then). The outcome is discarded, so, as after a 503, resubmitting the identical request is
    safe; _evaluate does so (WORKER_RETRIED), and one that keeps failing is the candidate's ungraded
    outcome (gpu_worker_teardown), not an outage that stops the run. The 2026-12-09 v12c recheck that
    failed so had passed three times on the same bytes. Both failures seen by 2026-12-12 (v12glc
    5399099.795, v12i 5399099.830) came with ~0 s of measure CPU and 8-37 s of lease held after the
    measure ended: the sandbox's namespace init outlived remote_executor's reap grace."""
    kind = error.get('kind') if isinstance(error, dict) else getattr(error, 'kind', None)
    message = str((error.get('message') if isinstance(error, dict) else getattr(error, 'message', None)) or '')
    return kind == 'runtime' and (message.startswith('program left background processes running')
                                  or re.fullmatch(r'worker exited with code -?\d+ during teardown', message) is not None)


class JudgeWindow:
    """One evaluation's retry window for busy and disconnected judge errors (judge_wait_seconds).
    It counts only time spent with the judge: from each attempt leaving the client slot queue
    (submitted_at, set by _measure) to its error. Time before submission (the CPU gate, the build)
    and time queued for a slot never use it up: on 2026-12-12 a request queued 81 min for a slot,
    which closed a window that counted from the evaluate call before the judge had answered once."""

    def __init__(self, seconds):
        self.seconds, self.used = seconds, 0.0

    def spend(self, error):
        submitted = getattr(error, 'submitted_at', None)
        if submitted is not None:
            self.used += max(0.0, time.monotonic() - submitted)

    def open(self):
        return self.used < self.seconds


def judge_retry(error, window_open):
    """Whether generate() resubmits after this EvaluationInfrastructureError: a retryable error, inside
    the wait window."""
    return str(error) in RETRYABLE_JUDGE_ERRORS and window_open


def retry_pause(error, disconnects):
    """Seconds to wait before resubmitting. disconnects counts the dropped connections in a row, this one
    included: an unreachable judge is asked every 5 s at first, then ever more slowly, down to once a minute
    (every attempt stores its request, and an outage lasts hours)."""
    if str(error) != JUDGE_DISCONNECTED:
        return 5
    return min(60, 5 * 2 ** max(0, min(disconnects, 10) - 6))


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
# Other CUDA errors are run once more (execution_verdict); an error that names no CUDA error leaves the
# candidate ungraded (gpu_evaluator_error), unless it is the kernel's own refused tensor map
# (refused_tensor_map).


def execution_kind(error):
    """The failure_kind of an exception raised while running the candidate on the GPU, or None when
    only a second run can tell (another CUDA error)."""
    text = str(error or '')
    if any(name in text for name in ENVIRONMENT_CUDA_ERRORS):
        return 'gpu_environment_error'
    if any(name in text for name in KERNEL_CUDA_ERRORS):
        return 'gpu_execution_error'
    return None if re.search(r'cuda', text, re.IGNORECASE) else 'gpu_evaluator_error'


# The checks runtime.cuTensorMapEncodeTiled (tvm-tirx src/backend/cuda/runtime/cuda_device_api.cc at release.json's
# commit) makes on the tensor map a kernel's host code sets up, by the setting each one refuses: the whole text after
# "Check failed: <condition>". No other check of the runtime has these texts. Left out, so ungraded: the checks on
# what the compiler may have chosen (the argument count, the data type, the descriptor's own address).
_INDEX = r'\[\d\]'
TENSOR_MAP_CHECKS = {
    'tensorRank': (r'tensorRank must be non-zero', r'cuTensorMapEncodeTiled only supports up to 5D tensors',
                   r'tensorRank must be greater than or equal to 3 when interleave is not NONE'),
    'globalAddress': (r'globalAddress must be 32-byte aligned',),
    'globalDim': (rf'globalDim{_INDEX} must be non-zero', rf'globalDim{_INDEX} must be less than or equal to 2\^32',
                  r'globalDim\[0\] must be a multiple of 128 for packed 16U4/16U6 align16 formats',
                  r'globalDim\[0\] must be a multiple of 2 for packed 16U4 align8 format'),
    'globalStrides': (rf'globalStrides{_INDEX} must be non-negative', r'global strides must be multiple of 16',
                      rf'globalStrides{_INDEX} must be less than 2\^40',
                      rf'globalStrides{_INDEX} must be a multiple of 32'),
    'boxDim': (rf'boxDim{_INDEX} must be non-zero', rf'boxDim{_INDEX} must be less than or equal to 256',
               r'boxDim\[0\] must be 128 for packed 16U4/16U6 align16 formats',
               r'boxDim\[0\] \* elementSizeInBytes\(tensorDataType\) must be a multiple of 16 bytes',
               r'CU_TENSOR_MAP_SWIZZLE_(32|64|128)B implies the bounding box inner dimension will be <= \1\.'),
    'elementStrides': (rf'elementStrides{_INDEX} must be non-zero',
                       rf'elementStrides{_INDEX} must be less than or equal to 8',
                       r'elementStrides\[0\] must be one for non-interleaved tiled TMA'),
    'interleave': (r'Unsupported interleave enum value: -?\d+',
                   r'packed 16U6 align16 formats require interleave NONE for 128B swizzles'),
    'swizzle': (r'Unsupported swizzle enum value: -?\d+', r'CU_TENSOR_MAP_INTERLEAVE_32B requires CU_TENSOR_MAP_SWIZZLE_32B',
                r'CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B supports only NONE, 128B, or 128B_ATOM_32B swizzle'),
    'l2Promotion': (r'Unsupported l2Promotion enum value: -?\d+',),
    'oobFill': (r'Unsupported oobFill enum value: -?\d+',
                r'CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA requires a floating-point tensorDataType',
                r'CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA is not supported for packed tensorDataType')}
_CHECK_FAILED = r'Check failed: (?:[^\n]+ \(-?\d+ vs\. -?\d+\) : |\([^\n]+\) is false: )'
# The one check with no text of its own, so known by its condition: the address of the tensor the map is over. The
# worker's buffers are aligned to 256 bytes, so only the kernel's own offset can misalign it.
_ADDRESS_CHECK = r'Check failed: \(reinterpret_cast<uint64_t>\(tensor_ptr\) & 0b1111\) == 0 \(\d+ vs\. 0\) :'


def in_own_phase(report):
    """Whether this report's error was raised in one of our own measure phases (trusted_*). A report without a
    phase (a worker without phase lines) is not known to be."""
    return str(report.get('phase') or '').startswith('trusted_')


def refused_tensor_map(error, phase):
    """The setting of the kernel's tensor map that its encode call refused, or None when this error does not
    prove one. phase is the worker's last phase line: candidate_run covers the kernel's call and the sync after
    it, and nothing else in that process encodes a tensor map. A worker without phase lines proves nothing.
    (One refused only while timed, after the same call passed the tests, is unclear and not covered.)"""
    if not str(phase or '').startswith('candidate_run '):
        return None
    text = str(error or '').strip()
    if re.fullmatch(_ADDRESS_CHECK, text):
        return 'globalAddress'
    return next((setting for setting, checks in TENSOR_MAP_CHECKS.items()
                 for check in checks if re.fullmatch(_CHECK_FAILED + check, text)), None)


# What the model reads for a runtime_crash (core.tool_result shows the report's error).
CRASH_WHERE = {'candidate_load': 'while loading the compiled kernel', 'candidate_run': 'while running',
               'candidate_timing': 'while it was being timed'}


def runtime_crash_message(signal, phase):
    """The error of a runtime_crash report: the signal and where in the evaluation the kernel's code
    was running, from the phase line (e.g. 'candidate_run case 1')."""
    name, _, detail = str(phase or '').partition(' ')
    where = CRASH_WHERE.get(name, 'while running')
    if name == 'candidate_run' and detail:
        where += f' test {detail}'
    return (f'The kernel crashed the evaluation process with {signal or "a signal"} {where}, before it '
            'returned. No result was produced.')


# The measure phases (task_worker.phase lines) in which the candidate's own kernel runs or is timed.
# A limit the measure reaches in one of them is the kernel's: a kernel that never finishes keeps the
# host thread waiting on the GPU (spinning: the CPU-time limit; blocked: the wall limit), and one
# that finishes in time leaves the phase within milliseconds of GPU work. A limit reached in any other
# phase (loading, test cases and reference, copies, checks, Torch timing) or in no known phase (a
# worker without phase lines, an older executor) is ours: not graded, as before.
KERNEL_PHASES = ('candidate_run', 'candidate_timing')
# How many attempts of the same bytes must reach a limit in a kernel phase before it is the kernel's
# failure (kernel_timeout, graded -1). One attempt is not enough: the judge GPU can stall on its own:
# one attempt of a candidate whose other five attempts were each killed in candidate_run spent 88 s of
# system time inside the NVIDIA driver in trusted_setup (v12i 5399099.1417 episode 9). The kernel
# phases keep their own 90 s CPU budget (task_worker.CpuBudget), but such a stall can also come while
# the kernel runs. A second attempt costs at most one more measure budget of the lease (90 s of CPU in
# the kernel phases, or the 240 s wall backstop) and keeps one host episode from grading a kernel -1;
# a third, as worker kills had, adds nothing once two attempts agree.
KERNEL_TIMEOUT_ATTEMPTS = 2


def hang_phase(report):
    """The measure phase in which this report's CPU-time or wall limit was reached, when it is one of
    the kernel's (KERNEL_PHASES) and the sandbox's CPU time was mostly its own (user) time; else None.

    A host thread waiting on a kernel that never finishes burns user time: every candidate_run kill in
    the v12 arms had 87-89 s user and 1-3 s system. Mostly system time is the judge's, not the
    kernel's (host_pressure_suspected): time inside the NVIDIA driver while the GPU is slow to set up
    a context or allocate. It came in bursts across arms (2026-12-12/13: 98 of 109 v12 measure kills,
    76 of them at the first allocation in trusted_setup with ~2 s user) and can land in any phase: one
    v12j kill (5408167.1417 episode 16) landed in candidate_timing with 21 s user and 70 s system,
    between two kills in our own phases, and the same bytes then passed four times."""
    kind = report.get('failure_kind')
    if kind == 'gpu_worker_cpu_limit' and report.get('worker_step') == 'measure':
        phase, cpu = report.get('phase'), report.get('worker_cpu_seconds') or {}
    elif kind == 'gpu_timeout':
        parts = timeout_parts(report.get('timeout_detail'))
        phase = timeout_phase(report.get('timeout_detail'))
        cpu = parts[1] if parts is not None else {}
    else:
        return None
    if cpu.get('system', 0) > cpu.get('user', 0) or cpu_limit_unconfirmed(report):
        return None
    return phase if str(phase or '').partition(' ')[0] in KERNEL_PHASES else None


def own_phase_timeout(report):
    """Whether this report is a wall timeout reached in one of our own measure phases (trusted_*).
    Those phases are bounded by the wall budget, not by the kernel's CPU budget (task_worker.CpuBudget),
    so a judge GPU stall there ends as such a timeout, where it used to end as a CPU-limit kill: it is
    repeated as a worker kill is (WORKER_RETRIED). A timeout in a kernel phase is hang_phase's; one in no
    known phase (an older executor) stays unrepeated."""
    return (report.get('failure_kind') == 'gpu_timeout'
            and str(report.get('phase') or '').startswith('trusted_'))


def kernel_timeout_message(phase):
    """The error of a kernel_timeout report: where the kernel was when the limit was reached."""
    name, _, detail = str(phase or '').partition(' ')
    where = CRASH_WHERE.get(name, 'while running')
    if name == 'candidate_run' and detail:
        where += f' test {detail}'
    return (f'The kernel did not finish within the time limit {where}, in {KERNEL_TIMEOUT_ATTEMPTS} separate '
            'runs. No result was produced.')


# The per-launch deadline of the candidate's test runs (staged_measure.launch; remote_executor
# _launch_deadline): seconds a test launch may stay unfinished on the GPU, counted from when the GPU has
# begun it. A breach ends the measure at once, where a kernel that never finishes used to hold the lease
# until the 90 s CPU-time limit (about 92 s per attempt). A fixed 10 s for every task, whatever its
# reference time: margin (2026-12-18 judge-timeout study, 72 lc128 runs), the slowest correct launch of
# 3,335 correct measures took 35.9 ms (gemm_mlp), 1/279 of it, and the Torch references take 0.02-5.4 ms.
# Bytes already measured correct (PROVEN_K) get no deadline, and the RL config's "launch_deadline": false
# turns it off (the measure is then the base's: no deadline in the request).
LAUNCH_DEADLINE_SECONDS = 10
# The failure_kind of a measure that ended at the deadline (remote_executor._measure_envelope). A
# confirmed one (deadline_confirmed) counts as a limit in a kernel phase (hang_phase), so two attempts
# make the kernel's kernel_timeout (KERNEL_TIMEOUT_ATTEMPTS); any other stays ungraded and is repeated as
# a worker kill (WORKER_RETRIED).
DEADLINE_KIND = 'kernel_deadline'


def deadline_confirmed(report):
    """Whether a measure that ended at its launch deadline counts against the kernel: the GPU had begun the
    launch (outcome 'exceeded', not 'not_started') and passed its check (the canary) afterwards. Like a
    CPU-time or wall limit in a kernel phase, it takes KERNEL_TIMEOUT_ATTEMPTS such attempts to grade it."""
    breach = report.get('deadline') or {}
    canary = report.get('canary') or {}
    return (report.get('failure_kind') == DEADLINE_KIND and breach.get('outcome') == 'exceeded'
            and canary.get('ok') is True)


def same_error(first, second):
    """Whether two error texts are the same error, ignoring addresses and other numbers."""
    def normal(text):
        return re.sub(r'0x[0-9a-fA-F]+|\d+', '#', str(text or '')).strip()
    return normal(first) == normal(second)


WORKER_KILLED = {'gpu_worker_cpu_limit', 'gpu_worker_killed'}
# The judge discarded a completed measure at its worker teardown (judge_teardown_failed).
WORKER_TEARDOWN = 'gpu_worker_teardown'
# Worker outcomes without a verdict that _evaluate repeats on the identical request, each kind
# recorded under its own report key.
# kcoral ended the request at its own time limit (HTTP 504: a worker that did not start, finish or
# tear down in time; judge_request_timed_out), so no result reached us.
WORKER_TIMEOUT = 'gpu_worker_timeout'
# A launch deadline the GPU check did not confirm (deadline_confirmed): the GPU never began the launch,
# or failed its check after it.
WORKER_RETRIED = {**{kind: 'worker_kill_retries' for kind in WORKER_KILLED},
                  WORKER_TEARDOWN: 'worker_teardown_retries', WORKER_TIMEOUT: 'worker_timeout_retries',
                  DEADLINE_KIND: 'kernel_deadline_retries', UNREADABLE: 'worker_unreadable_retries'}
WORKER_KILL_RETRIES = 2

# Bytes this evaluator (one episode) has already measured correct are "proven": a later evaluation
# of them (the model evaluating them again) is not a test of whether the
# kernel finishes, so a judge-side limit must not take their verdict away. Their measure budget is
# PROVEN_K x the slowest correct measure of those bytes, never below the usual wall backstop and at
# most PROVEN_MAX_SECONDS, with the sandbox's CPU limit 30 s below it (the CPU clock too is inflated
# on the shared host: kills there showed ~89 s of system time in the GPU driver), and a timeout or a
# worker kill is repeated until a verdict, while this episode's proven retries have used at most
# PROVEN_RETRY_SECONDS of measure budget.
# Derivation (2026-12-12, 31 v12glc/v12i runs): of 420 later correct measures of bytes already measured
# correct, the ratio to the slowest earlier measure was p90 1.34, p99 2.83, max 4.43, and above 3x for
# 0.71%. So one attempt at 3x fails about 1 in 140; the retries make a lost verdict need several
# such host episodes in a row. Correct measures are at most ~91 s (the 90 s CPU limit), so 3x stays
# under PROVEN_MAX_SECONDS, which with the prepare step and the reap keeps kcoral's request timeout
# under its 900 s maximum.
PROVEN_K = 3
PROVEN_MAX_SECONDS = 600
PROVEN_RETRY_SECONDS = 1800
# What a proven evaluation repeats, each kind under its own report key.
PROVEN_RETRIED = {**WORKER_RETRIED, 'gpu_timeout': 'proven_timeout_retries'}


def measured_seconds(report):
    """Wall seconds of the report's measure step (from go to its end), or None."""
    marks = report.get('worker_marks') or {}
    if isinstance(marks.get('go'), (int, float)) and isinstance(marks.get('measure'), list) and len(marks['measure']) == 2:
        return marks['measure'][1] - marks['go']
    return None


def proven_budget(slowest, large_compile):
    """The measure budget of proven bytes whose slowest correct measure took ``slowest`` seconds."""
    base = 875 if large_compile else 240  # remote_executor._budget
    return max(base, min(PROVEN_MAX_SECONDS, math.ceil(PROVEN_K * slowest)))


def request_timeout(large_compile, measure_seconds=None):
    """kcoral's timeout for a measure request: room for the prepare step, the measure and the reap."""
    usual = 895 if large_compile else 600
    return usual if measure_seconds is None else max(usual, min(measure_seconds + 250, 895))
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
# A registry task's split measure is also staged: its launcher derives the test cases (seed, inputs,
# float64 reference, initial buffers) in the cpu_only run, so the GPU run holds the lease only to
# load, run, check and time (remote_executor, staged_measure.py). The verdict, report and timing
# are the unstaged measure's. False measures every registry task as before.
STAGED_MEASURE = True
STAGED = 'staged_measure.py'


# generate()'s busy-retry loop publishes its retry count here; asyncio.to_thread copies the
# context, so the evaluation thread records it in client_timing.
BUSY_RETRIES = contextvars.ContextVar('kcoral_busy_retries', default=0)

# The expected lease hold (seconds) of a measure request, for the client queue order (queue_key):
# the bytes' own last hold when they were measured before, else the median of this evaluator's
# last LEASE_HISTORY holds, else DEFAULT_MEASURE_LEASE_SECONDS (a staged measure's hold is the
# GPU work and the checks: a few seconds, against ~20 s unstaged; 2026-12-13 judge-wait analysis).
LEASE_HISTORY = 8
DEFAULT_MEASURE_LEASE_SECONDS = 8.0


def held_seconds(report):
    """The GPU lease a measure request held (kcoral lease_held_ms), in seconds, or None."""
    held = (report.get('service_lease_ms') or {}).get('held')
    return held / 1e3 if isinstance(held, (int, float)) and held >= 0 else None


def record_busy(path, error, timing):
    """Best-effort evidence for a 503: no service result exists, so nothing else is written."""
    try:
        path.write_text(json.dumps({'status_code': 503, 'busy_at': time.time(),
            'request_id': getattr(error, 'request_id', None), 'kind': getattr(error, 'kind', None),
            'message': getattr(error, 'message', str(error)), 'client_timing': timing}, indent=2))
    except OSError:
        pass  # a full quota must not replace the busy condition with a crash


def judge_request_timed_out(error):
    """Whether kcoral refused a request with HTTP 504: its own execution limit ended the request (a
    worker that did not start, finish or tear down in time), so no result was returned."""
    return getattr(error, 'status_code', None) == 504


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
            raise EvaluationInfrastructureError(JUDGE_BUSY) from error
        raise
    except TransportError as error:
        # The connection dropped before any response (e.g. the server or the SSH tunnel reset
        # it). No result reached us, so this is the same no-outcome condition as a 503.
        if busy_path is not None:
            path = busy_path.with_suffix('').with_suffix('.disconnected.json')
            try:
                path.write_text(json.dumps({'disconnected_at': time.time(), 'error': str(error),
                                            'client_timing': timing}, indent=2))
            except OSError:
                pass  # evidence is best-effort; the retry condition must survive a full quota
        raise EvaluationInfrastructureError(JUDGE_DISCONNECTED) from error


# Clients that are not rollout arms may hold only a share of the slots. TIRX_SLOT_CLASS names the
# process's class: arm (the default; no cap), training or audit. A capped class takes one of its
# class tokens, flock'd files $TIRX_RL_RUNTIME/kcoral-class-<class>-{0..cap-1}.lock, before it joins
# the slot queue, and keeps it until its slot is released, so at most `cap` of its requests are
# queued or held at once. TIRX_SLOT_CLASS_CAP overrides the cap: a number (this class) or
# class=cap pairs (training=2,audit=1). Every client of a class should use the same cap.
SLOT_CLASS_CAPS = {'training': 2, 'audit': 1}


def slot_class():
    """(class, cap) of this process; cap None when the class is not capped."""
    name = os.environ.get('TIRX_SLOT_CLASS', '').strip() or 'arm'
    caps = dict(SLOT_CLASS_CAPS)
    override = os.environ.get('TIRX_SLOT_CLASS_CAP', '').strip()
    try:
        if override.isdigit():
            caps[name] = int(override)
        elif override:
            caps.update((k.strip(), int(v)) for k, v in (pair.split('=') for pair in override.split(',')))
    except ValueError:
        pass  # a malformed override keeps the defaults
    cap = caps.get(name)
    if name == 'arm' or not re.fullmatch(r'[a-z0-9_-]{1,32}', name) or cap is None or not 0 < cap < KCORAL_MAX_IN_FLIGHT:
        return name, None
    return name, cap


def _open_lock(path):
    return open(path, 'a')


def _take_class_token(directory, name, cap, poll_seconds):
    """Wait for one of the class's `cap` tokens; return its locked handle. Raises OSError if a token
    file cannot be opened (the caller then queues without one)."""
    while True:
        for index in range(cap):
            handle = _open_lock(os.path.join(directory, f'kcoral-class-{name}-{index}.lock'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            return handle
        episode_clock.check_cap()
        time.sleep(poll_seconds)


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


# Order of our client queue. A waiter's ticket name starts with its key, and the oldest live key takes
# the next free slot. The key is the enqueue time (wall-clock nanoseconds, shared across hosts up to
# clock skew) shifted by the request's expected GPU lease hold: QUEUE_AGING seconds of queue per
# second of lease, at most QUEUE_MAX_SHIFT. Among requests that arrive close together the shortest
# expected lease goes first; a later request passes an earlier one only if it arrived within the
# difference of their shifts, so none waits more than QUEUE_MAX_SHIFT behind later arrivals (aging).
# A retry (repeating an attempt that reached no verdict) is keyed QUEUE_RETRY_FRONT earlier, ahead of
# every first attempt. Keys keep the name format of the plain arrival-time FIFO (20 digits), so
# clients without this order (older checkouts sharing the runtime) read the same queue: theirs are
# keys with no shift.
# Replay of 2026-12-12/13 (judge-wait analysis model, the client's own lease estimates): against the
# FIFO, this order with retries at the front cut the mean wait 7% in both the v12n and v12j blocks
# (retries alone 3% and 7%) with a p90 no worse; larger shifts gained little more and raised the
# p90. An oracle that knew each lease would gain 26-34%: the estimate, not the order, is the limit.
QUEUE_AGING = 10
QUEUE_MAX_SHIFT = 300
QUEUE_RETRY_FRONT = 3600


def queue_key(now_ns, lease_seconds=None, retry=False):
    """The ticket key (nanoseconds) of a waiter enqueued at now_ns."""
    if retry:
        return now_ns - QUEUE_RETRY_FRONT * 10**9
    if lease_seconds is None:
        return now_ns
    shift = min(QUEUE_AGING * max(0.0, float(lease_seconds)), QUEUE_MAX_SHIFT)
    return now_ns + int(shift * 1e9)


# A ticket no waiter holds is kept under this hidden name and taken again by the next one: on a full quota a file can
# still be locked and renamed, but not created.
FREE_TICKET = '.free-'


def _free_ticket(tickets):
    """The locked handle and path of a kept ticket, or None."""
    for name in os.listdir(tickets):
        if not name.startswith(FREE_TICKET):
            continue
        path = os.path.join(tickets, name)
        try:
            handle = open(path, 'r+')
        except FileNotFoundError:
            continue  # another waiter took it
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if os.path.samestat(os.fstat(handle.fileno()), os.stat(path)):
                return handle, path
        except (BlockingIOError, FileNotFoundError):
            pass
        except BaseException:
            handle.close()
            raise
        handle.close()
    return None


def _keep_ticket(tickets, path):
    """Put a ticket whose lock the caller holds aside for the next waiter; never raises."""
    try:
        os.rename(path, os.path.join(tickets, FREE_TICKET + uuid.uuid4().hex))
    except OSError:
        pass


def _enqueue(tickets, key=None):
    """Take or create, and flock, this waiter's ticket; return (name, handle).

    The name orders the queue: the key (queue_key; default the wall-clock nanoseconds now),
    then host, pid and thread to break ties. The ticket is locked under a hidden name and then
    renamed, so no peer can see it unlocked and mistake it for a dead waiter's.
    """
    os.makedirs(tickets, exist_ok=True)
    key = time.time_ns() if key is None else key
    name = f'{key:020d}-{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}'
    try:
        kept = _free_ticket(tickets)
    except OSError:
        kept = None  # a kept ticket that this node cannot open
    if kept:
        handle, hidden = kept
        try:
            os.rename(hidden, os.path.join(tickets, name))
            return name, handle
        except OSError:
            handle.close()  # a new ticket may still be possible
        except BaseException:
            handle.close()
            raise
    hidden = os.path.join(tickets, '.' + name)
    handle = open(hidden, 'w')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        os.rename(hidden, os.path.join(tickets, name))
    except BaseException:
        try:
            os.unlink(hidden)
        except OSError:
            pass
        handle.close()
        raise
    return name, handle


def _older_live_ticket(tickets, name):
    """Whether a live waiter queued before `name`. Tickets whose flock can be taken belong to
    dead processes (the kernel released their lock) and are put aside for a later waiter."""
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
            _keep_ticket(tickets, path)
        finally:
            handle.close()
    return False


# The waiter at the head of our queue (no older live ticket) polls for a free slot this often; the
# others poll every poll_seconds. The slots are ~96% busy, so the head's poll is the handover gap
# between a release and the next acquire: a replay of the real holds of 2026-12 (slots-investigation/
# replay_check.py) put the 0.25 s mean gap of a 0.5 s poll at 97 s -> 114 s of mean wait.
HEAD_POLL_SECONDS = 0.05


# The hold log: one JSON line per kcoral_slot wait, appended after the slot is released, to
# $TIRX_RL_RUNTIME/kcoral-slot-holds/<UTC day of the release>.log (read by slot_holds.py). It records
# every holder of ours (evaluations, gpu_run, profiles, calibration, audits, probes),
# including those that leave no evaluation file. A wait that never got a slot (e.g. the episode cap)
# is recorded with acquired and slot null, and released when the wait ended. Observability only: a
# record that cannot be written (full quota, a missing directory) is dropped, and the slot's
# behaviour does not depend on it. Each acquisition is also noted in <day>.acquired
# (mark_slot_acquired), so a slot acquired and never released shows.
SLOT_HOLD_DIRECTORY = 'kcoral-slot-holds'
SLOT_POOL = 'kcoral'
# A line is one write() of at most this many bytes, so concurrent appends from any host never interleave.
SLOT_HOLD_LINE_BYTES = 4000
# The holder kinds a caller passes (older logs also have 'recheck'); a process may name its own (TIRX_SLOT_KIND, e.g. calibrate).
SLOT_KINDS = ('evaluate', 'start_timing', 'gpu_run', 'profile', 'calibrate', 'probe', 'other')


def _run_name():
    """This process's run, if the environment names one: the experiment directory's name."""
    output = os.environ.get('TIRX_RL_OUTPUT')
    return os.path.basename(os.path.normpath(output)) if output else None


def slot_hold_record(timing, kind, released, outcome, error=None):
    """The hold log's record of one kcoral_slot wait (see SLOT_HOLD_DIRECTORY)."""
    job = os.environ.get('SLURM_JOB_ID')
    if job and os.environ.get('SLURM_STEP_ID'):
        job = f"{job}.{os.environ['SLURM_STEP_ID']}"
    return {'wait_start': timing.get('slot_wait_start'), 'acquired': timing.get('slot_acquired'),
            'released': released, 'slot': timing.get('slot_index'), 'pool': SLOT_POOL,
            'queue_position': timing.get('queue_position'), 'queue': timing.get('queue'),
            'kind': os.environ.get('TIRX_SLOT_KIND') or kind or timing.get('kind') or 'other',
            'retry': timing.get('retry'), 'expected_lease_seconds': timing.get('expected_lease_seconds'),
            'poll_seconds': timing.get('poll_seconds'), 'head_at': timing.get('queue_head_at'),
            'host': socket.gethostname(), 'pid': os.getpid(), 'run': _run_name(), 'job': job,
            'program': os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else None,
            'class': timing.get('slot_class'), 'class_wait': timing.get('class_wait_seconds'),
            'busy_retries': timing.get('busy_retries'), 'outcome': outcome,
            'error': None if error is None else str(error)[:200]}


def slot_hold_line(record):
    """One newline-terminated JSON line of at most SLOT_HOLD_LINE_BYTES; long strings are cut."""
    line = json.dumps(record, separators=(',', ':'), default=str) + '\n'
    if len(line.encode()) <= SLOT_HOLD_LINE_BYTES:
        return line
    record = {k: v[:200] if isinstance(v, str) else v for k, v in record.items()}
    return json.dumps(record, separators=(',', ':'), default=str) + '\n'


def _append_hold_line(directory, moment, suffix, record):
    """Append one record to <directory>/kcoral-slot-holds/<UTC day of moment><suffix> with a single
    O_APPEND write; never raise."""
    try:
        line = slot_hold_line(record).encode()
        day = time.strftime('%Y-%m-%d', time.gmtime(moment))
        holds = os.path.join(directory, SLOT_HOLD_DIRECTORY)
        os.makedirs(holds, exist_ok=True)
        descriptor = os.open(os.path.join(holds, day + suffix), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o664)
        try:
            os.write(descriptor, line)
        finally:
            os.close(descriptor)
    except Exception:  # noqa: BLE001 - observability only: no failure here may reach the holder
        pass


def log_slot_hold(directory, timing, kind, released, outcome, error=None):
    """Append one wait's record to the hold log (<day>.log); never raise."""
    try:
        record = slot_hold_record(timing, kind, released, outcome, error)
    except Exception:  # noqa: BLE001 - observability only
        return
    _append_hold_line(directory, released, '.log', record)


def mark_slot_acquired(directory, timing, kind):
    """Note an acquired slot in <day>.acquired from a background thread, off the holder's path, so a
    hold that never logs its release (a killed process, a hang) is still visible (slot_holds.py
    flags it). Returns the thread, or None; never raises."""
    try:
        record = {**slot_hold_record(timing, kind, None, 'held'), 'released': None}
        writer = threading.Thread(target=_append_hold_line, args=(directory, timing['slot_acquired'], '.acquired', record),
                                  daemon=True, name='kcoral-slot-acquired')
        writer.start()
        return writer
    except Exception:  # noqa: BLE001 - observability only
        return None


class RequestCancelled(Exception):
    """The request was withdrawn while it waited for a slot (kcoral_slot's `cancelled`): nothing was sent."""


@contextmanager
def kcoral_slot(poll_seconds=0.5, timing=None, *, lease_seconds=None, retry=False, kind=None, cancelled=None,
                on_queued=None):
    """Hold one of KCORAL_MAX_IN_FLIGHT cross-process slots around one kcoral request.

    The slots are flock'd files $TIRX_RL_RUNTIME/kcoral-slot-{0..5}.lock (required), shared by
    every process of ours that submits to the judge. Each waiter holds a flock'd ticket in
    $TIRX_RL_RUNTIME/kcoral-tickets/ named by its key (queue_key: arrival time, shifted by the
    expected lease_seconds, or to the front for a retry), and only the oldest live key may take
    a free slot. Without lease_seconds and retry the key is the arrival time: first come, first served.

    A used ticket is kept for the next waiter (FREE_TICKET). If none is kept and none can be created
    (ENOSPC/EDQUOT on a full quota), the waiter falls back to unordered polling for a slot rather than
    failing the evaluation.

    The head of the queue (no older live ticket, checked on every poll) polls for a free slot
    every HEAD_POLL_SECONDS; every other waiter, and the unordered fallback, every poll_seconds.

    `timing`, when given, receives wall-clock (epoch) slot_wait_start and slot_acquired, the
    slot index, the number of tickets ahead at enqueue, the queue mode and the key's shift, when
    the waiter first became the head (queue_head_at) and its last poll interval (poll_seconds).

    A client of a capped class (slot_class) first takes a class token, counted in the slot wait.

    Every wait appends one record to the hold log (log_slot_hold) after the slot is released,
    with `kind` naming the holder (SLOT_KINDS; else timing['kind'], else 'other'). TIRX_SLOT_KIND,
    when set, names every hold of the process (e.g. calibrate).

    `cancelled` (a threading.Event), when set while the waiter has no slot, ends the wait with
    RequestCancelled; `on_queued(position)` is called once when the first try finds no slot, with the
    waiter's 1-based place in the queue at enqueue (None when the queue is unordered).
    """
    timing = {} if timing is None else timing
    directory = os.environ['TIRX_RL_RUNTIME']
    tickets = os.path.join(directory, 'kcoral-tickets')
    now = time.time_ns()
    timing['slot_wait_start'] = now / 1e9
    ticket = token = None
    outcome, released, failure = 'ok', None, None
    try:
        timing['slot_class'], cap = slot_class()
        if cap is not None:
            # A capped class's token first (SLOT_CLASS_CAPS); its wait is part of the slot wait.
            try:
                token = _take_class_token(directory, timing['slot_class'], cap, poll_seconds)
            except OSError as error:  # e.g. a full quota: queue as before, never fail the request
                timing['slot_class_fallback'] = errno.errorcode.get(error.errno, str(error.errno))
            timing['class_wait_seconds'] = time.time() - timing['slot_wait_start']
            now = time.time_ns()  # the queue key is the arrival in the slot queue
        key = queue_key(now, lease_seconds, retry)
        timing.update(queue_shift_seconds=(key - now) / 1e9, expected_lease_seconds=lease_seconds, retry=retry)
        try:
            name, ticket = _enqueue(tickets, key)
        except OSError as error:
            timing['queue'] = f'unordered ({errno.errorcode.get(error.errno, error.errno)})'
        else:
            timing['queue'] = 'fifo'
            timing['queue_position'] = sum(1 for other in os.listdir(tickets)
                                           if not other.startswith('.') and other < name)
        try:
            waiting = False
            while True:
                head = ticket is not None and not _older_live_ticket(tickets, name)
                if head:
                    timing.setdefault('queue_head_at', time.time())
                interval = min(HEAD_POLL_SECONDS, poll_seconds) if head else poll_seconds
                timing['poll_seconds'] = interval
                if ticket is None or head:
                    taken = _try_slot(directory)
                    if taken:
                        break
                if cancelled is not None and cancelled.is_set():
                    # Nothing was sent: the wait is no one's run, and not the model's time either.
                    episode_clock.exclude('judge_slot', time.time() - timing['slot_wait_start'])
                    raise RequestCancelled()
                if not waiting:
                    waiting = True
                    if on_queued is not None:
                        position = timing.get('queue_position')
                        on_queued(None if position is None else position + 1)
                episode_clock.check_cap()  # a judge that never frees a slot cannot hold the episode forever
                if cancelled is not None:
                    cancelled.wait(interval)
                else:
                    time.sleep(interval)
        finally:
            if ticket is not None:
                _keep_ticket(tickets, os.path.join(tickets, name))
                ticket.close()
        index, handle = taken
        timing['slot_acquired'] = time.time()
        timing['slot_index'] = index
        # The slots are shared by every episode of the run: waiting for one is not the model's time.
        episode_clock.exclude('judge_slot', timing['slot_acquired'] - timing['slot_wait_start'])
        writer = mark_slot_acquired(directory, timing, kind)
        try:
            yield index
        finally:
            handle.close()  # closing the descriptor releases the lock
            released = time.time()
            if writer is not None:
                writer.join(5)  # after the release: the note is written before the hold's line
    except BaseException as error:
        outcome, failure = type(error).__name__, error
        raise
    finally:
        if token is not None:
            token.close()  # the class token, once the slot is released
        # After the release, so the record never delays a peer's slot.
        log_slot_hold(directory, timing, kind, time.time() if released is None else released, outcome, failure)


# Before queueing for a slot the judge must answer /health within this many seconds. A judge we
# cannot reach (a VPN outage, a stalled tunnel that accepts the connection and never answers) would
# otherwise be found only inside a slot, whose health check has no read limit: one such hold lasted
# 34 min. The in-slot check stays.
JUDGE_PRECHECK_SECONDS = 30


def judge_silent(url, seconds=None):
    """Whether the judge's /health gave no answer within `seconds`. Any answer, and an immediate
    failure (refused, an HTTP error), is not silence: the in-slot check handles those as before."""
    try:
        import httpx  # kcoral's own HTTP client
    except ImportError:
        return False
    try:
        httpx.get(url.rstrip('/') + '/health', headers=KCORAL_HEADERS,
                  timeout=JUDGE_PRECHECK_SECONDS if seconds is None else seconds)
    except httpx.TimeoutException:
        return True
    except Exception:  # noqa: BLE001 - only a timeout is silence
        return False
    return False


def precheck_judge(url, kind=None, timing=None):
    """Raise the disconnected-judge infrastructure error, without taking a slot, if the judge is silent
    (judge_silent). Its submitted_at is when the check began (JudgeWindow); timing, when given,
    receives judge_silent_since (epoch). The hold log records it as a wait that got no slot."""
    started, start = time.monotonic(), time.time()
    if not judge_silent(url):
        return
    if timing is not None:
        timing['judge_silent_since'] = start
    log_slot_hold(os.environ.get('TIRX_RL_RUNTIME'), {'slot_wait_start': start, 'queue': 'not queued: judge silent'},
                  kind, time.time(), 'JudgeSilent', f'no /health answer in {JUDGE_PRECHECK_SECONDS} s')
    error = EvaluationInfrastructureError(JUDGE_DISCONNECTED)
    error.submitted_at = started
    raise error


def judge_ready(url):
    """Whether the judge answers /health and takes requests (a server that is closing has no capacity)."""
    try:
        import httpx  # kcoral's own HTTP client
        answer = httpx.get(url.rstrip('/') + '/health', headers=KCORAL_HEADERS, timeout=JUDGE_PRECHECK_SECONDS)
        return answer.status_code == 200 and answer.json()['load']['request_capacity'] > 0
    except Exception:  # noqa: BLE001 - no connection, or not the judge's answer
        return False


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
    queues a busy submission itself. A server that has closed answers 503 until it is restarted: nothing was
    sent, so the caller tries again as after a lost connection.
    """
    try:
        health = client.health()
    except KCoralError as error:
        if getattr(error, 'status_code', None) == 503:
            raise EvaluationInfrastructureError(JUDGE_DISCONNECTED) from error
        raise
    if health.get('target', {}).get('arch') != 'sm_100a':
        raise EvaluationInfrastructureError('Unexpected service target')
    if health.get('versions', {}).get('tvm_tirx') != COMPILER:
        raise EvaluationInfrastructureError(f'Expected the calibrated TIRx {COMPILER} service')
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
    def __init__(self, output_dir, *, url='http://127.0.0.1:8901', expected_device_uuid=DEVICE, size=None, task='gemm',
                 execution_runtime=None, image=None, launch_deadline=True, time_baseline=False, quick_exit=False,
                 parallel_check=False):
        """time_baseline: every request also times the task's reference (baseline_ms), as calibration needs.
        quick_exit: the measure's process ends at once after its report (measure_launcher.quick_exit).
        parallel_check: the outputs are checked beside the GPU's work (staged_measure.ParallelCheck)."""
        self.time_baseline, self.quick_exit, self.parallel_check = time_baseline, quick_exit, parallel_check
        self.directory = Path(output_dir)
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
        self.staged = (BASE/STAGED).read_text()
        # The staged measure's per-launch deadline for bytes not yet measured correct (None: off).
        self.launch_deadline = LAUNCH_DEADLINE_SECONDS if launch_deadline else None
        trusted = self.directory/'trusted'
        trusted.mkdir()
        judge_only = {'remote_executor.py':self.wrapper, LAUNCHER:self.launcher, STAGED:self.staged}
        for name, source in {**self.files, **judge_only}.items():
            (trusted/name).write_text(source)
        self.hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in self.files.items()}
        (trusted/'sha256.json').write_text(json.dumps(self.hashes,indent=2))
        # Where our build runs: the same sandbox backend and pinned image as the CPU gate.
        self.task = task
        self.execution_runtime = execution_runtime if execution_runtime is not None else sandbox_runtime()
        self.image = image if image is not None else default_image(self.execution_runtime, task)
        # Builds of identical trusted bytes are reproducible (byte-identical libraries), so the
        # evaluations of one kernel share one build; each still has its own judge request.
        self.builds = {}
        # sha256 -> {'slowest_seconds', 'measured_in'}: bytes measured correct (PROVEN_K).
        self.proven = {}
        # Measure budget the proven retries of this episode have used (PROVEN_RETRY_SECONDS).
        self.proven_retry_seconds = 0
        # Lease holds (seconds) of this evaluator's measures: the last of each sha256, and the recent
        # ones in order (expected_lease).
        self.lease_by_digest, self.recent_leases = {}, []

    def expected_lease(self, digest):
        """The expected lease hold of a measure of these bytes (LEASE_HISTORY)."""
        if digest in self.lease_by_digest:
            return self.lease_by_digest[digest]
        if self.recent_leases:
            return median(self.recent_leases)
        return DEFAULT_MEASURE_LEASE_SECONDS

    def record_lease(self, digest, report):
        seconds = held_seconds(report)
        if seconds is not None:
            self.lease_by_digest[digest] = seconds
            self.recent_leases = (self.recent_leases + [seconds])[-LEASE_HISTORY:]

    async def __call__(self, source, metadata, *, large_compile=False, record_proof=True):
        """record_proof False: a correct measure does not make these bytes proven (self.proven), as for a
        candidate the CPU checks could not finish on (checked_evaluator._evaluate_unfinished), whose later
        evaluations take the usual path."""
        if metadata.get('task_id') != self.task_id:
            raise EvaluationInfrastructureError('Unknown trusted task_id')
        async with self.lock:
            self.count += 1
            stem = self.directory/f'evaluation-{self.count:03d}'
            stem.with_suffix('.py').write_text(source)
            return await self._evaluate(source, stem, large_compile, record_proof)

    async def time_only(self, source, large_compile=False):
        """A report with the timing of a kernel already known to be correct (start_grade.py), measured as an
        evaluation measures it, and no verdict: no test case is judged. One request, not repeated."""
        async with self.lock:
            self.count += 1
            stem = self.directory/f'timing-{self.count:03d}'
            stem.with_suffix('.py').write_text(source)
            return await self._evaluate_once(source, stem, large_compile, timing_only=True)

    async def _evaluate(self, source, stem, large_compile=False, record_proof=True):
        # A worker killed by its CPU-time limit reports no verdict. The same bytes have
        # passed in seconds and then been killed at ~100 s on the shared B200 host, so
        # repeat the identical request a bounded number of times; likewise a measure the
        # judge discarded at its worker teardown. Never retry on a verdict or a measured
        # speed; every attempt keeps its own evidence files. One that persists stays this
        # candidate's ungraded outcome inside its episode. Bytes already measured correct get
        # a longer budget and are repeated, timeouts too, until a verdict (PROVEN_K).
        digest = hashlib.sha256(source.encode()).hexdigest()
        proof = self.proven.get(digest)
        budget = proven_budget(proof['slowest_seconds'], large_compile) if proof else None
        retryable = PROVEN_RETRIED if proof else WORKER_RETRIED
        retried, attempt, hangs = {}, 0, []
        while True:
            attempt_stem = stem if attempt == 0 else stem.with_name(f'{stem.name}-retry{attempt}')
            # A repeat of an attempt without a verdict is a retry: it
            # goes to the front of our client queue (queue_key).
            clock = episode_clock.CLOCK.get()
            mark = clock.mark() if clock is not None else None
            report = await self._evaluate_once(source, attempt_stem, large_compile, budget,
                                               retry=attempt > 0,
                                               launch_deadline=None if proof else self.launch_deadline)
            if mark is not None and infra_failure(report):
                # The attempt failed for a reason of ours: its time is not the model's.
                clock.exclude_since('judge_infra_failure', mark)
            kind = report.get('failure_kind')
            # A limit reached while the kernel ran or was timed (hang_phase) is repeated to confirm it
            # (KERNEL_TIMEOUT_ATTEMPTS). Not for proven bytes: they finished on the GPU before, so a
            # limit is the host's, and they are repeated as above.
            # A launch deadline the GPU check confirmed (deadline_confirmed) is such a limit too.
            hang = hang_phase(report) if proof is None else None
            if proof is None and deadline_confirmed(report):
                hang = f"candidate_run case {report['deadline']['case']}"
            if hang is not None:
                hangs.append({'attempt': attempt_stem.name, 'failure_kind': kind, 'phase': hang,
                              'exit_code': report.get('exit_code'),
                              'worker_cpu_seconds': report.get('worker_cpu_seconds'),
                              'timeout_detail': report.get('timeout_detail'),
                              **({'deadline': report.get('deadline'), 'canary': report.get('canary')}
                                 if kind == DEADLINE_KIND else {}),
                              'service_request_id': report.get('service_request_id')})
                if len(hangs) == KERNEL_TIMEOUT_ATTEMPTS:
                    report = self._kernel_timeout(report, hangs)
                    break
            own = own_phase_timeout(report) and kind not in retryable
            if (kind not in retryable and hang is None and not own) or report.get('numerically_correct') is not None:
                break
            if DEFERRED.get() and hang is None:
                break  # a deferred re-measure (deferred_remeasure.py): its next attempt is the retry
            if kind == UNREADABLE and (report['worker_step'] == 'prepare'  # built again already (_build)
                                       or len(retried.get(retryable[kind], [])) == UNREADABLE_RETRIES):
                break
            if proof is None:
                if attempt == WORKER_KILL_RETRIES:
                    break
            elif self.proven_retry_seconds + budget > PROVEN_RETRY_SECONDS:
                report['proven_retries_exhausted'] = {'used_seconds': self.proven_retry_seconds,
                                                      'limit_seconds': PROVEN_RETRY_SECONDS}
                break
            else:
                self.proven_retry_seconds += budget
            key = 'kernel_timeout_retries' if hang is not None else 'own_phase_timeout_retries' if own else retryable[kind]
            retried.setdefault(key, []).append(
                {'attempt': attempt_stem.name, 'exit_code': report.get('exit_code'), 'failure_kind': kind,
                 'worker_step': report.get('worker_step'),
                 'worker_cpu_seconds': report.get('worker_cpu_seconds'),
                 'host_pressure_suspected': report.get('host_pressure_suspected'),
                 'timeout_detail': report.get('timeout_detail'), 'measure_seconds': budget,
                 **({'phase': report['phase'], 'printed': report['printed']} if kind == UNREADABLE else {}),
                 'service_request_id': report.get('service_request_id')})
            attempt += 1
        report.update(retried)
        if hangs and report.get('failure_kind') != 'kernel_timeout':
            report['kernel_phase_limits'] = hangs  # unconfirmed: the report keeps its own outcome
        if proof:
            report['proven_budget'] = {'measure_seconds': budget, 'k': PROVEN_K, **proof}
        if retried or proof or hangs:
            stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
        if report.get('failure_kind') == UNREADABLE and not DEFERRED.get():  # a deferred one was not repeated
            note_unreadable(report, str(self.directory), repeated=report['worker_step'] == 'prepare'  # built twice (_build)
                            or bool(retried.get(retryable[UNREADABLE])))
        if report.get('failure_kind') == 'execution':
            report = await self._execution_verdict(report, source, stem, large_compile)
        if record_proof:
            self.prove(source, report, stem.name)
        return report

    def prove(self, source, report, measured_in=None):
        """Keep these bytes as measured correct (self.proven) when their report says so. measured_in: that evaluation's
        name, the latest by default."""
        digest, seconds = hashlib.sha256(source.encode()).hexdigest(), measured_seconds(report)
        proof = self.proven.get(digest)
        if report.get('numerically_correct') is True and seconds is not None:
            if proof is None or seconds > proof['slowest_seconds']:
                self.proven[digest] = {'slowest_seconds': round(seconds, 3),
                                       'measured_in': measured_in or f'evaluation-{self.count:03d}'}

    def _kernel_timeout(self, report, hangs):
        """The failed report of bytes whose measure reached its CPU-time or wall limit in a kernel phase
        in KERNEL_TIMEOUT_ATTEMPTS attempts (hang_phase), or ran past its launch deadline (deadline_confirmed)."""
        return {**report, 'failure_kind': 'kernel_timeout', 'stage': 'gpu_execution',
                'numerically_correct': None, 'limit_kind': report.get('failure_kind'),
                'phase': hangs[-1]['phase'], 'kernel_timeout_attempts': hangs,
                'error': kernel_timeout_message(hangs[-1]['phase'])}

    async def _execution_verdict(self, report, source, stem, large_compile):
        """Classify an exception raised while running the candidate (execution_kind). An error only
        a second run can attribute is run once more: the same error again is the kernel's; anything
        else (another outcome, or a pass) leaves it ungraded, so neither a GPU fault nor a kernel
        that fails only sometimes is graded on one run. A tensor map its own encode call refused is
        the kernel's in one run: the check reads nothing but the kernel's settings.

        A CUDA error raised in one of our own phases (in_own_phase) is never the kernel's by itself: every
        worker syncs after the kernel before such a phase begins, so the kernel's own fault is raised
        before it. It is run once more too: a complete evaluation, on inputs of its own. When that ends in an
        ordinary verdict, a pass or a wrong result, its report is the evaluation's, with the first error in
        execution_rerun (`used`), for our own reports only; otherwise only a kernel fault in the kernel's own
        phase of that run is graded."""
        kind = execution_kind(report.get('error'))
        ours = in_own_phase(report)
        if ours and kind == 'gpu_execution_error':
            kind = None
        setting = refused_tensor_map(report.get('error'), report.get('phase')) if kind == 'gpu_evaluator_error' else None
        if setting:
            kind = 'gpu_execution_error'
            report.update(refused_tensor_map=setting, worker_error=report['error'],
                          error=f"cuTensorMapEncodeTiled refused the kernel's tensor map for its {setting}: {report['error']}")
        if kind is None:
            proven = hashlib.sha256(source.encode()).hexdigest() in self.proven
            again = await self._evaluate_once(source, stem.with_name(f'{stem.name}-rerun'), large_compile, retry=True,
                                              launch_deadline=None if proven else self.launch_deadline)
            same = again.get('failure_kind') == 'execution' and same_error(report.get('error'), again.get('error'))
            passed = again.get('numerically_correct') is True and not again.get('failure_kind')
            wrong = again.get('numerically_correct') is False and again.get('failure_kind') == 'correctness'
            if ours and (passed or wrong):
                rerun = {'used': f'{stem.name}-rerun', 'failure_kind': again.get('failure_kind'), 'phase': again.get('phase'),
                         'service_request_id': again.get('service_request_id'),
                         'service_instance_id': again.get('service_instance_id'),
                         'first': {'failure_kind': report.get('failure_kind'), 'phase': report.get('phase'),
                                   'error': str(report.get('error') or '')[-500:],
                                   'service_request_id': report.get('service_request_id'),
                                   'service_instance_id': report.get('service_instance_id')}}
                kept = {key: value for key, value in report.items()
                        if key.endswith('_retries') or key in ('kernel_phase_limits', 'proven_budget')}
                report = {**again, **kept, 'execution_rerun': rerun}
                stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
                print(f'{stem}: an error in our phase {rerun["first"]["phase"]}, and the repeat '
                      f'{"passed" if passed else "found a wrong result"}: '
                      f'{rerun["first"]["error"][:200]}', flush=True)
                return report
            if ours:
                fault = not in_own_phase(again) and (again.get('failure_kind') == 'gpu_runtime_error' or (
                    again.get('failure_kind') == 'execution' and execution_kind(again.get('error')) == 'gpu_execution_error'))
                # The same error outside the kernel's run twice: the GPU's or our own code's, not graded.
                kind = ('gpu_execution_error' if fault else
                        'gpu_environment_error' if same and in_own_phase(again) else 'gpu_execution_unconfirmed')
            else:
                kind = 'gpu_execution_error' if same and not in_own_phase(again) else 'gpu_execution_unconfirmed'
            report['execution_rerun'] = {'failure_kind': again.get('failure_kind'),
                                         'error': str(again.get('error') or '')[-500:], 'phase': again.get('phase'),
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
            # What an earlier evaluation's build printed is on that evaluation's record alone.
            return {k: v for k, v in build.items() if k != 'unreadable_before'} | {'reused_from': original}
        build = await self._built(files, stem, large_compile)
        if build['exit_code'] == 0 and not build['timed_out'] and not build_report(build['stdout']):
            # Built once more, in a fresh sandbox. A second unreadable report leaves the candidate ungraded (_evaluate_once).
            print(f'{stem}: the build printed no readable report, built again: {build["stdout"][:300]!r}', flush=True)
            first, build = build, await self._built(files, stem.with_name(stem.name + '-rebuild'), large_compile)
            build['unreadable_before'] = first['stdout'][:300]
        if build['timed_out']:
            raise EvaluationInfrastructureError('Trusted build exceeded its wall-clock budget')
        expected = set(self.shape.artifacts)
        build['ready'] = False
        if build['exit_code'] == 0:
            build['report'] = build_report(build['stdout'])
            if build['report'] is None:
                return build
            note_readable('prepare')
            build['ready'] = build['report'] == PREPARED
            if build['ready'] and set(build['artifacts']) != expected:
                raise EvaluationInfrastructureError('Trusted build exported an unexpected artifact set')
        if build['exit_code'] == 0 or build_cpu_limit_reached(build, large_compile):
            self.builds[key] = build, stem.name
            while len(self.builds) > BUILD_CACHE_SIZE:
                self.builds.pop(next(iter(self.builds)))
        return build

    async def _built(self, files, stem, large_compile):
        build = await build_judge_artifacts(self.execution_runtime, self.image, self.task, files, self.worker,
                                            large_compile=large_compile, log_dir=stem.with_suffix('.build'))
        stem.with_suffix('.build.json').write_text(json.dumps(describe(build), indent=2, default=str))
        return build

    def _unreadable(self, source, stem, step, phase, text):
        """The ungraded report of a worker that ended well and printed no whole report. Nothing is read from what it
        printed. Each is logged with its phase: a kernel that could spoil its own report would turn a failure into an
        ungraded candidate, so a person has to look at repeated ones of a candidate_* phase."""
        digest = hashlib.sha256(source.encode()).hexdigest()
        print(f'UNREADABLE REPORT: {stem}: kernel {digest[:12]}, {step} step, phase {phase}: {text[:300]!r}', flush=True)
        return {'correct': False, 'eligible': False, 'numerically_correct': None,
                'failure_kind': UNREADABLE, 'stage': 'gpu_worker', 'worker_step': step, 'phase': phase,
                'sha256': digest, 'task_id': self.task_id, 'reference_sha256': self.hashes[self.reference_name],
                'exit_code': 0, 'printed': text[:300],
                'error': f'The {step} worker printed no readable report: {text[:300]!r}'}

    def _killed(self, source, exit_code, cpu, step, phase=None, envelope=None):
        expected_hash = hashlib.sha256(source.encode()).hexdigest()
        # The sandbox's CPU-time limits ([soft, hard]; deferred_remeasure.cpu_limit_unconfirmed) and its
        # memory-pressure evidence, when the executor recorded them.
        recorded = {key: envelope[key] for key in ('cpu_limits', 'memory_pressure') if (envelope or {}).get(key)}
        return {**recorded, 'correct': False, 'eligible': False, 'numerically_correct': None,
                'failure_kind': KILLED_EXIT_CODES[exit_code], 'stage': 'gpu_worker', 'worker_step': step,
                # The measure's last phase line when the limit stopped it (hang_phase), or None.
                'phase': phase,
                'sha256': expected_hash, 'task_id': self.task_id,
                'reference_sha256': self.hashes[self.reference_name],
                'exit_code': exit_code, 'worker_cpu_seconds': cpu,
                # Time inside the NVIDIA driver while the judge GPU stalls (hang_phase) is
                # charged as system time; such kills are the judge's, not candidate work.
                'host_pressure_suspected': bool(cpu) and cpu.get('system', 0) > cpu.get('user', 0),
                'error': 'The isolated evaluation worker exhausted its CPU allowance before reporting a numerical verdict.'}

    def _unfinished_build(self, source, build, large_compile):
        """The failed report of bytes our build spent its whole CPU-time limit on (build_cpu_limit_reached).
        CPU time does not stretch with host load and the limit is far above any build that finished, so it
        is the kernel's outcome, like a compile error: no retry, no deferred re-measure, no judge request."""
        from .judge_build import PREPARE_CPU
        limit = PREPARE_CPU[large_compile][0]
        report = self._killed(source, build['exit_code'], build.get('worker_cpu_seconds'), 'prepare')
        report.pop('host_pressure_suspected')
        return {**report, 'failure_kind': 'compile_error', 'limit_kind': KILLED_EXIT_CODES[build['exit_code']],
                'error': BUILD_UNFINISHED.format(limit=limit)}

    async def _evaluate_once(self, source, stem, large_compile=False, measure_seconds=None, retry=False,
                             launch_deadline=None, timing_only=False):
        files={**self.files,'kernel.py':source}
        expected_hashes={**self.hashes,'kernel.py':hashlib.sha256(source.encode()).hexdigest()}
        build = await self._build(files, stem, large_compile)
        if build['source_hashes'] != expected_hashes:
            raise EvaluationInfrastructureError('Built evaluator/source identity mismatch')
        prepare_step = {'exit_code': build['exit_code'], 'worker_cpu_seconds': build.get('worker_cpu_seconds'),
                        'wall_seconds': build.get('wall_seconds'), 'host': 'local',
                        'reused_from': build.get('reused_from'),
                        **({'unreadable_before': build['unreadable_before']} if 'unreadable_before' in build else {})}
        if build_cpu_limit_reached(build, large_compile):
            report = self._unfinished_build(source, build, large_compile)
            report['worker_steps'] = {'prepare': prepare_step}
            stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
            return report
        if build['exit_code'] in KILLED_EXIT_CODES:
            report = self._killed(source, build['exit_code'], build.get('worker_cpu_seconds'), 'prepare')
            report['worker_steps'] = {'prepare': prepare_step}
            stem.with_suffix('.json').write_text(json.dumps(report,indent=2))
            return report
        if build['exit_code']:
            # No GPU in this sandbox, so no CUDA fault can be candidate feedback here.
            raise EvaluationInfrastructureError(f"Trusted build exit {build['exit_code']}: {build['stderr'][-4000:]}")
        if build['report'] is None:
            report = self._unreadable(source, stem, 'prepare', BUILD_PHASE, build['stdout'])
            report['worker_steps'] = {'prepare': prepare_step}
            stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
            return report
        if not build['ready']:
            # The worker's own verdict before any GPU work (source contract, compile error).
            # It leaves the GPU's identity fields empty; no judge request is made.
            report = self._check_identity(dict(build['report']), source)
            report.update(service_request_id=None, service_instance_id=None, device_uuid=None,
                          isolation=BUILD_ISOLATION, trusted_source_hashes=build['source_hashes'],
                          worker_steps={'prepare': prepare_step})
            report.setdefault('worker_cpu_seconds', build.get('worker_cpu_seconds'))
            stem.with_suffix('.json').write_text(json.dumps(report,indent=2))
            return report
        report = await asyncio.to_thread(self._measure, source, stem, files, build, prepare_step, large_compile,
                                         measure_seconds, retry, launch_deadline, timing_only)
        self.record_lease(expected_hashes['kernel.py'], report)
        return report

    def _measure(self, source, stem, files, build, prepare_step, large_compile, measure_seconds=None, retry=False,
                 launch_deadline=None, timing_only=False):
        # File uploads release the GPU lease and the module upload takes it. In the split measure
        # the cpu_only prepare run releases it again while the sandbox starts and imports, and the
        # measure run takes it back to load, test and time, so the lease is held for GPU work.
        split = SPLIT_MEASURE
        staged = split and STAGED_MEASURE
        judge_files = {**files, LAUNCHER: self.launcher} if split else files
        manifest = {'artifact_sha256':build['artifact_sha256'],'large_compile':large_compile}
        if self.time_baseline:
            manifest['time_baseline'] = True  # remote_executor._baseline_env
        if staged:
            judge_files[STAGED] = self.staged
            manifest['staged'] = True
            if self.quick_exit:
                manifest['quick_exit'] = True  # remote_executor._switch
            if self.parallel_check:
                manifest['parallel_check'] = True  # remote_executor._switch
            if timing_only:
                manifest['timing_only'] = True  # remote_executor._timing_only
            if launch_deadline is not None:
                manifest['launch_deadline_seconds'] = launch_deadline  # remote_executor._launch_deadline
        if measure_seconds is not None:
            manifest['measure_seconds'] = measure_seconds  # remote_executor._measure_seconds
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
        lease = self.expected_lease(hashlib.sha256(source.encode()).hexdigest())
        kind = 'start_timing' if timing_only else 'evaluate'
        precheck_judge(self.url, kind, timing)  # an unreachable judge never holds a slot
        with kcoral_slot(timing=timing, lease_seconds=lease, retry=retry or BUSY_RETRIES.get() > 0,
                         kind=kind), \
                Client(self.url, headers=KCORAL_HEADERS) as client:
            submitted = time.monotonic()  # left the slot queue: the judge retry window counts from here
            try:
                try:
                    health = check_judge(client)
                except (TransportError, KCoralError) as error:  # e.g. the server is restarting
                    if isinstance(error, KCoralError) and error.status_code != 503:  # 503: it has closed
                        raise
                    raise EvaluationInfrastructureError(JUDGE_DISCONNECTED) from error
                timing['health_checked'] = time.time()
                try:
                    result=execute_or_busy(client,p,timeout_seconds=request_timeout(large_compile, measure_seconds),
                                           busy_path=stem.with_suffix('.busy.json'),timing=timing)
                except KCoralError as error:
                    if not judge_request_timed_out(error):
                        raise
                    timing['execute_returned'] = time.time()
                    # kcoral ended the request at its own limit; our measure ends within its own
                    # budget first, so this is a judge worker that did not start, finish or tear
                    # down in time: no verdict, repeated as a worker kill (WORKER_RETRIED).
                    report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                              'failure_kind': WORKER_TIMEOUT, 'stage': 'gpu_worker',
                              'sha256': hashlib.sha256(source.encode()).hexdigest(), 'task_id': self.task_id,
                              'reference_sha256': self.hashes[self.reference_name],
                              'judge_error': str(error)[:500], 'client_timing': timing,
                              'error': 'The GPU evaluation service did not finish this request within its time '
                                       'limit; no verdict was reached.'}
                    stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
                    return report
            except EvaluationInfrastructureError as error:
                error.submitted_at = submitted  # JudgeWindow
                raise
            timing['execute_returned'] = time.time()
        episode_clock.exclude('judge_queue', episode_clock.service_waits(result))
        stem.with_suffix('.service.json').write_text(json.dumps({'health':health,'result':asdict(result),'client_timing':timing},indent=2))
        if result.status!='COMPLETED':
            if judge_teardown_failed(result.error):
                # kcoral discarded the outcome, so nothing of it is read: no verdict was reached.
                # Ungraded (performance_reward.failure_credit); _evaluate repeats the request.
                report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                          'failure_kind': WORKER_TEARDOWN, 'stage': 'gpu_worker',
                          'sha256': hashlib.sha256(source.encode()).hexdigest(), 'task_id': self.task_id,
                          'reference_sha256': self.hashes[self.reference_name],
                          'service_request_id': result.request_id, 'service_instance_id': health['instance_id'],
                          'judge_error': result.error,
                          'error': 'The GPU evaluation worker failed at its shutdown, so the evaluation '
                                   'service discarded its result; no verdict was reached.'}
                stem.with_suffix('.json').write_text(json.dumps(report,indent=2))
                return report
            if not judge_timed_out(result.error):
                raise EvaluationInfrastructureError(str(result.error))
            # Ungraded (performance_reward.failure_credit): no numerical verdict was reached. Repeated
            # to confirm a limit reached in a kernel phase (_evaluate, hang_phase), or as a worker kill
            # when reached in our own phase (own_phase_timeout); a timeout in no known phase is not
            # repeated, since a kernel that hangs would hold a shared judge slot for the whole limit again.
            report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': 'gpu_timeout', 'stage': 'gpu_execution',
                      'sha256': hashlib.sha256(source.encode()).hexdigest(), 'task_id': self.task_id,
                      'reference_sha256': self.hashes[self.reference_name],
                      'service_request_id': result.request_id, 'service_instance_id': health['instance_id'],
                      'timeout_detail': timeout_detail(result.error),
                      'phase': timeout_phase(timeout_detail(result.error)),
                      **({'memory_pressure': timeout_evidence(timeout_detail(result.error))}
                         if timeout_evidence(timeout_detail(result.error)) else {}),
                      'error': 'The GPU evaluation did not finish within its time limit; no numerical verdict '
                               'was reached.'}
            stem.with_suffix('.json').write_text(json.dumps(report,indent=2))
            return report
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
        if envelope.get('failure_kind') == DEADLINE_KIND:
            # A test launch ran past its deadline, or the GPU never began it (remote_executor
            # deadline_breach), and the GPU check that followed: _evaluate decides (deadline_confirmed).
            # Until then, and when it stays unconfirmed, no verdict.
            report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': DEADLINE_KIND, 'stage': 'gpu_execution',
                      'sha256': expected_hashes['kernel.py'], 'task_id': self.task_id,
                      'reference_sha256': self.hashes[self.reference_name],
                      'exit_code': envelope['exit_code'], 'phase': envelope.get('phase'),
                      'deadline': envelope.get('deadline'), 'canary': envelope.get('canary'),
                      'error': 'The GPU run was stopped at its launch deadline; no verdict was reached.'}
        elif envelope['exit_code'] in KILLED_EXIT_CODES:
            report = self._killed(source, envelope['exit_code'], cpu, envelope.get('worker_step'),
                                  envelope.get('phase'), envelope)
            if cpu_limit_unconfirmed(report):
                report['cpu_limit_unconfirmed'] = True
        elif envelope['exit_code']:
            # CUDA can abort the fresh worker before it serializes its report. A CUDA error the
            # kernel causes is its failure, a GPU or driver failure leaves it ungraded
            # (execution_kind); any other worker failure remains an infrastructure error.
            kind = execution_kind(envelope['stderr'])
            if kind not in ('gpu_execution_error', 'gpu_environment_error') and envelope.get('failure_kind') == 'runtime_crash':
                # The measure crashed by a signal while the candidate's code ran (its last phase line,
                # remote_executor._measure_envelope), e.g. host code writing through a GPU pointer:
                # a failed candidate, not an outage.
                report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                          'failure_kind': 'runtime_crash', 'stage': 'gpu_execution',
                          'sha256': expected_hashes['kernel.py'], 'task_id': self.task_id,
                          'reference_sha256': self.hashes[self.reference_name],
                          'exit_code': envelope['exit_code'], 'signal': envelope.get('signal'),
                          'phase': envelope.get('phase'),
                          'error': runtime_crash_message(envelope.get('signal'), envelope.get('phase'))}
            elif kind not in ('gpu_execution_error', 'gpu_environment_error'):
                raise EvaluationInfrastructureError(f"Isolated worker exit {envelope['exit_code']}: {envelope['stderr'][-4000:]}")
            else:
                report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                          'failure_kind': 'gpu_runtime_error' if kind == 'gpu_execution_error' else kind,
                          'stage': 'gpu_execution', 'sha256': expected_hashes['kernel.py'], 'task_id': self.task_id,
                          'reference_sha256': self.hashes[self.reference_name],
                          'phase': envelope.get('phase'),
                          'error': envelope['stderr'][-4000:], 'exit_code': envelope['exit_code']}
                if kind == 'gpu_execution_error' and in_own_phase(report):
                    report['failure_kind'] = 'execution'  # not the kernel's by itself: _execution_verdict decides
        else:
            report = printed_report(envelope['stdout'])
            if report is None:
                report = self._unreadable(source, stem, 'measure', envelope.get('phase'), envelope['stdout'])
            else:
                note_readable('measure')
            if report.get('failure_kind') == 'execution' and envelope.get('phase'):
                report['phase'] = envelope['phase']  # where it was raised (refused_tensor_map)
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
        for key in ('cpu_limits', 'memory_pressure'):
            if envelope.get(key):
                report['worker_steps']['measure'][key] = envelope[key]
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
        if version not in (None, COMPILER) or (report.get('correct') and version != COMPILER):
            raise EvaluationInfrastructureError(f'Worker compiler changed: expected {COMPILER}, got {version}')
        return report
