"""A registry task's measure step in two stages, so its CPU work runs before the GPU lease.

task_worker.measure derives every test case under the lease: the secret seed, ``oracle.cases``,
the float64 ``oracle.reference`` and the output prefill. That work needs no GPU and is most of the
lease hold (2026-12-13 judge-wait analysis: kernels ran ~0.05 s of a ~20 s hold; the reference is
0.1-27 s per case on a CPU node, ``assess`` 0.04-0.33 s). Here ``plan`` does it in the measure
sandbox while measure_launcher.py waits for ``go`` (remote_executor.prepare_measure is cpu_only),
and ``measure`` does the rest after ``go``, exactly as task_worker.measure does it after deriving
each case: the same loop (candidate run, ``assess``, stop at the first failing case), the same phase
lines, report and timing, but the Torch cross-check of the references runs only on a failing case
(run_cases). Where the references agree, the verdict and the report are task_worker.measure's for the
same seed. Only a staged measure has the per-launch deadline of the test runs (DEADLINE_ENV);
with it, the report also records the limit and each test launch's span.

A timing-only measure (TIMING_ONLY_ENV; a start kernel whose correctness is already established,
start_grade.py) derives only the last case, launches the kernel on it once and then times it with the
same calls on the same buffers as a full measure, which ends its cases with that one. It judges no
output, so its report carries the timing and no verdict (correct stays False).

This file runs on the judge only: the client uploads it with the launcher, never in our build or a
model's sandbox. It imports task_worker for every helper, so the two cannot drift apart.
"""
import hashlib
import importlib
import json
import math
import os
import secrets
import sys
import time

import numpy as np

from public_case import failed_where
from task_worker import (PHASE, PREPARED, TRUSTED, KernelExecutionError, from_torch, initial_state, load_failure,
                         parameter_names, phase, time_baseline, to_torch)

# The per-launch deadline of the candidate's test runs (candidate_run). The client sets it in the
# sandbox's environment (remote_executor.DEADLINE_ENV) for bytes it has not yet measured correct; without
# it each run ends in dev.sync() as before. A launch is bracketed by two CUDA events on its stream, and
# its end is polled with short sleeps instead of a spinning sync. The clock starts only once the launch
# call has returned and the start event is seen complete: the candidate's work is then queued with
# nothing of ours ahead of it, so module loading, argument packing and any host stall before that point
# never count. A host stall after it only delays the next look, and the end event is queried once more
# before a breach is declared, so the time counted is a lower bound on how long the GPU had the launch
# unfinished. The candidate's timing (candidate_timing) has no deadline: its bytes have just finished
# every test case, and the CPU-time limit (task_worker.CpuBudget) stays its bound, as it stays the
# backstop for everything here.
DEADLINE_ENV = 'TIRX_LAUNCH_DEADLINE_SECONDS'
# Exit codes of a breach, which remote_executor reads together with the deadline's phase line: the
# launch ran past the deadline; or its start event was not reached within it (the GPU never began the
# launch, which no kernel causes: our own work was all that was ahead of it).
DEADLINE_EXCEEDED, DEADLINE_NOT_STARTED = 86, 87
DEADLINE_PHASE = 'kernel_deadline'
# Poll interval: the first look is immediate, then the sleep doubles up to the cap.
POLL_FIRST, POLL_MAX = 0.0002, 0.005

# Set in the sandbox of a timing-only measure (remote_executor.TIMING_ONLY_ENV).
TIMING_ONLY_ENV = 'TIRX_TIMING_ONLY'

# Phase times for the request's record only (remote_executor._sandbox_marks reads the file once the
# process has ended). Nothing here or there decides anything by them.
MARKS = '/work/.kcoral/tirx-marks'


def mark(name):
    """Append this moment to MARKS; nothing happens where that directory does not exist."""
    try:
        fd = os.open(MARKS, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        with os.fdopen(fd, 'w') as handle:
            handle.write(f'{name} {time.monotonic():.4f}\n')
    except Exception:  # never the run's failure, whatever its code has done to this process
        pass


class _QueryFailed(Exception):
    """An event query raised (a CUDA error); the caller's dev.sync() then raises it as before."""


def _complete(event):
    try:
        return bool(event.query())
    except Exception as exc:
        raise _QueryFailed() from exc


def wait_launch(start, end, limit, *, clock=time.monotonic, sleep=time.sleep):
    """Wait for event ``end`` (recorded after the launch; ``start`` before it). Call it once the launch
    call has returned. None when ``end`` completed or a query raised; else (outcome, seconds):
    'exceeded' when ``end`` was still incomplete ``limit`` seconds after ``start`` was first seen
    complete, 'not_started' when ``start`` was still incomplete ``limit`` seconds after the call.
    staged_measure.py and run_kernel.py hold the same copy (test_launch_deadline keeps them equal)."""
    try:
        returned, started, pause = clock(), None, POLL_FIRST
        while True:
            if _complete(end):
                return None
            if started is None and _complete(start):
                started = clock()
            now = clock()
            if started is None and now - returned > limit:
                if _complete(end):
                    return None
                if not _complete(start):
                    return 'not_started', now - returned
                started = clock()
            elif started is not None and now - started > limit:
                if _complete(end):
                    return None
                return 'exceeded', now - started
            sleep(pause)
            pause = min(pause * 2, POLL_MAX)
    except _QueryFailed:
        return None


def deadline_seconds():
    """The per-launch deadline this sandbox was started with (DEADLINE_ENV), or None."""
    text = os.environ.get(DEADLINE_ENV)
    if not text:
        return None
    limit = float(text)
    if not (math.isfinite(limit) and limit > 0):
        raise RuntimeError(f'Invalid {DEADLINE_ENV}: {text!r}')
    return limit


def breach(case, outcome, waited, limit):
    """End the measure at a deadline breach: the phase line remote_executor reads, then the exit code
    (no cleanup: the process exit tears down the CUDA context and the unfinished launch with it)."""
    sys.stderr.write(f'{PHASE} {DEADLINE_PHASE} case={case} outcome={outcome} waited={waited:.3f} '
                     f'limit={limit:g}\n')
    sys.stderr.flush()
    os._exit(DEADLINE_EXCEEDED if outcome == 'exceeded' else DEADLINE_NOT_STARTED)


def launch(executable, args, limit, case, spans):
    """One test launch of the candidate under the deadline ``limit`` (seconds). The events are on
    Torch's current stream, which the launch is put on too (tvm_ffi.use_torch_stream, as gpu_timing
    does; it is the default stream, as without it). Appends the start-to-end milliseconds, an upper bound
    on the launch's GPU time, to ``spans``. Returns once the launch ended; the caller then syncs as before."""
    import torch
    import tvm_ffi
    try:
        stream = torch.cuda.current_stream()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    except Exception:
        executable(*args)  # no CUDA events here (Torch could not set up CUDA): the launch without a deadline
        return
    with tvm_ffi.use_torch_stream(stream):
        start.record(stream)
        executable(*args)
        end.record(stream)
    outcome = wait_launch(start, end, limit)
    if outcome is not None:
        breach(case, *outcome, limit)
    try:
        spans.append(round(start.elapsed_time(end), 4))
    except Exception:
        pass  # a failed launch: the sync that follows raises its error


class Plan:
    """Everything of one measure that is fixed before the GPU: the prepared identity, the seed and
    every case's (name, state, expected), in the oracle's order (timing_only: just the last)."""

    def __init__(self, oracle, prepared, seed, cases, timing_only=False):
        self.oracle, self.prepared, self.seed, self.cases = oracle, prepared, seed, cases
        self.timing_only = timing_only


def plan(oracle_name):
    """The CPU part of task_worker.measure, before ``go``: identity checks against the prepare step,
    the seed, and each case's inputs, float64 expected values and initial buffer state. Touches no GPU."""
    import tvm_tirx as tvm
    from gpu_timing import TIMER_ID
    if os.getuid() != 65534:
        raise RuntimeError('Expected isolated unprivileged worker')
    phase('trusted_plan')
    oracle = importlib.import_module(oracle_name)
    prepared = json.loads((PREPARED / 'prepare.json').read_text())
    report = prepared['identity']
    if (report['compiler_version'] != tvm.__version__ or report['timer_id'] != TIMER_ID
            or report['sha256'] != hashlib.sha256((TRUSTED / 'kernel.py').read_bytes()).hexdigest()):
        raise RuntimeError('Prepared artifacts do not match this evaluation')
    seed = secrets.randbits(32)
    timing_only = os.environ.get(TIMING_ONLY_ENV) == '1'
    cases = list(oracle.cases(seed))[-1 if timing_only else 0:]
    return Plan(oracle, prepared, seed, [(name, *derive_case(oracle, inputs)) for name, inputs in cases], timing_only)


def derive_case(oracle, inputs):
    """(state, expected) of one case, as task_worker.check_cases derives them."""
    expected = oracle.reference(inputs)
    return initial_state(oracle, inputs, expected), expected


def run_cases(oracle, cases, run, device):
    """task_worker.check_cases over cases already derived (Plan.cases): the same candidate run and assess
    per case, in order, stopping at the first failing case. The Torch cross-check runs only on that case,
    before it becomes a verdict: assess compares the candidate with the CPU reference alone, so where the
    references agree every verdict is check_cases's, and where they disagree a failure is still the
    harness's fault (RuntimeError). A passing candidate itself agrees with the CPU reference. Returns
    the last Torch inputs, which the baseline is timed on when asked for: those are uploaded before the
    first case, so Torch sets up CUDA in our phase, never in the candidate's (candidate_run)."""
    reports = []
    dtypes = {name: dtype for name, _, dtype, _ in oracle.BUFFERS}

    def upload(state):
        return [to_torch(state[buffer], device) for buffer in parameter_names(oracle)]

    tensors = upload(cases[-1][1]) if cases else None
    for number, (name, state, expected) in enumerate(cases, 1):
        mark(f'case {number}')
        after = run({buffer: array.copy() for buffer, array in state.items()})
        check = {**oracle.assess(state, after, expected), 'case': name}
        mark('assessed')
        reports.append(check)
        if not check['ok']:
            tensors = upload(state)
            baseline = {**state, **{buffer: from_torch(value, dtypes[buffer])
                                    for buffer, value in oracle.torch_reference(*tensors).items()}}
            trusted = oracle.assess(state, baseline, expected)
            if not trusted['ok']:
                raise RuntimeError(f'Trusted Torch/CPU oracle disagreement in {name}: {trusted}')
            mark('cross_checked')
            check['where'] = failed_where(oracle, state, after, expected)
            return reports, check, tensors
    return reports, None, tensors


def measure(plan):
    """GPU part of task_worker.measure, after ``go``: load, test every case and time the kernel."""
    import tvm_ffi
    import tvm_tirx as tvm
    import tvm_tirx.tirx  # noqa: F401  (task_worker.measure imports it before the GPU too)
    from tvm_tirx.codegen import Executable
    from gpu_timing import samples_ms, Copies, BACKENDS
    oracle, prepared, seed = plan.oracle, plan.prepared, plan.seed
    report = prepared['identity']
    limit = deadline_seconds()
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    if json.loads(json.dumps(target.export(), default=str)) != prepared['target']:
        raise RuntimeError('Compile target differs between the prepare and measure sandboxes')
    dev = tvm.cuda(0)
    phase('candidate_load')
    try:
        executable = Executable(tvm_ffi.load_module(str(PREPARED / 'candidate.so')))
    except Exception as exc:
        failed = load_failure(report, exc)  # NVRTC rejecting the source at the load: compile_error
        if failed is None:
            raise
        return failed
    mark('loaded')
    phase('trusted_setup')
    arrays = [tvm.runtime.empty(shape, dtype, dev) for _, shape, dtype, _ in oracle.BUFFERS]
    args = [a._create_view((math.prod(spec[1]),)) if rank == 1 and len(spec[1]) != 1 else a
            for a, rank, spec in zip(arrays, prepared['candidate_parameter_ranks'], oracle.BUFFERS, strict=True)]
    mark('buffers_ready')

    runs, spans = [0], []
    # The deadline's evidence in every report after the load: the limit and each test launch's span.
    deadline = {} if limit is None else {'launch_deadline_seconds': limit, 'launch_span_ms': spans}

    def run(state):
        try:
            for array, name in zip(arrays, parameter_names(oracle), strict=True):
                array.copyfrom(state[name])
            mark('copied_in')
            runs[0] += 1
            phase('candidate_run', f'case {runs[0]}')
            if limit is None:
                executable(*args)
            else:
                launch(executable, args, limit, runs[0], spans)
            dev.sync()
            mark('launched')
            phase('trusted_check', f'case {runs[0]}')
            after = {name: array.numpy() for array, name in zip(arrays, parameter_names(oracle), strict=True)}
            mark('copied_out')
            return after
        except Exception as exc:
            raise KernelExecutionError(str(exc)) from exc

    try:
        if plan.timing_only:
            [(_, state, _)] = plan.cases
            run(state)
            tensors = [to_torch(state[buffer], 'cuda') for buffer in parameter_names(oracle)]
            reports, failure = [], None
        else:
            reports, failure, tensors = run_cases(oracle, plan.cases, run, 'cuda')
    except KernelExecutionError as exc:
        return {**report, 'numerically_correct': False, 'failure_kind': 'execution',
                'error': str(exc)[-2500:], 'input_seed': seed, **deadline}
    if failure is not None:
        return {**report, 'numerically_correct': False, 'failure_kind': 'correctness', 'case': failure['case'],
                'error': str(failure), 'correctness_cases': reports, 'input_seed': seed, **deadline}
    mark('timing')
    phase('trusted_setup')  # ours: the copies that do not fit are not the kernel's failure
    copies = Copies(args, number=50)
    mark('copies_ready')
    phase('candidate_timing')
    measured = samples_ms(executable, copies, number=50)
    mark('candidate_timed')
    # Ours from here on, timed or not: a crash or a limit reached after the kernel is not the kernel's.
    phase('trusted_timing')
    del copies
    baseline = time_baseline(samples_ms, oracle.torch_reference, tensors)
    if baseline:
        mark('baseline_timed')
    verdict = {'timing_only': True, 'failure_kind': None} if plan.timing_only else {
        'numerically_correct': True, 'correct': True, 'eligible': True, 'failure_kind': None,
        'correctness_cases': reports, 'tolerance': oracle.TOLERANCE}
    return {**report, **verdict, 'input_seed': seed,
            'latency_ms': float(np.median(measured)), **baseline,
            'timing_backends': list(BACKENDS), 'candidate_samples_ms': measured, **deadline}


def planned(oracle_name):
    """``plan`` and its CPU and wall seconds, for the launcher's ready line."""
    started, cpu = time.monotonic(), time.process_time()
    result = plan(oracle_name)
    return result, {'plan_seconds': round(time.monotonic() - started, 3),
                    'plan_cpu_seconds': round(time.process_time() - cpu, 3), 'cases': len(result.cases)}
