"""A registry task's measure step in two stages, so its CPU work runs before the GPU lease.

task_worker.measure derives every test case under the lease: the secret seed, ``oracle.cases``,
the float64 ``oracle.reference`` and the output prefill. That work needs no GPU and is most of the
lease hold (2026-12-13 judge-wait analysis: kernels ran ~0.05 s of a ~20 s hold; the reference is
0.1-27 s per case on a CPU node, ``assess`` 0.04-0.33 s). Here ``plan`` does it in the measure
sandbox while measure_launcher.py waits for ``go`` (remote_executor.prepare_measure is cpu_only),
and ``measure`` does the rest after ``go``, exactly as task_worker.measure does it after deriving
each case: the same loop (Torch cross-check, candidate run, ``assess``, stop at the first failing
case), the same phase lines, report and timing. The verdict and the report are task_worker.measure's
for the same seed.

This file runs on the judge only: the client uploads it with the launcher, never in our build or a
model's sandbox. It imports task_worker for every helper, so the two cannot drift apart.
"""
import hashlib
import importlib
import json
import math
import os
import secrets
import time

import numpy as np

from task_worker import (PREPARED, TRUSTED, KernelExecutionError, from_torch, initial_state, load_failure,
                         parameter_names, phase, to_torch)


class Plan:
    """Everything of one measure that is fixed before the GPU: the prepared identity, the seed and
    every case's (name, state, expected), in the oracle's order."""

    def __init__(self, oracle, prepared, seed, cases):
        self.oracle, self.prepared, self.seed, self.cases = oracle, prepared, seed, cases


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
    return Plan(oracle, prepared, seed, [(name, *derive_case(oracle, inputs)) for name, inputs in oracle.cases(seed)])


def derive_case(oracle, inputs):
    """(state, expected) of one case, as task_worker.check_cases derives them."""
    expected = oracle.reference(inputs)
    return initial_state(oracle, inputs, expected), expected


def run_cases(oracle, cases, run, device):
    """task_worker.check_cases over cases already derived (Plan.cases): the same Torch cross-check,
    candidate run and assess per case, in order, stopping at the first failing case."""
    reports, tensors = [], None
    dtypes = {name: dtype for name, _, dtype, _ in oracle.BUFFERS}
    for name, state, expected in cases:
        tensors = [to_torch(state[buffer], device) for buffer in parameter_names(oracle)]
        baseline = {**state, **{buffer: from_torch(value, dtypes[buffer])
                                for buffer, value in oracle.torch_reference(*tensors).items()}}
        check = oracle.assess(state, baseline, expected)
        if not check['ok']:
            raise RuntimeError(f'Trusted Torch/CPU oracle disagreement in {name}: {check}')
        after = run({buffer: array.copy() for buffer, array in state.items()})
        check = {**oracle.assess(state, after, expected), 'case': name}
        reports.append(check)
        if not check['ok']:
            return reports, check, tensors
    return reports, None, tensors


def measure(plan):
    """GPU part of task_worker.measure, after ``go``: load, test every case and time against Torch."""
    import tvm_ffi
    import tvm_tirx as tvm
    import tvm_tirx.tirx  # noqa: F401  (task_worker.measure imports it before the GPU too)
    from tvm_tirx.codegen import Executable
    from gpu_timing import samples_ms, BACKENDS
    oracle, prepared, seed = plan.oracle, plan.prepared, plan.seed
    report = prepared['identity']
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
    phase('trusted_setup')
    arrays = [tvm.runtime.empty(shape, dtype, dev) for _, shape, dtype, _ in oracle.BUFFERS]
    args = [a._create_view((math.prod(spec[1]),)) if rank == 1 and len(spec[1]) != 1 else a
            for a, rank, spec in zip(arrays, prepared['candidate_parameter_ranks'], oracle.BUFFERS, strict=True)]

    runs = [0]

    def run(state):
        try:
            for array, name in zip(arrays, parameter_names(oracle), strict=True):
                array.copyfrom(state[name])
            runs[0] += 1
            phase('candidate_run', f'case {runs[0]}')
            executable(*args)
            dev.sync()
            phase('trusted_check', f'case {runs[0]}')
            return {name: array.numpy() for array, name in zip(arrays, parameter_names(oracle), strict=True)}
        except Exception as exc:
            raise KernelExecutionError(str(exc)) from exc

    try:
        reports, failure, tensors = run_cases(oracle, plan.cases, run, 'cuda')
    except KernelExecutionError as exc:
        return {**report, 'numerically_correct': False, 'failure_kind': 'execution',
                'error': str(exc)[-2500:], 'input_seed': seed}
    if failure is not None:
        return {**report, 'numerically_correct': False, 'failure_kind': 'correctness', 'case': failure['case'],
                'error': str(failure), 'correctness_cases': reports, 'input_seed': seed}
    phase('candidate_timing')
    measured = samples_ms(executable, args, number=50)
    phase('trusted_timing')
    timing = samples_ms(oracle.torch_reference, tensors, number=50)
    return {**report, 'numerically_correct': True, 'correct': True, 'eligible': True, 'failure_kind': None,
            'correctness_cases': reports, 'input_seed': seed, 'tolerance': oracle.TOLERANCE,
            'latency_ms': float(np.median(measured)), 'baseline_ms': float(np.median(timing)),
            'timing_backends': list(BACKENDS), 'candidate_samples_ms': measured, 'baseline_samples_ms': timing}


def planned(oracle_name):
    """``plan`` and its CPU and wall seconds, for the launcher's ready line."""
    started, cpu = time.monotonic(), time.process_time()
    result = plan(oracle_name)
    return result, {'plan_seconds': round(time.monotonic() - started, 3),
                    'plan_cpu_seconds': round(time.process_time() - cpu, 3), 'cases': len(result.cases)}
