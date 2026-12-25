"""Trusted evaluation of a registry oracle task in two sandboxed steps. NOT YET RUN ON A B200.

A task's judge entry is a generated one-line file (its registry shape's ``generated_files``) that
calls ``main('<oracle module>')``. ``prepare`` checks the source contract and compiles without a
GPU; ``measure`` tests and times on it. The oracle module supplies everything task-specific:

- ``TASK_ID``, ``ENTRY``, ``SHAPE`` (reported), ``TOLERANCE`` (reported).
- ``BUFFERS``: ``(name, shape, dtype, role)`` in parameter order, ``role`` one of ``input``
  (must be bit-identical afterwards), ``output`` (prefilled by ``initial_outputs``) or ``inout``
  (given by the case and checked by ``assess``). A kernel parameter may be declared with the
  buffer's shape or flattened to one dimension.
- ``cases(seed)``: ``(name, {buffer: array})`` for every input and inout buffer, finite values.
- ``reference(inputs)``: the expected values ``assess`` takes.
- ``initial_outputs(inputs, expected)``: the prefill of each output buffer, chosen so a skipped
  write cannot leave a valid value.
- ``assess(before, after, expected)``: ``{'ok': bool, ...}`` over every buffer after the kernel.
- ``torch_reference(*tensors)``: given every buffer in BUFFERS order, the new values of the
  output/inout buffers from Torch (without writing its arguments): a second implementation
  cross-checked on every case, and the timing baseline.
- ``numsim_case()``: the CPU-gate NumSim probe case.

The pieces that need no GPU (buffer checks, Torch conversion, the case loop) are plain functions
so CPU tests run them with a stand-in kernel.
"""
import contextlib
import ctypes
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import sys

import numpy as np

TRUSTED = Path('/opt/trusted')
# Written by the prepare step; mounted read-only for the measure step.
ARTIFACTS = Path('/work/artifacts')
PREPARED = Path('/opt/artifacts')
DTYPES = ('bfloat16', 'float32', 'uint8', 'int32')


class KernelExecutionError(Exception):
    """The candidate failed while running; its message is candidate feedback."""


def parameter_names(oracle):
    return tuple(name for name, *_ in oracle.BUFFERS)


def accepted_shapes(shape):
    return [list(shape), [math.prod(shape)]]


def check_parameters(oracle, params):
    """The candidate's declared buffers against BUFFERS; returns each parameter's rank. The CPU checks ask the same of the
    task's kernel (harness_check.check_declared)."""
    if len(params) != len(oracle.BUFFERS):
        raise ValueError(f'{oracle.ENTRY} requires {len(oracle.BUFFERS)} buffers {parameter_names(oracle)}')
    ranks = []
    for param, (name, shape, dtype, _) in zip(params, oracle.BUFFERS, strict=True):
        declared = [int(v) for v in param.shape]
        if str(param.dtype) != dtype or declared not in accepted_shapes(shape):
            accepted = ' or '.join(str(one) for one in accepted_shapes(shape)[:min(len(shape), 2)])
            raise ValueError(f'{name} must be {dtype} of shape {accepted}; this kernel declares {param.dtype} of shape {declared}')
        ranks.append(len(declared))
    return ranks


# The bits an output element holds before the launch where its oracle put NaN: a NaN that no computation gives. NumSim and
# NumPy compute 0x7fc0, 0xffc0 and 0x7fff in BF16 (0x7e00, 0xfe00 and 0x7fff in FP16; 0x7fc00000, 0xffc00000 and 0x7fffffff
# in FP32), so an element that still has these bits was not written, or got its value from one that was not.
UNWRITTEN = {'bfloat16': 0x7fe5, 'float16': 0x7f25, 'float32': 0x7fe5a5a5}


def mark_unwritten(oracle, name, array):
    """The array of an output or inout buffer with UNWRITTEN in place of NumPy's NaN; its other NaNs, the random padding
    of a state buffer, stay. An OUT buffer of bytes is taken as the arrays that its oracle's split() reads in it."""
    marked = np.ascontiguousarray(array).copy()
    for part in oracle.split(marked) if name == 'OUT' and hasattr(oracle, 'split') else [marked]:
        code = UNWRITTEN.get(str(part.dtype))
        if code is not None:
            bits = part.view(f'uint{8 * part.itemsize}')
            bits[bits == np.full(1, np.nan, part.dtype).view(bits.dtype)] = code
    return marked


def initial_state(oracle, inputs, expected):
    """Every buffer's contents before the kernel runs, in BUFFERS order and dtype."""
    state = {**inputs, **oracle.initial_outputs(inputs, expected)}
    for name, shape, dtype, role in oracle.BUFFERS:
        array = state.get(name)
        if array is None or tuple(array.shape) != tuple(shape) or str(array.dtype) != dtype:
            raise RuntimeError(f'Trusted case is missing or malformed for buffer {name}')
        if role != 'input':
            state[name] = mark_unwritten(oracle, name, array)
    if set(state) != set(parameter_names(oracle)):
        raise RuntimeError('Trusted case has buffers outside BUFFERS')
    return {name: np.ascontiguousarray(state[name]) for name in parameter_names(oracle)}


def to_torch(array, device):
    import torch
    if str(array.dtype) == 'bfloat16':
        return torch.from_numpy(array.view(np.int16).copy()).view(torch.bfloat16).to(device)
    return torch.from_numpy(array.copy()).to(device)


def from_torch(tensor, dtype):
    import torch
    if dtype == 'bfloat16':
        import ml_dtypes
        return tensor.detach().view(torch.int16).cpu().numpy().view(ml_dtypes.bfloat16)
    return tensor.detach().cpu().numpy().astype(dtype)


def check_cases(oracle, seed, run, device):
    """Run every case through `run(state) -> state after`, cross-checking Torch first.

    Returns (reports, failure, last torch tensors); failure is None or the failing case's report.
    A Torch/CPU oracle disagreement is a trusted-harness fault, never a candidate verdict.
    """
    reports, tensors = [], None
    dtypes = {name: dtype for name, _, dtype, _ in oracle.BUFFERS}
    for name, inputs in oracle.cases(seed):
        expected = oracle.reference(inputs)
        state = initial_state(oracle, inputs, expected)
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
            from public_case import failed_where  # beside this file in the trusted directory
            check['where'] = failed_where(oracle, state, after, expected)
            return reports, check, tensors
    return reports, None, tensors


def identity(oracle, oracle_name, source):
    from gpu_timing import TIMER_ID
    import tvm_tirx as tvm
    return {'task_id': oracle.TASK_ID, 'sha256': hashlib.sha256(source).hexdigest(),
            'reference_sha256': hashlib.sha256((TRUSTED / f'{oracle_name}.py').read_bytes()).hexdigest(),
            'compiled': False, 'numerically_correct': None, 'correct': False, 'eligible': False,
            'instruction_policy': 'unrestricted', 'timer_id': TIMER_ID, 'compiler_version': tvm.__version__,
            'shape': oracle.SHAPE, 'buffers': [[n, list(s), d, r] for n, s, d, r in oracle.BUFFERS],
            'arch': 'sm_100a', 'baseline': 'Torch reference; correctness independently checked on CPU'}


# A failure that names the build environment, not the kernel (a copy of cpu_gate.ENVIRONMENT_ERRORS,
# which test_device_compile keeps equal): CUDA headers, the CUDA toolkit, a missing tool or package,
# or NVRTC itself failing without a source diagnostic.
ENVIRONMENT_ERRORS = re.compile(
    r'Cannot find CUDA (?:headers|path)|cuda-bindings. package is not available'
    r'|Failed to (?:create NVRTC program|get (?:CUBIN|PTX)(?: size)?)'
    r'|NVRTC compilation failed(?: \(couldn.t get log\))?: (?:\S*NVRTC_ERROR|-?\d)'
    r'|NVRTC_ERROR_(?:OUT_OF_MEMORY|PROGRAM_CREATION_FAILURE|BUILTIN_OPERATION_FAILURE|INTERNAL_ERROR)'
    r'|cannot open source file|catastrophic error|nvcc: (?:not found|command not found)'
    r'|No such file or directory|Permission denied|out of memory|Cannot allocate memory'
    r'|empty result is generated'
    # A failed allocation, only as a line of its own: a real compile error may quote these words.
    r'|(?m:^(?:InternalError: )?std::bad_alloc$|^memory allocation of \d+ bytes failed$)',
    re.IGNORECASE)


# A line of an NVRTC log that states an error (not a warning or a remark).
NVRTC_ERROR_LINE = re.compile(r': (?:catastrophic )?error\b|errors? detected')


def nvrtc_errors_first(text):
    """An NVRTC failure's text with its error lines first: its "NVRTC compilation failed" line, the
    error lines, a blank line, then the whole text (a copy of harness_check.nvrtc_errors_first, which
    the CPU gate's compile_error carries). Any other text is returned unchanged."""
    lines = text.splitlines()
    head = next((line for line in lines if line.startswith('NVRTC compilation failed')), None)
    errors = [line for line in lines if NVRTC_ERROR_LINE.search(line)]
    return '\n'.join([head, *errors, '', text]) if head and errors else text


def nvrtc_failure(exc):
    """'kernel' when this exception is NVRTC rejecting the kernel's generated source, 'environment' when
    it is NVRTC failing for the build environment (ENVIRONMENT_ERRORS), else None."""
    text = str(exc)
    if ENVIRONMENT_ERRORS.search(text) and re.search(r'NVRTC|CUDA|nvcc', text):
        return 'environment'
    return 'kernel' if 'NVRTC compilation failed' in text else None


def compile_device_source(executable):
    """Compile each CUDA module tvm.compile left as raw source, as the measure step's load does
    (harness_check.compile_device_source, which the CPU gate runs, does the same).

    A tvm.compile whose CUDA code generation runs NVRTC (image v12p's, in this sandbox too) leaves
    compiled modules, and this has nothing to do. One that does not returns a fallback module that keeps
    the generated source and the resolved backend_config, and the GPU worker compiles them when it loads
    the library (CUDAModuleCreateImpl -> tvm_callback_cuda_compile). This runs that same callback on the
    same source and configuration; the result is discarded."""
    import tvm_ffi
    for module in executable.mod.imports:
        if module.kind != 'cuda':
            continue
        code, fmt, _ = module.get_function('__tvm_cuda_binary')()
        if str(fmt) != 'cuda':
            continue  # already compiled
        tvm_ffi.get_global_func('tvm_callback_cuda_compile')(bytes(code).decode(), module.inspect_source('backend_config'))


# NVRTC failed for the build environment, not the kernel: an ungraded candidate (performance_reward.INVALID
# leaves it out), so the episode goes on. The model reads core.tool_result's generic not-graded text.
ENVIRONMENT_FAILURE = 'compile_environment_error'


def nvrtc_report(report, exc):
    """The report of a build that NVRTC failed: the kernel's compile_error (its errors first) when NVRTC
    rejected the source, ENVIRONMENT_FAILURE (ungraded) when it failed for the environment."""
    if nvrtc_failure(exc) == 'environment':
        return {**report, 'compiled': False, 'failure_kind': ENVIRONMENT_FAILURE, 'error': str(exc)[-2500:]}
    return {**report, 'compiled': False, 'failure_kind': 'compile_error', 'error': nvrtc_errors_first(str(exc))[:4000]}


def load_failure(report, exc):
    """The measure step's report when NVRTC failed while loading the prepared library (one exported with
    uncompiled CUDA source): as prepare would have reported it (nvrtc_report). None for any other
    failure, which the caller raises."""
    return nvrtc_report(report, exc) if nvrtc_failure(exc) else None


def prepare(oracle_name):
    """CPU sandbox without a GPU: source contract, compile for sm_100a (tvm.compile, then the NVRTC
    compile of the measure step's load), export the library.

    NVRTC rejecting the generated source, in tvm.compile or in compile_device_source, is the kernel's
    compile_error with the CPU gate's wording (harness_check.compile_kernel: errors first). NVRTC
    failing for the build environment (ENVIRONMENT_ERRORS) is not the kernel's: inside tvm.compile there
    is no library, and the candidate is ungraded (ENVIRONMENT_FAILURE; the episode goes on); in
    compile_device_source the library is exported as before and the GPU load decides, the report
    recording the failure."""
    import tvm_tirx as tvm
    import tvm_tirx.tirx
    from factory_contract import library_violations, load_kernel, module_violations, validate
    if os.getuid() != 65534:
        raise RuntimeError('Expected isolated unprivileged worker')
    oracle = importlib.import_module(oracle_name)
    source = (TRUSTED / 'kernel.py').read_bytes()
    report = identity(oracle, oracle_name, source)
    try:
        validate(source.decode(), entry=oracle.ENTRY, parameters=parameter_names(oracle))
    except (ValueError, SyntaxError) as exc:
        return {**report, 'failure_kind': 'source_contract', 'error': str(exc)[-2500:]}
    try:
        fn = load_kernel(str(TRUSTED / 'kernel.py'), entry=oracle.ENTRY, parameters=parameter_names(oracle))
        ranks = check_parameters(oracle, fn.params)
    except Exception as exc:
        return {**report, 'failure_kind': 'compile_error', 'error': str(exc)[-2500:]}
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    try:
        executable = tvm.compile(tvm.IRModule({'main': fn}), target=target)
    except Exception as exc:
        if nvrtc_failure(exc):
            return nvrtc_report(report, exc)
        return {**report, 'failure_kind': 'compile_error', 'error': str(exc)[-2500:]}
    # Before the CUDA compile, which runs the compiler the backend_config names.
    refused = module_violations(executable)
    if refused:
        return {**report, 'failure_kind': 'source_contract', 'error': '\n'.join(refused)[-2500:]}
    try:
        compile_device_source(executable)
    except (MemoryError, OSError, RecursionError) as exc:
        report['device_compile_unchecked'] = f'{type(exc).__name__}: {exc}'[-2500:]
    except Exception as exc:
        if nvrtc_failure(exc) == 'kernel':
            return nvrtc_report(report, exc)
        report['device_compile_unchecked'] = str(exc)[-2500:]
    ARTIFACTS.mkdir()
    executable.export_library(str(ARTIFACTS / 'candidate.so'))
    refused = library_violations(ARTIFACTS / 'candidate.so')
    if refused:
        shutil.rmtree(ARTIFACTS)
        return {**report, 'failure_kind': 'source_contract', 'error': '\n'.join(refused)[-2500:]}
    cuda = '\n'.join(m.inspect_source() for m in executable.mod.imports if m.kind == 'cuda')
    report.update(compiled=True, generated_code={'candidate_cuda': cuda})
    (ARTIFACTS / 'prepare.json').write_text(json.dumps({'identity': report,
        'target': json.loads(json.dumps(target.export(), default=str)), 'candidate_parameter_ranks': ranks}))
    return {'prepared': True}


# Phase lines (stderr) around the candidate's code in the measure step: a crash by signal (a host-side
# write through a GPU pointer, say) then names the code that ran. remote_executor._measure_envelope
# reads and removes them, so the report and stderr are what they were without them.
PHASE = 'tirx-measure-phase'
# Seconds between the measure's whole CPU cap (the hard RLIMIT_CPU) and the soft limit of our own
# phases, so that cap stops a measure with SIGXCPU (gpu_worker_cpu_limit) rather than SIGKILL.
TRUSTED_CPU_MARGIN = 5


class CpuBudget:
    """The measure's CPU-time limit, split by phase (remote_executor._sandbox_launch sets both ends).

    The sandbox starts the measure with RLIMIT_CPU soft at the kernel's budget (90 s) and hard at the
    whole measure's cap, below its wall budget. In the candidate_* phases the soft limit allows the
    kernel's budget less what earlier candidate phases used, so a kernel that never finishes is still
    stopped by SIGXCPU in its own phase with mostly user time (kcoral_evaluator.hang_phase). In our own
    phases it is the cap: their CPU time, most of it system time spent in the NVIDIA driver when the
    judge GPU is slow to set up a context or allocate (v12 kills: ~2 s user and 88-210 s system,
    starting at the first CUDA allocation), no longer ends the measure at the kernel's budget; the
    wall budget does. A sandbox whose hard limit leaves no room above the soft one (an older
    executor, a large compile, a client-raised budget) keeps the single limit, untouched."""

    def __init__(self):
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        self.hard, self.kernel, self.trusted = hard, soft, hard - TRUSTED_CPU_MARGIN
        self.enabled = resource.RLIM_INFINITY not in (soft, hard) and self.trusted > soft
        self.spent, self.entered = 0.0, None  # kernel-phase CPU so far; CPU at the current one's start

    @staticmethod
    def used():
        """CPU seconds of every thread of this process: what RLIMIT_CPU counts."""
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return usage.ru_utime + usage.ru_stime

    def enter(self, name):
        if not self.enabled:
            return
        import resource
        now = self.used()
        if self.entered is not None:
            self.spent += now - self.entered
            self.entered = None
        soft = self.trusted
        if name.startswith('candidate_'):
            self.entered = now
            soft = min(soft, math.ceil(now + self.kernel - self.spent))
        resource.setrlimit(resource.RLIMIT_CPU, (soft, self.hard))


_budget = None


def phase(name, detail=''):
    """Mark the start of a phase of the measure step: candidate_* while the candidate's code runs,
    trusted_* while ours does. Moves the CPU-time limit to the phase's budget (CpuBudget)."""
    global _budget
    if _budget is None:
        _budget = CpuBudget()
    # The line first: a limit already reached is then reported in the phase that reached it.
    sys.stderr.write(f'{PHASE} {name} {detail}'.rstrip() + '\n')
    sys.stderr.flush()
    _budget.enter(name)


# Set in the measure's sandbox to time the task's Torch reference too, after the kernel (remote_executor
# TIME_BASELINE_ENV). For calibration only: evaluations report no baseline_ms, and what they show the model of
# PyTorch's time is stored (baseline-times.json).
TIME_BASELINE_ENV = 'TIRX_TIME_BASELINE'


def time_baseline(samples_ms, function, args):
    """The report's baseline fields, or none when the request did not ask for them."""
    if os.environ.get(TIME_BASELINE_ENV) != '1':
        return {}
    timing = samples_ms(function, args, number=50)
    return {'baseline_ms': float(np.median(timing)), 'baseline_samples_ms': timing}


def measure(oracle_name):
    """GPU sandbox: load the prepared library, test every case and time it."""
    import tvm_ffi
    import tvm_tirx as tvm
    import tvm_tirx.tirx
    from tvm_tirx.codegen import Executable
    from gpu_timing import samples_ms, Copies, TIMER_ID, BACKENDS
    if os.getuid() != 65534:
        raise RuntimeError('Expected isolated unprivileged worker')
    oracle = importlib.import_module(oracle_name)
    prepared = json.loads((PREPARED / 'prepare.json').read_text())
    report = prepared['identity']
    if (report['compiler_version'] != tvm.__version__ or report['timer_id'] != TIMER_ID
            or report['sha256'] != hashlib.sha256((TRUSTED / 'kernel.py').read_bytes()).hexdigest()):
        raise RuntimeError('Prepared artifacts do not match this evaluation')
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    if json.loads(json.dumps(target.export(), default=str)) != prepared['target']:
        raise RuntimeError('Compile target differs between the prepare and measure sandboxes')
    dev = tvm.cuda(0)
    phase('candidate_load')
    try:
        executable = Executable(tvm_ffi.load_module(str(PREPARED / 'candidate.so')))
    except Exception as exc:
        failed = load_failure(report, exc)
        if failed is None:
            raise
        return failed
    phase('trusted_setup')
    arrays = [tvm.runtime.empty(shape, dtype, dev) for _, shape, dtype, _ in oracle.BUFFERS]
    args = [a._create_view((math.prod(spec[1]),)) if rank == 1 and len(spec[1]) != 1 else a
            for a, rank, spec in zip(arrays, prepared['candidate_parameter_ranks'], oracle.BUFFERS, strict=True)]
    seed = secrets.randbits(32)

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
        reports, failure, tensors = check_cases(oracle, seed, run, 'cuda')
    except KernelExecutionError as exc:
        return {**report, 'numerically_correct': False, 'failure_kind': 'execution',
                'error': str(exc)[-2500:], 'input_seed': seed}
    if failure is not None:
        return {**report, 'numerically_correct': False, 'failure_kind': 'correctness', 'case': failure['case'],
                'error': str(failure), 'correctness_cases': reports, 'input_seed': seed}
    phase('trusted_setup')  # ours: the copies that do not fit are not the kernel's failure
    copies = Copies(args, number=50)
    phase('candidate_timing')
    measured = samples_ms(executable, copies, number=50)
    # Ours from here on, timed or not: a crash or a limit reached after the kernel is not the kernel's.
    phase('trusted_timing')
    del copies
    baseline = time_baseline(samples_ms, oracle.torch_reference, tensors)
    return {**report, 'numerically_correct': True, 'correct': True, 'eligible': True, 'failure_kind': None,
            'correctness_cases': reports, 'input_seed': seed, 'tolerance': oracle.TOLERANCE,
            'latency_ms': float(np.median(measured)), **baseline,
            'timing_backends': list(BACKENDS), 'candidate_samples_ms': measured}


@contextlib.contextmanager
def kernel_output_to_stderr():
    """fd 1 pointed at stderr while entered: the prepare step loads, traces and compiles the candidate, whose
    own output (a print while tracing) would otherwise precede the step's report on stdout, which the caller
    parses whole."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        ctypes.CDLL(None).fflush(None)  # what C code printed, which would come out when the process ends
        os.dup2(saved, 1)
        os.close(saved)


def keep_stdout():
    """This process's stdout as a new sys.stdout's file, for the step's report. fd 1 goes to /dev/null to the end of the
    process, so what a library prints from C, also as it is unloaded, mixes neither with the report nor with stderr, where
    the phase lines and the CUDA errors are read."""
    sys.stdout.flush()
    own = os.fdopen(os.dup(1), 'w')
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    os.close(null)
    return own


def main(oracle_name, step=None):
    step = step or sys.argv[1]
    if step == 'prepare':
        with kernel_output_to_stderr():
            return prepare(oracle_name)
    if step == 'measure':
        own = keep_stdout()
        report = measure(oracle_name)
        sys.stdout.flush()
        sys.stdout = own  # the entry prints the report
        return report
    raise ValueError('Unknown evaluation step')
