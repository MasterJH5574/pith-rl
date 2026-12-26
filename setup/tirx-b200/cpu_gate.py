"""Trusted preflight in its own CPU-only container, never the model workspace."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import hashlib
import re
import signal
import sys
import tempfile
import time
import traceback
import harness_check
from harness_check import bound_result, check, compile_check

# Output is bounded by construction (harness_check.bound_result): the worker captures at most
# 1,000,000 bytes of the gate's stdout and 16,000 of its stderr, and more is an infrastructure error.
CHECK_BUDGET = 96 * 1024
OUTPUT_BUDGET = 600_000
STDERR_TAIL = 8192


@contextmanager
def stderr_tail(limit=STDERR_TAIL):
    """Send the checkers' stderr (Python and native, fd 2) to a file; re-emit only its last bytes."""
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile() as sink:
        os.dup2(sink.fileno(), 2)
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            size = sink.seek(0, 2)
            sink.seek(max(0, size - limit))
            if size > limit:
                os.write(2, f'[cpu_gate: {size - limit} earlier stderr bytes dropped]\n'.encode())
            os.write(2, sink.read())


def bounded(checks):
    """Every check fits CHECK_BUDGET (and all of them OUTPUT_BUDGET); verdicts are unchanged."""
    out = {name: bound_result(item, CHECK_BUDGET) for name, item in checks.items()}
    if len(json.dumps(out, separators=(',', ':'), default=str)) > OUTPUT_BUDGET:
        out = {name: bound_result(item, OUTPUT_BUDGET // (4 * len(checks))) for name, item in checks.items()}
    return out


# Signals of a native crash (an abort, e.g. std::terminate in TVM, or a fault). Any other signal (an
# out-of-memory or CPU-time kill) ends the gate as before.
CRASH_SIGNALS = (signal.SIGABRT, signal.SIGSEGV, signal.SIGBUS, signal.SIGFPE, signal.SIGILL)


class ChildKilled(Exception):
    """A forked step of the gate ended by a signal that is not diagnosed here."""
    def __init__(self, signum):
        super().__init__(f'CPU gate step killed by signal {signum}')
        self.signum = signum


def in_child(fn, *args):
    """(fn(*args), None) computed in a forked child (its result sent back as JSON), or (None, signal)
    when a signal ended the child. An exception in fn is raised here. Native code that aborts the
    process (TVM throwing inside a noexcept visitor ends in std::terminate) then ends only the child."""
    read, write = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        os.close(read)
        code = 0
        try:
            payload = {'value': fn(*args)}
        except BaseException:
            payload, code = {'exception': traceback.format_exc()}, 1
        try:
            with os.fdopen(write, 'wb') as sink:
                sink.write(json.dumps(payload, separators=(',', ':'), default=str).encode())
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
    os.close(write)
    with os.fdopen(read, 'rb') as source:
        data = source.read()
    _, status = os.waitpid(pid, 0)
    if os.WIFSIGNALED(status):
        return None, os.WTERMSIG(status)
    payload = json.loads(data)
    if 'exception' in payload:
        raise RuntimeError('CPU gate step failed:\n' + payload['exception'].rstrip())
    return payload['value'], None


def definite_fault(result):
    """A check result that already decides the candidate's verdict: the source contract or the trace
    failing (the same for both checks, which load the kernel alike), or error-level checker findings.
    A review-level finding, an unsupported or failed analysis and a clean result do not."""
    kind = result.get('failure_kind')
    return kind in ('source_contract', 'trace_error') or (
        kind == 'checker_findings' and (result.get('report') or {}).get('verdict') == 'error')


# The process's stderr outside stderr_tail (main), for marks that a killed gate leaves behind; None without a gate.
MARKS = None


def started(tool):
    """Record that a check starts, as a timing mark of the gate's command (checked_evaluator.split_gate_timing): the
    last one names the check that a gate stopped by its time or memory limit was running."""
    if MARKS is not None:
        os.write(MARKS, f'tirx-gate-timing {tool}_start {time.time()}\n'.encode())


def mark_place():
    """Leave the place of the running check (harness_check.place) as another mark (checked_evaluator.split_gate_place): in
    the process that outlives the checks, before the gate's limit and when the checks' process was killed."""
    where = harness_check.PLACE is not None and harness_check.place()
    if where and MARKS is not None:
        os.write(MARKS, f'tirx-gate-place {where["check"]} {where["said"]}\n'.encode())


def checks_and_diagnosis(path):
    # racecheck first: most rejected candidates fail it, and its definite fault (definite_fault) is the
    # verdict whatever synccheck would report, so synccheck is not run and its result is absent. Any
    # other racecheck result is followed by synccheck, as before; a clean kernel always gets both.
    started('racecheck')
    race = check(path, 'racecheck')
    if definite_fault(race):
        return bounded({'racecheck': race})
    started('synccheck')
    checks = {'synccheck': check(path, 'synccheck'), 'racecheck': race}
    blocked = [c for c in checks.values() if c.get('failure_kind') in ('checker_unsupported', 'checker_execution')]
    if blocked and not any(c.get('failure_kind') in ('compile_error','checker_findings','trace_error','source_contract')
                           for c in checks.values()):
        # A coverage gap does not make a kernel invalid. Look for an
        # independent compiler diagnosis on precisely the same immutable bytes.
        started('dump')
        compiled = check(path, 'dump')
        for c in blocked:
            if c['source_sha256'] != compiled['source_sha256']:
                raise RuntimeError('Compiler/checker identity mismatch')
            c['compile_diagnostic'] = {k: compiled[k] for k in
                ('source_sha256','status','stage','failure_kind','error','compiler','compiler_output') if k in compiled}
            if compiler_diagnosis(compiled):
                c.update(status='failed', stage='compile', failure_kind='compile_error',
                         error=compiled['error'])
    return bounded(checks)


# A compile failure that names the build environment, not the kernel: CUDA headers, the CUDA
# toolkit, a missing tool or package, or NVRTC itself failing without a source diagnostic. The GPU
# evaluation's own prepare step may well succeed, so such a failure is never the kernel's error.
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


def compiler_diagnosis(compiled):
    """Only a verified compiler diagnosis is promoted: the kernel failing to build for the GPU
    (harness_check.TVMCompileError: tvm.compile, or NVRTC on the CUDA source tvm.compile left
    uncompiled in this CPU sandbox; the GPU evaluation runs the same tvm.compile in its prepare step
    and the same NVRTC compile when its measure step loads the library), or the CUDA codegen
    diagnostic below. A failure naming the build environment (ENVIRONMENT_ERRORS), an unknown tool
    crash, a failure after the build (the dump's dump_module and its nvcc), or a successful build
    establishes nothing about a non-clean synchronization/race check. It is read from the compiler's own output
    (compiler_output) where the error is only what that says about errors."""
    error = compiled.get('compiler_output') or compiled.get('error') or ''
    return (compiled.get('failure_kind') == 'compile_error' and not ENVIRONMENT_ERRORS.search(error) and (
        compiled.get('compiler') == 'tvm'
        or bool(re.fullmatch(r'Unknown threadscope [\w.]+', error)
                and 'thread_storage_scope.h' in compiled.get('traceback', ''))))


def preflight(path):
    """synccheck and racecheck (with the compile diagnosis of a blocked check) in a forked child. When
    a native crash ends that child, the kernel is loaded and compiled in another child exactly as the
    GPU evaluation's prepare step does (harness_check.compile_check: load_kernel and tvm.compile,
    nothing else): a compiler diagnosis, or that load and compile crashing on these bytes, is the
    kernel's compile error. Otherwise the crash ends the gate as before."""
    quiet = harness_check.say_place_before('TIRX_GATE_LIMIT', mark_place)
    try:
        checks, signum = in_child(checks_and_diagnosis, path)
    finally:
        quiet()
    if signum is not None:
        mark_place()
    if signum is None:
        return checks
    if signum not in CRASH_SIGNALS:
        raise ChildKilled(signum)
    compiled, compile_signum = in_child(compile_check, path)
    if compile_signum is None and compiler_diagnosis(compiled):
        said = {k: compiled[k] for k in ('error', 'compiler_output') if k in compiled}
    elif compile_signum in CRASH_SIGNALS:
        said = {'error': f'Loading and compiling the kernel for sm_100a as the GPU evaluation does (tvm.compile) '
                         f'crashed (signal {compile_signum}), as the CPU checks did (signal {signum}): no kernel '
                         'binary can be built from these bytes.'}
    else:
        raise ChildKilled(signum)
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {name: {'source_sha256': sha, 'tool': name, 'status': 'failed', 'stage': 'compile',
                   'failure_kind': 'compile_error', **said, 'checker_crash_signal': signum}
            for name in ('synccheck', 'racecheck')}


def main(path=Path('/workspace/kernel.py'), stdin=sys.stdin, stdout=None):
    """Write the bounded JSON result, and only it, to stdout (default: the process's fd 1).

    While the checks run, fd 1 joins fd 2 in stderr_tail's sink: anything the candidate's Python,
    native code or a child process prints is kept only as part of the bounded stderr tail, so it can
    neither overflow the worker's stdout capture nor corrupt the JSON. An exception that escapes the
    checks is printed there too, within the tail, and the gate exits 1 as an uncaught one would."""
    global MARKS
    path.write_text(stdin.read())
    sys.stdout.flush()
    result = os.dup(1)
    MARKS = os.dup(2)
    harness_check.keep_place()
    failed = False
    try:
        with stderr_tail():
            os.dup2(2, 1)
            try:
                text = json.dumps(bounded(preflight(path)), separators=(',', ':'), default=str)
            except ChildKilled as killed:
                failed = killed.signum
                print(f'cpu_gate: {killed}', file=sys.stderr)
            except BaseException:
                failed = True
                traceback.print_exc()
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(result, 1)
        if failed is not False and failed is not True:
            # The checks' process ended by a signal it would also have ended the gate with.
            if failed not in (signal.SIGKILL, signal.SIGSTOP):
                signal.signal(failed, signal.SIG_DFL)
            os.kill(os.getpid(), failed)
        if failed:
            raise SystemExit(1)
        if stdout is None:
            data = (text + '\n').encode()
            while data:
                data = data[os.write(result, data):]
        else:
            print(text, file=stdout)
    finally:
        os.close(result)
        os.close(MARKS)
        MARKS = None


# The gate is evaluate's own step: the controller runs `python /opt/cpu_gate.py --gate` in a sandbox
# of its own (enroot_worker.GATE_COMMAND, checked_evaluator), whose /workspace/kernel.py it writes
# from stdin. The same file is in every sandbox image, so any other invocation (a model's
# `python /opt/cpu_gate.py --help`, or no arguments with nothing on stdin, which used to empty the
# model's own kernel.py) is refused before anything is read or written.
GATE_FLAG = '--gate'
REFUSAL = ('cpu_gate.py: this is the CPU gate that evaluate runs in a sandbox of its own, not a command for '
           'this workspace; nothing was read or written. To run the same CPU checks on a file, use '
           'python /opt/harness_check.py synccheck FILE or python /opt/harness_check.py racecheck FILE.')


def script(argv, run=main):
    """The command line's exit: the gate only for exactly GATE_FLAG, else the refusal (exit 2)."""
    if argv != [GATE_FLAG]:
        print(REFUSAL, file=sys.stderr)
        return 2
    run()
    return 0


if __name__ == '__main__':
    sys.exit(script(sys.argv[1:]))
