"""Trusted preflight in its own CPU-only container, never the model workspace."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import traceback
from harness_check import bound_result, check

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


class ConcurrentCheck:
    """check(path, mode) in a forked child while the parent runs another check.

    The child is a fork of this process taken before any check has run: the same code, imports and
    path. It runs exactly check(path, mode), pickles the result (so its types and order are kept)
    into a file and exits, which frees its memory at once. Its stdout and stderr go to a file of
    their own; result() copies that to fd 2, so the stream reads as if the checks had run one after
    the other. The child is the cgroup's preferred out-of-memory victim and dies with the parent.

    result() is None when the child delivered no result (killed, crashed or raised). The caller then
    runs the check itself as the gate always did, so a check that fails ends the gate exactly as it
    did before; only the child's time is lost."""

    def __init__(self, path, mode):
        import pickle
        import signal
        self.data, self.output = tempfile.TemporaryFile(), tempfile.TemporaryFile()
        sys.stdout.flush()
        sys.stderr.flush()
        self.pid = os.fork()
        if self.pid == 0:
            status = 1
            try:
                _die_with_parent(signal.SIGKILL)
                try:
                    with open('/proc/self/oom_score_adj', 'w') as adj:
                        adj.write('1000')
                except OSError:
                    pass
                os.dup2(self.output.fileno(), 1)
                os.dup2(self.output.fileno(), 2)
                pickle.dump(check(path, mode), self.data, protocol=pickle.HIGHEST_PROTOCOL)
                self.data.flush()
                status = 0
            except BaseException:
                traceback.print_exc()
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(status)

    def result(self):
        import pickle
        _, status = os.waitpid(self.pid, 0)
        self.pid = None
        if os.waitstatus_to_exitcode(status) != 0:
            return None
        self.data.seek(0)
        result = pickle.load(self.data)
        sys.stdout.flush()
        sys.stderr.flush()
        self.output.seek(0)
        while chunk := self.output.read(1 << 20):
            while chunk:
                chunk = chunk[os.write(2, chunk):]
        return result

    def close(self):
        """Kill and reap the child if result() did not, and drop its files."""
        import signal
        if self.pid is not None:
            try:
                os.kill(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(self.pid, 0)
            self.pid = None
        self.data.close()
        self.output.close()


def _die_with_parent(sig):
    """prctl(PR_SET_PDEATHSIG): the kernel sends sig to this process when its parent exits."""
    import ctypes
    try:
        ctypes.CDLL(None, use_errno=True).prctl(1, int(sig), 0, 0, 0)
    except (OSError, AttributeError):
        pass


def run_checks(path):
    """{'synccheck': check(path, 'synccheck'), 'racecheck': check(path, 'racecheck')}.

    Racecheck runs in a forked child while synccheck runs here, so their traces, native builds and
    executions overlap instead of following each other. They share nothing but the NumSim build
    cache, whose artifacts are content-addressed: each result is the one its check computes alone.
    """
    child = ConcurrentCheck(path, 'racecheck')
    try:
        synccheck = check(path, 'synccheck')
        racecheck = child.result()
    finally:
        child.close()
    if racecheck is None:
        racecheck = check(path, 'racecheck')
    return {'synccheck': synccheck, 'racecheck': racecheck}


def preflight(path):
    checks = run_checks(path)
    blocked = [c for c in checks.values() if c.get('failure_kind') == 'checker_unsupported']
    if blocked and not any(c.get('failure_kind') in ('compile_error','checker_findings','trace_error','source_contract')
                           for c in checks.values()):
        # A coverage gap does not make a kernel invalid. Look for an
        # independent compiler diagnosis on precisely the same immutable bytes.
        compiled = check(path, 'dump')
        for c in blocked:
            if c['source_sha256'] != compiled['source_sha256']:
                raise RuntimeError('Compiler/checker identity mismatch')
            c['compile_diagnostic'] = {k: compiled[k] for k in
                ('source_sha256','status','stage','failure_kind','error') if k in compiled}
            # Only this verified CUDA codegen diagnostic is promoted. An unknown
            # compiler/tool crash, missing binary, or successful compilation
            # establishes nothing about a non-clean synchronization/race check.
            if (compiled['failure_kind'] == 'compile_error'
                    and re.fullmatch(r'Unknown threadscope [\w.]+', compiled.get('error',''))
                    and 'thread_storage_scope.h' in compiled.get('traceback','')):
                c.update(status='failed', stage='compile', failure_kind='compile_error',
                         error=compiled['error'])
    return checks


def main(path=Path('/workspace/kernel.py'), stdin=sys.stdin, stdout=None):
    """Write the bounded JSON result, and only it, to stdout (default: the process's fd 1).

    While the checks run, fd 1 joins fd 2 in stderr_tail's sink: anything the candidate's Python,
    native code or a child process prints is kept only as part of the bounded stderr tail, so it can
    neither overflow the worker's stdout capture nor corrupt the JSON. An exception that escapes the
    checks is printed there too, within the tail, and the gate exits 1 as an uncaught one would."""
    path.write_text(stdin.read())
    sys.stdout.flush()
    result = os.dup(1)
    failed = False
    try:
        with stderr_tail():
            os.dup2(2, 1)
            try:
                text = json.dumps(bounded(preflight(path)), separators=(',', ':'), default=str)
            except BaseException:
                failed = True
                traceback.print_exc()
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(result, 1)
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


if __name__ == '__main__':
    main()
