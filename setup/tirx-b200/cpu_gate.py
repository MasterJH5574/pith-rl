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


def preflight(path):
    checks = {name: check(path, name) for name in ('synccheck', 'racecheck')}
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
