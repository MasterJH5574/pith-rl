"""Whether a candidate fails before any check starts, answered in the episode's own sandbox (enroot_worker load_check).

evaluate's CPU gate runs in a sandbox of its own, which can wait minutes for free CPUs of the allocation; in run
5486805.1457 (episode 10) two kernels that did not load waited 696 s and 782 s for a 3 s answer. This runs the gate's own code
(harness_check.check of cpu_gate.py's first check, racecheck) up to the end of the load. A kernel that breaks a source rule or
does not load gets the same result as in the gate, printed as the gate prints it. Anything else prints {}, and the gate
then decides: a kernel that loads, a crash, and a failure that may come from this sandbox (its memory, its files).
"""
import json
import os
from pathlib import Path
import sys
import tempfile

LOAD_FAILURES = ('source_contract', 'trace_error')


class Undecided(BaseException):
    """Not an Exception, which harness_check would report as the kernel's failure."""


def load(path):
    """racecheck's result for a kernel that fails up to the end of its load, else None."""
    import harness_check
    failure = harness_check.failure

    def failed(identity, stage, exc, *said, **more):  # its text arguments pass through unchanged
        if stage not in LOAD_FAILURES or isinstance(exc, (MemoryError, OSError)):
            raise Undecided
        return failure(identity, stage, exc, *said, **more)

    def loaded(*_):
        raise Undecided
    if not callable(harness_check.refuse_uncompilable):  # the last step of the load
        return None
    harness_check.failure, harness_check.refuse_uncompilable = failed, loaded
    try:
        result = harness_check.check(path, 'racecheck')
    except Undecided:
        return None
    return result if result.get('failure_kind') in LOAD_FAILURES else None


def main():
    # The kernel's own prints must not reach the result.
    out, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    os.dup2(null, 2)
    import cpu_gate
    with tempfile.TemporaryDirectory(prefix='tirx-load-') as directory:
        path = Path(directory) / 'kernel.py'
        path.write_text(sys.stdin.read())
        result, signum = cpu_gate.in_child(load, path)  # a crash ends only the child: undecided
        checks = {'racecheck': result} if signum is None and result else {}
        text = json.dumps(cpu_gate.bounded(cpu_gate.bounded(checks)), separators=(',', ':'), default=str)
        text = text.replace(directory, '/workspace')  # where the gate has the kernel
    with os.fdopen(out, 'w') as stream:
        stream.write(text + '\n')


if __name__ == '__main__':
    main()
