"""Trusted preflight in its own CPU-only container, never the model workspace."""
import json
from pathlib import Path
import re
import sys
from harness_check import check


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
                         error=compiled['error'], next_step='Use a documented CUDA thread binding and recompile the candidate.')
    return checks


if __name__ == '__main__':
    path = Path('/workspace/kernel.py')
    path.write_text(sys.stdin.read())
    print(json.dumps(preflight(path), indent=2))
