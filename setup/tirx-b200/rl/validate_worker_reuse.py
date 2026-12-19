"""Check that our judge requests let kcoral reuse its GPU workers (operator diagnostic, not grading).

Builds the public reference GEMM once with our usual local build, then sends N measure
requests exactly as KcoralEvaluator does, plus one extra instruction after measure_isolated
that reports the kcoral worker process: its pid and start time, how many of these probes the
same interpreter has served, its children and the children its parent (kcoral's supervisor)
has adopted. kcoral retires a worker when either list is non-empty when the program returns.

Reuse is shown by a probe count above 1, or by a pid and start time seen on an earlier
request. Worker seats are picked by the pool, so with several idle seats five requests may
land on different processes; then the empty child lists are the evidence, and the server's
event log should show no ``worker_retired reason=request_limit`` for these request ids.

usage: validate_worker_reuse.py <output_dir> [--requests 5] [--url http://127.0.0.1:8901]
"""
import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.kcoral_evaluator import (KCORAL_HEADERS, KcoralEvaluator, check_judge,
                                                  execute_or_busy, kcoral_slot)
from kcoral.client import Client, Program

PROBE = r'''
def worker_identity():
    import builtins, os, pathlib
    def children(pid):
        found = set()
        for task in pathlib.Path(f'/proc/{pid}/task').iterdir():
            try:
                found.update(map(int, (task / 'children').read_text().split()))
            except (FileNotFoundError, ProcessLookupError):
                pass
        return sorted(found)
    builtins._tirx_reuse_probes = getattr(builtins, '_tirx_reuse_probes', 0) + 1
    pid, parent = os.getpid(), os.getppid()
    try:
        adopted = [c for c in children(parent) if c != pid]
    except OSError as error:
        adopted = repr(error)
    return {'pid': pid, 'parent_pid': parent,
            'start_ticks': int(pathlib.Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
            'probes_served': builtins._tirx_reuse_probes,
            'children': children(pid), 'parent_adopted': adopted}
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--requests', type=int, default=5)
    parser.add_argument('--url', default='http://127.0.0.1:8901')
    args = parser.parse_args()
    output = Path(args.output)
    evaluator = KcoralEvaluator(output / 'evaluator', url=args.url)
    source = evaluator.files[evaluator.reference_name]
    files = {**evaluator.files, 'kernel.py': source}
    build = asyncio.run(evaluator._build(files, output / 'build', False))
    if build['exit_code'] or not build['ready']:
        raise SystemExit(f"reference build failed: exit {build['exit_code']}: {build['stderr'][-2000:]}")
    rows, seen = [], {}
    for index in range(args.requests):
        p = Program()
        for name, data in sorted(build['artifacts'].items()):
            p.upload_file(blob=data, path='prepared/' + name)
        m = p.upload(kind='module', source=evaluator.wrapper)
        r = p.run(fn=p.get_function(module=m, name='measure_isolated'),
                  args=[files, evaluator.worker, {'artifact_sha256': build['artifact_sha256'], 'large_compile': False}])
        p.return_(key='evaluation', value=r)
        probe = p.upload(kind='module', source=PROBE)
        p.return_(key='worker', value=p.run(fn=p.get_function(module=probe, name='worker_identity'), args=[]))
        timing = {'request_written': time.time()}
        with kcoral_slot(timing=timing, kind='other'), Client(args.url, headers=KCORAL_HEADERS) as client:
            health = check_judge(client)
            result = execute_or_busy(client, p, timeout_seconds=600, timing=timing)
        record = {'index': index, 'health': health, 'result': asdict(result), 'client_timing': timing}
        (output / f'request-{index:02d}.json').write_text(json.dumps(record, indent=2, default=str))
        results = result.results or {}
        envelope, worker = results.get('evaluation') or {}, results.get('worker') or {}
        try:
            report = json.loads(envelope.get('stdout') or '')
        except ValueError:
            report = {}
        key = (worker.get('pid'), worker.get('start_ticks'))
        row = {'index': index, 'status': result.status, 'request_id': result.request_id,
               'instance_id': health.get('instance_id'), 'gpu_ids': list(result.gpu_ids),
               'exit_code': envelope.get('exit_code'), 'correct': report.get('correct'),
               'latency_ms': report.get('latency_ms'), 'lease_wait_ms': result.lease_wait_ms,
               'lease_held_ms': result.lease_held_ms, 'worker_pid': worker.get('pid'),
               'probes_served': worker.get('probes_served'), 'seen_at': seen.get(key),
               'worker_children': worker.get('children'), 'supervisor_adopted': worker.get('parent_adopted')}
        seen.setdefault(key, index)
        rows.append(row)
        print(json.dumps(row), flush=True)
    clean = all(r['worker_children'] == [] and r['supervisor_adopted'] == [] for r in rows)
    reused = sum(1 for r in rows if (r['probes_served'] or 0) > 1 or r['seen_at'] is not None)
    summary = {'requests': rows, 'no_children_left': clean, 'requests_on_a_reused_worker': reused,
               'distinct_workers': len(seen)}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'requests'}))
    if not clean:
        raise SystemExit('a request left child processes; kcoral retired its worker')


if __name__ == '__main__':
    main()
