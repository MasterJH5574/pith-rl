"""Diagnose where the isolated B200 worker spends CPU time (operator diagnostic, not grading).

Runs the unchanged calibrated b200_worker.main() on the public reference GEMM inside the
same sandbox and prlimit as real evaluations, via the allow-listed probe_worker.py entry.
A sampler thread records process CPU time, thread count and the main thread's stack each
second; SIGXCPU (the 90 s soft limit) dumps the samples before the hard kill.

usage: probe_worker_phases.py <output_dir> [requests]
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.kcoral_evaluator import KCORAL_HEADERS, kcoral_slot
from kcoral.client import Client, Program

PROBE = r'''
import json, os, resource, signal, sys, threading, time, traceback
samples, started = [], time.monotonic()
main_id = threading.main_thread().ident

def cpu():
    u = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round(u.ru_utime + u.ru_stime, 2), round(c.ru_utime + c.ru_stime, 2)

def sample():
    frame = sys._current_frames().get(main_id)
    stack = traceback.extract_stack(frame)[-4:] if frame else []
    own, children = cpu()
    samples.append({'t': round(time.monotonic() - started, 2), 'cpu': own, 'children_cpu': children,
                    'threads': threading.active_count(),
                    'os_threads': len(os.listdir('/proc/self/task')),
                    'stack': [f'{os.path.basename(f.filename)}:{f.lineno}:{f.name}' for f in stack]})

def sampler():
    while True:
        sample(); time.sleep(1)

def dump(status, extra=None):
    sample()
    print(json.dumps({'status': status, 'samples': samples, **(extra or {})}), flush=True)

def on_xcpu(signum, frame):
    dump('sigxcpu'); os._exit(152)

signal.signal(signal.SIGXCPU, on_xcpu)
threading.Thread(target=sampler, daemon=True).start()
sys.path.insert(0, '/opt/trusted')
import b200_worker
try:
    report = b200_worker.main()
    dump('completed', {'correct': report.get('correct'), 'latency_ms': report.get('latency_ms'),
                       'baseline_ms': report.get('baseline_ms'), 'timing_backends': report.get('timing_backends')})
except Exception as error:
    dump('error', {'error': repr(error)})
'''

output = Path(sys.argv[1])
requests = int(sys.argv[2]) if len(sys.argv) > 2 else 8
output.mkdir(parents=True, exist_ok=True)
base = Path(__file__).resolve().parents[1]
wrapper = (base / 'remote_executor.py').read_text()
files = {name: (base / name).read_text() for name in
         ('b200_worker.py', 'native_reference.py', 'gpu_timing.py', 'factory_contract.py', 'exploration_contract.py')}
files['harness_benchmark_common.py'] = (base / 'upstream/benchmark_common.py').read_text()
files['kernel.py'] = files['native_reference.py']
files['probe_worker.py'] = PROBE
summary = []
for index in range(requests):
    p = Program()
    m = p.upload(kind='module', source=wrapper)
    r = p.run(fn=p.get_function(module=m, name='execute_isolated'),
              args=[files, 'probe_worker.py', True, False])
    p.return_(key='inner', value=r)
    record = {'index': index, 'submitted_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    with kcoral_slot(kind='probe'), Client(os.environ['TIRX_KCORAL_URL'], headers=KCORAL_HEADERS) as client:
        record['health_before'] = client.health()['load']
        result = client.execute(p, timeout_seconds=600, output_limit_bytes=2000000)
        record['health_after'] = client.health()['load']
    record['result'] = {k: v for k, v in asdict(result).items() if k != 'results'}
    inner = (result.results or {}).get('inner') or {}
    record['exit_code'] = inner.get('exit_code')
    record['stderr_tail'] = (inner.get('stderr') or '')[-1500:]
    try:
        record['probe'] = json.loads((inner.get('stdout') or '').strip().splitlines()[-1])
    except (ValueError, IndexError):
        record['probe'] = None
    (output / f'request-{index:02d}.json').write_text(json.dumps(record, indent=2))
    last = (record['probe'] or {}).get('samples', [{}])[-1]
    row = {'index': index, 'exit': record['exit_code'], 'elapsed_s': round(result.elapsed_ms / 1000, 1) if result.elapsed_ms else None,
           'lease_held_s': round((result.lease_held_ms or 0) / 1000, 1), 'status': (record['probe'] or {}).get('status'),
           'cpu_s': last.get('cpu'), 'children_cpu_s': last.get('children_cpu'), 'os_threads': last.get('os_threads'),
           'load_before': record['health_before'], 'load_after': record['health_after']}
    summary.append(row)
    print(json.dumps(row), flush=True)
    time.sleep(20)
(output / 'summary.json').write_text(json.dumps(summary, indent=2))
