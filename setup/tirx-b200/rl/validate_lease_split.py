"""Validate the split judge measure against a private kcoral server (operator diagnostic, not grading).

The split measure runs prepare_measure (cpu_only: verify uploads, start the sandbox, imports)
and measure_prepared (under the GPU lease: test and time) in one kcoral request; the
single-run fallback is measure_isolated. validate_lease_split.sh starts the server on
127.0.0.1 and runs this. Every check writes its rows here and its verdict to summary.json:

- G1 lease timeline: lease_held_ms against the worker's own marks, single run vs split. In the
  split the hold should exclude the prepare run (sandbox start, imports).
- G3 timing: about 20 measures per path, interleaved; medians agree within noise.
- G4 the launcher waiting for go holds no GPU context: an extra cpu_only instruction between
  the two runs lists the sandbox's processes, `nvidia-smi --query-compute-apps` and their
  open /dev/nvidia* files.
- G5 failures (forged upload, launcher exit before ready, worker crash after go, go never
  sent, measure timeout) leave no child, and the server retires no worker.
- G6 six concurrent requests per path: throughput, and the worker marks (one monotonic clock
  per host) show measure runs never overlap while prepares overlap other requests' measures.

Workload: on an sm_100a server, the reference GEMM through b200_worker, as KcoralEvaluator
sends it. Elsewhere (an H200) the sm_100a reference cannot run, so a validation-only worker
under the operator probe name (probe_worker.py) times a BF16 128x128 NT GEMM with torch through
the same imports, sandbox, launcher and harness timer, while the uploaded artifacts are still
the reference GEMM build, verified and staged as usual.

Our build runs in the Enroot executor named by TIRX_ENROOT_CONFIG, on the node holding its
rootfs; the libraries are saved under <output_dir>/reference-artifacts for --artifacts. With
--build-only it stops there (a CPU step), and no server is needed.

usage: validate_lease_split.py <output_dir> --url URL --server-log-dir DIR
                               [--artifacts DIR] [--measures 20] [--skip-timeout]
       validate_lease_split.py <output_dir> --remote --url $TIRX_KCORAL_URL [--requests 9]
       validate_lease_split.py <output_dir> --build-only

--remote targets the shared B200 judge (run_lease_split_remote.sh): each request holds one of
our kcoral_slot() FIFO slots and is resubmitted on 503; single and split alternate for G1 and
G3 on the same requests, and G5 sends the two failures that complete (launcher exit before
ready, worker crash after go) with the worker probe. No G4 (nvidia-smi on the judge host) or G6.
Failed requests are reported in the summary, never dereferenced.
"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.kcoral_evaluator import (KCORAL_HEADERS, LAUNCHER, EvaluationInfrastructureError,
                                                  KcoralEvaluator, check_judge, execute_or_busy, kcoral_slot)
from kcoral.client import Client, Program

ARTIFACTS = ('prepare.json', 'reference.so', 'candidate.so')
BUSY_ATTEMPTS = 10

# Validation-only stand-in for b200_worker's measure step on a GPU that cannot run sm_100a.
PORTABLE_WORKER = r'''
"""Validation stand-in: b200_worker's measure imports and timer, timing a torch NT GEMM."""
import json, os, sys

def measure():
    if os.getuid() != 65534:
        raise RuntimeError("Evaluator must run as sandbox UID 65534")
    import numpy as np
    import ml_dtypes
    import tvm_ffi
    import tvm_tirx as tvm
    import tvm_tirx.tirx
    from tvm_tirx.codegen import Executable
    import torch
    from gpu_timing import samples_ms, TIMER_ID, BACKENDS
    dev = tvm.cuda(0)
    if not dev.exist:
        raise RuntimeError("Evaluation GPU unavailable")
    prepared = json.loads(open("/opt/artifacts/prepare.json").read())
    major = int(dev.compute_version.split(".")[0])
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    a, b = (torch.randn(128, 128, device="cuda").to(dtype) for _ in range(2))
    c = torch.empty(128, 128, device="cuda", dtype=dtype)
    def gemm(a, b, c):
        torch.matmul(a, b.T, out=c)
    gemm(a, b, c); dev.sync()
    samples = samples_ms(gemm, (a, b, c), number=50)
    return {"workload": "torch_nt_gemm_128_" + str(dtype).removeprefix("torch."),
            "device": dev.device_name, "compute_capability": dev.compute_version,
            "correct": True, "baseline_ms": float(np.median(samples)), "latency_ms": float(np.median(samples)),
            "baseline_samples_ms": samples, "timing_backends": list(BACKENDS), "timer_id": TIMER_ID,
            "prepared_task_id": prepared["identity"].get("task_id")}

if __name__ == "__main__":
    print(json.dumps(measure()))
'''
CRASH_WORKER = 'import sys\nif __name__ == "__main__":\n    raise RuntimeError("validation worker crash after go")\n'
HANG_WORKER = 'import time\nif __name__ == "__main__":\n    time.sleep(400)\n'
EARLY_EXIT_LAUNCHER = 'import sys\nsys.stderr.write("validation launcher exit before ready\\n")\nsys.exit(3)\n'

# Extra instructions: the kcoral worker's identity and leftover children (as validate_worker_reuse),
# the sandbox seen from outside while the launcher waits for go, and a step that fails then.
PROBE = r'''
def worker_identity():
    import os, pathlib
    def children(pid):
        found = set()
        for task in pathlib.Path(f'/proc/{pid}/task').iterdir():
            try:
                found.update(map(int, (task / 'children').read_text().split()))
            except (FileNotFoundError, ProcessLookupError):
                pass
        return sorted(found)
    pid, parent = os.getpid(), os.getppid()
    try:
        adopted = [c for c in children(parent) if c != pid]
    except OSError as error:
        adopted = repr(error)
    return {'pid': pid, 'children': children(pid), 'parent_adopted': adopted}

def inspect_waiting(prepared):
    """cpu_only, between prepare_measure and measure_prepared."""
    import os, pathlib, subprocess, time
    time.sleep(1.0)  # let the launcher settle in its wait for go
    def descendants(pid):
        found, todo = [], [pid]
        while todo:
            current = todo.pop()
            try:
                tasks = list(pathlib.Path(f'/proc/{current}/task').iterdir())
            except FileNotFoundError:
                continue
            for task in tasks:
                try:
                    kids = list(map(int, (task / 'children').read_text().split()))
                except (FileNotFoundError, ProcessLookupError):
                    kids = []
                found += kids; todo += kids
        return found
    sandbox = [prepared.proc.pid] + descendants(prepared.proc.pid)
    files = {}
    for pid in sandbox:
        try:
            names = os.listdir(f'/proc/{pid}/fd')
        except OSError as error:
            files[pid] = 'unreadable: ' + type(error).__name__
            continue
        targets = []
        for name in names:
            try:
                targets.append(os.readlink(f'/proc/{pid}/fd/{name}'))
            except OSError:
                pass
        files[pid] = sorted(t for t in targets if t.startswith('/dev/nvidia'))
    query = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=60)
    apps = {}
    for line in query.stdout.splitlines():
        fields = [f.strip() for f in line.split(',')]
        if fields and fields[0].isdigit():
            apps[int(fields[0])] = fields[1] if len(fields) > 1 else None
    return {'launcher_alive': prepared.proc.poll() is None, 'sandbox_pids': sandbox,
            'sandbox_nvidia_files': {str(k): v for k, v in files.items()},
            'compute_apps': {str(k): v for k, v in apps.items()}, 'nvidia_smi_exit': query.returncode,
            'sandbox_contexts': sorted(set(sandbox) & set(apps)),
            'kcoral_worker_listed': os.getpid() in apps, 'kcoral_worker_pid': os.getpid()}

def abandon(prepared):
    """cpu_only: fail after prepare, so measure_prepared never runs (go is never sent)."""
    raise RuntimeError('validation: abandoning the prepared measure')
'''


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


class Judge:
    def __init__(self, url, wrapper, launcher, output, *, shared=False):
        self.url, self.wrapper, self.launcher, self.output = url, wrapper, launcher, output
        self.shared = shared  # a judge other runs use: take our kcoral_slot, resubmit on 503
        self.count = 0

    def program(self, split, files, entry, manifest, artifacts, *, between=None, identity=False):
        """One request as KcoralEvaluator builds it, plus optional probe instructions.

        Every get_function precedes the first run (each takes the lease), so between the two
        runs of the split only cpu_only runs execute.
        """
        p = Program()
        for name, data in sorted(artifacts.items()):
            p.upload_file(blob=data, path='prepared/' + name)
        m = p.upload(kind='module', source=self.wrapper)
        probe = p.upload(kind='module', source=PROBE) if (between or identity) else None
        if split:
            judge_files = {LAUNCHER: self.launcher, **files}
            prepare = p.get_function(module=m, name='prepare_measure', cpu_only=True)
            measure = p.get_function(module=m, name='measure_prepared')
            middle = p.get_function(module=probe, name=between, cpu_only=True) if between else None
            who = p.get_function(module=probe, name='worker_identity') if identity else None
            prepared = p.run(fn=prepare, args=[judge_files, entry, manifest])
            if middle is not None:
                p.return_(key='between', value=p.run(fn=middle, args=[prepared]))
            r = p.run(fn=measure, args=[prepared])
        else:
            who = p.get_function(module=probe, name='worker_identity') if identity else None
            r = p.run(fn=p.get_function(module=m, name='measure_isolated'), args=[files, entry, manifest])
        p.return_(key='evaluation', value=r)
        if who is not None:
            p.return_(key='worker', value=p.run(fn=who, args=[]))
        return p

    def execute(self, label, program, timeout=600):
        self.count += 1
        index = self.count
        timing = {}
        if self.shared:
            for attempt in range(BUSY_ATTEMPTS):
                try:
                    with kcoral_slot(timing=timing, kind='other'), Client(self.url, headers=KCORAL_HEADERS) as client:
                        submitted = time.time()
                        result = execute_or_busy(client, program, timeout)
                    break
                except EvaluationInfrastructureError:
                    if attempt == BUSY_ATTEMPTS - 1:
                        raise
                    time.sleep(60)  # no worker slot freed (503); nothing ran
        else:
            submitted = time.time()
            with Client(self.url, headers=KCORAL_HEADERS) as client:
                result = client.execute(program, timeout_seconds=timeout, output_limit_bytes=2000000)
        returned = time.time()
        record = {'label': label, 'submitted': submitted, 'returned': returned, 'client_timing': timing,
                  'result': asdict(result)}
        (self.output / 'requests' / f'{index:03d}-{label}.json').write_text(json.dumps(record, indent=2, default=str))
        return row(label, result, submitted, returned)


def row(label, result, submitted, returned):
    results = result.results or {}
    envelope = results.get('evaluation') or {}
    try:
        report = json.loads(envelope.get('stdout') or '')
    except ValueError:
        report = {}
    marks = envelope.get('marks') or {}
    span = lambda key: (marks[key][1] - marks[key][0]) * 1000 if isinstance(marks.get(key), list) else None
    return {'label': label, 'status': result.status, 'request_id': result.request_id,
            'error': (result.error or {}).get('message') if isinstance(result.error, dict) else result.error,
            'exit_code': envelope.get('exit_code'), 'correct': report.get('correct'),
            'latency_ms': report.get('latency_ms'), 'baseline_ms': report.get('baseline_ms'),
            'timing_backends': report.get('timing_backends'),
            'lease_wait_ms': result.lease_wait_ms, 'lease_held_ms': result.lease_held_ms,
            'client_ms': (returned - submitted) * 1000, 'submitted': submitted, 'returned': returned,
            'prepare_ms': span('prepare'), 'measure_run_ms': span('measure'), 'marks': marks,
            'device_uuid': envelope.get('device_uuid'), 'wall_seconds': envelope.get('wall_seconds'), 'worker_cpu_seconds': envelope.get('worker_cpu_seconds'),
            'stderr_tail': (envelope.get('stderr') or '')[-1500:],
            'between': results.get('between'), 'worker': results.get('worker')}


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def intervals(rows, key):
    return [(r['marks'][key][0], r['marks'][key][1], i) for i, r in enumerate(rows)
            if isinstance(r['marks'].get(key), list)]


def overlap_seconds(first, second):
    """Total overlap between intervals of different requests."""
    return sum(max(0.0, min(a1, b1) - max(a0, b0)) for a0, a1, i in first for b0, b1, j in second if i != j)


def ok(r):
    return r['status'] == 'COMPLETED' and r['exit_code'] == 0


def summarize_g1(rows, expected):
    """Lease hold against the worker marks per path. Failed rows are counted, never dereferenced."""
    g1 = {}
    for name, items in rows.items():
        excess = [r['lease_held_ms'] - r['measure_run_ms'] for r in items
                  if r['lease_held_ms'] is not None and r['measure_run_ms'] is not None]
        g1[name] = {'completed': sum(ok(r) for r in items), 'requests': len(items),
                    'failed': [{k: r[k] for k in ('label', 'status', 'exit_code', 'error', 'stderr_tail')}
                               for r in items if not ok(r)],
                    'lease_held_ms': median(r['lease_held_ms'] for r in items if ok(r)),
                    'lease_wait_ms': median(r['lease_wait_ms'] for r in items if ok(r)),
                    'measure_run_ms': median(r['measure_run_ms'] for r in items if ok(r)),
                    'prepare_ms': median(r['prepare_ms'] for r in items if ok(r)),
                    'held_minus_measure_run_ms': median(excess),
                    'client_ms': median(r['client_ms'] for r in items)}
    def ordered(r):
        m = r['marks']
        return (isinstance(m.get('prepare'), list) and isinstance(m.get('measure'), list) and 'go' in m
                and m['prepare'][1] <= m['go'] <= m['measure'][1])
    split = [r for r in rows['split'] if ok(r)]
    g1['split_marks_ordered'] = bool(split) and all(ordered(r) for r in split)
    numbers = [g1['single']['lease_held_ms'], g1['split']['lease_held_ms'],
               g1['split']['held_minus_measure_run_ms'], g1['split']['prepare_ms']]
    g1['pass'] = bool(g1['single']['completed'] == g1['split']['completed'] == expected
                      and g1['split_marks_ordered'] and None not in numbers
                      and numbers[1] < numbers[0] and numbers[2] < numbers[3])
    return g1


def summarize_g3(timing, expected):
    """Timing medians per path; the paths agree within 3% or the larger relative IQR."""
    g3 = {}
    for name, items in timing.items():
        good = [r for r in items if ok(r)]
        latencies = [r['latency_ms'] for r in good if r['latency_ms'] is not None]
        baselines = [r['baseline_ms'] for r in good if r['baseline_ms'] is not None]
        quartiles = statistics.quantiles(baselines, n=4) if len(baselines) >= 4 else None
        g3[name] = {'measures': len(items), 'valid': len(baselines), 'baseline_ms_median': median(baselines),
                    'latency_ms_median': median(latencies),
                    'baseline_ms_iqr': quartiles[2] - quartiles[0] if quartiles else None,
                    'timing_backends': sorted({b for r in good for b in (r['timing_backends'] or [])}),
                    'device_uuids': sorted({str(r['device_uuid']) for r in good}),
                    'baseline_ms': baselines, 'latency_ms': latencies}
    single, split = g3['single'], g3['split']
    if single['valid'] and split['valid']:
        g3['relative_difference'] = split['baseline_ms_median'] / single['baseline_ms_median'] - 1
        noise = max(single['baseline_ms_iqr'] or 0, split['baseline_ms_iqr'] or 0) / single['baseline_ms_median']
        g3['relative_noise_iqr'] = noise
        g3['pass'] = (single['valid'] == split['valid'] == expected
                      and abs(g3['relative_difference']) <= max(0.03, noise)
                      and single['timing_backends'] == split['timing_backends'])
    else:
        g3['pass'] = False
    return g3


def retired_events(log_dir, since, until):
    found = []
    for path in sorted(Path(log_dir).glob('runs/*/events.jsonl')):
        for line in path.read_text().splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get('event') not in ('worker_retired', 'worker_failed', 'worker_replace_failed'):
                continue
            stamp = datetime.datetime.fromisoformat(event['timestamp'].replace('Z', '+00:00'))
            if since <= stamp <= until:
                found.append(event)
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--url')
    parser.add_argument('--server-log-dir')
    parser.add_argument('--build-only', action='store_true', help='build and save the reference GEMM, then stop')
    parser.add_argument('--artifacts', help='prebuilt prepare.json, reference.so, candidate.so (skips our build)')
    parser.add_argument('--measures', type=int, default=20)
    parser.add_argument('--timeline-requests', type=int, default=5)
    parser.add_argument('--concurrency', type=int, default=6)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--skip-timeout', action='store_true', help='skip the 120 s measure-timeout case')
    parser.add_argument('--remote', action='store_true',
                        help='the shared B200 judge: G1, G3 and two G5 cases only, each request in one of our kcoral slots')
    parser.add_argument('--requests', type=int, default=9, help='--remote: requests per path')
    args = parser.parse_args()
    if not args.build_only and not args.url:
        parser.error('--url is required unless --build-only')
    if not (args.build_only or args.remote or args.server_log_dir):
        parser.error('--server-log-dir is required for a local server')
    output = Path(args.output)
    (output / 'requests').mkdir(parents=True, exist_ok=True)
    started = utc_now()
    runtime = {'backend': 'docker'} if args.artifacts else None
    evaluator = KcoralEvaluator(output / 'evaluator', url=args.url, execution_runtime=runtime,
                                image='unused' if args.artifacts else None)
    reference = evaluator.files[evaluator.reference_name]
    if args.artifacts:
        artifacts = {name: (Path(args.artifacts) / name).read_bytes() for name in ARTIFACTS}
        build_note = {'source': str(Path(args.artifacts).resolve())}
    else:
        files = {**evaluator.files, 'kernel.py': reference}
        build = asyncio.run(evaluator._build(files, output / 'build', False))
        if build['exit_code'] or not build['ready']:
            raise SystemExit(f"reference build failed: exit {build['exit_code']}: {build['stderr'][-2000:]}")
        artifacts = build['artifacts']
        saved = output / 'reference-artifacts'
        saved.mkdir(exist_ok=True)
        for name, data in artifacts.items():
            (saved / name).write_bytes(data)
        build_note = {'source': 'KcoralEvaluator._build (our trusted local build)', 'saved': str(saved),
                      'wall_seconds': build.get('wall_seconds')}
        print('reference GEMM built: ' + str(saved), flush=True)
    if args.build_only:
        return
    with Client(args.url, headers=KCORAL_HEADERS) as client:
        health = check_judge(client) if args.remote else client.health()
    arch = health.get('target', {}).get('arch')
    manifest = {'artifact_sha256': {k: hashlib.sha256(v).hexdigest() for k, v in artifacts.items()}, 'large_compile': False,
                'time_baseline': True}
    if arch == 'sm_100a':
        entry, files, workload = evaluator.worker, {**evaluator.files, 'kernel.py': reference}, 'reference GEMM via b200_worker'
    else:
        entry = 'probe_worker.py'
        files = {**evaluator.files, 'kernel.py': reference, 'probe_worker.py': PORTABLE_WORKER}
        workload = f'portable torch NT GEMM via probe_worker.py ({arch} cannot run the sm_100a reference)'
    judge = Judge(args.url, evaluator.wrapper, evaluator.launcher, output, shared=args.remote)
    summary = {'started': started.isoformat(), 'url': args.url, 'health': health, 'workload': workload,
               'entry': entry, 'artifacts': build_note, 'artifact_sha256': manifest['artifact_sha256'],
               'mode': 'remote' if args.remote else 'local'}
    if args.remote:
        return remote(args, judge, summary, files, entry, manifest, artifacts, evaluator, reference, output)

    def save():
        (output / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))

    def measure(split, label, **extra):
        return judge.execute(label, judge.program(split, files, entry, manifest, artifacts, **extra))

    # Warm every worker's imports and the GPU clocks before anything is compared.
    for i in range(2):
        for split in (False, True):
            measure(split, f'warmup-{"split" if split else "single"}-{i}')

    # G1: sequential, so the lease is never contended and lease_held_ms is this request's own.
    rows = {'single': [], 'split': []}
    for i in range(args.timeline_requests):
        for split in (False, True):
            name = 'split' if split else 'single'
            rows[name].append(measure(split, f'g1-{name}-{i}'))
    g1 = summarize_g1(rows, args.timeline_requests)
    g1['rows'] = rows
    summary['g1_lease_timeline'] = g1
    save()

    # G3: interleaved, so drift affects both paths alike.
    timing = {'single': [], 'split': []}
    for i in range(args.measures):
        for split in ((False, True) if i % 2 == 0 else (True, False)):
            name = 'split' if split else 'single'
            timing[name].append(measure(split, f'g3-{name}-{i}'))
    g3 = summarize_g3(timing, args.measures)
    summary['g3_timing'] = g3
    save()

    # G4: the launcher between prepare and measure, seen from outside.
    g4_rows = [measure(True, f'g4-{i}', between='inspect_waiting') for i in range(3)]
    def clean(r):
        b = r['between'] or {}
        return (r['status'] == 'COMPLETED' and r['exit_code'] == 0 and b.get('launcher_alive')
                and b.get('nvidia_smi_exit') == 0 and b.get('sandbox_contexts') == []
                and all(v == [] for v in (b.get('sandbox_nvidia_files') or {}).values() if isinstance(v, list)))
    summary['g4_waiting_child'] = {
        'pass': all(clean(r) for r in g4_rows),
        'control_kcoral_worker_listed': [(r['between'] or {}).get('kcoral_worker_listed') for r in g4_rows],
        'rows': g4_rows}
    save()

    # G5: failures. Each must leave no child (worker probe where the program completes) and the
    # server must retire no worker in this window.
    g5_start = utc_now()
    portable = {**evaluator.files, 'kernel.py': reference}
    forged = {**manifest, 'artifact_sha256': {**manifest['artifact_sha256'], 'candidate.so': '0' * 64}}
    cases = []
    def case(name, program, expect, timeout=600):
        r = judge.execute('g5-' + name, program, timeout=timeout)
        r['case'], r['expected'] = name, expect
        worker = r['worker'] or {}
        r['ok'] = ((expect == 'failed' and r['status'] == 'FAILED')
                   or (expect != 'failed' and r['status'] == 'COMPLETED' and r['exit_code'] == expect
                       and worker.get('children') == [] and worker.get('parent_adopted') == []))
        cases.append(r)
        summary['g5_failures'] = {'cases': cases}
        save()
    case('forged_upload', judge.program(True, files, entry, forged, artifacts), 'failed')
    case('launcher_exits_before_ready', _with_launcher(judge, files, entry, manifest, artifacts), 3)
    case('worker_crashes_after_go', judge.program(True, {**portable, 'probe_worker.py': CRASH_WORKER}, 'probe_worker.py',
                                                  manifest, artifacts, identity=True), 1)
    case('go_never_sent', judge.program(True, files, entry, manifest, artifacts, between='abandon'), 'failed')
    if not args.skip_timeout:
        case('measure_timeout', judge.program(True, {**portable, 'probe_worker.py': HANG_WORKER}, 'probe_worker.py',
                                              manifest, artifacts), 'failed', timeout=600)
    # A request after the failures must still run normally on the reused pool.
    after = measure(True, 'g5-after', identity=True)
    time.sleep(2.0)  # let retirement events, if any, reach the log
    g5_end = utc_now()
    retired = retired_events(args.server_log_dir, g5_start, g5_end)
    summary['g5_failures'] = {
        'pass': all(c['ok'] for c in cases) and not retired and after['status'] == 'COMPLETED'
                and after['exit_code'] == 0 and (after['worker'] or {}).get('children') == [],
        'retired_or_failed_workers': retired, 'cases': cases, 'after': after}
    save()

    # G6: throughput with concurrent requests.
    g6 = {}
    for name, split in (('single', False), ('split', True)):
        rounds = []
        for k in range(args.rounds):
            with ThreadPoolExecutor(args.concurrency) as pool:
                begun = time.time()
                items = list(pool.map(lambda i: measure(split, f'g6-{name}-{k}-{i}'), range(args.concurrency)))
                ended = time.time()
            rounds.append({'wall_seconds': ended - begun, 'throughput_per_second': len(items) / (ended - begun),
                           'completed': sum(r['status'] == 'COMPLETED' and r['exit_code'] == 0 for r in items),
                           'measure_overlap_seconds': overlap_seconds(intervals(items, 'measure'), intervals(items, 'measure')) / 2,
                           'prepare_overlapping_other_measures_seconds':
                               overlap_seconds(intervals(items, 'prepare'), intervals(items, 'measure')) if split else None,
                           'lease_wait_ms_median': median(r['lease_wait_ms'] for r in items),
                           'lease_held_ms_median': median(r['lease_held_ms'] for r in items),
                           'client_ms_median': median(r['client_ms'] for r in items), 'rows': items})
        g6[name] = {'throughput_per_second': median(r['throughput_per_second'] for r in rounds), 'rounds': rounds}
    g6['speedup'] = g6['split']['throughput_per_second'] / g6['single']['throughput_per_second']
    g6['pass'] = (all(r['completed'] == args.concurrency and r['measure_overlap_seconds'] == 0
                      for name in ('single', 'split') for r in g6[name]['rounds'])
                  and g6['speedup'] >= 0.95)
    summary['g6_throughput'] = g6
    summary['finished'] = utc_now().isoformat()
    summary['retired_or_failed_workers_whole_run'] = retired_events(args.server_log_dir, started, utc_now())
    summary['pass'] = {g: summary[k]['pass'] for g, k in (('G1', 'g1_lease_timeline'), ('G3', 'g3_timing'),
                       ('G4', 'g4_waiting_child'), ('G5', 'g5_failures'), ('G6', 'g6_throughput'))}
    save()
    print(json.dumps({'workload': workload, 'pass': summary['pass'],
                      'g1_lease_held_ms': {k: g1[k]['lease_held_ms'] for k in ('single', 'split')},
                      'g3_relative_difference': g3.get('relative_difference'), 'g6_speedup': g6['speedup']}, indent=2))
    if not all(summary['pass'].values()):
        raise SystemExit(1)


def remote(args, judge, summary, files, entry, manifest, artifacts, evaluator, reference, output):
    """The shared B200 judge: small and in our kcoral slots. No nvidia-smi (G4), no throughput (G6)."""
    def save():
        (output / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))

    def measure(split, label, **extra):
        return judge.execute(label, judge.program(split, files, entry, manifest, artifacts, **extra))

    if entry != evaluator.worker:
        raise SystemExit('--remote expects the sm_100a judge and the b200_worker reference GEMM')
    # One warm-up per path, then alternate (order flipped every pair) so drift hits both alike.
    for split in (False, True):
        measure(split, 'warmup-' + ('split' if split else 'single'))
    rows = {'single': [], 'split': []}
    for i in range(args.requests):
        for split in ((False, True) if i % 2 == 0 else (True, False)):
            name = 'split' if split else 'single'
            rows[name].append(measure(split, f'g13-{name}-{i}'))
            summary['rows'] = rows
            save()
    summary['g1_lease_timeline'] = summarize_g1(rows, args.requests)
    summary['g3_timing'] = summarize_g3(rows, args.requests)
    save()

    # G5: two failures that still complete, so the worker probe in the same request shows any
    # leftover child (kcoral retires a worker that has one).
    portable = {**evaluator.files, 'kernel.py': reference}
    cases = []
    for name, program, expected in (
            ('launcher_exits_before_ready', _with_launcher(judge, files, entry, manifest, artifacts), 3),
            ('worker_crashes_after_go', judge.program(True, {**portable, 'probe_worker.py': CRASH_WORKER},
                                                      'probe_worker.py', manifest, artifacts, identity=True), 1)):
        r = judge.execute('g5-' + name, program)
        worker = r['worker'] or {}
        r['case'], r['expected'] = name, expected
        r['ok'] = (r['status'] == 'COMPLETED' and r['exit_code'] == expected
                   and worker.get('children') == [] and worker.get('parent_adopted') == [])
        cases.append(r)
    after = measure(True, 'g5-after', identity=True)
    worker = after['worker'] or {}
    summary['g5_failures'] = {
        'pass': all(c['ok'] for c in cases) and ok(after) and worker.get('children') == []
                and worker.get('parent_adopted') == [],
        'worker_pids': [(c['worker'] or {}).get('pid') for c in cases] + [worker.get('pid')],
        'cases': cases, 'after': after}
    summary['finished'] = utc_now().isoformat()
    summary['pass'] = {g: summary[k]['pass'] for g, k in (('G1', 'g1_lease_timeline'), ('G3', 'g3_timing'),
                                                         ('G5', 'g5_failures'))}
    save()
    g1, g3 = summary['g1_lease_timeline'], summary['g3_timing']
    print(json.dumps({'workload': summary['workload'], 'pass': summary['pass'],
                      'g1_lease_held_ms': {k: g1[k]['lease_held_ms'] for k in ('single', 'split')},
                      'g1_prepare_ms': g1['split']['prepare_ms'],
                      'g3_baseline_ms': {k: g3[k]['baseline_ms_median'] for k in ('single', 'split')},
                      'g3_relative_difference': g3.get('relative_difference')}, indent=2))
    if not all(summary['pass'].values()):
        raise SystemExit(1)


def _with_launcher(judge, files, entry, manifest, artifacts):
    """The split request with a launcher that exits before ready, and the worker probe."""
    original = judge.launcher
    judge.launcher = EARLY_EXIT_LAUNCHER
    try:
        return judge.program(True, files, entry, manifest, artifacts, identity=True)
    finally:
        judge.launcher = original


if __name__ == '__main__':
    main()
