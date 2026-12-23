"""Staged against unstaged measure on the shared B200 judge, on recorded kernels (operator diagnostic).

The staged measure (remote_executor manifest ``staged``, staged_measure.py) derives a registry task's
test cases before the GPU lease; the unstaged one derives them under it. Each request here builds the
kernel on the judge host (the worker's prepare step in a cpu_only sandbox run, as prepare_isolated
does, its libraries put where a client uploads them; no build of ours, so no Enroot executor is
needed) and then measures it through this checkout's prepare_measure / measure_prepared, staged or
not. Both sides of a kernel alternate which goes first.

Recorded per request: the envelope's verdict (exit code, report, crash signal and phase, or the
raised timeout), latency and Torch baseline, kcoral's lease wait and hold, and the GPU run's own
span (marks). OUTPUT/summary.json compares the sides per kernel.

Strict budget, for a judge that rollouts share:
- one request at a time, at least --gap seconds apart, at most --max-requests in all (counted in
  OUTPUT/requests.count across invocations);
- before each request, the judge's load: while more than --max-waiting rollout requests wait (our
  client queue's live tickets in --rollout-runtime, plus kcoral's requests_waiting), it waits;
- any judge error other than a measure's own timeout stops the run.

With --baseline TREE both sides are staged, and the "old" side measures with TREE's judge files
(setup/tirx-b200: remote_executor.py, the launcher, the staged measure and every trusted file such as
task_worker.py) where this checkout's differ: a change to the measure against the tree before it.

PLAN.json: [{"name", "category", "task", "shape" (or null), "source" (path), "large_compile", "repeats"}].

usage (through with_kcoral_tunnel.sh): validate_staged_measure.py OUTPUT PLAN.json [--max-requests 60]
       [--gap 30] [--max-waiting 2] [--rollout-runtime DIR] [--client tirx-lease-fix] [--baseline TREE]
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'setup/tirx-b200'
sys.path.insert(0, str(ROOT))
from examples.tirx_agent.task_registry import trusted_files  # noqa: E402
from kcoral.client import Client, Program  # noqa: E402

LAUNCHER, STAGED = 'measure_launcher.py', 'staged_measure.py'
# Appended to remote_executor.py in the uploaded module: the judge host's own build of the kernel.
BUILD = r'''

def build_for_validation(files, entry, large_compile, staged):
    """Operator validation only: the worker's prepare step in a sandbox on this host (as
    prepare_isolated runs it), its libraries written under UPLOADS as a client uploads them.
    Returns the measure manifest; a kernel that does not build raises."""
    import hashlib
    import json
    import pathlib
    _check(files, entry)
    result, box = _sandboxed(files, entry, ('prepare',), gpu=False, large_compile=large_compile,
                             timeout=875 if large_compile else 120)
    try:
        if result['exit_code'] != 0 or json.loads(result['stdout'] or 'null') != {'prepared': True}:
            raise RuntimeError('validation build did not prepare: ' + result['stdout'][-1000:] + result['stderr'][-1500:])
        uploads = pathlib.Path(UPLOADS)
        uploads.mkdir(exist_ok=True)
        digests = {}
        for name in sorted(_expected_artifacts(entry)):
            data = _read_regular(box.workspace / 'artifacts' / name)
            (uploads / name).write_bytes(data)
            digests[name] = hashlib.sha256(data).hexdigest()
    finally:
        box.close()
    return {'artifact_sha256': digests, 'large_compile': large_compile, **({'staged': True} if staged else {})}
'''
# Report fields fresh per request: random inputs, measured times, per-case error figures.
PER_REQUEST = {'input_seed', 'latency_ms', 'baseline_ms', 'candidate_samples_ms', 'baseline_samples_ms',
               'correctness_cases', 'error', 'generated_code'}


def verdict(envelope, error=None):
    """What the client reads (kcoral_evaluator._measure): exit code, report, crash signal and phase;
    a measure that raised is its error text up to the CPU figures."""
    if error is not None:
        return {'raised': str(error.get('message', ''))[:200].split('; sandbox cpu')[0]}
    report = json.loads(envelope['stdout']) if envelope['exit_code'] == 0 else None
    return {'exit_code': envelope['exit_code'], 'failure_kind': envelope.get('failure_kind'),
            'signal': envelope.get('signal'), 'phase': envelope.get('phase'),
            # The backends as a set: a request that also timed the reference (trees before 2026-12-23) lists more.
            'report': report and {k: sorted(set(v)) if k == 'timing_backends' else v
                                  for k, v in report.items() if k not in PER_REQUEST}}


def summary_of(record):
    """correct, correctness@<cases>, runtime_crash@<phase>, execution, timeout, exit <code>, error."""
    v = record.get('verdict') or {}
    if 'raised' in v:
        return 'timeout' if v['raised'].startswith('TimeoutExpired') else 'raised'
    if v.get('failure_kind') == 'runtime_crash':
        return f"runtime_crash@{v.get('phase')}"
    report = v.get('report')
    if report is None:
        return f"exit {v.get('exit_code')}"
    if report.get('correct'):
        return 'correct'
    if report.get('failure_kind') == 'correctness':
        return f"correctness@{record.get('cases_run')}"
    return str(report.get('failure_kind'))


def rollout_waiting(runtime, health):
    tickets = Path(runtime) / 'kcoral-tickets'
    live = sum(1 for name in os.listdir(tickets) if not name.startswith('.')) if tickets.is_dir() else 0
    return live + int((health.get('load') or {}).get('requests_waiting') or 0), live


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output')
    parser.add_argument('plan')
    parser.add_argument('--max-requests', type=int, default=60)
    parser.add_argument('--gap', type=float, default=30)
    parser.add_argument('--max-waiting', type=int, default=2)
    parser.add_argument('--rollout-runtime', default='/mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/runtime')
    parser.add_argument('--client', default='tirx-lease-fix')
    parser.add_argument('--baseline', help='a checkout whose judge files the old side measures with (both staged)')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    counter = output / 'requests.count'
    plan = json.loads(Path(args.plan).read_text())
    baseline = Path(args.baseline) / 'setup/tirx-b200' if args.baseline else None

    def judge_file(name, side):
        """A judge file's text on one side: the baseline tree's for the old side of --baseline."""
        if baseline is not None and side == 'old':
            return (baseline / name).read_text()
        return (BASE / name).read_text()

    wrappers = {side: judge_file('remote_executor.py', side) + BUILD for side in ('old', 'new')}
    judge_only = {side: {LAUNCHER: judge_file(LAUNCHER, side), STAGED: judge_file(STAGED, side)}
                  for side in ('old', 'new')}
    records_path = output / 'records.json'
    records = json.loads(records_path.read_text()) if records_path.exists() else []
    done = {(r['name'], r['repeat'], r['side']) for r in records}
    url = os.environ['TIRX_KCORAL_URL']
    headers = {'X-KCoral-Client': args.client}
    last = 0.0
    stop = None
    for index, item in enumerate(plan):
        task_id, worker, reference, files = trusted_files(item['task'], item.get('shape'))
        source = Path(item['source']).read_text()
        # The task's trusted files (task_worker.py, the oracle) are the same task's on both sides.
        # Generated entries (the one-line workers) are not files of either tree.
        side_files = {side: {name: judge_file(name, side) if baseline is not None and side == 'old'
                             and (baseline / name).exists() else text
                             for name, text in files.items()} for side in ('old', 'new')}
        for repeat in range(item.get('repeats', 1)):
            order = ('old', 'new') if (index + repeat) % 2 == 0 else ('new', 'old')
            for side in order:
                if (item['name'], repeat, side) in done:
                    continue
                count = int(counter.read_text()) if counter.exists() else 0
                if count >= args.max_requests:
                    stop = f'request budget of {args.max_requests} reached'
                    break
                with Client(url, headers=headers) as client:
                    while True:
                        health = client.health()
                        waiting, tickets = rollout_waiting(args.rollout_runtime, health)
                        pause = max(0.0, last + args.gap - time.monotonic())
                        if waiting <= args.max_waiting and pause == 0:
                            break
                        print(f'waiting: {waiting} rollout requests waiting ({tickets} tickets), '
                              f'gap {pause:.0f} s', flush=True)
                        time.sleep(max(pause, 30.0 if waiting > args.max_waiting else 0.0))
                    staged = side == 'new' or baseline is not None
                    build_files = {**side_files[side], 'kernel.py': source}
                    judge_files = {**build_files, LAUNCHER: judge_only[side][LAUNCHER],
                                   **({STAGED: judge_only[side][STAGED]} if staged else {})}
                    p = Program()
                    m = p.upload(kind='module', source=wrappers[side])
                    build = p.get_function(module=m, name='build_for_validation', cpu_only=True)
                    prepare = p.get_function(module=m, name='prepare_measure', cpu_only=True)
                    measure = p.get_function(module=m, name='measure_prepared')
                    manifest = p.run(fn=build, args=[build_files, worker, bool(item.get('large_compile')), staged])
                    p.return_(key='evaluation', value=p.run(fn=measure, args=[p.run(fn=prepare, args=[judge_files, worker, manifest])]))
                    counter.write_text(str(count + 1))
                    started = time.monotonic()
                    try:
                        result = client.execute(p, timeout_seconds=895 if item.get('large_compile') else 600,
                                                output_limit_bytes=2000000)
                    except Exception as error:  # 503, transport: a judge error
                        stop = f'judge error: {type(error).__name__}: {error}'
                        last = time.monotonic()
                        break
                    last = time.monotonic()
                service = asdict(result)
                service.pop('results', None)
                record = {'name': item['name'], 'category': item['category'], 'task': item['task'],
                          'shape': item.get('shape'), 'repeat': repeat, 'side': side,
                          'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
                          'client_seconds': round(last - started, 3), 'health_load': health.get('load'),
                          'rollout_waiting': waiting,
                          'service': {k: service.get(k) for k in ('status', 'request_id', 'queue_ms', 'elapsed_ms',
                                                                   'lease_wait_ms', 'lease_held_ms', 'error')}}
                if result.status == 'COMPLETED':
                    envelope = result.results['evaluation']
                    record['verdict'] = verdict(envelope)
                    report = json.loads(envelope['stdout']) if envelope['exit_code'] == 0 else {}
                    record.update(latency_ms=report.get('latency_ms'), baseline_ms=report.get('baseline_ms'),
                                  cases_run=len(report.get('correctness_cases') or []), marks=envelope.get('marks'),
                                  worker_cpu_seconds=envelope.get('worker_cpu_seconds'),
                                  stderr_tail=envelope['stderr'][-1500:])
                    marks = envelope.get('marks') or {}
                    if isinstance(marks.get('measure'), list):
                        record['measure_run_seconds'] = round(marks['measure'][1] - marks['measure'][0], 3)
                elif (result.error or {}).get('kind') == 'engine' and str((result.error or {}).get('message', '')).startswith('TimeoutExpired'):
                    record['verdict'] = verdict(None, result.error)  # the kernel's own timeout: a verdict
                elif 'validation build did not prepare' in str((result.error or {}).get('message', '')):
                    record['build_failed'] = str(result.error.get('message'))[:1500]  # the kernel's, not the judge's
                else:
                    record['judge_error'] = result.error
                    stop = f"judge error: {str(result.error)[:300]}"
                record['summary'] = summary_of(record)
                records.append(record)
                records_path.write_text(json.dumps(records, indent=2) + '\n')
                print(json.dumps({k: record.get(k) for k in ('name', 'repeat', 'side', 'summary', 'latency_ms',
                                                            'measure_run_seconds', 'client_seconds')}
                                 | {'lease_ms': [record['service']['lease_wait_ms'], record['service']['lease_held_ms']]}),
                      flush=True)
                if stop:
                    break
            if stop:
                break
        if stop:
            break
    write_summary(output, records)
    if stop:
        print('stopped: ' + stop, flush=True)
        sys.exit(1)


def write_summary(output, records):
    summary = {}
    for name in dict.fromkeys(r['name'] for r in records):
        rows = [r for r in records if r['name'] == name]
        entry = {'category': rows[0]['category'], 'task': rows[0]['task'], 'shape': rows[0]['shape']}
        for side in ('old', 'new'):
            mine = [r for r in rows if r['side'] == side]
            held = [r['service']['lease_held_ms'] for r in mine if r['service'].get('lease_held_ms') is not None]
            runs = [r['measure_run_seconds'] for r in mine if r.get('measure_run_seconds') is not None]
            latency = [r['latency_ms'] for r in mine if r.get('latency_ms')]
            entry[side] = {'verdicts': [r['summary'] for r in mine], 'latency_ms': latency,
                           'baseline_ms': [r['baseline_ms'] for r in mine if r.get('baseline_ms')],
                           'lease_held_ms': held, 'measure_run_seconds': runs,
                           'median_latency_ms': median(latency) if latency else None,
                           'median_lease_held_ms': median(held) if held else None}
        old = {json.dumps(r['verdict'], sort_keys=True) for r in rows if r['side'] == 'old' and 'verdict' in r}
        new = {json.dumps(r['verdict'], sort_keys=True) for r in rows if r['side'] == 'new' and 'verdict' in r}
        entry['verdicts_identical'] = bool(old) and old == new
        summary[name] = entry
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
