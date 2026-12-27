"""A timing-only request against a full evaluation on the shared B200 judge (operator diagnostic).

For each start kernel it sends --pairs pairs of requests, a full staged measure and one with the manifest's
timing_only (start_grade.py), alternating which goes first, through this checkout's judge files and
validate_staged_measure.py's way of building on the judge host (so it needs no executor). It checks that
- the full measure passes and the timing-only one gives a timing, no verdict and no test case;
- both name the same kernel, task, reference, timer, compiler and timing backends;
- the median latency_ms agrees within --tolerance (and baseline_ms, in records that have it);
- the timing-only requests hold the GPU lease no longer than the full ones.
It exits 1 when a check fails or the judge errs. OUTPUT/records.json keeps each request, OUTPUT/summary.json the
checks. Run again with the same OUTPUT it sends only the requests that gave no timing yet, so it can be stopped
at any time and run one task at a time.

One request at a time, at least --gap seconds apart, and none while more than --max-waiting rollout requests
wait. Default: the fastest start kernel of each task whose reference is staged, 5 pairs each. It prints how many
requests are left and the GPU seconds they are expected to take; --plan stops there.

usage (through with_kcoral_tunnel.sh; see validate_start_timing.sh): validate_start_timing.py OUTPUT [TASK or VARIANT...]
       [--pairs 5] [--gap 30] [--max-waiting 2] [--tolerance 0.02] [--rollout-runtime DIR] [--plan]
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

from validate_staged_measure import BASE, BUILD, LAUNCHER, STAGED, rollout_waiting

from examples.tirx_agent.start_kernel import get_variant, variants  # noqa: E402 (validate_staged_measure sets the path)
from examples.tirx_agent.task_registry import trusted_files  # noqa: E402
from kcoral.client import Client, Program  # noqa: E402

# The GPU lease of one request until this run has measured its own: a guess on the high side.
LEASE_SECONDS = 10
SAME = ('sha256', 'task_id', 'reference_sha256', 'timer_id', 'compiler_version', 'timing_backends')
MARK = r'''

def only_time_for_validation(manifest):
    """Operator validation only: the manifest of a timing-only request."""
    return {**manifest, 'timing_only': True}
'''


def chosen(names):
    """The variants named, a task's name standing for its fastest one; by default every staged start task's."""
    every = variants()
    fastest = {}
    for variant in sorted(every.values(), key=lambda v: v.latency_ms):
        if 'task_worker.py' in trusted_files(variant.task, variant.shape)[3]:  # as KcoralEvaluator.staged
            fastest.setdefault(variant.task, variant)
    picked = [fastest.get(name) or get_variant(name) for name in names] or list(fastest.values())
    return list({variant.id: variant for variant in picked}.values())


def judge_files(variant):
    _, worker, _, files = trusted_files(variant.task, variant.shape)
    files = {**files, 'kernel.py': variant.source}
    return worker, files, {**files, **{name: (BASE / name).read_text() for name in (LAUNCHER, STAGED)}}


def files_digest(variant):
    """Of all a request sends: one kernel's records are comparable only when it is the same."""
    sent = [*judge_files(variant), (BASE / 'remote_executor.py').read_text() + BUILD + MARK]
    return hashlib.sha256(json.dumps(sent, sort_keys=True).encode()).hexdigest()


def remaining(records, variant, pairs):
    """[(pair, timing_only)] of the requests that gave no timing yet, in order; the first of a pair alternates."""
    done = {(r['pair'], r['timing_only']) for r in records if r['variant'] == variant.id and timed(r)}
    return [(pair, only) for pair in range(pairs) for only in ((False, True) if pair % 2 == 0 else (True, False))
            if (pair, only) not in done]


def timed(record):
    return bool((record.get('report') or {}).get('latency_ms'))


def expected_seconds(records, left):
    """The GPU lease seconds of the requests in left ([(variant, pair, timing_only)]): each its kernel's median so far."""
    def one(variant, only):
        held = [r['lease_held_ms'] for r in records if timed(r) and r['lease_held_ms']
                and (r['variant'], r['timing_only']) == (variant.id, only)]
        return median(held) / 1000 if held else LEASE_SECONDS
    return sum(one(variant, only) for variant, _, only in left)


def program(variant, timing_only):
    worker, files, sent = judge_files(variant)
    p = Program()
    m = p.upload(kind='module', source=(BASE / 'remote_executor.py').read_text() + BUILD + MARK)

    def call(name, *args, cpu_only=True):
        return p.run(fn=p.get_function(module=m, name=name, **({'cpu_only': True} if cpu_only else {})), args=list(args))
    manifest = call('build_for_validation', files, worker, False, True)
    if timing_only:
        manifest = call('only_time_for_validation', manifest)
    p.return_(key='evaluation', value=call('measure_prepared', call('prepare_measure', sent, worker, manifest),
                                           cpu_only=False))
    return p


def compare(rows, tolerance):
    """The checks of one kernel's records: {check: passed} and the numbers behind them."""
    full, only = ([r for r in rows if r['timing_only'] is flag] for flag in (False, True))
    times = {key: [median(r['report'][key] for r in side) for side in (full, only)]
             for key in ('latency_ms', 'baseline_ms') if all(r['report'].get(key) for r in rows)}
    held = [median(r['lease_held_ms'] for r in side) for side in (full, only)]
    checks = {'full_measure_passes': all(r['report'].get('correct') is True for r in full),
              'timing_only_has_no_verdict': all(
                  r['report'].get('timing_only') is True and r['report'].get('correct') is False
                  and r['report'].get('failure_kind') is None and 'correctness_cases' not in r['report'] for r in only),
              'same_identity': len({json.dumps([r['report'].get(k) for k in SAME]) for r in rows}) == 1,
              **{key.replace('_ms', '_agrees'): abs(b / a - 1) <= tolerance for key, (a, b) in times.items()},
              'lease_no_longer': held[1] <= held[0]}
    return {'checks': checks, 'pairs': len(only),
            **{key: {'full': a, 'timing_only': b, 'ratio': b / a} for key, (a, b) in times.items()},
            'lease_held_ms': {'full': held[0], 'timing_only': held[1]},
            **{f'all_{key}': {'full': [r['report'][key] for r in full], 'timing_only': [r['report'][key] for r in only]}
               for key in times}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('names', nargs='*', help='tasks or start-kernel variants')
    parser.add_argument('--pairs', type=int, default=5)
    parser.add_argument('--gap', type=float, default=30)
    parser.add_argument('--max-waiting', type=int, default=2)
    parser.add_argument('--tolerance', type=float, default=.02)
    parser.add_argument('--rollout-runtime', default=os.environ.get('TIRX_ROLLOUT_RUNTIME'),
                        help="the rollouts' workspace/runtime, whose waiting requests go first (TIRX_ROLLOUT_RUNTIME)")
    parser.add_argument('--plan', action='store_true', help='print what is left to send and stop')
    args = parser.parse_args()
    picked = chosen(args.names)  # refuse a wrong name before any request
    path = args.output / 'records.json'
    records = json.loads(path.read_text()) if path.exists() else []
    digests = {variant.id: files_digest(variant) for variant in picked}
    if any(r['files_sha256'] != digests.get(r['variant'], r['files_sha256']) for r in records):
        sys.exit(f'{path} was made with other judge files; use a new OUTPUT')
    left = [(variant, *request) for variant in picked for request in remaining(records, variant, args.pairs)]
    print(f'{len(left)} requests to send, about {expected_seconds(records, left):.0f} GPU seconds, at least '
          f'{max(0, len(left) - 1) * args.gap / 60:.0f} min: ' + ', '.join(v.id for v in picked), flush=True)
    if args.plan:
        return
    if not args.rollout_runtime:
        parser.error("name the rollouts' runtime directory: --rollout-runtime or TIRX_ROLLOUT_RUNTIME")
    args.output.mkdir(parents=True, exist_ok=True)
    for number, (variant, pair, timing_only) in enumerate(left):
        time.sleep(args.gap if number else 0)
        with Client(os.environ['TIRX_KCORAL_URL'], headers={'X-KCoral-Client': 'tirx-start-timing'}) as client:
            while rollout_waiting(args.rollout_runtime, client.health())[0] > args.max_waiting:
                print('waiting for the rollouts', flush=True)
                time.sleep(30)
            result = client.execute(program(variant, timing_only), timeout_seconds=600, output_limit_bytes=2000000)
        service = asdict(result)
        record = {'variant': variant.id, 'pair': pair, 'timing_only': timing_only, 'files_sha256': digests[variant.id],
                  'status': result.status, 'request_id': result.request_id, 'error': service.get('error'),
                  'lease_held_ms': service.get('lease_held_ms')}
        records.append(record)
        if result.status == 'COMPLETED':
            envelope = result.results['evaluation']
            record.update(exit_code=envelope['exit_code'], marks=envelope.get('marks'),
                          stderr_tail=envelope['stderr'][-1500:],
                          report=json.loads(envelope['stdout']) if envelope['exit_code'] == 0 else {})
        path.write_text(json.dumps(records, indent=1, default=str) + '\n')
        if not timed(record):
            sys.exit(f'stopped: no timing from {variant.id} (timing_only {timing_only}): see records.json')
        print(json.dumps({k: record[k] for k in ('variant', 'pair', 'timing_only', 'lease_held_ms')}
                         | {k: record['report'].get(k) for k in ('latency_ms', 'baseline_ms')})
              + f'; {len(left) - number - 1} left, about {expected_seconds(records, left[number + 1:]):.0f} GPU seconds',
              flush=True)
    summary = {variant.id: compare([r for r in records if r['variant'] == variant.id and timed(r)], args.tolerance)
               for variant in picked}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1), flush=True)
    if not all(all(kernel['checks'].values()) for kernel in summary.values()):
        sys.exit('FAILED: see summary.json')
    print('passed', flush=True)


if __name__ == '__main__':
    main()
