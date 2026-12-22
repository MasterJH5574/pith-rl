"""A timing-only request against a full evaluation on the shared B200 judge (operator diagnostic).

For each start kernel it sends --pairs pairs of requests, a full staged measure and one with the manifest's
timing_only (start_grade.py), alternating which goes first, through this checkout's judge files and
validate_staged_measure.py's way of building on the judge host (so it needs no executor). It checks that
- the full measure passes and the timing-only one gives a timing, no verdict and no test case;
- both name the same kernel, task, reference, timer, compiler and timing backends;
- the median latencies agree within --tolerance;
- the timing-only requests hold the GPU lease no longer than the full ones.
It exits 1 when a check fails or the judge errs. OUTPUT/records.json keeps each request, OUTPUT/summary.json the checks.

One request at a time, at least --gap seconds apart, and none while more than --max-waiting rollout requests
wait. Default: 2 kernels, 2 pairs, 8 requests.

usage (through with_kcoral_tunnel.sh; see validate_start_timing.sh): validate_start_timing.py OUTPUT [VARIANT...]
       [--pairs 2] [--gap 30] [--max-waiting 2] [--tolerance 0.03] [--rollout-runtime DIR]
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

from validate_staged_measure import BASE, BUILD, LAUNCHER, STAGED, rollout_waiting

from examples.tirx_agent.start_kernel import get_variant  # noqa: E402 (validate_staged_measure sets the path)
from examples.tirx_agent.task_registry import trusted_files  # noqa: E402
from kcoral.client import Client, Program  # noqa: E402

VARIANTS = ('gemm_swiglu__start_slow_3f3f04f6', 'gemm_swiglu__start_best_2948674e')
SAME = ('sha256', 'task_id', 'reference_sha256', 'timer_id', 'compiler_version', 'timing_backends')
MARK = r'''

def only_time_for_validation(manifest):
    """Operator validation only: the manifest of a timing-only request."""
    return {**manifest, 'timing_only': True}
'''


def program(variant, timing_only):
    _, worker, _, files = trusted_files(variant.task)
    files = {**files, 'kernel.py': variant.source}
    p = Program()
    m = p.upload(kind='module', source=(BASE / 'remote_executor.py').read_text() + BUILD + MARK)

    def call(name, *args, cpu_only=True):
        return p.run(fn=p.get_function(module=m, name=name, **({'cpu_only': True} if cpu_only else {})), args=list(args))
    manifest = call('build_for_validation', files, worker, False, True)
    if timing_only:
        manifest = call('only_time_for_validation', manifest)
    judge_files = {**files, **{name: (BASE / name).read_text() for name in (LAUNCHER, STAGED)}}
    p.return_(key='evaluation', value=call('measure_prepared', call('prepare_measure', judge_files, worker, manifest),
                                           cpu_only=False))
    return p


def compare(rows, tolerance):
    """The checks of one kernel's records: {check: passed} and the numbers behind them."""
    full, only = ([r for r in rows if r['timing_only'] is flag] for flag in (False, True))
    latency = [median(r['report']['latency_ms'] for r in side) for side in (full, only)]
    held = [median(r['lease_held_ms'] for r in side) for side in (full, only)]
    checks = {'full_measure_passes': all(r['report'].get('correct') is True for r in full),
              'timing_only_has_no_verdict': all(
                  r['report'].get('timing_only') is True and r['report'].get('correct') is False
                  and r['report'].get('failure_kind') is None and 'correctness_cases' not in r['report'] for r in only),
              'same_identity': len({json.dumps([r['report'].get(k) for k in SAME]) for r in rows}) == 1,
              'latency_agrees': abs(latency[1] / latency[0] - 1) <= tolerance,
              'lease_no_longer': held[1] <= held[0]}
    return {'checks': checks, 'latency_ms': {'full': latency[0], 'timing_only': latency[1]},
            'lease_held_ms': {'full': held[0], 'timing_only': held[1]},
            'all_latency_ms': {'full': [r['report']['latency_ms'] for r in full],
                               'timing_only': [r['report']['latency_ms'] for r in only]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('variants', nargs='*', default=VARIANTS)
    parser.add_argument('--pairs', type=int, default=2)
    parser.add_argument('--gap', type=float, default=30)
    parser.add_argument('--max-waiting', type=int, default=2)
    parser.add_argument('--tolerance', type=float, default=.03)
    parser.add_argument('--rollout-runtime', default='/mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/runtime')
    args = parser.parse_args()
    variants = [get_variant(name) for name in args.variants]  # refuse a wrong name before any request
    args.output.mkdir(parents=True, exist_ok=True)
    records, summary = [], {}
    for variant in variants:
        for pair in range(args.pairs):
            for timing_only in ((False, True) if pair % 2 == 0 else (True, False)):
                with Client(os.environ['TIRX_KCORAL_URL'], headers={'X-KCoral-Client': 'tirx-start-timing'}) as client:
                    time.sleep(args.gap if records else 0)
                    while rollout_waiting(args.rollout_runtime, client.health())[0] > args.max_waiting:
                        print('waiting for the rollouts', flush=True)
                        time.sleep(30)
                    result = client.execute(program(variant, timing_only), timeout_seconds=600, output_limit_bytes=2000000)
                service = asdict(result)
                record = {'variant': variant.id, 'timing_only': timing_only, 'status': result.status,
                          'request_id': result.request_id, 'error': service.get('error'),
                          'lease_held_ms': service.get('lease_held_ms')}
                records.append(record)
                if result.status == 'COMPLETED':
                    envelope = result.results['evaluation']
                    record.update(exit_code=envelope['exit_code'], marks=envelope.get('marks'),
                                  stderr_tail=envelope['stderr'][-1500:],
                                  report=json.loads(envelope['stdout']) if envelope['exit_code'] == 0 else {})
                (args.output / 'records.json').write_text(json.dumps(records, indent=1, default=str) + '\n')
                if not (record.get('report') or {}).get('latency_ms'):
                    sys.exit(f"stopped: no timing from {variant.id} (timing_only {timing_only}): see records.json")
                print(json.dumps({k: record[k] for k in ('variant', 'timing_only', 'lease_held_ms')}
                                 | {'latency_ms': record['report']['latency_ms']}), flush=True)
        summary[variant.id] = compare([r for r in records if r['variant'] == variant.id], args.tolerance)
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
        print(variant.id, json.dumps(summary[variant.id]), flush=True)
    if not all(all(kernel['checks'].values()) for kernel in summary.values()):
        sys.exit('FAILED: see summary.json')
    print('passed', flush=True)


if __name__ == '__main__':
    main()
