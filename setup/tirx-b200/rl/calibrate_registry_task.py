"""Operator-only B200 reference-time calibration of a registry task (after calibrate_harness_timing.py).

Sends the task's reference kernel (rl/controls/<task>.py, a correct kernel that passes the CPU gate)
through the production evaluator, CheckedEvaluator: the CPU gate, our judge-prepare build, then the
kcoral judge, nine times in a row. Every report must be correct and eligible with the pinned harness
timer, and the sources the judge hashed must be this checkout's. A negative control (--negative, a
kernel the oracle must reject) is evaluated once and must fail with failure_kind correctness.

It prints (and writes as harness-calibration-entry.json) the entry to move from
harness-calibration.json "pending" into "tasks":
- reference_ms: the median latency of the reference kernel over the nine requests (as for GEMM and
  attention, whose reference_ms is their control's measured time). --reference baseline takes the
  median Torch baseline (baseline_ms) instead; choose one before activating the task.
- baseline_ms: the median baseline time; rollouts refuse a judge whose baseline drifts more than 10%
  from it (performance_reward.expected_baseline_ms). Calibration itself is refused when the judge's
  baseline drifts more than 3% from a pinned one or across the nine requests.
- worker, worker_sha256, reference_sha256: the shape's judge entry and oracle module, as the judge
  hashed them; timing_backends: the timer's backends, identical in every report.
Nothing is written into the registry; set the task's status to active by hand afterwards.

usage (through with_kcoral_tunnel.sh; see calibrate_registry_task.sh):
  calibrate_registry_task.py OUTPUT_DIR TASK [--kernel PATH] [--negative PATH] [--reference control|baseline]
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from examples.tirx_agent.checked_evaluator import CheckedEvaluator  # noqa: E402
from examples.tirx_agent.environment import sandbox_runtime  # noqa: E402
from examples.tirx_agent.kcoral_evaluator import default_image  # noqa: E402
from examples.tirx_agent.performance_reward import BASELINE_DRIFT_CALIBRATION, HARNESS_CALIBRATION  # noqa: E402
from examples.tirx_agent.task_registry import get_task, trusted_files  # noqa: E402

REQUESTS = 9


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def check_report(report, task_id, files, worker, reference_name):
    """Why this report cannot be calibration evidence, or None."""
    if not (report.get('correct') and report.get('eligible') and report.get('numerically_correct')):
        return f"not correct and eligible: {report.get('failure_kind')} {str(report.get('error'))[:500]}"
    if report.get('task_id') != task_id or report.get('timer_id') != HARNESS_CALIBRATION['timer_id']:
        return f"task {report.get('task_id')} / timer {report.get('timer_id')}"
    hashes = report.get('trusted_source_hashes', {})
    for name, pinned in HARNESS_CALIBRATION['timing_sha256'].items():
        if hashes.get(name) != pinned:
            return f'timing source {name} differs from the pinned harness timer'
    if hashes.get(worker) != digest(files[worker]) or report.get('reference_sha256') != digest(files[reference_name]):
        return 'worker or oracle hash differs from this checkout'
    return None


def baseline_spread(reports):
    """The largest relative distance of a request's baseline_ms from their median. Past
    BASELINE_DRIFT_CALIBRATION the judge's timing moved during the calibration, which is refused."""
    middle = median(r['baseline_ms'] for r in reports)
    return max(abs(r['baseline_ms'] / middle - 1) for r in reports)


def entry(reports, worker, files, reference_name, reference):
    backends = {json.dumps(r['timing_backends']) for r in reports}
    if len(backends) != 1:
        raise RuntimeError(f'Timing backends differ between requests: {sorted(backends)}')
    field = 'latency_ms' if reference == 'control' else 'baseline_ms'
    return {'reference_ms': median(r[field] for r in reports), 'baseline_ms': median(r['baseline_ms'] for r in reports),
            'worker': worker,
            'worker_sha256': digest(files[worker]), 'reference_sha256': digest(files[reference_name]),
            'timing_backends': reports[0]['timing_backends']}


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output')
    parser.add_argument('task')
    parser.add_argument('--kernel')
    parser.add_argument('--negative')
    parser.add_argument('--reference', choices=('control', 'baseline'), default='control')
    args = parser.parse_args()
    task = get_task(args.task)
    shape = task.shape()
    kernel = Path(args.kernel) if args.kernel else ROOT / 'setup/tirx-b200/rl/controls' / f'{task.name}.py'
    source = kernel.read_text()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    task_id, worker, reference_name, files = trusted_files(task.name)
    runtime = sandbox_runtime()
    evaluator = CheckedEvaluator(output / 'evaluations', default_image(runtime, task.name),
                                 os.environ['TIRX_KCORAL_URL'], task=task.name, execution_runtime=runtime,
                                 baseline_drift=BASELINE_DRIFT_CALIBRATION)
    (output / 'evaluations').mkdir(exist_ok=True)
    result = {'status': 'running', 'task': task.name, 'task_id': task_id, 'kernel': str(kernel),
              'source_sha256': digest(source), 'reference': args.reference, 'reports': [], 'triples': []}
    try:
        for i in range(REQUESTS):
            report = await evaluator(source, {'task_id': task_id})
            result['reports'].append(report)
            problem = check_report(report, task_id, files, worker, reference_name)
            if problem:
                raise RuntimeError(f'Request {i + 1}: {problem}')
            if (i + 1) % 3 == 0:
                times = sorted(r['latency_ms'] for r in result['reports'][-3:])
                result['triples'].append({'latencies_ms': times, 'median_ms': median(times),
                                          'within_5_percent': min(times[1] / times[0], times[2] / times[1]) <= 1.05})
            (output / 'result.json').write_text(json.dumps(result, indent=2))
            print(f"Request {i + 1}/{REQUESTS}: reference={report['latency_ms'] * 1000:.3f} us "
                  f"torch={report['baseline_ms'] * 1000:.3f} us", flush=True)
        if args.negative:
            bad = await evaluator(Path(args.negative).read_text(), {'task_id': task_id})
            result['negative_control'] = bad
            if bad.get('correct') or bad.get('failure_kind') != 'correctness':
                raise RuntimeError(f"Negative control was not rejected as incorrect: {bad.get('failure_kind')}")
        spread = baseline_spread(result['reports'])
        result['baseline_spread_relative'] = spread
        if spread > BASELINE_DRIFT_CALIBRATION:
            raise RuntimeError(f'The judge baseline varied by {spread:.1%} across the requests '
                               f'(limit {BASELINE_DRIFT_CALIBRATION:.0%}); not calibrating on a drifting judge')
        result['entry'] = entry(result['reports'], worker, files, reference_name, args.reference)
        result['status'] = 'completed'
        (output / 'harness-calibration-entry.json').write_text(json.dumps({shape.task_id: result['entry']}, indent=2) + '\n')
        print(json.dumps({shape.task_id: result['entry']}, indent=2))
        if not all(t['within_5_percent'] for t in result['triples']):
            print('warning: a triple varies by more than 5 percent; consider repeating', flush=True)
    except BaseException as error:
        result.update(status='failed', error=str(error))
        raise
    finally:
        (output / 'result.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
