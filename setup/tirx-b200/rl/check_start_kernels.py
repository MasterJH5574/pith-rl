"""Operator-only: verify start kernels, once when they are added and again as a step of every release
(examples/tirx_agent/start_grade.py).

Each kernel's exact bytes go through the production evaluator, CheckedEvaluator (the CPU gate, our build and
the judge's correctness cases), as an episode's evaluate would send them: one judge request per kernel, more only
when a request ends without a verdict for one of our reasons. OUTPUT_DIR/correctness/<sha256>.json gets every
verdict, passed or failed; copy the files into setup/tirx-b200/start-kernels/correctness/ and commit them. A
stored failure stops every run with "start_kernel_pregraded", so fix the checker, or remove the variant and its
record. The full reports stay in OUTPUT_DIR. No latency is stored: the runs time the kernels themselves.

A kernel the check could not reach a verdict on gets no file (its earlier one stays valid) and makes the exit
status 1, as a failure does. A pass over 2% faster than the variant's recorded latency_ms is printed: under the
default reward (performance_reward.gate_log) an episode that returned the start kernel unchanged would earn more
than start_f, so latency_ms needs an update.

usage (through with_kcoral_tunnel.sh; see check_start_kernels.sh):
  check_start_kernels.py OUTPUT_DIR [--parallel N] [VARIANT...]   (default: every variant)
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from examples.tirx_agent import start_grade, start_kernel  # noqa: E402
from examples.tirx_agent.performance_reward import REWARD_DEFAULTS, failure_credit  # noqa: E402
from examples.tirx_agent.task_registry import get_task  # noqa: E402

# An evaluate the judge refused as busy or dropped ran nothing; it is sent again after each of these waits.
UNANSWERED_DELAYS = (30, 60, 120)


async def evaluate(evaluator, variant, sleep):
    metadata = {'task_id': get_task(variant.task).shape(variant.shape).task_id}
    for delay in (*UNANSWERED_DELAYS, None):
        try:
            return await evaluator(variant.source, metadata)
        except Exception as error:
            from examples.tirx_agent.kcoral_evaluator import EvaluationInfrastructureError, judge_retry
            if not isinstance(error, EvaluationInfrastructureError) or not judge_retry(error, delay is not None):
                raise
            print(f'{variant.id}: {error}; again in {delay} s', flush=True)
            await sleep(delay)


async def check(variant, evaluator, identity, output, sleep=asyncio.sleep):
    """Check one variant and write its record; whether it passed. Raises, writing none, without a verdict."""
    from examples.tirx_agent.checked_evaluator import needs_large_compile
    report = await evaluate(evaluator, variant, sleep)
    (Path(output) / f'{variant.id}.json').write_text(json.dumps(report, indent=1, default=str))
    passed = bool(report.get('correct') and report.get('eligible'))
    if not passed and failure_credit(report) is None:
        raise RuntimeError(f"no verdict: {report.get('failure_kind')} {str(report.get('error'))[:500]}")
    start_grade.write_json(Path(output) / 'correctness' / f'{variant.sha256}.json',
                           start_grade.correctness_record(variant, report, identity,
                                                          needs_large_compile(report.get('cpu_checks') or {})))
    if not passed:
        print(f"{variant.id}: FAILED: {report.get('failure_kind')} {str(report.get('error'))[:500]}", flush=True)
        return False
    print(f"{variant.id}: correct, {report['latency_ms']} ms, recorded {variant.latency_ms} ms", flush=True)
    speedup = variant.latency_ms / report['latency_ms']
    if speedup > 1 + REWARD_DEFAULTS['start_min_speedup']:
        print(f'{variant.id}: {speedup:.3f}x faster than the recorded latency_ms, so the unchanged start kernel '
              'would score as an improvement; update latency_ms', flush=True)
    return True


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('variants', nargs='*')
    parser.add_argument('--parallel', type=int, default=4, help='kernels checked at a time (a CPU gate each)')
    args = parser.parse_args()
    from examples.tirx_agent.checked_evaluator import CheckedEvaluator
    from examples.tirx_agent.environment import sandbox_runtime
    from examples.tirx_agent.kcoral_evaluator import default_image
    names = args.variants or start_kernel.variants()
    variants = [start_kernel.get_variant(name) for name in dict.fromkeys(names)]  # refuse a wrong name before any request
    runtime, slots = sandbox_runtime(), asyncio.Semaphore(args.parallel)

    async def one(variant):
        async with slots:
            image = default_image(runtime, variant.task)
            directory = args.output / 'evaluations' / variant.id
            directory.mkdir(parents=True, exist_ok=True)
            evaluator = CheckedEvaluator(directory, image, os.environ['TIRX_KCORAL_URL'], task=variant.task,
                                         size=variant.shape, execution_runtime=runtime)
            try:
                return await check(variant, evaluator, start_grade.evaluator_identity(variant, image, runtime),
                                   args.output)
            except Exception as error:  # noqa: BLE001 (the other kernels still get their check)
                print(f'{variant.id}: NOT checked: {type(error).__name__}: {error}', flush=True)
                return False
    passed = await asyncio.gather(*map(one, variants))
    if not all(passed):
        raise SystemExit('Not verified: ' + ', '.join(v.id for v, ok in zip(variants, passed) if not ok))


if __name__ == '__main__':
    asyncio.run(main())
