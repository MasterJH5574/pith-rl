"""Operator-only: grade start kernels once, for episodes to reuse (examples/tirx_agent/start_grade.py).

For each variant it sends the start kernel's exact bytes through the production evaluator, CheckedEvaluator
(the CPU gate, our build, the kcoral judge), as an episode would: one evaluate, then the final evaluation's
three rechecks. That is 4 judge requests per variant, more only when a request ends without a verdict for
one of our reasons (final_evaluation's retries). It writes OUTPUT_DIR/graded/<sha256>.json; copy that into
setup/tirx-b200/start-kernels/graded/ and commit it. The full reports stay in OUTPUT_DIR.

Run it with the executor and checkout the episodes will use: the grade is valid only for the same sandbox
image, gate files, judge files, compiler, judge GPU and calibration.

No file is written unless every request passed, the grade would be used by such an episode
(start_grade.problem, which also wants the evaluate within 5% of the rechecks' median), and the median is
within 5% of another recheck (score_rechecks). All episodes share these numbers, so an outlier would not
average out over them. Nor when the median is over 5% faster than the variant's recorded latency_ms: under
the default reward (performance_reward.gate_log) an episode that returned the start kernel unchanged would
then earn more than start_f. Update latency_ms first.

usage (through with_kcoral_tunnel.sh; see grade_start_kernel.sh):
  grade_start_kernel.py OUTPUT_DIR VARIANT...
"""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from examples.tirx_agent import start_grade, start_kernel  # noqa: E402
from examples.tirx_agent.performance_reward import REWARD_DEFAULTS, final_evaluation, judge_unanswered  # noqa: E402
from examples.tirx_agent.task_registry import get_task  # noqa: E402

# An evaluate the judge refused as busy or dropped ran nothing; it is sent again after each of these waits.
UNANSWERED_DELAYS = (30, 60, 120)


async def first_evaluate(evaluator, source, metadata, sleep):
    for delay in (*UNANSWERED_DELAYS, None):
        try:
            return await evaluator(source, metadata)
        except Exception as error:
            if delay is None or not judge_unanswered(error):
                raise
            print(f'{error}; again in {delay} s', flush=True)
            await sleep(delay)


async def grade(variant, evaluator, identity, output, sleep=asyncio.sleep, retries=None):
    """Grade one variant and write its file; its path. Raises, writing none, on anything but a clean grade."""
    metadata = {'task_id': get_task(variant.task).shape().task_id}
    record = {'variant': variant.id, 'evaluate': None, 'final': None}
    try:
        evaluate = record['evaluate'] = await first_evaluate(evaluator, variant.source, metadata, sleep)
        if not (evaluate.get('correct') and evaluate.get('eligible')):
            raise RuntimeError(f"The evaluate did not pass: {evaluate.get('failure_kind')} "
                               f"{str(evaluate.get('error'))[:500]}")
        final = record['final'] = await final_evaluation(evaluator, variant.source, metadata, retries=retries)
        score = final['performance_score']
        if score.get('reward') is None or score.get('failure_kind') is not None:
            raise RuntimeError(f"The final evaluation did not pass: {score.get('failure_kind')} "
                               f"{str(final.get('error'))[:500]}")
        content = start_grade.build(variant, evaluate, final, identity,
                                    datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
        print(f"{variant.id}: evaluate {evaluate['latency_ms']} ms, rechecks {score['latencies_ms']} ms, recorded "
              f'{variant.latency_ms} ms', flush=True)
        reason = start_grade.problem(json.loads(json.dumps(content)), variant, identity)
        if reason:
            raise RuntimeError(f'An episode would not use this grade: {reason}')
        if not score['timing_consistent_within_5_percent']:
            raise RuntimeError('The rechecks differ by more than 5%; grade it again')
        speedup = variant.latency_ms / score['median_latency_ms']
        if speedup > 1 + REWARD_DEFAULTS['start_min_speedup']:
            raise RuntimeError(f'{speedup:.3f}x faster than the recorded latency_ms, so the unchanged start kernel '
                               'would score as an improvement; update latency_ms first')
        path = Path(output) / 'graded' / f'{variant.sha256}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, indent=1) + '\n')
        return path
    finally:
        (Path(output) / f'{variant.id}.json').write_text(json.dumps(record, indent=1, default=str))


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('variants', nargs='+')
    args = parser.parse_args()
    from examples.tirx_agent.checked_evaluator import CheckedEvaluator
    from examples.tirx_agent.environment import sandbox_runtime
    from examples.tirx_agent.kcoral_evaluator import default_image
    variants = [start_kernel.get_variant(name) for name in dict.fromkeys(args.variants)]  # refuse a wrong name before any request
    runtime = sandbox_runtime()
    failed = []
    for variant in variants:
        image = default_image(runtime, variant.task)
        directory = args.output / 'evaluations' / variant.id
        directory.mkdir(parents=True, exist_ok=True)
        evaluator = CheckedEvaluator(directory, image, os.environ['TIRX_KCORAL_URL'], task=variant.task,
                                     execution_runtime=runtime)
        try:
            path = await grade(variant, evaluator, start_grade.evaluator_identity(variant.task, image, runtime),
                               args.output)
            print(f'{variant.id}: graded, {path}', flush=True)
        except Exception as error:  # noqa: BLE001 (the other variants still get their grade)
            failed.append(variant.id)
            print(f'{variant.id}: NOT graded: {type(error).__name__}: {error}', flush=True)
    if failed:
        raise SystemExit(f'Not graded: {", ".join(failed)}')


if __name__ == '__main__':
    asyncio.run(main())
