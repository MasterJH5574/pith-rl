"""Operator controls through promoted Enroot and the pinned remote B200 judge."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from examples.tirx_agent.checked_evaluator import CheckedEvaluator
from examples.tirx_agent.environment import sandbox_runtime
from examples.tirx_agent.kcoral_evaluator import EvaluationInfrastructureError
from examples.tirx_agent.performance_reward import score_rechecks


async def main():
    output = Path(sys.argv[1]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = sandbox_runtime()
    for name, digest in runtime['execution_sha256'].items():
        if hashlib.sha256((REPO / 'examples/tirx_agent' / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Executor changed since promotion: ' + name)
    results = {'passed': False, 'runtime_id': runtime['runtime_id'], 'controls': {}}

    async def evaluate(evaluator, source):
        deadline = time.monotonic() + 900
        while True:
            try:
                return await evaluator(source, {'task_id': evaluator.gpu.task_id})
            except EvaluationInfrastructureError as error:
                if str(error) != 'kcoral is busy; retry when idle' or time.monotonic() >= deadline:
                    raise
                await asyncio.sleep(30)

    try:
        for task in ('gemm', 'attention'):
            source = (Path(__file__).parent / 'controls' / (task + '.py')).read_text()
            directory = output / task
            directory.mkdir()
            evaluator = CheckedEvaluator(directory, runtime['tasks'][task]['source_image'],
                os.environ['TIRX_KCORAL_URL'], task=task, execution_runtime=runtime)
            reports = [await evaluate(evaluator, source) for _ in range(3)]
            score = score_rechecks(evaluator.gpu.task_id, hashlib.sha256(source.encode()).hexdigest(), reports)
            if score['reward'] is None:
                raise RuntimeError(score)
            results['controls'][task] = {'passed': True, 'score': score, 'reports': reports}
            (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
            print(task, 'CPU safety, GPU correctness and three-timing reward passed', flush=True)
        # Preserve the legal interface and memory accesses; deliberately write zero.
        wrong = source.replace('txl.assign(acc[0],acc[0]/total[0])',
                               'txl.assign(acc[0],txl.float32(0))')
        if wrong == source:
            raise RuntimeError('Negative control mutation did not apply')
        bad = await evaluate(evaluator, wrong)
        if bad.get('correct') or bad.get('failure_kind') != 'correctness':
            raise RuntimeError({'negative_control_failed': bad})
        results['controls']['wrong-attention'] = {'passed': True, 'report': bad}
        results['passed'] = True
    except BaseException as error:
        results['error'] = str(error)
        raise
    finally:
        (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    asyncio.run(main())
