"""Operator-only: B200 correctness and latency of candidate sources, skipping only our CPU gate.

Each kernel goes through the production judge client (KcoralEvaluator: our sandboxed judge build,
then one kcoral program with X-KCoral-Client tirx-rl and the shared request slots), one request at
a time. This is the evaluation the CPU gate normally guards, so use it only on sources whose gate
ran out of time or memory, to learn how they perform; nothing is graded or fed to training.

The build sandbox runs directly in this Slurm step (no nested sandbox step). Run under
with_kcoral_tunnel.sh with TIRX_RL_RUNTIME set to the directory holding the kcoral slot files:
  judge_without_gate.py <executor.json> <output_dir> <task> <kernel.py>...
Results: <output_dir>/results.jsonl, one line per kernel; full reports in evaluations/.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
from examples.tirx_agent import enroot_environment  # noqa: E402
from examples.tirx_agent.kcoral_evaluator import KcoralEvaluator, default_image  # noqa: E402
from measure_gate_stages import direct  # noqa: E402

KEPT = ('correct', 'numerically_correct', 'compiled', 'eligible', 'failure_kind', 'stage', 'error',
        'latency_ms', 'baseline_ms', 'candidate_samples_ms', 'timing_backends', 'task_id',
        'service_request_id', 'device_uuid', 'worker_cpu_seconds')


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('executor')
    parser.add_argument('output')
    parser.add_argument('task')
    parser.add_argument('kernels', nargs='+')
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = json.loads(Path(args.executor).read_text())
    job = f"{os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}"
    runtime |= {'validated': True, 'backend': 'enroot', 'python': sys.executable,
                'state_directory': f'/tmp/pith-rl-judge-without-gate-{job}'}
    enroot_environment.asyncio.create_subprocess_exec = direct(asyncio.create_subprocess_exec)
    evaluator = KcoralEvaluator(output / 'evaluations', url=os.environ['TIRX_KCORAL_URL'], task=args.task,
                                execution_runtime=runtime, image=default_image(runtime, args.task))
    with (output / 'results.jsonl').open('a') as results:
        for kernel in args.kernels:
            source = Path(kernel).read_text()
            started = time.time()
            try:
                report = await evaluator(source, {'task_id': evaluator.task_id}, large_compile=True)
            except Exception as error:  # an infrastructure fault: record it and go on
                report = {'infrastructure_error': repr(error)[-1000:]}
            row = {'kernel': kernel, 'sha256': hashlib.sha256(source.encode()).hexdigest(), 'task': args.task,
                   'step': job, 'seconds': round(time.time() - started, 1),
                   **{k: report[k] for k in (*KEPT, 'infrastructure_error') if k in report}}
            results.write(json.dumps(row) + '\n')
            results.flush()
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
