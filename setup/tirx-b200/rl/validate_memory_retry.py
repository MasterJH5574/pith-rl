"""The CPU check's out-of-memory retry in real sandboxes, at small limits so that it is cheap (no judge request).

Runs CheckedEvaluator, its GPU evaluator replaced by a stub that passes, on a start kernel whose module also
holds --hold GiB while it is loaded, with two pairs of limits in place of CPU_GATE_MEMORY and
CPU_GATE_RETRY_MEMORY:
- small then large: the first check is killed for its memory, the one repeat passes;
- small then small: both are killed; the report is cpu_check_memory_exceeded and there is no third run.

usage (in a CPU allocation with room for --large; ROOTFS from prepare_local_rootfs.sh):
  validate_memory_retry.py ROOTFS OUTPUT [--hold 4] [--small 3g] [--large 24g] [--variant ID]
Afterwards run cancel_sandbox_steps.py --job $SLURM_JOB_ID --state-root OUTPUT/workers.
"""
import argparse
import asyncio
import json
from pathlib import Path
import socket
import sys
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from examples.tirx_agent import checked_evaluator, start_kernel  # noqa: E402
from examples.tirx_agent.task_registry import gate_file_pins, task_file_pins, task_masks, tasks  # noqa: E402


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('rootfs')
    parser.add_argument('output', type=Path)
    parser.add_argument('--hold', type=int, default=4)
    parser.add_argument('--small', default='3g')
    parser.add_argument('--large', default='24g')
    parser.add_argument('--variant', default='gemm_swiglu__start_slow_3f3f04f6')
    args = parser.parse_args()
    variant = start_kernel.get_variant(args.variant)
    source = f"{variant.source}\n_HELD = b'x' * ({args.hold} << 30)\n"
    runtime = {'backend': 'enroot', 'runtime_id': 'memory-retry', 'validated': True, 'sandbox_cpus': 4,
               'python': sys.executable, 'state_directory': str(args.output / 'workers'),
               'tasks': {name: {'rootfs': args.rootfs, 'source_image': 'validation-only', 'node': socket.gethostname()}
                         for name in tasks()},
               'task_files': task_file_pins(), 'gate_files': gate_file_pins(), 'task_masks': task_masks()}
    failed = []
    for name, retry, passes in (('retry-passes', args.large, True), ('retry-killed', args.small, False)):
        directory = args.output / name
        directory.mkdir(parents=True)
        evaluator = checked_evaluator.CheckedEvaluator(directory, 'validation-only', 'http://unused', task=variant.task,
                                                       execution_runtime=runtime)
        evaluator.gpu = mock.AsyncMock(return_value={'correct': True, 'eligible': True, 'latency_ms': 1.})
        limits = {checked_evaluator.CPU_GATE_MEMORY: args.small, checked_evaluator.CPU_GATE_RETRY_MEMORY: retry}
        runs, real = [], evaluator._run_cpu_gate

        async def run_gate(source, stem, escalated=False, memory=checked_evaluator.CPU_GATE_MEMORY,
                           runs=runs, real=real, limits=limits):
            runs.append(f'{limits[memory]} for {memory}')
            return await real(source, stem, escalated, limits[memory])
        evaluator._run_cpu_gate = run_gate
        report = await evaluator(source, {})
        (directory / 'report.json').write_text(json.dumps(report, indent=1, default=str))
        got = report.get('correct'), report.get('failure_kind'), len(runs)
        want = (True, None, 2) if passes else (False, 'cpu_check_memory_exceeded', 2)
        print(name, 'limits', runs, 'correct, failure_kind, runs:', got, 'as expected' if got == want else f'WANTED {want}',
              flush=True)
        if got != want:
            failed.append(name)
    if failed:
        raise SystemExit(f'FAILED: {failed}')


if __name__ == '__main__':
    asyncio.run(main())
