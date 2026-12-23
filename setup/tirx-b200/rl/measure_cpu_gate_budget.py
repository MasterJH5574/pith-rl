"""Operator-only: measure how long a task's reference kernel takes in the CPU gate.

Runs the production CPU gate (CheckedEvaluator._run_cpu_gate: a fresh Enroot sandbox per run, the
image's prebuilt NumSim cache, the worker's gate command) on the task's reference kernel, sequentially,
``--repeats`` times. Each run's time is its gate request (the command CPU_GATE_SECONDS bounds: the
registry copy and cpu_gate.py), from the run's preflight-NNN.timing.json. Every run must hit the
prebuilt NumSim cache (warm: no dependency build) and both checks must be clean; otherwise the
measurement is refused.

No task needs this: the gate's limit is the same for every task (task_registry.CPU_GATE_SECONDS) and the
registry records no gate time. It is a diagnostic, for a task whose clean kernels reach that limit or
for a new image or node. A run may take up to the escalated limit (ESCALATION_SECONDS). Nothing is graded.

usage (inside a CPU step of the allocation; see measure_cpu_gate_budget.sh):
  measure_cpu_gate_budget.py <executor.json> <output_dir> <task> [--shape LABEL] [--kernel PATH] [--repeats N]
The kernel defaults to setup/tirx-b200/rl/controls/<task>.py, or <task>_<shape>.py with --shape (a
non-default shape, gated in a sandbox of that shape). The executor need not be activated (a
candidate's executor/executor.json works); it must list the task (promote_enroot_runtime.py lists
every registry task) and use the prebuilt NumSim cache.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import socket
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from examples.tirx_agent.checked_evaluator import ESCALATION_SECONDS, CheckedEvaluator, gate_cpus  # noqa: E402
from examples.tirx_agent.kcoral_evaluator import default_image  # noqa: E402
from examples.tirx_agent.task_registry import CPU_GATE_SECONDS, get_task  # noqa: E402

# The duration that the limit bounds (worker --timeout around the gate command), then fallbacks.
GATE_DURATION = ('gate_request', 'checks')


def run_seconds(timing):
    durations = timing.get('durations', {})
    for name in GATE_DURATION:
        if isinstance(durations.get(name), (int, float)):
            return float(durations[name]), name
    raise RuntimeError(f'No gate duration in timing record: {sorted(durations)}')


def derive(runs):
    """{'median_seconds'} from accepted runs, or a refusal reason."""
    problems = [f"run {r['run']}: {r['problem']}" for r in runs if r.get('problem')]
    if problems:
        return {'refused': problems}
    return {'median_seconds': round(statistics.median(r['seconds'] for r in runs), 1)}


def check_run(result, timing, digest):
    """A reason this run cannot count as a warm reference measurement, or None."""
    if result.returncode:
        return f'gate exit {result.returncode}: {result.stderr[-500:]}'
    checks = json.loads(result.stdout)
    for mode in ('racecheck', 'synccheck'):  # the gate leaves synccheck out after a definite racecheck fault
        if mode not in checks:
            return f'{mode} not run'
        if checks[mode].get('source_sha256') != digest:
            return f'{mode} checked other bytes'
        if checks[mode].get('report', {}).get('verdict') != 'clean':
            return f"{mode} verdict {checks[mode].get('report', {}).get('verdict')!r}, not clean"
    cache = timing.get('numsim_cache') or {}
    if not cache.get('cache_hit'):
        return f'NumSim cache was not warm: {cache}'
    return None


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('executor')
    parser.add_argument('output')
    parser.add_argument('task')
    parser.add_argument('--shape', help='a non-default shape of the task (default: the default shape)')
    parser.add_argument('--kernel', help='reference kernel (default: rl/controls/<task>[_<shape>].py)')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--evidence', help='where the evidence is published (default: output)')
    args = parser.parse_args()
    task = get_task(args.task)
    shape = task.shape(args.shape)
    stem = task.name if shape.label == task.default_shape else f'{task.name}_{shape.label}'
    kernel = Path(args.kernel) if args.kernel else HERE / 'controls' / f'{stem}.py'
    if not kernel.is_file():
        raise SystemExit(f'No reference kernel for {stem}: write rl/controls/{stem}.py '
                         '(a correct, clean kernel, validated through the judge) or pass --kernel')
    if args.repeats < 1:
        raise SystemExit('--repeats must be positive')
    source = kernel.read_text()
    digest = hashlib.sha256(source.encode()).hexdigest()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = json.loads(Path(args.executor).read_text())
    if task.name not in runtime['tasks']:
        raise SystemExit(f'The executor does not list {task.name}; promote an image that carries it')
    if runtime.get('numsim_prebuilt', True) is False:
        raise SystemExit('The executor disables the prebuilt NumSim cache; the measurement needs a warm cache')
    for entry in runtime['tasks'].values():
        entry['node'] = socket.gethostname()
    runtime |= {'runtime_id': 'cpu-gate-budget-measurement-only', 'validated': True, 'backend': 'enroot',
                'state_directory': str(output / 'workers')}
    evaluator = CheckedEvaluator(output, default_image(runtime, task.name), 'http://unused',
                                 size=args.shape, task=task.name, execution_runtime=runtime)
    # Measure without the gate's limit cutting the run short.
    evaluator.cpu_gate_seconds = ESCALATION_SECONDS
    runs = []
    for run in range(1, args.repeats + 1):
        stem = output / f'preflight-{run:03d}'
        stem.with_suffix('.py').write_text(source)
        started = time.monotonic()
        result = await evaluator._run_cpu_gate(source, stem)
        timing = json.loads(stem.with_suffix('.timing.json').read_text())
        seconds, measured = run_seconds(timing)
        row = {'run': run, 'seconds': round(seconds, 3), 'measured': measured,
               'wall_seconds': round(time.monotonic() - started, 3), 'exit_code': result.returncode,
               'numsim_cache': timing.get('numsim_cache'), 'durations': timing.get('durations'),
               'problem': check_run(result, timing, digest)}
        runs.append(row)
        print(json.dumps(row), flush=True)
    summary = {'task': task.name, 'shape': shape.label, 'kernel': str(kernel), 'kernel_sha256': digest, 'host': socket.gethostname(),
               'runtime_id': json.loads(Path(args.executor).read_text()).get('runtime_id'),
               'gate_cpus': gate_cpus(runtime) or 2, 'limit_seconds': CPU_GATE_SECONDS, 'runs': runs, **derive(runs)}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if 'refused' in summary:
        print('refused: ' + '; '.join(summary['refused']), file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps({'task': task.name, 'median_seconds': summary['median_seconds'],
                      'limit_seconds': CPU_GATE_SECONDS, 'evidence': args.evidence or str(output)}))


if __name__ == '__main__':
    asyncio.run(main())
