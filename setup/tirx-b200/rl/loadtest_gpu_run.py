"""Load test: does run traffic change evaluate's results? (RUN_KERNEL.md, "Checking it empirically")

Phases, all against the live judge, one process:
  0. the GPU smoke cases of smoke_run_kernel.GPU_CASES (stop on any failure);
  A. EVALS evaluations of a control kernel, one at a time, alone;
  B. EVALS evaluations of the same kernel interleaved with RUNS kernel-runner GPU runs issued one at a
     time from a second task (the runs of one episode are sequential), one of which never terminates
     (killed at remote_runner.RUN_SECONDS; the GPU check then runs).
Evaluations go through KcoralEvaluator, the judge half of evaluate (the CPU gate does not touch the
judge and is skipped): one build in our Enroot sandbox, then one judge request per evaluation, as the
final rechecks of one kernel do. Runs go through GpuRunner with a local workspace, as probe_gpu_run.py.
Writes results.json and summary.json and prints the summary: verdicts per phase (must be identical),
latency_ms / baseline_ms / their ratio (median, min, max per phase) and evaluation wall time.
usage: TIRX_KCORAL_URL=... TIRX_RL_RUNTIME=... loadtest_gpu_run.py EXECUTOR_JSON OUTPUT_DIR [TASK] [EVALS] [RUNS]
"""
import asyncio
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from examples.tirx_agent import gpu_run, run_tool  # noqa: E402
from examples.tirx_agent.kcoral_evaluator import EvaluationInfrastructureError, KcoralEvaluator  # noqa: E402
from examples.tirx_agent.task_registry import controls  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_gpu_run import SANDBOX_ONLY, fake_workspace  # noqa: E402
from smoke_run_kernel import GPU_CASES, TOOL_CASES  # noqa: E402

GPU = f'python {run_tool.PATH}'
S = '/workspace/samples/'
# The run mix of phase B: values, layouts, timing, profiling and the harness tools, cycled; one kernel
# that never terminates in the middle.
RUN_MIX = [f"{GPU} {S}affine.py --set 'X=np.arange(64).reshape(8, 8)' --expect 'Y=2 * X + 1'",
           f"{GPU} {S}fragment.py --fill -1",
           f"{GPU} {S}reverse.py --set 'X=np.arange(64)' --bench",
           f"{GPU} {S}to_bf16.py --set 'X=np.linspace(-2, 2, 64).reshape(4, 16)' --bench",
           f"{GPU} {S}grid.py --profile",
           f"python /workspace/.tirx/kcoral_python.py --send {S}affine.py --send {S}gpu_probe.py -- gpu_probe.py",
           f"python /workspace/.tirx/kcoral_ncu.py --send {S}affine.py --send {S}gpu_probe.py -f "
           f"-o /workspace/prof/mix.ncu-rep --launch-count 1 --section SpeedOfLight -- python gpu_probe.py"]
HANG = f"{GPU} {S}hang.py"


async def evaluate(evaluator, source):
    deadline = time.monotonic() + 900
    while True:
        started = time.monotonic()
        try:
            report = await evaluator(source, {'task_id': evaluator.task_id})
            return report, round(time.monotonic() - started, 2)
        except EvaluationInfrastructureError as error:
            if str(error) != 'kcoral is busy; retry when idle' or time.monotonic() >= deadline:
                raise
            await asyncio.sleep(10)


def row(phase, index, report, seconds):
    return {'phase': phase, 'index': index, 'at': time.time(), 'seconds': seconds,
            'correct': report.get('correct'), 'failure_kind': report.get('failure_kind'),
            'numerically_correct': report.get('numerically_correct'),
            'latency_ms': report.get('latency_ms'), 'baseline_ms': report.get('baseline_ms')}


def spread(values):
    values = [v for v in values if isinstance(v, (int, float))]
    if not values:
        return None
    return {'n': len(values), 'median': statistics.median(values), 'min': min(values), 'max': max(values),
            'stdev': statistics.stdev(values) if len(values) > 1 else 0.0}


async def main():
    executor, output = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]).resolve()
    task = sys.argv[3] if len(sys.argv) > 3 else 'silu_and_mul'
    evals = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    runs = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    output.mkdir(parents=True, exist_ok=True)
    url = os.environ['TIRX_KCORAL_URL']
    runtime = {**executor, 'backend': 'enroot', 'state_directory': str(output / 'workers')}
    if os.environ.get('LOADTEST_ROOTFS'):  # a node-local extraction (prepare_local_rootfs.sh) of the same image
        for prepared in runtime['tasks'].values():
            prepared.update(rootfs=os.environ['LOADTEST_ROOTFS'], node=socket.gethostname())
    results = {'task': task, 'evals': evals, 'runs': runs, 'smoke': [], 'evaluations': [], 'gpu_runs': []}

    def save():
        (output / 'results.json').write_text(json.dumps(results, indent=1, default=str))

    if os.environ.get('LOADTEST_MODE') == 'nsys':
        # The kcoral_nsys check: one capture on the judge, its summary, the judge's nsys version.
        env = gpu_run.RunnerEnvironment(fake_workspace(output / 'run-workspace'),
                                        gpu_run.GpuRunner(url, output / 'gpu-runs', limit=10))
        for name, command, code, present, absent in TOOL_CASES:
            if 'nsys' not in name:
                continue
            result = await env.run(command)
            ok = (code is None or result['exit_code'] == code) and all(x in result['output'] for x in present)
            results['smoke'].append({'name': name, 'ok': ok, 'exit_code': result['exit_code'], 'output': result['output']})
            print(f"{'ok  ' if ok else 'FAIL'} {name} exit={result['exit_code']}", flush=True)
            print(result['output'][-2500:], flush=True)
            save()
        return

    if os.environ.get('LOADTEST_MODE') == 'hang':
        # The follow-up: the never-terminating kernel (90 s kill, then the GPU check), one ordinary run,
        # one evaluation; in that order, one at a time.
        env = gpu_run.RunnerEnvironment(fake_workspace(output / 'run-workspace'),
                                        gpu_run.GpuRunner(url, output / 'gpu-runs', limit=10))
        for index, command in enumerate((HANG, RUN_MIX[0])):
            started = time.monotonic()
            result = await env.run(command)
            results['gpu_runs'].append({'index': index, 'command': command, 'at': time.time(),
                                        'seconds': round(time.monotonic() - started, 2),
                                        'exit_code': result['exit_code'], 'output': result['output'][-1500:]})
            print('run', index, result['exit_code'], results['gpu_runs'][-1]['seconds'], flush=True)
            print(result['output'][-800:], flush=True)
            save()
        evaluator = KcoralEvaluator(output / 'evaluations', url=url, task=task, execution_runtime=runtime,
                                    image=runtime['tasks'][task]['source_image'])
        report, seconds = await evaluate(evaluator, controls()[task].read_text())
        results['evaluations'].append(row('after_hang', 0, report, seconds))
        print('evaluation', results['evaluations'][-1], flush=True)
        for path in sorted((output / 'gpu-runs').glob('gpu-run-*.json')):
            record = json.loads(path.read_text())
            envelope = record.get('envelope') or {}
            print(path.name, {k: envelope.get(k) for k in ('timed_out', 'exit_code', 'wall_seconds')},
                  'canary', envelope.get('canary'), flush=True)
        save()
        return

    # 0. The runner's own GPU cases.
    env = gpu_run.RunnerEnvironment(fake_workspace(output / 'smoke-workspace'),
                                    gpu_run.GpuRunner(url, output / 'smoke-runs', limit=100))
    for name, command, code, present, absent in GPU_CASES + TOOL_CASES:
        skip = [word for word in os.environ.get('LOADTEST_SKIP', '').split(',') if word]
        if any(word in name for word in (*SANDBOX_ONLY, *skip)):
            continue
        result = await env.run(command)
        ok = (code is None or result['exit_code'] == code) and all(s in result['output'] for s in present) and not any(
            s in result['output'] for s in absent)
        results['smoke'].append({'name': name, 'ok': ok, 'output': result['output']})
        print(f"{'ok  ' if ok else 'FAIL'} smoke {name}", flush=True)
    save()
    if not all(case['ok'] for case in results['smoke']):
        raise SystemExit('GPU smoke failed; no load test')

    source = controls()[task].read_text()
    evaluator = KcoralEvaluator(output / 'evaluations', url=url, task=task, execution_runtime=runtime,
                                image=runtime['tasks'][task]['source_image'])

    # A. Evaluations alone.
    for index in range(evals):
        report, seconds = await evaluate(evaluator, source)
        results['evaluations'].append(row('alone', index, report, seconds))
        print('alone', index, results['evaluations'][-1], flush=True)
        save()

    # B. Evaluations while runs go on.
    env = gpu_run.RunnerEnvironment(fake_workspace(output / 'run-workspace'),
                                    gpu_run.GpuRunner(url, output / 'gpu-runs', limit=10 * runs))
    stop = asyncio.Event()

    async def run_traffic():
        for index in range(runs):
            # The hang goes early: the traffic stops once the evaluations are done.
            command = HANG if index == min(2, runs - 1) else RUN_MIX[index % len(RUN_MIX)]
            started = time.monotonic()
            result = await env.run(command)
            results['gpu_runs'].append({'index': index, 'command': command, 'at': time.time(),
                                        'seconds': round(time.monotonic() - started, 2),
                                        'exit_code': result['exit_code'], 'output': result['output'][-600:]})
            print('run', index, result['exit_code'], results['gpu_runs'][-1]['seconds'], flush=True)
            if stop.is_set():
                break

    traffic = asyncio.create_task(run_traffic())
    for index in range(evals):
        report, seconds = await evaluate(evaluator, source)
        results['evaluations'].append(row('with_runs', index, report, seconds))
        print('with_runs', index, results['evaluations'][-1], flush=True)
        save()
    stop.set()
    await traffic
    save()

    summary = {}
    for phase in ('alone', 'with_runs'):
        rows = [r for r in results['evaluations'] if r['phase'] == phase]
        summary[phase] = {
            'verdicts': sorted({json.dumps([r['correct'], r['failure_kind'], r['numerically_correct']]) for r in rows}),
            'latency_ms': spread([r['latency_ms'] for r in rows]),
            'baseline_ms': spread([r['baseline_ms'] for r in rows]),
            'speedup': spread([r['baseline_ms'] / r['latency_ms'] for r in rows
                               if r['latency_ms'] and r['baseline_ms']]),
            'evaluation_seconds': spread([r['seconds'] for r in rows])}
    hang = [r for r in results['gpu_runs'] if r['command'] == HANG]
    summary['verdicts_identical'] = summary['alone']['verdicts'] == summary['with_runs']['verdicts']
    canaries = []
    for path in sorted((output / 'gpu-runs').glob('gpu-run-*.json')):
        envelope = json.loads(path.read_text()).get('envelope') or {}
        if isinstance(envelope, dict) and 'canary' in envelope:
            canaries.append({'run': path.name, 'timed_out': envelope.get('timed_out'),
                             'ok': envelope['canary'].get('ok'), 'seconds': envelope['canary'].get('wall_seconds')})
    summary['canaries'] = canaries
    summary['runs'] = {'issued': len(results['gpu_runs']), 'exit_codes': sorted({r['exit_code'] for r in results['gpu_runs']}),
                       'hang': hang}
    (output / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == '__main__':
    asyncio.run(main())
