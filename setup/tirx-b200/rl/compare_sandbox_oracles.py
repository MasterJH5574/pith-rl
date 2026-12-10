"""Run harness_check in real tool sandboxes with the trusted oracle files and with the stripped copies,
and diff the results (the equivalence test of strip_sandbox_oracles.py).

For each kernel KERNELS/<task>--<label>--<id>.py, one Enroot sandbox of the task per variant: the
executor's task files pinned from this checkout, the trusted files from setup/tirx-b200 ("full") or
setup/tirx-b200/sandbox-oracles ("stripped"). In it, `harness_check.py numsim` (and `probe` for the
first kernel of a task), as the model runs them. The printed JSON must be equal, apart from the
checkers' wall-clock timings; where it is not, the trusted variant runs again, and a difference
counts only if the kernel gives the same result twice (a racy kernel's NumSim counts vary from run to
run) or the verdict (status, stage, failure kind) differs. Run in a Slurm job (each sandbox is a step
of it).

usage: compare_sandbox_oracles.py EXECUTOR KERNELS OUTPUT
"""
import asyncio
import copy
import hashlib
import json
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.enroot_environment import EnrootEnvironment  # noqa: E402
from examples.tirx_agent.task_registry import BASE, get_task, gate_file_pins, task_file_pins, task_masks  # noqa: E402


def variant_executor(executor, task, variant):
    """The executor with this checkout's pins for `task`, its trusted files full or stripped."""
    runtime = copy.deepcopy(executor)
    pins = task_file_pins([task])[task]
    if variant == 'full':
        for file in get_task(task).trusted_files:
            data = (BASE / file).read_bytes()
            pins[f'/opt/{file}'] = {'source': file, 'sha256': hashlib.sha256(data).hexdigest()}
    runtime.setdefault('task_files', {})[task] = pins
    runtime['gate_files'] = gate_file_pins()
    runtime.setdefault('task_masks', {})[task] = task_masks([task])[task]
    return runtime


async def run(executor, task, kernel, modes, log_dir):
    outputs = {}
    async with EnrootEnvironment(executor['tasks'][task]['source_image'], task=task, runtime=executor,
                                 log_dir=log_dir, memory='16g', workspace_size='4g', command_timeout=900) as env:
        await env.run('mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/')
        await env.run('printf %s ' + shlex.quote(kernel) + ' > /workspace/kernel.py')
        for mode in modes:
            result = await env.run(f'python /opt/harness_check.py {mode} /workspace/kernel.py')
            outputs[mode] = {'exit_code': result['exit_code'], 'output': result['output']}
    return outputs


def _normal(value):
    """The value without the checkers' wall-clock timings; NaN compares equal to NaN."""
    if isinstance(value, dict):
        return {k: _normal(v) for k, v in value.items() if not str(k).endswith('_wall_time_us')}
    if isinstance(value, list):
        return [_normal(v) for v in value]
    if isinstance(value, float) and value != value:
        return 'NaN'
    return value


def comparable(result):
    try:
        data = json.loads(result['output'].strip().splitlines()[-1])
    except (ValueError, IndexError):
        return result
    return {'exit_code': result['exit_code'], 'result': _normal(data)}


def verdict(result):
    data = result.get('result', {}) if isinstance(result, dict) else {}
    return {k: data.get(k) for k in ('status', 'stage', 'failure_kind')}


async def main():
    executor = json.loads(Path(sys.argv[1]).read_text())
    kernels, output = Path(sys.argv[2]), Path(sys.argv[3])
    output.mkdir(parents=True, exist_ok=True)
    seen, rows, different = set(), [], []
    for path in sorted(kernels.glob('*.py')):
        task, label, _ = path.stem.split('--')
        if task not in executor['tasks'] or task in ('gemm', 'attention'):
            continue
        modes = ['numsim'] + (['probe'] if task not in seen else [])
        seen.add(task)
        results = {}
        for variant in ('full', 'stripped'):
            runtime = variant_executor(executor, task, variant)
            results[variant] = await run(runtime, task, path.read_text(), modes, output / path.stem / variant)
        for mode in modes:
            full, stripped = comparable(results['full'][mode]), comparable(results['stripped'][mode])
            same = full == stripped
            repeat_same = None
            if not same:
                # Is it the kernel? The trusted files once more: a kernel whose NumSim result varies
                # from run to run (a race) differs from itself too.
                again = await run(variant_executor(executor, task, 'full'), task, path.read_text(), [mode],
                                  output / path.stem / 'full-again')
                repeat_same = comparable(again[mode]) == full
            row = {'kernel': path.name, 'mode': mode, 'same': same, 'full_repeat_same': repeat_same,
                   'same_verdict': verdict(full) == verdict(stripped), **verdict(full)}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if not same:
                (output / f'{path.stem}-{mode}-diff.json').write_text(json.dumps({'full': full, 'stripped': stripped}, indent=2))
                if repeat_same is not False or not row['same_verdict']:
                    different.append(row)
    (output / 'summary.json').write_text(json.dumps(rows, indent=2))
    print('all same' if not different else f'DIFFERENT: {different}', flush=True)
    return 1 if different else 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
