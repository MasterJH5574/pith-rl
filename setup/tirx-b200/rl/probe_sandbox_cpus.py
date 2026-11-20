"""Time the model-facing CPU probe and the trusted CPU gate at several sandbox CPU counts (diagnostic).

usage: probe_sandbox_cpus.py <executor.json> <output_dir> <cpus>[,<cpus>...] [source.py]

For each CPU count, in fresh production Enroot sandboxes (same image, worker, memory and timeouts
as an episode; only the Slurm step's CPU count and the worker's affinity differ):
  episode sandbox: each harness_check.py stage alone (dump, synccheck, racecheck, numsim), then the
                   full probe twice (warm: same sandbox, shared caches), as the model's tool calls;
  CPU gate:        CheckedEvaluator's cpu_gate request in its own fresh sandbox.
The default source is the public reference GEMM import that episodes start from. Verdicts must be
identical across CPU counts. Never grades anything; must run inside a step of the allocation.
"""
import asyncio
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.enroot_environment import EnrootEnvironment

REFERENCE = ("from tirx_kernels.gemm.fp16_bf16_gemm import make_kernel\n"
             "gemm = make_kernel('bf16', 128, 128, 128)\n")


def verdicts(text):
    """Stable verdict fields of a harness JSON report, without timings or paths."""
    try:
        data = json.loads(text[text.index('{'):])
    except ValueError:
        return {'unparsed_tail': text[-300:]}
    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items() if k in (
                'status', 'stage', 'failure_kind', 'verdict', 'ok', 'steps', 'report', 'synccheck',
                'racecheck', 'findings', 'failed_elements', 'max_abs_error', 'source_sha256')}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    return walk(data)


async def main():
    runtime = json.loads(Path(sys.argv[1]).read_text()) | {'backend': 'enroot'}
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    counts = [int(c) for c in sys.argv[3].split(',')]
    source = Path(sys.argv[4]).read_text() if len(sys.argv) > 4 else REFERENCE
    image = runtime['tasks']['gemm']['source_image']
    rows = []
    for cpus in counts:
        config = runtime | {'sandbox_cpus': cpus}
        row = {'cpus': cpus}
        started = time.monotonic()
        async with EnrootEnvironment(image, task='gemm', runtime=config, log_dir=output / f'cpus{cpus}-episode',
                                     memory='16g', workspace_size='4g', command_timeout=600) as env:
            row['episode_sandbox_start'] = round(time.monotonic() - started, 1)
            await env.run('mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/')
            await env.run("cat > /workspace/kernel.py <<'EOF'\n" + source + "EOF\n")
            for stage in ('dump', 'synccheck', 'racecheck', 'numsim', 'probe', 'probe'):
                key = stage if stage not in row else stage + '_warm'
                began = time.monotonic()
                result = await env.request('run', command=f'cd /workspace && python /opt/harness_check.py {stage} kernel.py')
                text = result['stdout'].decode(errors='replace') + result['stderr']
                row[key] = round(time.monotonic() - began, 1)
                row[key + '_verdict'] = verdicts(text)
                row[key + '_exit'] = result['exit_code']
                print(json.dumps({'cpus': cpus, 'stage': key, 'seconds': row[key], 'exit': result['exit_code']}), flush=True)
        began = time.monotonic()
        async with EnrootEnvironment(image, task='gemm', runtime=config, log_dir=output / f'cpus{cpus}-gate',
                                     memory='16g', workspace_size='2g', command_timeout=600) as env:
            result = await env.request('cpu_gate', source=source)
        row['cpu_gate'] = round(time.monotonic() - began, 1)
        row['cpu_gate_exit'] = result['exit_code']
        row['cpu_gate_verdict'] = verdicts(result['stdout'].decode(errors='replace'))
        print(json.dumps({'cpus': cpus, 'stage': 'cpu_gate', 'seconds': row['cpu_gate']}), flush=True)
        rows.append(row)
        (output / 'summary.json').write_text(json.dumps(rows, indent=1))
    reference = {k: v for k, v in rows[0].items() if k.endswith('_verdict') or k.endswith('_exit')}
    for row in rows[1:]:
        same = {k: row.get(k) == v for k, v in reference.items()}
        row['verdicts_match_first'] = all(same.values())
        row['mismatched'] = [k for k, ok in same.items() if not ok]
    (output / 'summary.json').write_text(json.dumps(rows, indent=1))
    print(json.dumps([{k: v for k, v in r.items() if not k.endswith('_verdict')} for r in rows], indent=1))


if __name__ == '__main__':
    asyncio.run(main())
