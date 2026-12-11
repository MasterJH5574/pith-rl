"""Run the layout probes' compile and NumSim modes in a real TIRx task sandbox (CPU only).

usage (inside a cpuonly Slurm job, cwd = a pith-rl checkout with a validated executor):
  python sandbox_run.py EXECUTOR.json STATE_DIR OUT_DIR MODE [MODE ...]
Copies ../ptx_layouts.py and this directory's cases.py, kernels.py, run_probes.py into the sandbox
workspace, runs `run_probes.py MODE` for each MODE and saves each result JSON under OUT_DIR.
"""
import asyncio
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, '.')
sys.path.insert(0, 'setup/tirx-b200/rl')
from examples.tirx_agent.enroot_environment import EnrootEnvironment  # noqa: E402
from localize_rootfs import localize  # noqa: E402

HERE = Path(__file__).resolve().parent
FILES = [HERE.parent / 'ptx_layouts.py', HERE / 'cases.py', HERE / 'kernels.py', HERE / 'run_probes.py']


async def main(executor_path, state, out, modes):
    executor = json.loads(Path(executor_path).read_text())
    executor['state_directory'] = str(Path(state).resolve())
    Path(state).mkdir(parents=True, exist_ok=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    print('localized', localize(executor), flush=True)
    async with EnrootEnvironment(executor['tasks']['gemm']['source_image'], task='gemm', runtime=executor,
                                 log_dir=out / 'commands', memory='16g', workspace_size='4g',
                                 command_timeout=3000) as env:
        result = await env.run('mkdir -p /workspace/cargo /workspace/lv && cp -r /opt/cargo/registry /workspace/cargo/')
        print(result['output'][-500:], flush=True)
        for path in FILES:
            data = base64.b64encode(path.read_bytes()).decode()
            result = await env.run(f"echo {data} | base64 -d > /workspace/lv/{path.name}")
            if result['exit_code']:
                raise RuntimeError(result)
        for mode in modes:
            result = await env.run(f'cd /workspace/lv && python run_probes.py {mode} /workspace/lv/{mode}.json '
                                   f'> /workspace/lv/{mode}.log 2>&1; tail -n 3 /workspace/lv/{mode}.log; '
                                   f'gzip -c /workspace/lv/{mode}.json | base64 -w0 > /workspace/lv/{mode}.b64; '
                                   f'wc -c < /workspace/lv/{mode}.b64')
            print(mode, result['output'][-2000:], flush=True)
            size = int(result['output'].strip().splitlines()[-1])
            chunks, step = [], 200000
            for offset in range(0, size, step):
                part = await env.run(f'tail -c +{offset + 1} /workspace/lv/{mode}.b64 | head -c {step}')
                chunks.append(part['output'].strip())
            import gzip
            (out / f'{mode}.json').write_bytes(gzip.decompress(base64.b64decode(''.join(chunks))))
            log = await env.run(f'tail -c 60000 /workspace/lv/{mode}.log')
            (out / f'{mode}.log').write_text(log['output'])
            summary = json.loads((out / f'{mode}.json').read_text())
            print(mode, json.dumps(summary['counts']), flush=True)
            for record in summary['results']:
                if record['status'] not in ('passed', 'compiled'):
                    print(' ', record['case'], record['status'],
                          (record.get('problems') or [record.get('error', '')])[:2], flush=True)


asyncio.run(main(*sys.argv[1:4], sys.argv[4:]))
