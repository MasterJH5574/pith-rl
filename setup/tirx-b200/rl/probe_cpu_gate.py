"""Time the trusted CPU preflight on fixed sources in the production Enroot sandbox (diagnostic).

usage: probe_cpu_gate.py <executor.json> <output_dir> <timeout_seconds> <name>=<source.py> ...

Runs each source alone, sequentially, with the same image, worker, 2-CPU step and memory as
CheckedEvaluator, but with a caller-chosen timeout, to tell a candidate-caused timeout from
contention. Never grades anything. Must run inside a step of the authorized allocation.
"""
import asyncio
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.enroot_environment import EnrootEnvironment


async def main():
    runtime = json.loads(Path(sys.argv[1]).read_text()) | {'backend': 'enroot'}
    output, timeout = Path(sys.argv[2]), int(sys.argv[3])
    output.mkdir(parents=True, exist_ok=True)
    image = json.loads((Path(__file__).resolve().parents[1] / 'runtime.json').read_text())['images']['gemm']
    summary = []
    for item in sys.argv[4:]:
        name, path = item.split('=', 1)
        source = Path(path).read_text()
        started = time.monotonic()
        async with EnrootEnvironment(image, task='gemm', runtime=runtime, log_dir=output / f'{name}.sandbox',
                                     memory='16g', workspace_size='2g', command_timeout=timeout) as env:
            result = await env.request('cpu_gate', source=source)
        row = {'name': name, 'seconds': round(time.monotonic() - started, 1), 'timeout': timeout,
               'exit_code': result.get('exit_code'), 'timed_out': result.get('timed_out'),
               'infrastructure_error': result.get('infrastructure_error'),
               'stderr_tail': (result.get('stderr') or '')[-1500:]}
        (output / f'{name}.json').write_text(json.dumps({**row, 'stdout': result['stdout'].decode(errors='replace')}, indent=2))
        summary.append(row)
        print(json.dumps(row), flush=True)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
