"""Manual cold-cache checker regression on the exact interrupted candidate."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.environment import make_environment

async def main():
    output = Path(sys.argv[1]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = json.loads(Path(os.environ.get('TIRX_VALIDATED_EXECUTOR',
                                             'workspace/runtime/tirx-enroot/validated/executor.json')).read_text())
    runtime.update(backend='enroot', state_directory=str(output/'workers'),
                   sandbox_cpus=int(os.environ.get('TIRX_VALIDATION_SANDBOX_CPUS', runtime.get('sandbox_cpus', 4))))
    for task in runtime['tasks'].values():
        task['node'] = socket.gethostname()
        # A node-local extraction of the same image under test (validate_local_rootfs.sh).
        task['rootfs'] = os.environ.get('TIRX_VALIDATION_ROOTFS', task['rootfs'])
    source = Path('setup/tirx-b200/rl/controls/gemm.py').read_text()  # the native GEMM control, clean under both checkers
    digest = hashlib.sha256(source.encode()).hexdigest()
    async def check(index):
        directory = output / str(index)
        directory.mkdir(exist_ok=True)
        started = time.monotonic()
        async with make_environment(runtime['tasks']['gemm']['source_image'], task='gemm', runtime=runtime,
                log_dir=directory, memory='16g', workspace_size='2g', command_timeout=600) as env:
            # cpu_gate bootstraps its own offline dependency cache, as in production.
            result = await env.request('cpu_gate', source=source)
            result['stdout'] = result['stdout'].decode(errors='replace')
            result['elapsed_seconds'] = time.monotonic()-started
            (directory/'result.json').write_text(json.dumps(result, indent=2))
            assert not result['timed_out'] and not result['truncated'] and result['exit_code'] == 0, result
            checks = json.loads(result['stdout'])
            for name in ('synccheck', 'racecheck'):
                assert checks[name]['source_sha256'] == digest
                assert checks[name]['report']['verdict'] == 'clean', checks[name]
            print(f'Cold concurrent checker {index} passed in {result["elapsed_seconds"]:.1f}s', flush=True)
            return {'index':index, 'elapsed_seconds':result['elapsed_seconds'], 'passed':True}
    results = await asyncio.gather(*(check(i) for i in range(4)), return_exceptions=True)
    report = {'passed':all(isinstance(r,dict) for r in results), 'source_sha256':digest,
              'results':[str(r) if isinstance(r,BaseException) else r for r in results]}
    (output/'results.json').write_text(json.dumps(report, indent=2))
    assert report['passed'], report

asyncio.run(main())
