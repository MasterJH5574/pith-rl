"""Trusted integration control: training container -> Slurm -> Enroot worker."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import socket

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from examples.tirx_agent.enroot_environment import EnrootEnvironment


async def main():
    runtime_dir = REPO / 'workspace/runtime'
    runtime = json.loads((runtime_dir / 'tirx-enroot/validated/executor.json').read_text())
    for name, expected in runtime['execution_sha256'].items():
        if hashlib.sha256((REPO / 'examples/tirx_agent' / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Validated executor changed: ' + name)
    prepared = runtime['tasks']['gemm']
    rootfs = Path(prepared['rootfs'])
    digest = prepared['source_image'].removeprefix('sha256:')
    if rootfs.with_name(rootfs.name + '.image-sha256').read_text().strip() != digest:
        raise RuntimeError('Task extraction is incomplete')
    output = Path(os.environ['TIRX_BRIDGE_OUTPUT'])
    runtime['state_directory'] = str(output / 'workers')
    prepared['node'] = socket.gethostname()
    async with EnrootEnvironment(prepared['source_image'], task='gemm', runtime=runtime,
            log_dir=output / 'commands', memory='2g', workspace_size='16m', command_timeout=5) as env:
        result = await env.run('echo bridge-control > kernel.py && test ! -e /run/munge/munge.socket.2 && test ! -e /dev/nvidia0')
        if result['exit_code'] or result['timed_out']:
            raise RuntimeError(result)
        assert await env.artifact() == 'bridge-control\n'
        assert (await env.run('setsid sleep 30 & wait'))['timed_out']
        assert await env.artifact() == 'bridge-control\n'
    (output / 'adapter.json').write_text(json.dumps({'passed': True,
        'allocation': os.environ['SLURM_JOB_ID'], 'worker_exit_code': env.proc.returncode,
        'rootfs': str(rootfs)}, indent=2) + '\n')


if __name__ == '__main__':
    asyncio.run(main())
