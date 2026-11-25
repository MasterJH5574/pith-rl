"""Diagnose archived factory latency inside the unchanged promoted executor."""
import asyncio
import json
import os
from pathlib import Path
import shlex
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.environment import make_environment

async def main():
    output = Path('workspace/factory-timeout') / f"{os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}"
    output.mkdir(parents=True, exist_ok=False)
    runtime = json.loads(Path('workspace/runtime/tirx-enroot/validated/executor.json').read_text())
    runtime['backend'] = 'enroot'
    runtime['state_directory'] = str(output.resolve() / 'workers')
    for task in runtime['tasks'].values():
        task['node'] = socket.gethostname()
    source = Path('setup/tirx-b200/rl/controls/gemm.py').read_text()  # the native GEMM control, clean under both checkers
    probe = """
import faulthandler, time, sys
sys.path.insert(0, '/opt')
faulthandler.dump_traceback_later(45, repeat=True)
t=time.monotonic()
def mark(s): print(s, time.monotonic()-t, flush=True)
mark('start')
from factory_contract import load_kernel
mark('factory imported')
f=load_kernel('/workspace/kernel.py')
mark('factory loaded')
from harness_check import check
mark('checker imported')
for mode in ('synccheck','racecheck'):
    print(check('/workspace/kernel.py', mode), flush=True)
    mark(mode)
"""
    async with make_environment(runtime['tasks']['gemm']['source_image'], task='gemm', runtime=runtime,
                                log_dir=output/'commands', memory='16g', workspace_size='2g', command_timeout=240) as env:
        command = 'mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/ && printf %s ' + shlex.quote(source) + ' > /workspace/kernel.py; python -u -c ' + shlex.quote(probe)
        result = await env.run(command)
        (output/'result.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)

asyncio.run(main())
