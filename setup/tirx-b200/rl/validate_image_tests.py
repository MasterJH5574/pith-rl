"""Tests of examples/tirx_agent that need the image's TIRx, NVRTC or C compiler and are skipped everywhere else, in a
production gate sandbox (the image, the repo's pinned gate and task files), from a copy of the files they read. A skipped test
fails this run: it is here because it is skipped elsewhere. Writes <out>/unittest.txt and <out>/intest.json.

usage (a CPU step of an allocation): validate_image_tests.py <repo> <rootfs> <out> <module[.Class]> ...   (names below examples.tirx_agent)
  gate11 ran: test_precompile test_cpu_gate.FreshGateProcessTests test_run_tool.LaunchShimTest
              test_b200.MeasureLauncherTests.test_real_runtime_imports_leave_the_gpu_untouched
"""
import asyncio
import base64
import io
import json
import os
from pathlib import Path
import re
import socket
import sys
import tarfile
import time

REPO, ROOTFS, OUT = (Path(p).resolve() for p in sys.argv[1:4])
NAMES = sys.argv[4:]
LIMIT = 1_900_000  # of a request to the sandbox's worker (2,000,000 characters)
COMMAND = ('set -o pipefail; cd /workspace && mkdir -p t && base64 -d | tar -xJf - -C t && cd t && '
           'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace/t python -m unittest -v {names} > /workspace/unittest.txt 2>&1; '
           's=$?; tail -c 3000 /workspace/unittest.txt; exit $s')
CHUNK = 11_000


def files():
    agent, setup = REPO / 'examples/tirx_agent', REPO / 'setup/tirx-b200'
    modules = {name.split('.')[0] for name in NAMES}
    yield from (p for p in agent.glob('*.py') if not p.name.startswith('test_') or p.stem in modules)
    for folder, pattern in ((agent / 'testdata', '**/*'), (setup, '*.py'), (setup, '*.json'), (setup / 'tasks', '*.json'), (setup / 'start-kernels', '**/*'),
                            (setup / 'upstream', '**/*'), (setup / 'kcoral_tools', '**/*'), (setup / 'rl/controls', '*'), (setup / 'rl', 'host_leaves.py'), (setup / 'rl', '*.json'),
                            (setup / 'prompts', '*'), (setup / 'docs', '*'), (setup / 'baselines', '*'), (setup / 'truth', '*')):
        yield from (p for p in folder.glob(pattern) if p.is_file() and '__pycache__' not in p.parts)


def payload():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz') as tar:
        for path in sorted({*files(), *(p for p in (REPO / 'examples/__init__.py',) if p.exists())}):
            tar.add(path, arcname=str(path.relative_to(REPO)))
    text = base64.b64encode(buf.getvalue()).decode()
    assert len(text) < LIMIT, f'{len(text)} characters: leave files out'
    return text


async def main():
    sys.path.insert(0, str(REPO))
    from examples.tirx_agent.enroot_environment import EnrootEnvironment
    from examples.tirx_agent.task_registry import gate_file_pins, task_file_pins, task_masks, tasks
    OUT.mkdir(parents=True, exist_ok=True)
    runtime = {'runtime_id': 'image-tests-only', 'validated': True, 'sandbox_cpus': 4, 'python': sys.executable, 'state_directory': str(OUT / 'workers'),
               'tasks': {t: {'rootfs': str(ROOTFS), 'source_image': 'validation-only', 'node': socket.gethostname()} for t in tasks()},
               'task_files': task_file_pins(), 'gate_files': gate_file_pins(), 'task_masks': task_masks()}
    began, log = time.monotonic(), b''
    async with EnrootEnvironment('validation-only', task='gemm', runtime=runtime, log_dir=OUT / 'sandbox', memory='16g', workspace_size='8g', command_timeout=3600) as env:
        result = await env.request('run', command=COMMAND.format(names=' '.join('examples.tirx_agent.' + n for n in NAMES)), source=payload())
        for index in range(400):
            piece = await env.run(f'dd if=/workspace/unittest.txt bs={CHUNK} skip={index} count=1 2>/dev/null | base64 -w0 | head -c 15990')
            data = base64.b64decode(piece['output'].strip() or '')
            log += data
            if len(data) < CHUNK:
                break
    text = log.decode(errors='replace')
    (OUT / 'unittest.txt').write_text(text)
    skipped = re.findall(r'\.\.\. skipped .*', text)
    summary = {'names': NAMES, 'exit_code': result.get('exit_code'), 'timed_out': result.get('timed_out'), 'seconds': round(time.monotonic() - began, 1), 'skipped': skipped,
               'gate_files': {k: v['sha256'] for k, v in runtime['gate_files'].items()},
               'failed': [l[:300] for l in text.splitlines() if l.startswith(('ERROR: ', 'FAIL: '))], 'tail': text.strip().splitlines()[-3:]}
    (OUT / 'intest.json').write_text(json.dumps(summary, indent=2) + '\n'); print(json.dumps(summary), flush=True)
    return int(not (result.get('exit_code') == 0 and not result.get('timed_out') and not skipped and re.search(r'^Ran [1-9]', text, re.M)))


if __name__ == '__main__':
    if os.environ.get('SIZE_ONLY') == '1':
        print(len(payload()), 'characters of', LIMIT); sys.exit()
    sys.exit(asyncio.run(main()))
