"""Prototype probe of the kernel runner's GPU path against a live judge, without an Enroot sandbox.

The episode's sandbox is replaced by a local directory standing in for /workspace (FakeWorkspace:
snapshot is a tar of it, run/request run bash there with /workspace mapped to it). Everything else
is the episode's code path: gpu_run.intercept, GpuRunner (snapshot, file selection, the kcoral
program of remote_runner.py) and the write-back of the arrays. The cases run one at a time.
usage: TIRX_KCORAL_URL=... TIRX_RL_RUNTIME=... probe_gpu_run.py OUTPUT_DIR
"""
import asyncio
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from examples.tirx_agent import gpu_run, run_tool  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_run_kernel import GPU_CASES, SAMPLES, TOOL_CASES  # noqa: E402


class FakeWorkspace:
    """A local directory standing in for the sandbox's /workspace (commands run in it as the cwd)."""

    def __init__(self, root):
        self.root = Path(root)
        self.last_run = None

    def _local(self, command):
        # The sandbox has `python`; a host may have only python3, so it is this interpreter.
        return f'python() {{ {shlex.quote(sys.executable)} "$@"; }}\n' + command.replace('/workspace', str(self.root))

    async def run(self, command):
        done = subprocess.run(['bash', '-c', self._local(command)], capture_output=True, text=True, timeout=600,
                              cwd=self.root)
        output = (done.stdout + done.stderr).replace(str(self.root), '/workspace')
        return {'exit_code': done.returncode, 'timed_out': False, 'truncated': False, 'output': output}

    async def request(self, method, *, command, source=''):
        done = subprocess.run(['bash', '-c', self._local(command)], input=source.encode(), capture_output=True,
                              timeout=600, cwd=self.root)
        return {'exit_code': done.returncode, 'stdout': done.stdout, 'stderr': done.stderr.decode(errors='replace')}

    async def snapshot(self, destination):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode='w') as tar:
            for path in sorted(self.root.rglob('*')):
                name = './' + path.relative_to(self.root).as_posix()
                if not path.is_file() or name.startswith(('./cargo', './.cache')):
                    continue
                data = path.read_bytes()
                if path.name == 'request.json':  # paths as the sandbox would have resolved them
                    data = data.replace(str(self.root).encode(), b'/workspace')
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        Path(destination).write_bytes(buffer.getvalue())


def fake_workspace(root):
    """A FakeWorkspace with the seeded tools and the sample kernels."""
    root = Path(root)
    (root / 'samples').mkdir(parents=True)
    env = FakeWorkspace(root)
    subprocess.run(['bash', '-c', env._local(run_tool.write_command())], check=True)
    for path in SAMPLES.glob('*.py'):
        shutil.copyfile(path, root / 'samples' / path.name)
    return env


# Cases that need the sandbox image's own tools.
SANDBOX_ONLY = ()


async def main():
    output = Path(sys.argv[1]).resolve()
    env = gpu_run.RunnerEnvironment(fake_workspace(output / 'workspace'),
                                    gpu_run.GpuRunner(os.environ['TIRX_KCORAL_URL'], output / 'gpu-runs', limit=100))
    results, failed = [], []
    for name, command, code, present, absent in GPU_CASES + TOOL_CASES:
        if any(word in name for word in SANDBOX_ONLY):
            continue
        started = time.monotonic()
        result = await env.run(command)
        seconds = round(time.monotonic() - started, 1)
        text = result['output']
        ok = ((code is None or result['exit_code'] == code) and all(s in text for s in present)
              and not any(s in text for s in absent))
        results.append({'name': name, 'command': command, 'exit_code': result['exit_code'], 'seconds': seconds,
                        'ok': ok, 'finished_at': time.time(), 'output': text})
        print(f"{'ok  ' if ok else 'FAIL'} {name} exit={result['exit_code']} {seconds}s", flush=True)
        if not ok:
            failed.append(name)
    (output / 'results.json').write_text(json.dumps(results, indent=1))
    print('failed:', failed or 'none')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
