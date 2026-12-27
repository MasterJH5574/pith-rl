"""CPU-only smoke of the kernel runner (run_kernel.py, config "run_kernel") in the isolated Enroot sandbox.

Starts one tool sandbox as an episode does (bootstrap, then run_tool.seed), copies the sample
kernels of examples/tirx_agent/testdata/run_kernel into /workspace/samples, and runs the runner on
them as the model would: values, dtypes, a layout comparison, the checks, a CTA subset, the Python
API and the refusals. Writes results.json (each case's command, exit code, seconds and output)
and exits non-zero when a case does not behave as expected.
usage (inside a CPU Slurm step of an sbatch allocation): smoke_run_kernel.py EXECUTOR_JSON OUTPUT_DIR
"""
import asyncio
import base64
import json
from pathlib import Path
import shlex
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from examples.tirx_agent import run_tool  # noqa: E402
from examples.tirx_agent.enroot_environment import EnrootEnvironment  # noqa: E402
from examples.tirx_agent import gpu_run  # noqa: E402
import os  # noqa: E402

SAMPLES = REPO / 'examples/tirx_agent/testdata/run_kernel'
RUN = f'cd /workspace/samples && python {run_tool.PATH} --cpu'
GPU = f'python {run_tool.PATH}'
S = '/workspace/samples/'
# (name, command, expected exit code, substrings the output must contain, substrings it must not)
CASES = [
    ('help', f'python {run_tool.PATH} --help', 0, ['--expect NAME=EXPR', '--bench', '--cpu'], []),
    ('affine-match', f"{RUN} affine.py --set 'X=np.arange(64).reshape(8, 8)' --expect 'Y=2 * X + 1'", 0,
     ['expect Y: MATCH: 0 of 64'], ['MISMATCH']),
    ('affine-preview-nan-fill', f"{RUN} affine.py --fill nan --set 'X=np.ones((8, 8))'", 0,
     ['Y: float32[8, 8] output (its bytes changed), fill nan', 'Y =', '3.'], ['X =']),
    ('bf16-rounded-match', f"{RUN} to_bf16.py --set 'X=np.linspace(-2, 2, 64).reshape(4, 16)' "
     "--expect 'Y=X' --rtol 0.004 --show 'Y[0, :6]'", 0, ['expect Y: MATCH', 'Y[0, :6] ='], []),
    ('bf16-exact-mismatch', f"{RUN} to_bf16.py --set 'X=np.linspace(-2, 2, 64).reshape(4, 16)' --expect 'Y=X'", 0,
     ['expect Y: MISMATCH', 'actual'], []),
    ('layout-hypothesis-right', f"{RUN} fragment.py --fill -1 "
     "--expect 'Y=np.fromfunction(lambda r, c: (r % 8) * 4 + c // 2, (16, 8))'", 0,
     ['expect Y: MATCH: 0 of 128'], ['MISMATCH']),
    ('layout-hypothesis-wrong', f"{RUN} fragment.py --fill -1 "
     "--expect 'Y=np.fromfunction(lambda r, c: (r % 8) + 8 * (c // 2), (16, 8))'", 0,
     ['expect Y: MISMATCH', 'Y[0, 2]'], []),
    ('layout-map-preview', f'{RUN} fragment.py --fill -1', 0, ['Y ='], []),
    ('smem-reverse-checks', f"{RUN} reverse.py --set 'X=np.arange(64)' --expect 'Y=X[::-1]' --check", 0,
     ['expect Y: MATCH', 'synccheck: clean', 'racecheck: clean'], []),
    ('smem-no-barrier-checks', f"{RUN} reverse_nosync.py --set 'X=np.arange(64)' --check", 0,
     ['racecheck:'], ['racecheck: clean']),
    ('cta-subset', f"{RUN} grid.py --fill nan --ctas 1,2 --show 'Y[:, :4]'", 0,
     ['CTAs 1,2 only', 'nan', '100', '200'], []),
    ('tools-seeded', 'ls /workspace/.tirx /workspace/.tirx/evolution/remote', 0,
     ['kcoral_python.py', 'kcoral_ncu.py', 'kcoral_compute_sanitizer.py', 'kcoral_iket.py', 'kcoral_tool.py'], []),
    ('tool-help', f'python {run_tool.DIRECTORY}/kcoral_ncu.py --help', 0, ['--export', 'server is implicit'],
     ['--remote REMOTE', 'KCoral server URL']),
    ('tool-not-whole-command', f"cd /workspace && python {run_tool.DIRECTORY}/kcoral_python.py -- -c pass", 2,
     ['the last command of a run_command'], []),
    ('tool-bad-args-in-sandbox', f'python {run_tool.DIRECTORY}/kcoral_python.py --send x.py', 2, ["with '--'"], []),
    ('nsight-cli-versions', 'nsys --version && ncu --version', 0, ['Nsight Systems', 'NVIDIA'], []),
    ('nsys-stats-offline', f'nsys stats --report cuda_gpu_kern_sum --format column {S}affine.nsys-rep', 0,
     ['cuda_gpu_kern_sum'], []),
    ('nsys-export-offline', f'nsys export --type sqlite --output /workspace/a.sqlite {S}affine.nsys-rep && '
     "python -c \"import sqlite3; print(sqlite3.connect('/workspace/a.sqlite').execute("
     "'select count(*) from CUPTI_ACTIVITY_KIND_KERNEL').fetchone())\"", 0, ['('], []),
    ('ncu-import-offline', f'ncu --import {S}affine.ncu-rep --page raw | grep -E "Metric Name|gpu__time_duration.sum"',
     0, ['Metric Name', 'gpu__time_duration.sum'], []),
    ('python-api', 'cd /workspace/samples && python driver.py', 0, ["'Y': ('float32', (8, 8))", 'max error 0.0'], []),
    ('not-whole-command', f"cd /workspace && {GPU} {S}affine.py", 2, ['the last command of a run_command', '--cpu'], ['[GPU run']),
    ('choose-entry-refused', f'{RUN} two.py', 2, ['defines 2 kernels', '--entry'], []),
    ('choose-entry', f"{RUN} two.py --entry second --expect 'Y=np.full(32, 2.0)'", 0, ['expect Y: MATCH'], []),
    ('wrong-shape-refused', f"{RUN} affine.py --set 'X=np.zeros((3, 3))'", 2, ['declared float32[8, 8]', 'has shape (3, 3)'], []),
    ('unknown-parameter-refused', f"{RUN} affine.py --set 'Q=1'", 2, ['has no parameter Q'], []),
    ('python-error', f"cd /workspace/samples && printf 'def broken(:\\n' > bad.py && python {run_tool.PATH} --cpu bad.py", 1,
     ['SyntaxError'], []),
    # The GPU request's compile step (remote_runner.compile_user) in this sandbox: sm_100a, no GPU.
    *[(f'compile-{name}', f'python {run_tool.PATH} {S}{name}.py --stage compile --out /tmp/c-{name} '
       f'&& ls /tmp/c-{name}', 0, [f'compiled {name}', 'kernel.so', 'kernel.json'], [])
      for name in ('affine', 'to_bf16', 'fragment', 'reverse', 'grid', 'hang')],
    ('saved-npz', f"({RUN} grid.py) > /dev/null && cd /workspace && python -c \"import numpy as np; d=np.load('run-output.npz'); "
     "print(sorted(d.files), d['Y'].dtype)\"", 0, ["['Y']"], []),
    # After saved-npz: a run that saves nothing leaves the output before it under the other name only.
    ('refused-run-sets-npz-aside', f"({RUN} affine.py --set 'Q=1') > /dev/null 2>&1; echo \"exit $?\"; ls /workspace", 0,
     ['exit 2', 'run-output.previous.npz'], ['run-output.npz']),
]
NSIGHT_OFFLINE = ('nsight-cli', 'nsys-stats', 'nsys-export', 'ncu-import')
# The same requests on the B200 through the judge (RunnerEnvironment), one at a time.
GPU_CASES = [
    ('gpu-affine-match', f"{GPU} {S}affine.py --set 'X=np.arange(64).reshape(8, 8)' --expect 'Y=2 * X + 1' "
     "--save /workspace/gpu/affine.npz", 0, ['[GPU runs used: 1 of', 'ran affine once on', 'Y: float32[8, 8] output (its bytes changed)',
                                             'saved to /workspace/gpu/affine.npz', 'expect Y: MATCH: 0 of 64'],
     ['MISMATCH', '/work/']),
    ('gpu-saved-npz', "python -c \"import numpy as np; d=np.load('/workspace/gpu/affine.npz'); "
     "print(sorted(d.files), d['Y'][1])\"", 0, ["['X', 'Y']", '17.'], []),
    ('gpu-bf16-rounded-match', f"{GPU} {S}to_bf16.py --set 'X=np.linspace(-2, 2, 64).reshape(4, 16)' "
     "--expect 'Y=X' --rtol 0.004 --show 'Y[0, :6]'", 0, ['expect Y: MATCH', 'Y[0, :6] ='], []),
    ('gpu-layout-hypothesis-right', f"{GPU} {S}fragment.py --fill -1 "
     "--expect 'Y=np.fromfunction(lambda r, c: (r % 8) * 4 + c // 2, (16, 8))'", 0, ['expect Y: MATCH: 0 of 128'], ['MISMATCH']),
    ('gpu-layout-hypothesis-wrong', f"{GPU} {S}fragment.py --fill -1 "
     "--expect 'Y=np.fromfunction(lambda r, c: (r % 8) + 8 * (c // 2), (16, 8))'", 0, ['expect Y: MISMATCH', 'Y[0, 2]'], []),
    ('gpu-smem-reverse', f"{GPU} {S}reverse.py --set 'X=np.arange(64)' --expect 'Y=X[::-1]'", 0, ['expect Y: MATCH'], []),
    ('gpu-grid', f"{GPU} {S}grid.py --fill nan --show 'Y[:, :3]'", 0, ['300.'], ['nan nan']),
    ('gpu-bench', f"{GPU} {S}affine.py --bench", 0, ['bench:', 'us per launch'], []),
    ('gpu-profile', f"{GPU} {S}affine.py --profile", 0, ['profile:'], []),
    ('gpu-entry-refused', f"{GPU} {S}two.py", 2, ['defines 2 kernels'], []),
    ('gpu-wrong-shape', f"{GPU} {S}affine.py --set 'X=np.zeros((3, 3))'", 2, ['declared float32[8, 8]', 'has shape (3, 3)'], []),
    ('gpu-missing-file', f"{GPU} /workspace/samples/none.py", 2, ['is not a regular file'], ['[GPU run']),
]
# The tirx-harness tools (kcoral_*), through the same controller path.
T = '/workspace/.tirx/'
TOOL_CASES = [
    ('tool-python-c', f"python {T}kcoral_python.py -- -c 'import torch; print(torch.cuda.get_device_name(0))'", 0,
     ['[GPU runs used:', 'B200'], []),
    ('tool-python-script', f'python {T}kcoral_python.py --send {S}affine.py --send {S}gpu_probe.py -- gpu_probe.py', 0,
     ['max error 0.0'], []),
    ('tool-python-isolation', f'python {T}kcoral_python.py --send {S}isolation.py -- isolation.py', 0,
     ["'isolation.py']", 'network blocked', 'uid 65534'], ['network open']),
    ('tool-python-exit-code', f"python {T}kcoral_python.py -- -c 'import sys; sys.exit(7)'", 7, [], []),
    ('tool-python-bad-args', f'python {T}kcoral_python.py --send {S}affine.py', 2, ["with '--'"], ['[GPU runs used:']),
    ('tool-ncu', f'python {T}kcoral_ncu.py --send {S}affine.py --send {S}gpu_probe.py -o /workspace/prof/affine.ncu-rep '
     '--launch-count 1 --section SpeedOfLight -- python gpu_probe.py', 0,
     ['kcoral_ncu: report saved to /workspace/prof/affine.ncu-rep',
      'text form saved to /workspace/prof/affine.ncu-rep.txt', 'captured with'], []),
    ('tool-ncu-details', 'head -c 3000 /workspace/prof/affine.ncu-rep.txt', 0, ['Duration'], []),
    ('tool-nsys', f'python {T}kcoral_nsys.py --send {S}affine.py --send {S}gpu_probe.py '
     '-o /workspace/prof/affine.nsys-rep -- python gpu_probe.py', 0,
     ['kcoral_nsys: report saved to /workspace/prof/affine.nsys-rep',
      'text form saved to /workspace/prof/affine.nsys-rep.txt', 'captured with', 'max error 0.0'], []),
    ('tool-nsys-summary', 'head -c 3000 /workspace/prof/affine.nsys-rep.txt', 0, ['cuda_gpu_kern_sum'], []),
    ('tool-sanitizer', f'python {T}kcoral_compute_sanitizer.py --send {S}affine.py --send {S}gpu_probe.py -- '
     '--tool memcheck python gpu_probe.py', 0, ['ERROR SUMMARY: 0 errors', 'max error 0.0'], []),
    ('tool-iket', f'python {T}kcoral_iket.py --send {S}affine.py --send {S}gpu_probe.py --output-dir /workspace/iket -- '
     'profile -- python gpu_probe.py', None, ['[GPU runs used:'], []),
]


def write_command(name, data):
    payload = base64.b64encode(data).decode()
    return (f"mkdir -p /workspace/samples && python3 -c 'import base64,sys; "
            f"open(sys.argv[1], \"wb\").write(base64.b64decode(sys.argv[2]))' "
            f'{shlex.quote("/workspace/samples/" + name)} {payload}')


async def main():
    executor, output = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    executor['state_directory'] = str(output / 'workers')
    if os.environ.get('SMOKE_ROOTFS'):  # a node-local extraction (prepare_local_rootfs.sh) of the same image
        for task in executor['tasks'].values():
            task['rootfs'] = os.environ['SMOKE_ROOTFS']
    image = executor['tasks']['gemm']['source_image']
    results, failed = [], []
    async with EnrootEnvironment(image, task='gemm', runtime=executor, log_dir=output / 'commands',
                                 memory='16g', workspace_size='4g', command_timeout=600) as env:
        boot = await env.run('mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/')
        assert not boot['exit_code'], boot
        await run_tool.seed(env)
        # SMOKE_FIXTURES: a directory of extra sample files (e.g. profiler reports from a GPU run).
        extra = Path(os.environ['SMOKE_FIXTURES']) if os.environ.get('SMOKE_FIXTURES') else None
        files = [p for p in SAMPLES.iterdir() if p.is_file()] + ([p for p in extra.iterdir() if p.is_file()]
                                                                  if extra else [])
        for path in sorted(files):
            if path.stat().st_size > 64 * 1024:  # over one argument's size: through stdin, in chunks
                error = await gpu_run.write_back(env, '/workspace/samples/' + path.name, path.read_bytes(), True)
                assert error is None, error
                continue
            written = await env.run(write_command(path.name, path.read_bytes()))
            assert not written['exit_code'], written
        listing = await env.run('ls -la /workspace/.tirx && sha256sum /workspace/.tirx/run_kernel.py')
        results.append({'name': 'seeded', 'output': listing['output']})
        gpu = gpu_run.RunnerEnvironment(env, gpu_run.GpuRunner(os.environ['TIRX_KCORAL_URL'], output / 'gpu-runs'))
        # The offline Nsight cases need an image with the Nsight CLIs and the report fixtures.
        offline = os.environ.get('SMOKE_NSIGHT') == '1'
        cases = [(name, env, case) for name, *case in CASES if offline or not name.startswith(NSIGHT_OFFLINE)]
        if os.environ.get('SMOKE_GPU') == '1':
            cases += [(name, gpu, case) for name, *case in GPU_CASES + TOOL_CASES]
        for name, runner, (command, code, present, absent) in cases:
            started = time.monotonic()
            result = await runner.run(command)
            seconds = round(time.monotonic() - started, 1)
            text = result['output']
            ok = ((code is None or result['exit_code'] == code) and not result['timed_out']
                  and all(s in text for s in present) and not any(s in text for s in absent))
            results.append({'name': name, 'command': command, 'exit_code': result['exit_code'],
                            'seconds': seconds, 'ok': ok, 'lines': len(text.splitlines()), 'output': text})
            print(f"{'ok  ' if ok else 'FAIL'} {name} exit={result['exit_code']} {seconds}s", flush=True)
            if not ok:
                failed.append(name)
    (output / 'results.json').write_text(json.dumps(results, indent=1))
    print('failed:', failed or 'none')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
