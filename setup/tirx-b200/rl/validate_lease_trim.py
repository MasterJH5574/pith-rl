"""Validate on the real judge what left the GPU lease (operator diagnostic, not grading):

- text: requests with --expect, --show and --save-only, each sent with its expressions evaluated under the lease, as
  before, and after it (run_kernel.show_later). The text, exit code and arrays must be the same; the lease of each is kept.
  One pair ends at the run's time limit inside an expression, which holds the lease for 90 s on the old side;
- faults: the quick GPU check (gpu_check.py) and the full one (run_kernel.py --stage canary), one after the other, on a
  healthy GPU and under faults that end by themselves. The quick check must never pass where the full one fails.

usage: TIRX_KCORAL_URL=... TIRX_RL_RUNTIME=... validate_lease_trim.py OUTPUT_DIR
Writes OUTPUT_DIR/{text,faults}.json; exit status 1 when either is not as required.
"""
import asyncio
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

SET = ['--set', 'X=np.random.default_rng(1).normal(size=(8, 8))']
CASES = {
    'expect': [*SET, '--expect', 'Y=X * 2 + 1', '--rtol', '1e-5'],
    'expect-wrong': [*SET, '--expect', 'Y=X * 3'],
    'show': [*SET, '--show', 'Y[:2]', '--show', 'np.abs(Y).max()'],
    'save-only': [*SET, '--save-only', 'Y', '--save-only', 'half=Y / 2'],
    'expression-error': [*SET, '--show', 'Y[99]'],
    'shape-error': [*SET, '--expect', 'Y=X[:, :3]'],
    'slow': [*SET, '--show', 'sum(i for i in range(10**8))'],
    'time-limit': [*SET, '--show', 'sum(i for i in range(10**11))'],
}
SPIN = b'''
.version 7.0
.target sm_70
.address_size 64
.visible .entry now(.param .u64 p) {
  .reg .u64 %d<3>;
  ld.param.u64 %d0, [p]; mov.u64 %d1, %globaltimer; st.global.u64 [%d0], %d1;
  ret;
}
.visible .entry spin(.param .u64 end) {
  .reg .u64 %d<3>; .reg .pred %p;
  ld.param.u64 %d0, [end];
again:
  mov.u64 %d1, %globaltimer;
  setp.lt.u64 %p, %d1, %d0;
  @%p bra again;
  ret;
}
.visible .entry bad() {
  .reg .u64 %d<3>;
  mov.u64 %d0, 64; mov.u64 %d1, 1; st.global.u64 [%d0], %d1;
  ret;
}
\x00'''


def fault(kind, amount):
    """In a process of its own: bring the GPU into a state, say so, and end when the parent closes stdin."""
    cuda = ctypes.CDLL('libcuda.so.1')

    def call(name, *args):
        code = getattr(cuda, name)(*args)
        if code:
            raise SystemExit(f'{name}: {code}')
    device, context, module = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p()
    call('cuInit', 0)
    call('cuDeviceGet', ctypes.byref(device), 0)
    call('cuDevicePrimaryCtxRetain', ctypes.byref(context), device)
    call('cuCtxSetCurrent', context)
    call('cuModuleLoadData', ctypes.byref(module), SPIN)

    def launch(name, blocks, threads, *values):
        function = ctypes.c_void_p()
        call('cuModuleGetFunction', ctypes.byref(function), module, name)
        params = (ctypes.c_void_p * max(1, len(values)))(*(ctypes.addressof(v) for v in values))
        call('cuLaunchKernel', function, blocks, 1, 1, threads, 1, 1, 0, None, params, None)
    if kind == 'memory':  # all but `amount` MiB
        free, total, pointer, step = ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_uint64(), 1 << 30
        while step >= 1 << 20:
            call('cuMemGetInfo_v2', ctypes.byref(free), ctypes.byref(total))
            if free.value - (amount << 20) < step or cuda.cuMemAlloc_v2(ctypes.byref(pointer), ctypes.c_size_t(step)):
                step >>= 1
    elif kind == 'busy':  # every SM, for `amount` seconds
        pointer, at = ctypes.c_uint64(), ctypes.c_uint64()
        call('cuMemAlloc_v2', ctypes.byref(pointer), ctypes.c_size_t(8))
        launch(b'now', 1, 1, pointer)
        call('cuMemcpyDtoH_v2', ctypes.byref(at), pointer, ctypes.c_size_t(8))
        launch(b'spin', 8192, 256, ctypes.c_uint64(at.value + int(amount * 1e9)))
    elif kind == 'crashed':
        launch(b'bad', 1, 1)
        if not cuda.cuCtxSynchronize():
            raise SystemExit('the bad store did not fail')
    print('there', flush=True)
    sys.stdin.read()
    os._exit(0)


def checks(env=None):
    """How the two checks end now."""
    found = {}
    for name, command, limit, passed in (
            ('quick', ['-I', '/opt/trusted/gpu_check.py'], 10, 'gpu check ok;'),
            ('full', ['/opt/trusted/run_kernel.py', '--stage', 'canary', '-'], 20, 'canary ok')):
        started = time.monotonic()
        try:
            done = subprocess.run([sys.executable, *command], capture_output=True, text=True, timeout=limit,
                                  env={**os.environ, **(env or {})})
            ok, said = done.returncode == 0 and passed in done.stdout, (done.stdout + done.stderr)[-300:]
        except subprocess.TimeoutExpired:
            ok, said = False, 'timeout'
        found[name] = {'ok': ok, 'seconds': round(time.monotonic() - started, 2), 'said': said}
    return found


def faults():
    report = {'healthy': checks(), 'no device': checks({'CUDA_VISIBLE_DEVICES': ''})}
    for name, kind, amount in (('4 MiB free', 'memory', 4), ('700 MiB free', 'memory', 700), ('busy', 'busy', 12),
                               ('after a crash, process alive', 'crashed', 0)):
        with subprocess.Popen([sys.executable, __file__, '--fault', kind, str(amount)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            said = proc.stdout.readline().strip()
            report[name] = checks() if said == 'there' else {'not made': said}
            proc.kill()
    report['healthy again'] = checks()
    return report


async def text(url, output, kernel):
    from unittest import mock
    from examples.tirx_agent import gpu_run
    report = {}
    for name, argv in CASES.items():
        sides = {}
        for side in ('under', 'after'):
            runner = gpu_run.GpuRunner(url, output / f'{name}-{side}')
            path = '/workspace/k.py'
            with mock.patch.object(gpu_run, 'shown_later', gpu_run.shown_later if side == 'after' else lambda args: False):
                result, writes = await runner._run([path, *argv], {path: kernel.encode()}, path, None, gpu_run.DEFAULT_SAVE)
            record = json.loads(next((output / f'{name}-{side}').glob('gpu-run-*.json')).read_text())
            envelope = record.get('envelope') or {}
            sides[side] = {'output': result['output'], 'exit_code': result['exit_code'], 'arrays': arrays(writes),
                           'lease_ms': (record.get('service') or {}).get('lease_held_ms'), 'shown': envelope.get('shown', False),
                           'canary': 'canary' in envelope}
        a, b = sides['under'], sides['after']
        same = all(a[key] == b[key] for key in ('output', 'exit_code', 'arrays'))
        report[name] = {'ok': same and 'ran ' in a['output'] + ('ran ' if name == 'time-limit' else '') and b['shown']
                        and not a['shown'], **sides}
        print('PASS' if report[name]['ok'] else 'FAIL', name, 'lease', a['lease_ms'], '->', b['lease_ms'], 'ms', flush=True)
    (output / 'text.json').write_text(json.dumps(report, indent=1))
    return all(case['ok'] for case in report.values())


def arrays(writes):
    import io
    import numpy as np
    found = {}
    for write in writes:
        with np.load(io.BytesIO(write['data'])) as archive:
            found.update({key: [archive[key].dtype.str, archive[key].tolist()] for key in archive.files})
    return found


async def send(output):
    sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]
    from examples.tirx_agent import gpu_run
    from probe_gpu_run import fake_workspace
    url, kernel = os.environ['TIRX_KCORAL_URL'], \
        (Path(gpu_run.__file__).parent / 'testdata/run_kernel/affine.py').read_text()
    output.mkdir(parents=True, exist_ok=True)
    same = await text(url, output, kernel)
    with tempfile.TemporaryDirectory() as directory:
        workspace = fake_workspace(Path(directory) / 'workspace')
        shutil.copyfile(__file__, workspace.root / 'faults.py')
        env = gpu_run.RunnerEnvironment(workspace, gpu_run.GpuRunner(url, output / 'gpu-runs'))
        result = await env.run('python /workspace/.tirx/kcoral_python.py --send /workspace/faults.py -- faults.py --inside')
    line = next((x for x in result['output'].splitlines() if x.startswith('{"healthy"')), None)
    (output / 'faults.json').write_text(json.dumps(json.loads(line), indent=1) if line else result['output'])
    caught = False
    if line:
        report = json.loads(line)
        for name, ends in report.items():
            print(name, {check: (end['ok'], end['seconds']) for check, end in ends.items()} if 'quick' in ends else ends)
        caught = all('quick' in ends and (ends['full']['ok'] or not ends['quick']['ok']) for ends in report.values()) \
            and all(report[name]['quick']['ok'] for name in ('healthy', 'healthy again'))
    print(json.dumps({'same_text': same, 'faults_caught': caught}))
    return 0 if same and caught else 1


def main(argv):
    if argv[:1] == ['--fault']:
        return fault(argv[1], int(argv[2]))
    if argv == ['--inside']:
        print(json.dumps(faults()))
        return 0
    if len(argv) != 1:
        raise SystemExit(__doc__)
    return asyncio.run(send(Path(argv[0]).resolve()))


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
