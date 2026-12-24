"""What do the profilers hold the GPU for before the kernel's launch, and does leaving Torch out change a report?
(operator diagnostic: three kcoral_python requests, each under the GPU lease)

usage: TIRX_KCORAL_URL=... TIRX_RL_RUNTIME=... measure_profiler_start.py OUTPUT_DIR KERNEL.py [REPS]

It sends itself with KERNEL (which must launch with every input 1) and writes OUTPUT_DIR/{captures,start,exit}.json:
- captures: REPS (default 2) alternating Nsight Compute captures of run_kernel.py with Torch imported first, as before
  run_kernel.without_torch, and as it is now: the phase times of each, and every raw metric compared between the two;
- start: for ncu, nsys and compute-sanitizer, which processes hold /dev/nvidia* files or the CUDA driver when the
  application has imported its runtime and made no CUDA call yet. Only a tool for which this is empty could start
  before the lease;
- exit: the seconds from an application's last line to the end of its process, for a normal exit and for os._exit.
"""
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

RUNNER, PY = '/opt/trusted/run_kernel.py', sys.executable
MARKS = '/work/.kcoral/tirx-marks'
# run_kernel.py as the profiled application, with Torch imported before it or not.
APPLICATION = 'import runpy, sys\nif {torch}:\n    import torch\nsys.argv = sys.argv[1:]\nrunpy.run_path(sys.argv[0], run_name="__main__")\n'
IDLE = '''import sys, time; sys.path.insert(0, "/opt/trusted")
import numpy, tvm_ffi, tvm_tirx
print("imported", flush=True)
time.sleep(4)
'''
EXIT = '''import os, sys, time
import numpy, torch, tvm_ffi, tvm_tirx
x = tvm_tirx.runtime.empty((1024, 1024), "float32", tvm_tirx.cuda(0)); tvm_tirx.cuda(0).sync()
print(time.monotonic(), flush=True)
if sys.argv[1] == "now":
    os._exit(0)
'''


def tools():
    """{name: its command up to the application} of the profilers this machine has."""
    import glob
    nsys = sorted(glob.glob('/opt/nvidia/nsight-systems/*/bin/nsys'))
    found = {'ncu': [shutil.which('ncu') or '/usr/local/cuda/bin/ncu', '--config-file', '0', '--section', 'SpeedOfLight'],
             'nsys': [nsys[-1] if nsys else '/usr/local/cuda/bin/nsys', 'profile', '-o', '/tmp/start', '-f', 'true'],
             'compute-sanitizer': [shutil.which('compute-sanitizer') or '/usr/local/cuda/bin/compute-sanitizer']}
    return {name: command for name, command in found.items() if Path(command[0]).exists()}


def marks():
    try:
        lines = Path(MARKS).read_text().splitlines()
        Path(MARKS).unlink()
    except OSError:
        return []
    return [(name, float(at)) for name, at in (line.split() for line in lines)]


def compiled(kernel):
    done = subprocess.run([PY, RUNNER, kernel, '--stage', 'compile', '--out', '/tmp/compiled'], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(done.stdout + done.stderr)
    return [RUNNER, kernel, '--stage', 'run', '--compiled', '/tmp/compiled', '--fill', '1', '--save', '/tmp/out.npz']


def capture(run, torch, preload):
    Path('/tmp/application.py').write_text(APPLICATION.format(torch=torch))
    marks()
    started = time.monotonic()
    done = subprocess.run([tools()['ncu'][0], '--config-file', '0', '--csv', '--page', 'raw', PY, '/tmp/application.py', *run],
                          capture_output=True, text=True, timeout=40,
                          env={**os.environ, **({'LD_PRELOAD': preload} if preload else {})})
    ended, phases, before = time.monotonic(), {}, started
    for name, at in [*marks(), ('exit', ended)]:
        phases[name], before = round(at - before, 2), at
    rows = list(csv.reader(io.StringIO('\n'.join(line for line in done.stdout.splitlines() if line.startswith('"')))))
    skip = {'ID', 'Process ID', 'Process Name', 'Host Name'}
    metrics = {f'{n}|{name}': value for n, row in enumerate(rows[2:]) for name, value in zip(rows[0], row) if name not in skip}
    return {'torch': torch, 'exit': done.returncode, 'seconds': round(ended - started, 2), 'phases': phases, 'metrics': metrics,
            'errors': [line for line in (done.stdout + done.stderr).splitlines() if line.startswith('==ERROR==')][:4]}


def compare(captures):
    """Each metric that is not one value everywhere: whether the two sides differ by more than each side's own spread."""
    sides = [[c['metrics'] for c in captures if c['torch'] is torch] for torch in (True, False)]
    names = sorted(set().union(*(m for side in sides for m in side)))
    report = {'metrics': len(names), 'identical': 0, 'within_spread': 0, 'beyond_spread': []}
    for name in names:
        values = [[m.get(name) for m in side] for side in sides]
        if len(set(values[0] + values[1])) == 1:
            report['identical'] += 1
            continue
        try:
            a, b = ([float(v.replace(',', '')) for v in side] for side in values)
            near = abs(sum(a) / len(a) - sum(b) / len(b)) <= max(max(a) - min(a), max(b) - min(b))
        except (AttributeError, ValueError):
            near = False
        if near:
            report['within_spread'] += 1
        else:
            report['beyond_spread'].append([name, *values])
    report['beyond_spread_total'] = len(report['beyond_spread'])
    report['beyond_spread'] = report['beyond_spread'][:20]  # the tool's output is limited
    return report


def captures(kernel, reps):
    sys.path.insert(0, '/opt/trusted')
    import run_kernel
    run, preload = compiled(kernel), run_kernel.launch_shim('/tmp/shim')
    found = [capture(run, torch, preload) for _ in range(reps) for torch in (True, False)]
    return {'comparison': compare(found), 'captures': [{k: v for k, v in c.items() if k != 'metrics'} for c in found]}


def holding():
    """{process: the GPU files and driver libraries it holds}, of every process this one can see."""
    found = {}
    for process in Path('/proc').glob('[0-9]*'):
        if process.name in (str(os.getpid()), '1'):
            continue
        try:
            held = {os.readlink(fd) for fd in (process / 'fd').iterdir()}
            held = {name for name in held if name.startswith('/dev/nvidia')}
            held |= {line.split()[-1] for line in (process / 'maps').read_text().splitlines() if 'libcuda.so' in line}
            name = (process / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')[:80]
        except OSError as error:
            held, name = {f'not readable: {error.strerror}'}, '?'
        if held:
            found[f'{process.name} {name}'] = sorted(held)
    return found


def start():
    Path('/tmp/idle.py').write_text(IDLE)
    report = {}
    for name, command in tools().items():
        begun = time.monotonic()
        with subprocess.Popen([*command, PY, '-u', '/tmp/idle.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as proc:
            for line in proc.stdout:
                if line.strip() == 'imported':
                    report[name] = {'seconds_to_imported': round(time.monotonic() - begun, 2), 'holding': holding()}
                    break
            proc.stdout.read()
    return report


def ends():
    report = {}
    for _ in range(3):
        for how in ('normal', 'now'):
            done = subprocess.run([PY, '-c', EXIT, how], capture_output=True, text=True, timeout=40)
            ended = time.monotonic()
            report.setdefault(how, []).append(round(ended - float(done.stdout.split()[-1]), 2) if done.returncode == 0
                                              else done.stderr[-300:])
    return report


async def send(output, kernel, reps):
    sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]
    from examples.tirx_agent import gpu_run
    from probe_gpu_run import fake_workspace
    output.mkdir(parents=True, exist_ok=True)
    failed = 0
    with tempfile.TemporaryDirectory() as directory:
        workspace = fake_workspace(Path(directory) / 'workspace')
        shutil.copyfile(kernel, workspace.root / 'kernel.py')
        shutil.copyfile(__file__, workspace.root / 'measure.py')
        env = gpu_run.RunnerEnvironment(workspace, gpu_run.GpuRunner(os.environ['TIRX_KCORAL_URL'], output / 'gpu-runs'))
        for mode in ('captures', 'start', 'exit'):
            result = await env.run('python /workspace/.tirx/kcoral_python.py --send /workspace/kernel.py --send '
                                   f'/workspace/measure.py -- measure.py --inside {mode} {reps}')
            line = next((x for x in result['output'].splitlines() if x.startswith('{"mode"')), None)
            (output / f'{mode}.json').write_text(json.dumps(json.loads(line), indent=1) if line else result['output'])
            print(mode, 'ok' if line else 'FAILED', output / f'{mode}.json', flush=True)
            failed += line is None
    return 1 if failed else 0


def main(argv):
    if argv[:1] == ['--inside']:
        mode, reps = argv[1], int(argv[2])
        report = captures('kernel.py', reps) if mode == 'captures' else start() if mode == 'start' else ends()
        print(json.dumps({'mode': mode, **report}))
        return 0
    if len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    import asyncio
    return asyncio.run(send(Path(argv[0]).resolve(), Path(argv[1]), int(argv[2]) if len(argv) == 3 else 2))


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
