"""Does the profiler's launch shim (run_kernel.LAUNCH_SHIM) change what is measured, and what does it
cost? Run on the GPU machine inside one kcoral_python request (operator diagnostic):

  kcoral_python.py --send measure_launch_shim.py --send KERNEL.py -- measure_launch_shim.py KERNEL.py REPS [BENCH]

For one kernel (compiled once with the trusted runner), alternating with and without the shim:
- REPS Nsight Compute captures each (SpeedOfLight, Occupancy, LaunchStats sections: every reported
  metric per launch, the launch count and the capture's wall time); a kernel over 48 KiB of dynamic
  shared memory gets one capture without the shim, which is expected to fail;
- BENCH (default 2) plain runs each with --bench under LD_PRELOAD or not: the printed outputs (must
  be byte-identical) and the timed latency, the runner's own timer and no profiler;
- three builds of the shim, timed.
Prints one JSON object.
"""
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, '/opt/trusted')
import run_kernel  # noqa: E402

KERNEL, REPS = sys.argv[1], int(sys.argv[2])
BENCH = int(sys.argv[3]) if len(sys.argv) > 3 else 2
NCU = shutil.which('ncu') or '/usr/local/cuda/bin/ncu'
PY = sys.executable
RUNNER = '/opt/trusted/run_kernel.py'
out = {'kernel': KERNEL, 'ncu': NCU}

builds = []
for index in range(3):
    started = time.monotonic()
    shim = run_kernel.launch_shim(f'/tmp/shim-{index}')
    builds.append(round(time.monotonic() - started, 3))
out['shim_build_seconds'] = builds
out['shim_built'] = shim is not None

started = time.monotonic()
done = subprocess.run([PY, RUNNER, KERNEL, '--stage', 'compile', '--out', '/tmp/compiled'], capture_output=True,
                      text=True)
out['compile'] = {'seconds': round(time.monotonic() - started, 3), 'exit': done.returncode,
                  'text': (done.stdout + done.stderr)[-300:]}
RUN = [PY, RUNNER, KERNEL, '--stage', 'run', '--compiled', '/tmp/compiled', '--fill', '1', '--save', '/tmp/out.npz']


def environment(with_shim):
    env = dict(os.environ)
    if with_shim:
        env['LD_PRELOAD'] = shim
    return env


def capture(with_shim):
    """One capture's every raw metric per launch (``--page raw``: one row per launch, a units row)."""
    command = [NCU, '--config-file', '0', '--section', 'SpeedOfLight', '--section', 'Occupancy', '--section',
               'LaunchStats', '--csv', '--page', 'raw', *RUN, '--profiled']
    started = time.monotonic()
    done = subprocess.run(command, capture_output=True, text=True, env=environment(with_shim), timeout=60)
    seconds = round(time.monotonic() - started, 3)
    rows = list(csv.reader(io.StringIO('\n'.join(line for line in done.stdout.splitlines() if line.startswith('"')))))
    metrics, launches = {}, 0
    if len(rows) >= 3:
        header, units = rows[0], rows[1]
        skip = {'ID', 'Process ID', 'Process Name', 'Host Name', 'Context', 'Stream', 'Device', 'CC'}
        for row in rows[2:]:
            if len(row) != len(header):
                continue
            launches += 1
            for name, unit, value in zip(header, units, row):
                if name not in skip:
                    metrics[f'{launches}|{name}'] = [value, unit]
    errors = [line for line in (done.stdout + done.stderr).splitlines() if line.startswith('==ERROR==')]
    return {'shim': with_shim, 'exit': done.returncode, 'seconds': seconds, 'launches': launches,
            'metrics': metrics, 'errors': errors[:4]}


def plain(with_shim):
    started = time.monotonic()
    done = subprocess.run([*RUN, '--bench'], capture_output=True, text=True, env=environment(with_shim), timeout=60)
    text = done.stdout
    bench = re.search(r'bench: ([0-9.]+) us per launch', text)
    shown = '\n'.join(line for line in text.splitlines() if not line.startswith('bench:'))
    return {'shim': with_shim, 'exit': done.returncode, 'seconds': round(time.monotonic() - started, 3),
            'bench_us': float(bench.group(1)) if bench else None, 'shown': shown, 'tail': text[-300:]}


large = None
captures = []
for index in range(REPS):
    for with_shim in (False, True):
        if with_shim is False and large and index:
            continue  # one failing capture is enough for a kernel the profiler cannot replay without the shim
        result = capture(with_shim)
        captures.append(result)
        if with_shim is False and large is None:
            large = result['exit'] != 0 or not result['metrics']
KEY = ('gpu__time_duration.sum', 'sm__throughput.avg.pct_of_peak_sustained_elapsed',
       'gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed',
       'dram__throughput.avg.pct_of_peak_sustained_elapsed', 'sm__warps_active.avg.pct_of_peak_sustained_active',
       'sm__maximum_warps_per_active_cycle_pct', 'launch__registers_per_thread', 'launch__shared_mem_per_block_dynamic',
       'launch__shared_mem_per_block_static', 'launch__grid_size', 'launch__block_size', 'Grid Size', 'Block Size',
       'Kernel Name', 'gpc__cycles_elapsed.max', 'sm__cycles_active.avg')


def number(value):
    try:
        return float(value.replace(',', ''))
    except ValueError:
        return None


def compare(captures):
    """Per metric over the captures that measured: identical everywhere, within the run-to-run
    spread, or beyond it (|mean with - mean without| > the larger spread of either side)."""
    measured = [c for c in captures if c['metrics']]
    names = sorted(set().union(*(c['metrics'] for c in measured))) if measured else []
    report = {'identical': 0, 'within_noise': 0, 'beyond_noise': [], 'missing_on_one_side': [], 'key': {}}
    for name in names:
        if name.split('|', 1)[1].startswith('device__attribute'):
            continue
        without = [c['metrics'].get(name, ['', ''])[0] for c in measured if not c['shim']]
        with_ = [c['metrics'].get(name, ['', ''])[0] for c in measured if c['shim']]
        unit = next(c['metrics'][name][1] for c in measured if name in c['metrics'])
        if name.split('|', 1)[1] in KEY:
            report['key'][name] = {'unit': unit, 'without': without, 'with': with_}
        if not without or not with_:
            report['missing_on_one_side'].append(name)
            continue
        if len(set(without + with_)) == 1:
            report['identical'] += 1
            continue
        a, b = [number(v) for v in without], [number(v) for v in with_]
        if None in a or None in b:
            report['beyond_noise'].append({'metric': name, 'without': without, 'with': with_})
            continue
        spread = max(max(a) - min(a), max(b) - min(b))
        gap = abs(sum(b) / len(b) - sum(a) / len(a))
        if gap <= spread:
            report['within_noise'] += 1
        else:
            report['beyond_noise'].append({'metric': name, 'unit': unit, 'without': without, 'with': with_})
    return report


out['captures'] = [{k: v for k, v in c.items() if k != 'metrics'} for c in captures]
out['comparison'] = compare(captures)
plains = [plain(with_shim) for _ in range(BENCH) for with_shim in (False, True)]
out['plain'] = [{k: v for k, v in p.items() if k != 'shown'} for p in plains]
out['outputs_identical'] = len({p['shown'] for p in plains}) == 1
out['shown'] = plains[0]['shown'][-600:]
print(json.dumps(out))
