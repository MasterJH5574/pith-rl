"""Operator-only: CPU checks must not change when sandboxes use the image's prebuilt NumSim cache.

On a candidate image with /opt/tirx-numsim-build (build_sandbox_image.sh), runs CheckedEvaluator's
CPU gate (GPU stage stubbed out, nothing graded) on known-good kernels and checker negative
controls, each cold (numsim_prebuilt: false, the worker's --cold-numsim) and prebuilt (the
default). Compares the reports CheckedEvaluator returns, exactly and with timing-like keys removed,
and measures gate time from the preflight-NNN.timing.json files. Then, in an episode-style sandbox
(generate.py's bootstrap, which copies the offline cargo registry; 4 GB workspace), runs the model's
harness_check.py synccheck, racecheck and numsim on the gemm reference cold and prebuilt and
compares their outputs, times and cache hits.

usage (inside a CPU step of the allocation, on the candidate's node; see validate_numsim_prebuilt.sh):
  validate_numsim_prebuilt.py <candidate executor.json> <output_dir> [--concurrency N] [--extra name=path[:task[:clean|blocked]]]
                              [--cold-umask OCT KNOWN_DEFECT --prebuilt-from DIR]
--cold-umask runs the cold sandboxes under another umask, for an image whose harness fails cold under the usual one; the
defect is written into the summary. --prebuilt-from takes the prebuilt half from an earlier run's output, after checking that
it used the same executor, code and kernels: only the cold half runs, so the umask reaches no prebuilt sandbox.
The executor need not be activated: it runs under a validation-only runtime id.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'setup/tirx-b200'), str(HERE)]
from examples.tirx_agent.checked_evaluator import CheckedEvaluator  # noqa: E402
from examples.tirx_agent.enroot_environment import EnrootEnvironment  # noqa: E402
from examples.tirx_agent.task_registry import controls as task_controls  # noqa: E402
from validate_tirx_runtime import EQUAL_WRITES, FAULTS, SOURCE, checked_on_data, said  # noqa: E402

TIMING_KEY = re.compile(r'(^|_)(time|times|timing|seconds|elapsed|duration|durations|wall|ms)($|_)')


def kernels(extra):
    controls = {
        **{f'{task}-reference': (path.read_text(), task, 'clean') for task, path in task_controls().items()},
        'safe-shared': (SOURCE, 'gemm', 'clean'),
        'equal-writes': (EQUAL_WRITES, 'gemm', 'clean'),
        # write-all among them has the shape of the kernel that ran the gate out of memory with an unbounded
        # racecheck findings list: its findings are capped by cpu_gate.py.
        **{name: (source, 'gemm', 'blocked') for name, (source, _) in FAULTS.items()},
    }
    for item in extra:
        name, _, spec = item.partition('=')
        # name=path[:task[:expected]], expected one of clean/blocked (e.g. the real write-all kernel: ::blocked)
        path, _, rest = spec.partition(':')
        task, _, expected = rest.partition(':')
        if expected not in ('', 'clean', 'blocked'):
            raise SystemExit(f'Unknown expected verdict for {name}: {expected}')
        controls[name] = (Path(path).read_text(), task or 'gemm', expected or None)
    return controls


def strip_timing(value):
    if isinstance(value, dict):
        return {k: strip_timing(v) for k, v in value.items() if not TIMING_KEY.search(str(k))}
    if isinstance(value, list):
        return [strip_timing(v) for v in value]
    return value


class GateOnly(CheckedEvaluator):
    """The production CPU gate and report; the GPU stage is replaced by a marker."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gpu = self._no_gpu

    @staticmethod
    async def _no_gpu(source, metadata, **kwargs):
        return {'gpu_stage': 'not run (validation)', **({'large_compile': True} if kwargs else {})}


async def gate(runtime, directory, source, task):
    image = runtime['tasks'][task]['source_image']
    evaluator = GateOnly(directory, image, 'http://unused', task=task, execution_runtime=runtime)
    started = time.monotonic()
    try:
        report = await evaluator(source, {})
    except Exception as error:  # infrastructure failures are recorded, not hidden
        report = {'infrastructure_error': f'{type(error).__name__}: {error}'}
    timings = []
    for path in sorted(directory.glob('preflight-*.timing.json')):
        timings.append(json.loads(path.read_text()))
    return {'report': report, 'seconds': round(time.monotonic() - started, 1), 'timings': timings}


# The exact empty-workspace bootstrap of a training episode (generate.py), which gives the model's
# checker calls the offline cargo registry; checked against generate.py's source below.
EPISODE_BOOTSTRAP = ('mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/ && '
                     'test -x /usr/local/bin/apply_patch && test ! -e /workspace/kernel.py')
# All three must hit the prebuilt cache: synccheck, racecheck and numsim (also run by the probe tool;
# its own feature set is prebuilt too). numsim's verdict need not be clean, only equal cold and prebuilt.
EPISODE_MODES = ('synccheck', 'racecheck', 'numsim')


async def episode_checks(runtime, directory, source):
    """A training episode's path: the generate.py bootstrap, the kernel file, then the model's checker calls."""
    if f"env.run('{EPISODE_BOOTSTRAP}')" not in (REPO / 'examples/tirx_agent/generate.py').read_text():
        raise RuntimeError('The episode bootstrap differs from generate.py')
    rows = {}
    async with EnrootEnvironment(runtime['tasks']['gemm']['source_image'], task='gemm', runtime=runtime,
                                 log_dir=directory, memory='16g', workspace_size='4g', command_timeout=600) as env:
        rows['numsim_prebuilt'] = env.ready.get('numsim_prebuilt')
        bootstrap = await env.request('run', command=EPISODE_BOOTSTRAP)
        if bootstrap['exit_code'] or bootstrap['timed_out']:
            raise RuntimeError(f'Episode bootstrap failed: {bootstrap}')
        write = await env.request('run', command='cat > /workspace/kernel.py', source=source)
        if write['exit_code']:
            raise RuntimeError(f'Writing the kernel failed: {write}')
        for mode in EPISODE_MODES:
            started = time.monotonic()
            result = await env.request('run', command=f'python /opt/harness_check.py {mode} /workspace/kernel.py')
            stdout = result['stdout'].decode(errors='replace')
            try:
                output = json.loads(stdout)
            except ValueError:
                output = stdout
            rows[mode] = {'seconds': round(time.monotonic() - started, 1), 'exit_code': result['exit_code'],
                          'timed_out': result['timed_out'], 'numsim_cache': result.get('numsim_cache'),
                          'output': output, 'stderr_tail': result['stderr'][-2000:]}
    return rows


def earlier_prebuilt(directory, runtime, controls):
    """({kernel: prebuilt result}, prebuilt episode checks) of an earlier run, which must have used this executor (but for the
    node's paths), these execution files and these kernels."""
    def pinned(executor):
        tasks = {t: {k: v for k, v in e.items() if k not in ('node', 'rootfs')} for t, e in executor['tasks'].items()}
        return {**{k: v for k, v in executor.items() if k != 'state_directory'}, 'tasks': tasks}
    if pinned(json.loads((directory / 'executor.json').read_text())) != pinned(runtime):
        raise SystemExit(f'{directory} used another executor')
    if json.loads((directory / 'summary.json').read_text())['execution_sha256'] != execution_sha256():
        raise SystemExit(f'{directory} ran other worker code')
    reports, results = json.loads((directory / 'reports.json').read_text()), {}
    if set(reports) != set(controls):
        raise SystemExit(f'{directory} checked other kernels: {sorted(set(reports) ^ set(controls))}')
    for name, (source, _, _) in controls.items():
        folder = directory / 'prebuilt' / name
        if (folder / 'preflight-001.py').read_text() != source:
            raise SystemExit(f'{directory} checked another version of {name}')
        timings = [json.loads(p.read_text()) for p in sorted(folder.glob('preflight-*.timing.json'))]
        if not timings:
            raise SystemExit(f'{directory} has no gate timing of {name}')
        results[name] = {'report': reports[name]['prebuilt'], 'timings': timings}
    return results, json.loads((directory / 'episode.json').read_text())['prebuilt']


def execution_sha256():
    return {name: hashlib.sha256((REPO / 'examples/tirx_agent' / name).read_bytes()).hexdigest()
            for name in ('enroot_entry.py', 'enroot_worker.py', 'enroot_environment.py')}


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('executor')
    parser.add_argument('output')
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--extra', action='append', default=[])
    parser.add_argument('--cold-umask', nargs=2, metavar=('OCT', 'KNOWN_DEFECT'))
    parser.add_argument('--prebuilt-from', type=Path)
    args = parser.parse_args()
    if bool(args.cold_umask) != bool(args.prebuilt_from):
        parser.error('--cold-umask and --prebuilt-from go together')
    if args.cold_umask:
        int(args.cold_umask[0], 8)
        # srun gives a step's processes this umask, not the caller's own.
        os.environ['SLURM_UMASK'] = args.cold_umask[0]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = json.loads(Path(args.executor).read_text())
    rootfs = Path(runtime['tasks']['gemm']['rootfs'])
    record = json.loads((rootfs / 'opt/sandbox-additions.json').read_text())
    if 'numsim_prebuild' not in record or not (rootfs / 'opt/tirx-numsim-build/manifest.json').is_file():
        raise SystemExit(f'{rootfs} has no prebuilt NumSim cache')
    for task in runtime['tasks'].values():
        task['node'] = socket.gethostname()
    runtime |= {'runtime_id': 'numsim-prebuilt-validation-only', 'validated': True, 'backend': 'enroot',
                'state_directory': str(output / 'workers')}
    (output / 'executor.json').write_text(json.dumps(runtime, indent=2))
    prebuild = {k: v for k, v in record['numsim_prebuild'].items() if k != 'environment'}
    print('prebuilt', json.dumps(prebuild), flush=True)
    variants = {'cold': runtime | {'numsim_prebuilt': False}, 'prebuilt': runtime}
    controls = kernels(args.extra)
    earlier, episode = {}, {}
    if args.prebuilt_from:
        earlier, episode['prebuilt'] = earlier_prebuilt(args.prebuilt_from.resolve(), runtime, controls)
    running = [v for v in variants if v == 'cold' or not earlier]
    semaphore = asyncio.Semaphore(args.concurrency)

    async def one(name, variant):
        source, task, _ = controls[name]
        async with semaphore:
            result = await gate(variants[variant], output / variant / name, source, task)
        print(name, variant, result['seconds'], 's', json.dumps(
            [t.get('numsim_cache') for t in result['timings']]), flush=True)
        return name, variant, result

    runs = [r for r in await asyncio.gather(*(one(n, v) for n in controls for v in running)) if r]
    results = {}
    for name, variant, result in runs:
        results.setdefault(name, {})[variant] = result
    for name, result in earlier.items():
        results[name]['prebuilt'] = result
    rows, passed = [], True
    for name, by_variant in results.items():
        cold = by_variant['cold']['report']
        expected = controls[name][2]
        verdict = ('infrastructure' if 'infrastructure_error' in cold else
                   'clean' if 'cpu_checks' in cold and cold.get('failure_kind') is None else 'blocked')
        row = {'kernel': name, 'cold_verdict': verdict, 'expected': expected,
               'expected_ok': expected is None or verdict == expected}
        checks = cold.get('cpu_checks', {})
        if name in FAULTS and not any(FAULTS[name][1] in said(check) for check in checks.values()):
            row['expected_ok'] = False  # blocked, but not for the planted fault
        if name == 'equal-writes' and not checked_on_data(checks.get('racecheck', {})):
            row['expected_ok'] = False  # clean without the run that proves the writes equal
        race = checks.get('racecheck', {}).get('report', {})
        row['racecheck_findings'] = {k: race.get(k) for k in ('findings_total', 'findings_truncated')}
        row['racecheck_findings']['kept'] = len(race.get('findings', []))
        if 'findings' in race and 'findings_total' not in race:
            row['expected_ok'] = False  # the image's cpu_gate.py must report the count
        report = by_variant['prebuilt']['report']
        gates = by_variant['prebuilt']['timings']
        row['prebuilt'] = {
            'report_identical': report == cold,
            'report_identical_without_timing': strip_timing(report) == strip_timing(cold),
            'cache_hit': [t.get('numsim_cache', {}).get('cache_hit') for t in gates],
            'seed_status': [t.get('numsim_prebuilt', {}).get('seeded') for t in gates],
        }
        cold_gates = by_variant['cold']['timings']
        expectations = [row['expected_ok'], row['prebuilt']['report_identical_without_timing'],
                        all(row['prebuilt']['cache_hit']),
                        not any(t.get('numsim_prebuilt', {}).get('seeded') for t in cold_gates)]
        row['passed'] = all(expectations)
        passed &= row['passed']
        for variant in variants:
            if variant in by_variant:
                gates = by_variant[variant]['timings']
                row[f'{variant}_seconds'] = [t.get('durations', {}).get('total') for t in gates]
                row[f'{variant}_check_seconds'] = [t.get('durations', {}).get('checks') for t in gates]
        rows.append(row)

    def median(variant, key='total'):
        values = [t['durations'][key] for by in results.values() if variant in by
                  for t in by[variant]['timings'] if key in t.get('durations', {})]
        return round(statistics.median(values), 1) if values else None

    for variant in running:
        episode[variant] = await episode_checks(variants[variant], output / 'episode' / variant,
                                                controls['gemm-reference'][0])
    episode_ok = all(strip_timing(episode['cold'][m]['output']) == strip_timing(episode['prebuilt'][m]['output'])
                     and episode['cold'][m]['exit_code'] == episode['prebuilt'][m]['exit_code']
                     and episode['prebuilt'][m]['numsim_cache']['cache_hit']
                     and (m == 'numsim' or episode['cold'][m]['exit_code'] == 0)
                     for m in EPISODE_MODES)
    passed &= episode_ok
    summary = {'passed': passed, 'host': socket.gethostname(), 'allocation': os.environ.get('SLURM_JOB_ID'),
               'concurrency': args.concurrency, 'rootfs': str(rootfs), 'prebuild': prebuild,
               'prebuilt_megabytes': round(prebuild['bytes'] / 2**20, 1), 'workspace_tmpfs_megabytes': 2048,
               'execution_sha256': execution_sha256(),
               **({'known_defect': args.cold_umask[1], 'cold_umask': args.cold_umask[0],
                   'prebuilt_from': str(args.prebuilt_from)} if earlier else {}),
               'median_gate_seconds': {v: median(v) for v in variants},
               'median_check_seconds': {v: median(v, 'checks') for v in variants},
               'median_slurm_step_wait_seconds': {v: median(v, 'slurm_step_wait') for v in variants},
               'episode_passed': episode_ok,
               'episode_seconds': {v: {m: episode[v][m]['seconds'] for m in EPISODE_MODES} for v in variants},
               'episode_cache_hit': {v: {m: (episode[v][m]['numsim_cache'] or {}).get('cache_hit') for m in EPISODE_MODES}
                                     for v in variants},
               'episode_seed': {v: episode[v]['numsim_prebuilt'] for v in variants},
               'kernels': rows}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (output / 'reports.json').write_text(json.dumps(
        {name: {variant: result['report'] for variant, result in by.items()} for name, by in results.items()},
        indent=2) + '\n')
    (output / 'episode.json').write_text(json.dumps(episode, indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('passed', 'prebuilt_megabytes', 'median_gate_seconds',
                                              'median_check_seconds', 'episode_passed', 'episode_seconds')}, indent=2))
    if earlier:
        print(f'KNOWN DEFECT of this image: {args.cold_umask[1]}. The cold half ran with umask {args.cold_umask[0]}; '
              f'the prebuilt half is {args.prebuilt_from}.')
    for row in rows:
        print(row['kernel'], 'PASS' if row['passed'] else 'FAIL', row['cold_verdict'],
              'cold', row.get('cold_seconds'), 'prebuilt', row.get('prebuilt_seconds'), flush=True)
    if not passed:
        raise SystemExit('Prebuilt-cache CPU checks differ from cold ones, or the prebuilt cache was not used')


if __name__ == '__main__':
    asyncio.run(main())
