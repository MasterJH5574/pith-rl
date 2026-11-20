"""Operator-only: CPU gate reports must not change when the gate's NumSim build cache is seeded.

Runs CheckedEvaluator's CPU gate (GPU stage stubbed out, nothing graded) on known-good kernels
and checker negative controls, each cold (no seed), seeded, and once with a seed whose manifest
hash is wrong (must fall back to a cold build). Compares the reports CheckedEvaluator returns,
exactly and with timing-like keys removed, and measures gate time cold vs seeded from the
preflight-NNN.timing.json files.

usage (inside a CPU step of the allocation, on its node; see validate_gate_build_cache.sh):
  validate_gate_build_cache.py <executor.json> <output_dir> [--concurrency N] [--extra name=path[:task]]
The executor need not be promoted with this worker: it runs under a validation-only runtime id.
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
from localize_rootfs import localize  # noqa: E402
from test_rc0 import SOURCE  # noqa: E402

TIMING_KEY = re.compile(r'(^|_)(time|times|timing|seconds|elapsed|duration|durations|wall|ms)($|_)')


def kernels(extra):
    controls = {
        'gemm-reference': ((HERE / 'controls/gemm.py').read_text(), 'gemm', 'clean'),
        'attention-reference': ((HERE / 'controls/attention.py').read_text(), 'attention', 'clean'),
        'safe-shared': (SOURCE, 'gemm', 'clean'),
        'race': (SOURCE.replace('    T.cuda.cta_sync()\n', ''), 'gemm', 'blocked'),
        'barrier': (SOURCE.replace('    T.cuda.cta_sync()', '    if t == 0:\n        T.cuda.cta_sync()'), 'gemm', 'blocked'),
        'bounds': (SOURCE.replace('s[t*2+j] =', 's[t*2+j+64] ='), 'gemm', 'blocked'),
        'bad-api': (SOURCE.replace('T.cuda.cta_sync()', 'T.no_such_operation()'), 'gemm', 'blocked'),
        'source-contract': ('import os\n' + SOURCE, 'gemm', 'blocked'),
    }
    for item in extra:
        name, _, spec = item.partition('=')
        path, _, task = spec.partition(':')
        controls[name] = (Path(path).read_text(), task or 'gemm', None)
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


def seed(runtime, root):
    completed = subprocess.run([sys.executable, str(HERE / 'gate_build_cache.py'), str(root / 'executor.json'),
                                '--root', str(root / 'seed')], stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(completed.stdout.strip().splitlines()[-1])


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('executor')
    parser.add_argument('output')
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--extra', action='append', default=[])
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = json.loads(Path(args.executor).read_text())
    runtime.pop('gate_cache', None)
    for task in runtime['tasks'].values():
        task['node'] = socket.gethostname()
    runtime |= {'runtime_id': 'gate-build-cache-validation-only', 'validated': True, 'backend': 'enroot',
                'state_directory': str(output / 'workers')}
    print('Node-local task rootfs:', localize(runtime), flush=True)
    (output / 'executor.json').write_text(json.dumps(runtime, indent=2))

    started = time.monotonic()
    seeded = seed(runtime, output)
    seed_seconds = round(time.monotonic() - started, 1)
    print('seed', json.dumps(seeded), f'built in {seed_seconds} s', flush=True)
    variants = {'cold': runtime,
                'seeded': runtime | {'gate_cache': seeded},
                'bad-seed': runtime | {'gate_cache': seeded | {'manifest_sha256': '0' * 64}}}
    controls = kernels(args.extra)
    semaphore = asyncio.Semaphore(args.concurrency)

    async def one(name, variant):
        source, task, _ = controls[name]
        if variant == 'bad-seed' and name != 'gemm-reference':
            return None
        async with semaphore:
            result = await gate(variants[variant], output / variant / name, source, task)
        print(name, variant, result['seconds'], 's', json.dumps(
            [t.get('gate_cache') for t in result['timings']]), flush=True)
        return name, variant, result

    runs = [r for r in await asyncio.gather(*(one(n, v) for n in controls for v in variants)) if r]
    results = {}
    for name, variant, result in runs:
        results.setdefault(name, {})[variant] = result
    rows, passed = [], True
    for name, by_variant in results.items():
        cold = by_variant['cold']['report']
        expected = controls[name][2]
        verdict = ('infrastructure' if 'infrastructure_error' in cold else
                   'clean' if 'cpu_checks' in cold and cold.get('failure_kind') is None else 'blocked')
        row = {'kernel': name, 'cold_verdict': verdict, 'expected': expected,
               'expected_ok': expected is None or verdict == expected}
        for variant in ('seeded', 'bad-seed'):
            if variant not in by_variant:
                continue
            report = by_variant[variant]['report']
            gates = by_variant[variant]['timings']
            row[variant] = {
                'report_identical': report == cold,
                'report_identical_without_timing': strip_timing(report) == strip_timing(cold),
                'cache_hit': [t.get('gate_cache', {}).get('cache_hit') for t in gates],
                'seed_status': [t.get('gate_cache_seed', {}).get('seeded') for t in gates],
            }
        expectations = [row['expected_ok'], row['seeded']['report_identical_without_timing'],
                        all(row['seeded']['cache_hit'])]
        if 'bad-seed' in row:
            expectations += [row['bad-seed']['report_identical_without_timing'],
                             not any(row['bad-seed']['cache_hit']), not any(row['bad-seed']['seed_status'])]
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

    summary = {'passed': passed, 'host': socket.gethostname(), 'allocation': os.environ.get('SLURM_JOB_ID'),
               'concurrency': args.concurrency, 'seed': seeded, 'seed_build_seconds': seed_seconds,
               'seed_megabytes': round(seeded['bytes'] / 2**20, 1), 'workspace_tmpfs_megabytes': 2048,
               'execution_sha256': {name: hashlib.sha256((REPO / 'examples/tirx_agent' / name).read_bytes()).hexdigest()
                                    for name in ('enroot_entry.py', 'enroot_worker.py', 'enroot_environment.py')},
               'median_gate_seconds': {v: median(v) for v in variants},
               'median_check_seconds': {v: median(v, 'checks') for v in variants},
               'median_slurm_step_wait_seconds': {v: median(v, 'slurm_step_wait') for v in variants},
               'kernels': rows}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (output / 'reports.json').write_text(json.dumps(
        {name: {variant: result['report'] for variant, result in by.items()} for name, by in results.items()},
        indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('passed', 'seed_megabytes', 'seed_build_seconds',
                                              'median_gate_seconds', 'median_check_seconds')}, indent=2))
    for row in rows:
        print(row['kernel'], 'PASS' if row['passed'] else 'FAIL', row['cold_verdict'],
              'cold', row.get('cold_seconds'), 'seeded', row.get('seeded_seconds'), flush=True)
    if not passed:
        raise SystemExit('Seeded CPU gate reports differ from cold ones, or the seed was not used/rejected')


if __name__ == '__main__':
    asyncio.run(main())
