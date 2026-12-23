"""Old single-step judge against our build plus the judge's measure step, on identical kernels.

usage: compare_judge_split.py OUTPUT BASE_TREE ROUNDS CASE...

BASE_TREE is a checkout of the previous judge (one execute_isolated run per request).
The new evaluator builds in the promoted Enroot sandbox (TIRX_SANDBOX_BACKEND=enroot,
TIRX_ENROOT_CONFIG). Each round evaluates every case once with each judge, alternating
which goes first. Verdicts, generated code, timing and the GPU lease's wait and hold
are compared in OUTPUT/summary.json; every report and service response stays under
OUTPUT/{old,new}/<case>/. A verdict from the new build makes no judge request, so its
GPU identity and service fields are empty by design and listed separately.
"""
import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
CONTROLS = ROOT / 'setup/tirx-b200/rl/controls'
NATIVE = (ROOT / 'setup/tirx-b200/native_reference.py').read_text()
WRONG_ATTENTION = ('txl.assign(acc[0],acc[0]/total[0])', 'txl.assign(acc[0],txl.float32(0))')


def cases():
    gemm = (CONTROLS / 'gemm.py').read_text()
    attention = (CONTROLS / 'attention.py').read_text()
    wrong = attention.replace(*WRONG_ATTENTION)
    bad_dtype = NATIVE.replace('C: T.Tensor((128, 128), "bfloat16")', 'C: T.Tensor((128, 128), "float32")')
    assert wrong != attention and bad_dtype != NATIVE
    return {
        'gemm': ('gemm', gemm),                                   # control kernel, positive
        'gemm-native': ('gemm', NATIVE),                          # inline native kernel, positive
        'gemm-compile-error': ('gemm', bad_dtype),                # rejected by the compile checks
        'gemm-source-contract': ('gemm', gemm + 'import os\n'),   # rejected by the source contract
        'attention': ('attention', attention),                    # positive
        'attention-wrong': ('attention', wrong),                  # correctness negative
        'attention-compile-error': ('attention', attention + 'import os\n'),
    }


def evaluator_class(tree, name):
    if Path(tree).resolve() == ROOT:
        sys.path.insert(0, str(ROOT))
        from examples.tirx_agent.kcoral_evaluator import KcoralEvaluator
        return KcoralEvaluator
    spec = importlib.util.spec_from_file_location(name, Path(tree) / 'examples/tirx_agent/kcoral_evaluator.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KcoralEvaluator


VERDICT = ('correct', 'eligible', 'numerically_correct', 'failure_kind', 'case', 'compiled',
           'tensor_core_mma', 'error', 'device', 'compute_capability', 'compiler_version',
           'timer_id', 'reference_sha256', 'sha256', 'timing_backends', 'tolerance')
# Fields that differ by design: request identity, task identity, per-step accounting.
EXPECTED_DIFFERENT = {'task_id', 'trusted_source_hashes', 'service_request_id', 'worker_steps',
                      'worker_marks', 'service_lease_ms', 'worker_cpu_seconds', 'service_instance_id',
                      'memory_pressure', 'cpu_limits'}
# A verdict from our build alone: no GPU, no judge request.
LOCAL_VERDICT = {'device', 'compute_capability', 'device_uuid', 'isolation'}
# Fields that are fresh per request: random seeds, measured samples and their per-case errors.
PER_REQUEST = {'input_seed', 'latency_ms', 'baseline_ms', 'candidate_samples_ms',
               'baseline_samples_ms', 'correctness_cases'}


def code_files(directory, count):
    stem = directory / f'evaluation-{count:03d}'
    return {path.name.removeprefix(stem.name + '-'): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.glob(stem.name + '-*_cuda.txt')}


async def main():
    output, base, rounds, names = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4:]
    output.mkdir(parents=True, exist_ok=True)
    selected = {name: case for name, case in cases().items() if name in names}
    assert set(selected) == set(names), names
    url = os.environ['TIRX_KCORAL_URL']
    judges = {'old': evaluator_class(base, 'old_kcoral_evaluator'),
              'new': evaluator_class(ROOT, 'new_kcoral_evaluator')}
    evaluators = {(side, name): judges[side](output / side / name, url=url, task=task)
                  for side in judges for name, (task, _) in selected.items()}
    for evaluator in evaluators.values():
        evaluator.time_baseline = True  # a tree without the setting always timed it
    records = []
    summary = {'base_tree': base, 'rounds': rounds, 'cases': {}}
    for round_index in range(rounds):
        for name, (task, source) in selected.items():
            order = ('old', 'new') if round_index % 2 == 0 else ('new', 'old')
            for side in order:
                evaluator = evaluators[side, name]
                started = time.monotonic()
                report = await evaluator(source, {'task_id': evaluator.task_id})
                path = evaluator.directory / f'evaluation-{evaluator.count:03d}.service.json'
                service = json.loads(path.read_text())['result'] if path.exists() else None
                record = {'round': round_index, 'case': name, 'side': side, 'report': report,
                          'client_seconds': round(time.monotonic() - started, 3),
                          'service_ms': service and {k: service[k] for k in ('queue_ms', 'elapsed_ms', 'lease_wait_ms', 'lease_held_ms')},
                          'code_sha256': code_files(evaluator.directory, evaluator.count)}
                records.append(record)
                (output / 'records.json').write_text(json.dumps(records, indent=2) + '\n')
                print(name, side, report.get('failure_kind'), report.get('latency_ms'),
                      record['service_ms'], flush=True)
    for name in selected:
        rows = {side: [r for r in records if r['case'] == name and r['side'] == side] for side in judges}
        old, new = rows['old'][0]['report'], rows['new'][0]['report']
        local = new.get('service_request_id') is None
        # A correctness failure's message counts the failing elements of fresh random inputs.
        seeded = {'error'} if old.get('failure_kind') == new.get('failure_kind') == 'correctness' else set()
        compared = sorted((set(old) | set(new)) - EXPECTED_DIFFERENT - PER_REQUEST - seeded
                          - (LOCAL_VERDICT if local else set()))
        differences = {key: [old.get(key), new.get(key)] for key in compared if old.get(key) != new.get(key)}
        stable = {side: all({k: r['report'].get(k) for k in VERDICT} == {k: rows[side][0]['report'].get(k) for k in VERDICT}
                            for r in rows[side]) for side in judges}
        entry = {'report_fields_differing': differences, 'verdicts_stable_within_side': stable,
                 'new_verdict_without_judge_request': local,
                 'local_verdict_fields': {k: [old.get(k), new.get(k)] for k in sorted(LOCAL_VERDICT)} if local else None,
                 'old_task_id': old.get('task_id'), 'new_task_id': new.get('task_id'),
                 'generated_code_identical': [r['code_sha256'] for r in rows['old']] == [r['code_sha256'] for r in rows['new']],
                 'case_names_identical': [[c['case'] for c in r['report'].get('correctness_cases', [])] for r in rows['old']]
                                         == [[c['case'] for c in r['report'].get('correctness_cases', [])] for r in rows['new']]}
        for side in judges:
            reports = [r['report'] for r in rows[side]]
            served = [r['service_ms'] for r in rows[side] if r['service_ms']]
            entry[side] = {'service_ms': [r['service_ms'] for r in rows[side]],
                           'client_seconds': [r['client_seconds'] for r in rows[side]],
                           'requests': [r.get('service_request_id') for r in reports],
                           'median_lease_wait_ms': median(s['lease_wait_ms'] for s in served) if served else None,
                           'median_lease_held_ms': median(s['lease_held_ms'] for s in served) if served else None}
            if all(r.get('latency_ms') for r in reports):
                entry[side].update(latency_ms=[r['latency_ms'] for r in reports],
                                   baseline_ms=[r['baseline_ms'] for r in reports],
                                   median_latency_ms=median(r['latency_ms'] for r in reports),
                                   median_baseline_ms=median(r['baseline_ms'] for r in reports))
        entry['verdict_equal'] = not differences and all(stable.values())
        summary['cases'][name] = entry
    summary['passed'] = all(e['verdict_equal'] and e['generated_code_identical'] for e in summary['cases'].values())
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: {'verdict_equal': v['verdict_equal'], 'code': v['generated_code_identical']}
                      for k, v in summary['cases'].items()}, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
