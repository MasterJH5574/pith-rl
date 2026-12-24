"""Record finished B200 calibrations of registry task shapes in this checkout.

Each DIRECTORY is the evidence of one calibrate_registry_task.sh run (result.json). Its entry goes into
harness-calibration.json "tasks" (out of "pending"), the PyTorch time of its requests into baseline-times.json when
the task has none yet (baseline_times.py derives it, here from those requests alone), and the golden record of the
registry (examples/tirx_agent/testdata) follows both. A run that did not complete, or whose timer, oracle or worker is
not this checkout's, is refused before anything is written. An oracle that differs only in its numsim_case(), which the
judge never calls, is the same one: the run's copy of it (evaluations/gpu/trusted) shows that, and the entry gets this
checkout's digest.

usage: record_calibration.py DIRECTORY...
"""
import ast
import json
import os
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]
import baseline_times  # noqa: E402
from examples.tirx_agent import task_registry  # noqa: E402
from examples.tirx_agent.performance_reward import DEVICE, HARNESS_CALIBRATION  # noqa: E402

BASELINES = task_registry.BASE / 'baseline-times.json'
GOLDEN = Path(task_registry.__file__).with_name('testdata') / 'task_registry_golden.json'


def checked(directory):
    """(task_id, entry, reports) of one evidence directory."""
    result = json.loads((Path(directory) / 'result.json').read_text())
    task_id, entry = result['task_id'], result.get('entry')
    found = task_registry.find_task_id(task_id)
    if result['status'] != 'completed' or not entry or found is None:
        raise SystemExit(f"{directory}: status {result['status']}, task {task_id}: nothing to record")
    task, shape = found
    _, worker, reference, files = task_registry.trusted_files(task.name, shape.label)
    pins = {'worker': worker, 'worker_sha256': digest(files[worker]),
            'reference_sha256': digest(files[reference])}
    if entry['reference_sha256'] != pins['reference_sha256']:
        measured = (Path(directory) / 'evaluations/gpu/trusted' / reference).read_text()
        if digest(measured) == entry['reference_sha256'] and graded(measured) == graded(files[reference]):
            entry = {**entry, 'reference_sha256': pins['reference_sha256']}
    changed = [name for name, value in pins.items() if entry[name] != value]
    timer = HARNESS_CALIBRATION['timing_sha256']
    for report in result['reports']:
        hashes = report['trusted_source_hashes']
        if report['timer_id'] != HARNESS_CALIBRATION['timer_id'] or any(hashes.get(n) != v for n, v in timer.items()):
            raise SystemExit(f'{directory}: measured with another timer')
    if changed or {r['device_uuid'] for r in result['reports']} != {DEVICE}:
        raise SystemExit(f'{directory}: not measured with this checkout on the judge GPU ({changed or "device"})')
    return task_id, entry, result['reports']


def graded(source):
    """An oracle module without its numsim_case(): all that the judge runs of it."""
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name == 'numsim_case')]
    return ast.dump(tree)


def digest(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def save(path, data, indent):
    temporary = path.with_name(path.name + '.new')
    temporary.write_text(json.dumps(data, indent=indent) + '\n')
    os.replace(temporary, path)


def main(directories):
    recorded = [checked(directory) for directory in directories]
    calibration = json.loads(task_registry.HARNESS_CALIBRATION.read_text())
    baselines, golden = json.loads(BASELINES.read_text()), json.loads(GOLDEN.read_text())
    for task_id, entry, reports in recorded:
        calibration['pending'].pop(task_id, None)
        old = calibration['tasks'].get(task_id, {}).get('reference_ms')
        calibration['tasks'][task_id] = entry
        golden['calibration'][task_id] = [entry[k] for k in ('reference_ms', 'worker', 'worker_sha256', 'reference_sha256')]
        if task_id not in baselines['tasks']:
            rows = [((r['service_instance_id'], r['service_request_id']), task_id, r['baseline_ms'], True) for r in reports]
            baselines['tasks'].update(baseline_times.summarize(rows))
        print(f"{task_id}: reference_ms {old} -> {entry['reference_ms']}")
    golden['calibration'] = dict(sorted(golden['calibration'].items()))
    golden['harness_calibration_tasks'] = sorted(calibration['tasks'])
    baselines['tasks'] = dict(sorted(baselines['tasks'].items()))
    save(task_registry.HARNESS_CALIBRATION, calibration, 2)
    save(BASELINES, baselines, 1)
    save(GOLDEN, golden, 1)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
