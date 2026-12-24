"""Record finished B200 calibrations of registry task shapes in this checkout.

Each DIRECTORY is the evidence of one calibrate_registry_task.sh run (result.json). Its entry goes into
harness-calibration.json "tasks" (out of "pending"), the PyTorch time of its requests into baseline-times.json
(as baseline_times.py derives it, here from those requests alone), and the golden record of the registry
(examples/tirx_agent/testdata) follows both. A run that did not complete, whose timer, oracle or worker is not this
checkout's, or whose reference is PyTorch with fewer than ENOUGH requests, is refused before anything is written. An
oracle that differs only in its numsim_case(), which the judge never calls, is the same one: the run's copy of it
(evaluations/gpu/trusted) shows that, and the entry gets this checkout's digest.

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
from examples.tirx_agent.performance_reward import DEVICE  # noqa: E402

ENOUGH = 9  # PyTorch dispatches from the judge host's CPU, so its time varies more than a kernel's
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
    if changed or {r['device_uuid'] for r in result['reports']} != {DEVICE}:
        raise SystemExit(f'{directory}: not measured with this checkout on the judge GPU ({changed or "device"})')
    if not all(timed_with(report) for report in result['reports']):
        raise SystemExit(f'{directory}: timed with another timer than this checkout\'s: time it again, into a new directory')
    task_registry.checked_reference(task_id, entry)
    if entry['reference_from'] == 'pytorch' and len(result['reports']) < ENOUGH:
        raise SystemExit(f"{directory}: PyTorch is the reference, which takes {ENOUGH} requests, not {len(result['reports'])}")
    return task_id, entry, result['reports']


def timed_with(report):
    """Whether a report's time comes from the timer that harness-calibration.json pins, by its ID and its files."""
    pinned = json.loads(task_registry.HARNESS_CALIBRATION.read_text())
    hashes = report.get('trusted_source_hashes', {})
    return report.get('timer_id') == pinned['timer_id'] and all(
        hashes.get(name) == value for name, value in pinned['timing_sha256'].items())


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
        rows = [((r['service_instance_id'], r['service_request_id']), task_id, r['baseline_ms'], True) for r in reports]
        baselines['tasks'].update(baseline_times.summarize(rows))
        print(f"{task_id}: reference_ms {old} -> {entry['reference_ms']} ({entry['reference_from']}); control {entry['control_ms']}, "
              f"PyTorch {entry['pytorch_ms']}, {entry['pytorch_range_ms']} over {entry['requests']} requests")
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
