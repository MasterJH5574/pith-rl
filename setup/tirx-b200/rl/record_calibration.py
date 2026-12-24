"""Record finished B200 calibrations of registry task shapes in this checkout.

Each DIRECTORY is the evidence of one calibrate_registry_task.sh run (result.json). Its entry goes into
harness-calibration.json "tasks" (out of "pending"), the PyTorch time of its requests into baseline-times.json
(as baseline_times.py derives it, here from those requests alone), and the golden record of the registry
(examples/tirx_agent/testdata) follows both. A run that did not complete, whose timer, oracle or worker is not this
checkout's, or whose reference is PyTorch with fewer than ENOUGH requests, is refused before anything is written. An
oracle that differs only in its numsim_case(), which the judge never calls, and in what was added for it is the same
one: the run's copy of it (evaluations/gpu/trusted, or the checkout TREE that measured) shows that, and the entry gets
this checkout's digest. So evidence can be recorded again after such a change, which brings the digests up to date.

usage: record_calibration.py [--measured-with TREE] DIRECTORY...
"""
import argparse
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


def checked(directory, tree=None):
    """(task_id, entry, reports) of one evidence directory; tree: the checkout that measured it."""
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
        for folder in (Path(directory) / 'evaluations/gpu/trusted', *([Path(tree) / 'setup/tirx-b200'] if tree else [])):
            measured = (folder / reference).read_text() if (folder / reference).is_file() else ''
            if digest(measured) == entry['reference_sha256'] and same_grading(measured, files[reference]):
                entry = {**entry, 'reference_sha256': pins['reference_sha256']}
                break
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


def same_grading(measured, now):
    """Whether two versions of an oracle module run the same code on the judge: they differ in numsim_case(), and
    in functions, imports and plain constants that one of them has more and that its other code never names."""
    versions = [parts(measured), parts(now)]
    common = versions[0].keys() & versions[1].keys()
    if any(versions[0][key][0] != versions[1][key][0] for key in common):
        return False
    named = {name for version in versions for key in common for name in version[key][1]}
    return all(key[0] != 'other' and key[1] not in named
               for version in versions for key in version.keys() - common)


def parts(source):
    """{part: (its code, the names in it)} of a module without its numsim_case() and docstring: a function by its
    name, an import by the name it binds, NAME = VALUE without a call by its name, any other statement by its place among those."""
    found, others = {}, 0
    tree = ast.parse(source)
    for statement in tree.body[ast.get_docstring(tree) is not None:]:
        names = {n.id for n in ast.walk(statement) if isinstance(n, ast.Name)}
        if isinstance(statement, ast.FunctionDef):
            if statement.name != 'numsim_case':
                found['def', statement.name] = ast.dump(statement), names
        elif isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                found['import', alias.asname or alias.name] = f'{statement.level} {statement.module} {alias.name}', set()
        elif (isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name) and len(statement.targets) == 1
              and not any(isinstance(n, ast.Call) for n in ast.walk(statement))):
            found['constant', statement.targets[0].id] = ast.dump(statement), names
        else:
            found['other', others] = ast.dump(statement), names
            others += 1
    return found


def digest(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def save(path, data, indent):
    temporary = path.with_name(path.name + '.new')
    temporary.write_text(json.dumps(data, indent=indent) + '\n')
    os.replace(temporary, path)


def main(directories, tree=None):
    recorded = [checked(directory, tree) for directory in directories]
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--measured-with', metavar='TREE')
    parser.add_argument('directories', nargs='+')
    args = parser.parse_args()
    main(args.directories, args.measured_with)
