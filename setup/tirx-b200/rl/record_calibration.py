"""Record finished B200 calibrations of registry task shapes in this checkout.

Each DIRECTORY is the evidence of one calibrate_registry_task.sh run (result.json). Its entry goes into
harness-calibration.json "tasks" (out of "pending"), the PyTorch time of its requests into baseline-times.json
(as baseline_times.py derives it, here from those requests alone), and the golden record of the registry
(examples/tirx_agent/testdata) follows both. A run that did not complete, whose timer or any other file of the judge
(each report has their hashes) is not this checkout's, or whose reference is PyTorch with fewer than ENOUGH requests, is
refused before anything is written. A file that differs only in its numsim_case(), which the judge never calls, and in
what was added for it is the same one: the run's copy of it (evaluations/gpu/trusted, or the checkout TREE that
measured) shows that, and the entry gets this checkout's digest of the oracle. So evidence can be recorded again after such a change, which brings the digests up to date.

--library DIRECTORY is the evidence of ENOUGH requests that also ran a kernel of another library (library_probe.py, which was
added to the oracle in that run's checkout). Its time goes into the entry of the same task as library_ms, with the
library's name, version and file hash, if every request found its output correct on every test case; the reference is then
the fastest of the three. The task's entry comes from a DIRECTORY, or is the recorded one.

usage: record_calibration.py [--measured-with TREE] [--library DIRECTORY]... [DIRECTORY...]
"""
import argparse
import ast
import json
import os
from pathlib import Path
from statistics import median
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
    folders = [Path(directory) / 'evaluations/gpu/trusted', *([Path(tree) / 'setup/tirx-b200'] if tree else [])]
    if graded_alike(reference, entry['reference_sha256'], files[reference], folders):
        entry = {**entry, 'reference_sha256': pins['reference_sha256']}
    changed = [name for name, value in pins.items() if entry[name] != value]
    if changed or {r['device_uuid'] for r in result['reports']} != {DEVICE}:
        raise SystemExit(f'{directory}: not measured with this checkout on the judge GPU ({changed or "device"})')
    if not all(timed_with(report) for report in result['reports']):
        raise SystemExit(f'{directory}: timed with another timer than this checkout\'s: time it again, into a new directory')
    changed = sorted({name for report in result['reports'] for name in changed_files(report, files, folders)})
    if changed:
        raise SystemExit(f"{directory}: graded by other files than this checkout's: {', '.join(changed)}")
    task_registry.checked_reference(task_id, entry)
    if entry['reference_from'] == 'pytorch' and len(result['reports']) < ENOUGH:
        raise SystemExit(f"{directory}: PyTorch is the reference, which takes {ENOUGH} requests, not {len(result['reports'])}")
    return task_id, entry, result['reports']


def library_time(directory):
    """(task_id, {'library_ms', 'library'}) of the evidence of a run with library_probe.py; refused unless each request ran
    this checkout's files, with nothing but an addition at the end of the oracle, and found the library correct on all cases."""
    result = json.loads((Path(directory) / 'result.json').read_text())
    task_id, reports = result['task_id'], result.get('reports', [])
    found = task_registry.find_task_id(task_id)
    if result['status'] != 'completed' or found is None or len(reports) < ENOUGH:
        raise SystemExit(f"{directory}: status {result['status']}, task {task_id}, {len(reports)} of {ENOUGH} requests: no library time")
    task, shape = found
    _, _, reference, files = task_registry.trusted_files(task.name, shape.label)
    folder = Path(directory) / 'evaluations/gpu/trusted'
    ran = (folder / reference).read_text()
    if not ran.startswith(files[reference]):
        raise SystemExit(f"{directory}: its oracle does not begin with this checkout's {reference}")
    times, libraries = [], []
    for report in reports:
        changed = changed_files(report, {**files, reference: ran}, [folder])
        if changed or report['device_uuid'] != DEVICE or not timed_with(report):
            raise SystemExit(f"{directory}: not this checkout's files, timer and judge GPU ({changed or 'device or timer'})")
        cases = [case.get('library', {}) for case in report['correctness_cases']]
        if report.get('correct') is not True or not cases or not all(case.get('ok') is True for case in cases):
            raise SystemExit(f'{directory}: the library is not correct on every case: {[case.get("error", case.get("ok")) for case in cases]}')
        if 'ms' not in cases[-1]:
            raise SystemExit(f'{directory}: a request did not time the library')
        times.append(cases[-1]['ms'])
        libraries.append(cases[-1]['source'])
    if any(library != libraries[0] for library in libraries):
        raise SystemExit(f'{directory}: its requests ran different libraries')
    return task_id, {'library_ms': median(times), 'library': libraries[0]}


def with_library(task_id, entry, library):
    """The entry with a library's time, and the reference that all its times give."""
    entry = {**entry, **library}
    entry.update(task_registry.reference_time(entry['control_ms'], entry['pytorch_ms'], **task_registry.library_source(entry)))
    task_registry.checked_reference(task_id, entry)
    return entry


def timed_with(report):
    """Whether a report's time comes from the timer that harness-calibration.json pins, by its ID and its files."""
    pinned = json.loads(task_registry.HARNESS_CALIBRATION.read_text())
    hashes = report.get('trusted_source_hashes', {})
    return report.get('timer_id') == pinned['timer_id'] and all(
        hashes.get(name) == value for name, value in pinned['timing_sha256'].items())


def changed_files(report, files, folders):
    """The judge's files, but the kernel, that are not this checkout's in a report, or that it has no hash of. files: the
    task's trusted files; the judge has the launcher and the staged measure besides."""
    hashes = {name: value for name, value in report.get('trusted_source_hashes', {}).items() if name != 'kernel.py'}
    beside = {name: (task_registry.BASE / name).read_text() for name in hashes.keys() - files.keys()
              if (task_registry.BASE / name).is_file()}
    now = {**files, **beside}
    return [name for name in hashes.keys() | files.keys()
            if name not in now or not graded_alike(name, hashes.get(name), now[name], folders)]


def graded_alike(name, measured_sha256, now, folders):
    """Whether the file of this hash is `now`, or one of `folders` has it and it runs the same code on the judge."""
    if measured_sha256 == digest(now):
        return True
    copies = [(folder / name).read_text() for folder in folders if (folder / name).is_file()]
    return any(digest(copy) == measured_sha256 and same_grading(copy, now) for copy in copies)


def same_grading(measured, now):
    """Whether two versions of a module run the same code on the judge: they differ in numsim_case(), and in functions,
    imports and plain constants whose name only one of them binds and the rest of its code never uses. The rest must be the
    same definitions in the same order, so a name bound in another way (a function, now an import) is a change."""
    versions = [definitions(measured), definitions(now)]
    bound = [{name for name, _, _ in version} - {None} for version in versions]
    added = bound[0] ^ bound[1]
    rest = [[d for d in version if d[0] not in added] for version in versions]
    return rest[0] == rest[1] and not any(names & (added | {'numsim_case'}) for _, _, names in rest[0])


def definitions(source):
    """[(name, code, names in it)] in order, of a module without its docstring and every numsim_case(). A function that
    runs nothing when it is defined, an imported name and NAME = VALUE without a call have their name; any other
    statement has None, for it may do more than bind one."""
    found, tree = [], WithoutNumsimCase().visit(ast.parse(source))
    for statement in tree.body[ast.get_docstring(tree) is not None:]:
        names = {n.id for n in ast.walk(statement) if isinstance(n, ast.Name)}
        names |= {n.name for n in ast.walk(statement) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n is not statement}
        names |= {(a.asname or a.name).partition('.')[0] for n in ast.walk(statement) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        calls = lambda *parts: any(isinstance(n, ast.Call) for part in parts if part is not None for n in ast.walk(part))
        if (isinstance(statement, ast.FunctionDef) and not statement.decorator_list
                and not calls(statement.args, statement.returns)):
            found.append((statement.name, ast.dump(statement), names))
        elif isinstance(statement, ast.ImportFrom) and statement.names[0].name != '*':
            found += [(a.asname or a.name, f'{statement.level} {statement.module} {a.name}', set()) for a in statement.names]
        elif (isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name) and len(statement.targets) == 1
              and not calls(statement)):
            found.append((statement.targets[0].id, ast.dump(statement), names - {statement.targets[0].id}
                          | {n.id for n in ast.walk(statement.value) if isinstance(n, ast.Name)}))
        else:
            own = {statement.name} if isinstance(statement, (ast.FunctionDef, ast.ClassDef)) else set()
            found.append((None, ast.dump(statement), names | own))
    return found


class WithoutNumsimCase(ast.NodeTransformer):
    """Takes out every function numsim_case, also one inside a function (gemm_oracle.oracle), and what a dict gives
    as its 'numsim_case'. Its name anywhere else is then a use by code that the judge may run."""

    def visit_FunctionDef(self, node):
        if node.name == 'numsim_case':
            return None
        self.generic_visit(node)
        node.body = node.body or [ast.Pass()]
        return node

    def visit_Dict(self, node):
        self.generic_visit(node)
        node.values = [ast.Constant(None) if isinstance(key, ast.Constant) and key.value == 'numsim_case' and isinstance(value, ast.Name)
                       else value for key, value in zip(node.keys, node.values)]
        return node


def digest(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def save(path, data, indent):
    temporary = path.with_name(path.name + '.new')
    temporary.write_text(json.dumps(data, indent=indent) + '\n')
    os.replace(temporary, path)


def main(directories, tree=None, libraries=()):
    recorded = [checked(directory, tree) for directory in directories]
    calibration = json.loads(task_registry.HARNESS_CALIBRATION.read_text())
    timed = dict(map(library_time, libraries))
    for task_id, _, _ in recorded:
        if 'library_ms' in calibration['tasks'].get(task_id, {}) and task_id not in timed:
            raise SystemExit(f'{task_id} has a library time: give its evidence too (--library)')
    present = {task_id for task_id, _, _ in recorded}
    for task_id in timed.keys() - present:
        if task_id not in calibration['tasks']:
            raise SystemExit(f'{task_id} has no calibration to add a library time to')
        recorded.append((task_id, calibration['tasks'][task_id], []))
    recorded = [(task_id, with_library(task_id, entry, timed[task_id]) if task_id in timed else entry, reports)
                for task_id, entry, reports in recorded]
    baselines, golden = json.loads(BASELINES.read_text()), json.loads(GOLDEN.read_text())
    for task_id, entry, reports in recorded:
        calibration['pending'].pop(task_id, None)
        old = calibration['tasks'].get(task_id, {}).get('reference_ms')
        calibration['tasks'][task_id] = entry
        golden['calibration'][task_id] = [entry[k] for k in ('reference_ms', 'worker', 'worker_sha256', 'reference_sha256')]
        rows = [((r['service_instance_id'], r['service_request_id']), task_id, r['baseline_ms'], True,
                 r['compiler_version']) for r in reports]
        if rows:
            baselines['tasks'].update(baseline_times.summarize(rows))
            baselines['compiler_versions'] = baseline_times.compilers(rows, baselines['compiler_versions'])
        print(f"{task_id}: reference_ms {old} -> {entry['reference_ms']} ({entry['reference_from']}); control {entry['control_ms']}, "
              f"PyTorch {entry['pytorch_ms']}, {entry['pytorch_range_ms']} over {entry['requests']} requests"
              + (f"; {entry['library']['name']} {entry['library_ms']}" if 'library' in entry else ''))
    golden['calibration'] = dict(sorted(golden['calibration'].items()))
    golden['harness_calibration_tasks'] = sorted(calibration['tasks'])
    baselines['tasks'] = dict(sorted(baselines['tasks'].items()))
    save(task_registry.HARNESS_CALIBRATION, calibration, 2)
    save(BASELINES, baselines, 1)
    save(GOLDEN, golden, 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--measured-with', metavar='TREE')
    parser.add_argument('--library', metavar='DIRECTORY', action='append', default=[])
    parser.add_argument('directories', nargs='*')
    args = parser.parse_args()
    if not args.directories + args.library:
        parser.error('nothing to record')
    main(args.directories, args.measured_with, args.library)
