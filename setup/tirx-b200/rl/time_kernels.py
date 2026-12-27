"""Time our kernels with this checkout's timer on the B200 judge: new reference and start times.

A change of gpu_timing.py makes every stored time stale: the task shapes' reference_ms (harness-calibration.json), the
PyTorch times (baseline-times.json) and the start kernels' latency_ms (start-kernels/variants.json). Here each kernel
gets one full staged evaluation (its test cases, then its timing) and further requests that only time it, built on the judge host as validate_staged_measure.py
does, so no executor or CPU gate is needed: the kernels passed both before and are unchanged. Requests take the
rollouts' slot queue (kcoral_slot); TIRX_SLOT_CLASS=audit and TIRX_SLOT_CLASS_CAP set the lanes.

usage (through with_kcoral_tunnel.sh): time_kernels.py OUTPUT (--references | --starts)
       [--only NAME...] [--requests N] [--dry]
  --references  the control kernel of every active or calibratable shape and, in the same requests, PyTorch; nine
                requests where PyTorch may be the faster, so the reward's reference. NAME is TASK or TASK:SHAPE. Then record_calibration.py OUTPUT/references/*
  --starts      every start kernel; NAME is a variant. Then time_kernels.py OUTPUT --record-starts
Requests of one kernel differ in turn, not in a row, so a slow drift meets every kernel. OUTPUT/requests/NAME-N.json
keeps each one and is not sent again, but one of another timer or kernel is refused; a request the judge never answered is sent again. A report that is not correct is
an answer: it is kept and never replaced. Exit status 0 when all is there, 3 when requests are
left, 1 when a kernel failed.
"""
import argparse
import asyncio
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]
from validate_staged_measure import BASE, BUILD, LAUNCHER, STAGED  # noqa: E402

from examples.tirx_agent import start_kernel, task_registry  # noqa: E402
from examples.tirx_agent.performance_reward import HARNESS_CALIBRATION  # noqa: E402
from examples.tirx_agent.task_registry import get_task, trusted_files  # noqa: E402

CONTROLS = BASE / 'rl/controls'
REQUESTS = 3
# The control's time varies by about 4% between processes; the others by under 1%.
MORE_REQUESTS = {'rope_kv_append': 9}
WITH_SETTINGS = '''

def with_settings(manifest, settings):
    """Operator timing only: a manifest that also times the PyTorch reference, or that skips the test cases."""
    return {**manifest, **settings}
'''


@dataclass(frozen=True)
class Job:
    name: str
    task: str
    shape: str
    source: str
    requests: int
    baseline: bool = False
    all_full: bool = False      # validate_timer.py; else only the first request runs every test case, the others just time


def references():
    """A job for each shape's control: those of active tasks, and any other whose reference time is pending."""
    jobs = []
    for name, task in task_registry.tasks().items():
        for label in task.shapes:
            path = CONTROLS / (f'{name}.py' if label == task.default_shape else f'{name}_{label}.py')
            if path.is_file():
                jobs.append(Job(f'{name}:{label}', name, label, path.read_text(), MORE_REQUESTS.get(name, REQUESTS), True))
            else:
                print(f'no control kernel, so not timed: {name}:{label}', flush=True)
    return jobs


def starts():
    return [Job(v.id, v.task, v.shape or get_task(v.task).default_shape, v.source, MORE_REQUESTS.get(v.task, REQUESTS))
            for v in start_kernel.variants().values()]


def times_only(job, number):
    return number > 0 and not job.all_full


def judge_files(job):
    """(task_id, entry, reference module, files of the build, files of the measure)."""
    task_id, worker, reference, files = trusted_files(job.task, job.shape)
    files = {**files, 'kernel.py': job.source}
    return task_id, worker, reference, files, {**files, **{name: (BASE / name).read_text() for name in (LAUNCHER, STAGED)}}


def program(job, number, large):
    from kcoral.client import Program
    _, worker, _, files, sent = judge_files(job)
    p = Program()
    m = p.upload(kind='module', source=(BASE / 'remote_executor.py').read_text() + BUILD + WITH_SETTINGS)

    def call(name, *args, cpu_only=True):
        return p.run(fn=p.get_function(module=m, name=name, **({'cpu_only': True} if cpu_only else {})), args=list(args))
    manifest = call('build_for_validation', files, worker, large, True)
    settings = {**({'time_baseline': True} if job.baseline else {}), **({'timing_only': True} if times_only(job, number) else {})}
    if settings:
        manifest = call('with_settings', manifest, settings)
    p.return_(key='evaluation', value=call('measure_prepared', call('prepare_measure', sent, worker, manifest), cpu_only=False))
    return p


def answer(job, result, instance):
    """The report of a completed request, with the identity record_calibration.py checks."""
    envelope = result.results['evaluation']
    if envelope['exit_code'] != 0:
        return {'correct': False, 'failure_kind': 'worker', 'phase': envelope.get('phase'), 'error': envelope['stderr'][-3000:]}
    report = json.loads(envelope['stdout'])
    report.pop('generated_code', None)
    return {**report, 'service_request_id': result.request_id, 'service_instance_id': instance,
            'trusted_source_hashes': envelope.get('source_hashes', {}), 'device_uuid': envelope.get('device_uuid'),
            'lease_held_ms': getattr(result, 'lease_held_ms', None)}


def identity_problem(job, report):
    """Why this is no timing of this kernel with this checkout's files, or None."""
    task_id, worker, reference, files, _ = judge_files(job)
    digest = lambda text: hashlib.sha256(text.encode()).hexdigest()
    hashes = report.get('trusted_source_hashes', {})
    pins = {'sha256': digest(job.source), 'task_id': task_id, 'timer_id': HARNESS_CALIBRATION['timer_id'],
            'reference_sha256': digest(files[reference])}
    wrong = [key for key, value in pins.items() if report.get(key) != value]
    wrong += [name for name, value in {**HARNESS_CALIBRATION['timing_sha256'], worker: digest(files[worker])}.items()
              if hashes.get(name) != value]
    if set(report.get('timing_backends') or ['none']) != {'cupti'} and (report.get('correct') or report.get('timing_only')):
        wrong.append('timing_backends')
    return ', '.join(wrong) or None


def send(job, number, large, dry):
    """One request in the slot queue: its report, or raises when the judge gave no answer."""
    from kcoral.client import Client
    from examples.tirx_agent.kcoral_evaluator import KCORAL_HEADERS, kcoral_slot
    p = program(job, number, large)
    if dry:
        return None
    with kcoral_slot(kind='calibrate'), Client(os.environ['TIRX_KCORAL_URL'], headers=KCORAL_HEADERS) as client:
        instance = client.health()['instance_id']
        result = client.execute(p, timeout_seconds=895 if large else 600, output_limit_bytes=2000000)
    if result.status != 'COMPLETED':
        raise RuntimeError(f'{result.status}: {str(result.error)[:1500]}')
    return answer(job, result, instance)


async def one(job, number, output, dry, tries=20, failures=3):
    """An outage is waited out for `tries` requests; a request the judge ran without a report, only `failures` times."""
    path = output / 'requests' / f'{job.name.replace(":", "-")}-{number}.json'
    if path.exists():
        return
    large, ran = False, 0
    for attempt in range(1, tries + 1):
        try:
            report = await asyncio.to_thread(send, job, number, large, dry)
        except Exception as error:  # noqa: BLE001 (no answer: an outage, or a build that needs the larger budget)
            print(f'{path.stem}: no answer ({attempt}): {type(error).__name__}: {str(error)[:600]}', flush=True)
            if dry:
                raise
            if 'did not prepare' in str(error):
                if large:
                    return
                large = True
                continue
            ran += isinstance(error, (RuntimeError, ValueError, KeyError))
            if ran == failures:
                return
            await asyncio.sleep(15)
            continue
        if dry:
            return print(f'built {path.stem}', flush=True)
        path.with_suffix('.part').write_text(json.dumps(report, indent=1))
        path.with_suffix('.part').rename(path)
        print(f"{path.stem}: passed={passed(report)} latency_ms={report.get('latency_ms')} "
              f"baseline_ms={report.get('baseline_ms')} lease_ms={report.get('lease_held_ms')}", flush=True)
        return


async def send_all(jobs, output, dry):
    """Each job's requests, in turn, without those that have a report; refuses first if one of those is stale."""
    (output / 'requests').mkdir(parents=True, exist_ok=True)
    collected(jobs, output)
    turns = [(job, n) for n in range(max(job.requests for job in jobs)) for job in jobs if n < job.requests]
    print(f'{len(jobs)} kernels, {len(turns)} requests', flush=True)
    await asyncio.gather(*(one(job, n, output, dry) for job, n in turns))


def collected(jobs, output):
    """{job name: its reports}, and how many are missing. A file of an earlier run may be of another timer, reference or
    kernel, whatever it said then: refused."""
    found, missing = {}, 0
    for job in jobs:
        paths = [output / 'requests' / f'{job.name.replace(":", "-")}-{n}.json' for n in range(job.requests)]
        found[job.name] = [json.loads(path.read_text()) for path in paths if path.exists()]
        missing += job.requests - len(found[job.name])
        for path, report in zip([path for path in paths if path.exists()], found[job.name]):
            problem = identity_problem(job, report)
            if problem:
                raise SystemExit(f'{path} is not of this kernel and this checkout\'s timer ({problem}): use a new OUTPUT')
    return found, missing


def passed(report):
    """Every test case passed; or, of a request that only times, there is a time."""
    if report.get('timing_only'):
        return report.get('failure_kind') is None and bool(report.get('latency_ms'))
    return bool(report.get('correct'))


def failed(jobs, found, expected=()):
    """The kernels with a request that did not pass (that passed, for one in `expected`)."""
    return sorted({job.name for job in jobs for r in found[job.name]
                   if passed(r) == (job.name in expected)})


def write_references(jobs, found, output):
    """An evidence directory for each shape, as calibrate_registry_task.py's."""
    from calibrate_registry_task import entry
    for job in jobs:
        reports, (task_id, worker, reference, files, _) = found[job.name], judge_files(job)
        directory = output / 'references' / job.name.replace(':', '-')
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'result.json').write_text(json.dumps({
            'status': 'completed', 'task': job.task, 'shape': job.shape, 'task_id': task_id,
            'source_sha256': hashlib.sha256(job.source.encode()).hexdigest(), 'reports': reports,
            'entry': entry(reports, worker, files, reference)}, indent=1))


def close_to_pytorch(jobs, found):
    """The jobs with PyTorch's requests: PyTorch may be the reference (record_calibration.ENOUGH), its time up to twice
    as long on a busy judge host."""
    from record_calibration import ENOUGH
    near = {job.name for job in jobs if all(r.get('baseline_ms') for r in found[job.name]) and median(
        r['baseline_ms'] for r in found[job.name]) < 2 * median(r['latency_ms'] for r in found[job.name])}
    return [replace(job, requests=max(job.requests, ENOUGH)) if job.name in near else job for job in jobs]


def selected(jobs, only):
    """The jobs that --only names, by job or by task; all without it."""
    unknown = set(only) - {name for job in jobs for name in (job.name, job.task)}
    if unknown:
        raise SystemExit(f'unknown: {sorted(unknown)}')
    return [job for job in jobs if not only or {job.name, job.task} & set(only)]


def record_starts(output, only=()):
    """The start kernels' new latency_ms, in start-kernels/variants.json; with `only`, of those alone: the others stay
    refused at launch while their time is another timer's (start_kernel.require_timed). A `control` start is the task's control
    kernel, whose time is the task's control_ms: record that first."""
    path = start_kernel.VARIANTS
    data = json.loads(path.read_text())
    jobs = [replace(job, requests=MORE_REQUESTS.get(job.task, REQUESTS)) for job in selected(starts(), only)]
    found, missing = collected(jobs, output)
    bad = failed(jobs, found)
    if missing or bad:
        raise SystemExit(f'{missing} requests missing, not passed: {bad}')
    for job in jobs:
        old, entry = data['variants'][job.name]['latency_ms'], data['variants'][job.name]
        times = [r['latency_ms'] for r in found[job.name]]
        if entry['rung'] == 'control':
            task_id = get_task(job.task).shape().task_id
            entry.update(latency_ms=task_registry.calibration(task_id)['control_ms'])
        else:
            entry.update(latency_ms=median(times), latency_source=f'time_kernels.py --starts: median of {len(times)} judge '
                         f'requests of this file, timer {HARNESS_CALIBRATION["timer_id"]}')
        entry.update(latency_timer=HARNESS_CALIBRATION['timer_id'])
        print(f"{job.name}: {old} -> {entry['latency_ms']} (measured {min(times)} to {max(times)})")
    path.write_text(json.dumps(data, indent=2) + '\n')


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument('--references', action='store_true')
    what.add_argument('--starts', action='store_true')
    what.add_argument('--record-starts', action='store_true')
    parser.add_argument('--only', nargs='+', default=())
    parser.add_argument('--requests', type=int)
    parser.add_argument('--dry', action='store_true', help='build every request and send nothing')
    args = parser.parse_args()
    if args.record_starts:
        return record_starts(args.output, args.only)
    jobs = selected(references() if args.references else starts(), args.only)
    if args.requests:
        jobs = [replace(job, requests=args.requests) for job in jobs]
    await send_all(jobs, args.output, args.dry)
    if args.dry:
        return None
    found, missing = collected(jobs, args.output)
    bad = failed(jobs, found)
    if args.references and not missing and not bad and (more := close_to_pytorch(jobs, found)) != jobs:
        jobs = more
        await send_all(jobs, args.output, args.dry)
        found, missing = collected(jobs, args.output)
        bad = failed(jobs, found)
    print(json.dumps({'missing': missing, 'not_passed': bad}), flush=True)
    if missing:
        raise SystemExit(3)
    if args.references:
        write_references([job for job in jobs if job.name not in bad], found, args.output)
    raise SystemExit(1 if bad else 0)


if __name__ == '__main__':
    asyncio.run(main())
