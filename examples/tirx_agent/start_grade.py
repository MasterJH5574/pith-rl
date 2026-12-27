"""A start kernel's grade, shared by every episode that starts from it.

The episodes of a start-kernel variant (start_kernel.py) all begin with the same correct bytes. Without
this, each one that evaluates them unchanged sends the judge an evaluate its nineteen siblings send too.
With "start_kernel_pregraded": true (generate.py; off by default) an evaluate of exactly these bytes
returns a report put together from two stored parts. Any other bytes go to the CPU gate and the judge as
before. The start kernel is still no incumbent until the model evaluates it; that it counts as correct in the
reward from the beginning is another setting, "start_kernel_correct" (counts_as_correct). The model sees the result an
evaluate of its own shows, without the time of the CPU checks (core.tool_result): none ran.

Correctness is a property of the kernel, settled when it is added: rl/check_start_kernels.py runs it
through the CPU gate and the GPU check and writes start-kernels/correctness/<sha256>.json, which is
committed. A later change of the checkers does not invalidate it; the episodes record which parts of the
evaluator have changed since (correctness_changed), and rerunning that script is a step of every release.
A stored failure of any start kernel stops a run that has the option on (failed_kernels). A start kernel without
a record starts no episode, whatever the option says: nobody has shown that it is correct (configure).

Latency depends on the setup it is measured on, so it is stored apart, in $TIRX_RL_RUNTIME/start-timings,
under the digest of what affects it (timing_identity, and the library versions the judge's /health names; it
names neither its GPU driver nor kcoral's own version, so a change of those is not noticed there). The reward
compares with the variant's recorded latency_ms. A timing more than TIMING_TOLERANCE off it is not stored,
and is repeated once: if the repeat is off too, the judge has drifted, and the faster of the two is what the
group's rewards compare with instead (reward_reference) and what an evaluate of the unchanged kernel
returns. A repeat that fails leaves the kernel untimed: a single odd timing is no reference. A group keeps the
outcome it began with, so its episodes share one reference. A stored timing serves the groups that start within
TIMING_SECONDS of it, so a drift that begins later is noticed. When the first episode of a group starts and no
timing fits, one background request only times the kernel (KcoralEvaluator.time_only: no CPU gate, no test
case) and saves it for the groups and runs of the next hour. No episode waits for it, except one that evaluates the
unchanged start kernel meanwhile: it waits for that same request, outside the model's time. If the timing
fails, the kernel is evaluated in the episode as any other.

One process at a time measures a timing, whatever the run or the node: it holds the flock of the timing's
.lock file, which the others poll, as they do the timing. The kernel frees the lock when its holder dies,
so a lock file that stays behind is not a held lock and needs no cleaning; a holder that hangs gives up after
PENDING_SECONDS, and so does whoever waits for it.

Where a result came from stays visible to analysis: a candidate answered this way carries
report['start_graded_from'], and metadata tirx_start_grade says whether that happened and why not.
"""
import asyncio
import contextvars
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
import weakref

from . import episode_clock
from .performance_reward import COMPILER, DEVICE, score_evaluation
from .start_kernel import DIRECTORY
from .task_registry import BASE, CPU_GATE_SECONDS, get_task, trusted_files

CORRECTNESS = DIRECTORY / 'correctness'
SCHEMA = 2  # of a correctness record; 1 was one file with the timing, tied to the evaluator
TIMING_SCHEMA = 1
# Run on the judge beside the task's trusted files (kcoral_evaluator).
# The /health versions a timing depends on.
JUDGE_VERSIONS = ('torch', 'cuda', 'tvm_tirx', 'tvm_ffi')
# The 13 kernels' timings of 2026-12-22 were all within 0.9% of the recorded latency_ms.
# Past it the reward compares with the new timing instead of the recorded one (reward_reference). Below the
# reward's start_min_speedup (2%), so a drift that is let pass is not by itself a paid speedup.
TIMING_TOLERANCE = .015
JUDGE_FILES = ('remote_executor.py', 'measure_launcher.py', 'staged_measure.py')
PHASE = 'start_graded'  # the origin phase of a stored recheck triple in episodes before b200-log1p-evaluation-v7
MARKER = 'start_graded_from'  # the report field of an evaluate answered from here
# What the two parts of the report keep: the verdict, and the timing with its identity. Left out: the
# resources and waits of the requests (worker CPU, GPU lease, client timing), which no episode spent, and
# free text that could name a path or a host.
VERDICT = ('compiled', 'correct', 'eligible', 'numerically_correct', 'failure_kind', 'evaluated_by', 'cpu_gate_time')
TIMING = ('task_id', 'sha256', 'reference_sha256', 'timer_id', 'compiler_version', 'device_uuid',
          'trusted_source_hashes', 'timing_backends', 'baseline', 'latency_ms', 'baseline_ms',
          'candidate_samples_ms', 'baseline_samples_ms', 'service_request_id', 'service_instance_id')
POLL_SECONDS = 5
# The most one process spends on a timing, waiting for another's or measuring (its judge queue included).
PENDING_SECONDS = 3600
# How long a timing serves groups that start; the groups it already serves keep it.
TIMING_SECONDS = 3600
# A failed or refused timing is tried again for the first group that starts this long after it.
FAILED_SECONDS = 1800


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def write_json(path, content):
    """Write a JSON file atomically: a reader sees the whole file or none."""
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(f'.{path.name}.{uuid.uuid4().hex}')
    try:
        scratch.write_text(json.dumps(content, indent=1) + '\n')
        os.replace(scratch, path)
    except OSError:
        scratch.unlink(missing_ok=True)
        raise


def timing_identity(variant, image):
    """{part: digest} of what a timing of this kernel depends on: its bytes and task, the sandbox image that
    builds it, every file the judge runs (the timer, and the oracle for the inputs it is timed on), the
    compiler and the judge's GPU. Digests only, so the file names no path."""
    files = {**trusted_files(variant.task, variant.shape)[3], **{name: (BASE / name).read_text() for name in JUDGE_FILES}}
    return {'sha256': variant.sha256, 'task_id': _task_id(variant), 'image': _digest(image),
            'judge_files': _digest(files), 'judge': _digest([COMPILER, DEVICE])}


def evaluator_identity(variant, image, runtime):
    """timing_identity's evaluator parts and the executor's pinned CPU-gate files (runtime:
    environment.sandbox_runtime()): what a correctness check ran with."""
    parts = {k: v for k, v in timing_identity(variant, image).items() if k not in ('sha256', 'task_id')}
    pins = {path: pin['sha256'] for path, pin in (runtime.get('gate_files') or {}).items()}
    return {**parts, 'gate_files': _digest(pins)}


def _task_id(variant):
    return get_task(variant.task).shape(variant.shape).task_id


def correctness_record(variant, report, identity, large_compile):
    """The content of start-kernels/correctness/<sha256>.json from the kernel's evaluate report, with each
    CPU check's outcome. large_compile: whether its build took the larger budget."""
    kept = {key: deepcopy(report[key]) for key in VERDICT if key in report}
    kept['cpu_checks'] = {tool: {'status': check.get('status'), 'failure_kind': check.get('failure_kind'),
                                 'report': {k: check['report'][k] for k in ('verdict', 'findings_total')
                                            if k in check['report']} if check.get('report') else {}}
                          for tool, check in (report.get('cpu_checks') or {}).items()}
    return {'schema': SCHEMA, 'sha256': variant.sha256, 'task_id': _task_id(variant), 'checked_at': _now(),
            'evaluator': identity, 'large_compile': large_compile, 'report': kept}


def load_correctness(variant, directory=CORRECTNESS):
    """(the variant's correctness record or None, why not or None)."""
    path = directory / f'{variant.sha256}.json'
    if not path.is_file():
        return None, 'no correctness record'
    record = json.loads(path.read_text())
    if (record['schema'], record['sha256'], record['task_id']) != (SCHEMA, variant.sha256, _task_id(variant)):
        return None, 'the correctness record is of another schema, kernel or task'
    return record, None


@lru_cache(maxsize=None)
def failed_kernels(directory=CORRECTNESS):
    """The sha256 of every kernel whose stored correctness check failed."""
    return [path.stem for path in sorted(directory.glob('*.json'))
            if json.loads(path.read_text())['report'].get('correct') is not True]


class TimingOff(ValueError):
    """A valid timing of the kernel that is more than TIMING_TOLERANCE off its recorded latency_ms."""


def check_timing(variant, report):
    """Raise unless the report is a timing of this kernel that the calibration accepts and that agrees with the
    recorded latency_ms (TimingOff)."""
    score_evaluation(_task_id(variant), variant.sha256,
                     {**report, 'correct': True, 'eligible': True, 'numerically_correct': True})
    if abs(report['latency_ms'] / variant.latency_ms - 1) > TIMING_TOLERANCE:
        raise TimingOff(f"timed at {report['latency_ms']} ms, more than {TIMING_TOLERANCE:.1%} off the recorded "
                        f'latency_ms, {variant.latency_ms} ms')


def _age(timing):
    """Seconds since the timing was measured."""
    return time.time() - datetime.fromisoformat(timing['timed_at']).timestamp()


def read_timing(path, variant, identity):
    """The stored timing, or None when there is none that is whole, valid and under TIMING_SECONDS old."""
    try:
        timing = json.loads(path.read_text())
        if timing['schema'] != TIMING_SCHEMA or timing['identity'] != identity or not isinstance(timing['timed_at'], str):
            return None
        check_timing(variant, timing['report'])
        return timing if _age(timing) < TIMING_SECONDS else None
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return None


async def measure_timing(variant, measure):
    """(a timing report, None), or (the faster of two, why they are off): one glitch must not become the
    group's reference, and the faster one never makes the unchanged kernel look improved. Raises when either
    request fails: a timing that is off counts only once it is repeated."""
    off = []
    for _ in range(2):
        report = await measure()
        try:
            check_timing(variant, report)
            return report, None
        except TimingOff as error:
            off.append(report)
            reason = str(error)
            print(f'{variant.id}: start kernel {reason}', flush=True)
    return min(off, key=lambda report: report['latency_ms']), reason


async def shared_timing(path, variant, identity, measure):
    """The timing stored at path; measured and stored by this process if there is none once it holds the lock.
    One that is off the recorded latency is returned with the reason ('off') and not stored. Where the store
    cannot be written (a full quota), this process measures for its own episodes: only the shared copy is lost."""
    async def timed():
        report, off = await measure_timing(variant, measure)
        timing = {'schema': TIMING_SCHEMA, 'identity': identity, 'timed_at': _now(),
                  'report': {key: report[key] for key in TIMING if key in report}}
        return {**timing, 'off': off} if off else timing

    while True:
        timing = read_timing(path, variant, identity)
        if timing is not None:
            return timing
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = open(path.with_suffix('.lock'), 'a')
        except OSError as error:
            print(f'{variant.id}: start kernel timed for this process only: {error}', flush=True)
            return await timed()
        with lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass  # another process is measuring it
            else:
                timing = read_timing(path, variant, identity)  # stored since the look above
                if timing is None:
                    timing = await timed()
                    if 'off' not in timing:
                        try:
                            write_json(path, timing)
                        except OSError as error:
                            print(f"{variant.id}: start kernel's timing not stored: {error}", flush=True)
                return timing
        await asyncio.sleep(POLL_SECONDS)


async def judge_versions(url):
    """{library: version} of JUDGE_VERSIONS from the judge's /health, asked until it answers. No slot, no lease."""
    import httpx  # kcoral's own HTTP client
    from .kcoral_evaluator import JUDGE_PRECHECK_SECONDS, KCORAL_HEADERS
    async with httpx.AsyncClient(headers=KCORAL_HEADERS, timeout=JUDGE_PRECHECK_SECONDS) as client:
        while True:
            try:
                health = (await client.get(url.rstrip('/') + '/health')).raise_for_status().json()
            except httpx.HTTPError:
                await asyncio.sleep(POLL_SECONDS)
            else:
                return {name: health['versions'].get(name) for name in JUDGE_VERSIONS}


async def time_kernel(variant, large_compile, image, runtime, judge_url, directory):
    """One timing-only request for the kernel, sent again only while the judge refuses or drops it."""
    from .kcoral_evaluator import (EvaluationInfrastructureError, JudgeWindow, KcoralEvaluator, judge_retry,
                                   judge_wait_seconds)
    evaluator = KcoralEvaluator(directory, url=judge_url, task=variant.task, size=variant.shape, image=image,
                                execution_runtime=runtime)
    window = JudgeWindow(judge_wait_seconds())
    while True:
        try:
            report = await evaluator.time_only(variant.source, large_compile)
        except EvaluationInfrastructureError as error:
            window.spend(error)
            if not judge_retry(error, window.open()):
                raise
            await asyncio.sleep(POLL_SECONDS)
        else:
            if report.get('failure_kind') is not None:
                raise RuntimeError(f"no timing: {report['failure_kind']}")
            return report


# event loop -> ({(store, identity): the task that finds or measures it}, {the same key: until when it
# serves new groups}, {(key, group): the group's task})
_timings = weakref.WeakKeyDictionary()


def begin_timing(store, variant, identity, versions, measure, group=None):
    """The task, one per process, whose result is (timing, None) or (None, why not). It belongs to no episode:
    it runs in an empty context, so its waits are on no episode's clock, and outlives the one that began it.
    versions: the judge's (judge_versions), read once for a timing.
    group: every episode of a group gets the task its first one got, whatever is timed again since."""
    async def find():
        full = {**identity, 'judge_versions': _digest(await versions())}
        path = store / f'{variant.sha256[:16]}-{_digest(full)[:16]}.json'
        return await shared_timing(path, variant, full, measure)

    async def run():
        try:
            timing = await asyncio.wait_for(find(), PENDING_SECONDS)
            if 'off' in timing:
                print(f"{variant.id}: start kernel {timing['off']}; the rewards compare with "
                      f"{timing['report']['latency_ms']} ms", flush=True)
                until[key] = time.monotonic() + FAILED_SECONDS
            else:
                until[key] = time.monotonic() + TIMING_SECONDS - _age(timing)
            return timing, None
        except Exception as error:  # noqa: BLE001 (the episodes then evaluate the kernel themselves)
            print(f'{variant.id}: start kernel not timed: {type(error).__name__}: {error}', flush=True)
            until[key] = time.monotonic() + FAILED_SECONDS
            return None, f'not timed: {type(error).__name__}'
    loop = asyncio.get_running_loop()
    tasks, until, groups = _timings.setdefault(loop, ({}, {}, {}))
    key = store, _digest(identity)
    if group is not None and (key, group) in groups:
        return groups[key, group]
    if key in until and time.monotonic() >= until[key]:
        del tasks[key], until[key]
    if key not in tasks:
        tasks[key] = contextvars.Context().run(loop.create_task, run())
    if group is not None:
        groups[key, group] = tasks[key]
    return tasks[key]


class StartGrade:
    """What core.run_episode asks for the unchanged start kernel's report, and the reward for its latency."""

    def __init__(self, variant, correctness, timing, record):
        self.sha256, self.correctness, self.timing, self.record = variant.sha256, correctness, timing, record

    async def settled(self, capped=True):
        """(timing, None) or (None, why not), once it is there; the wait is not the model's time. capped: the
        episode's real-time cap ends the wait."""
        clock = episode_clock.CLOCK.get()
        mark = clock.mark() if clock is not None else None
        try:
            while not self.timing.done():
                await asyncio.wait({self.timing}, timeout=POLL_SECONDS)
                if capped:
                    episode_clock.check_cap()
        finally:
            if mark is not None:
                clock.exclude_since('start_timing', mark)
        return self.timing.result()

    async def report(self):
        """The kernel's evaluate report, once its timing is there; None when it could not be timed, and the
        episode evaluates the kernel itself."""
        timing, reason = await self.settled()
        self.record.update(used=timing is not None, reason=reason)
        if timing is None:
            return None
        self.record.update(timed_at=timing['timed_at'], latency_ms=timing['report']['latency_ms'])
        verdict = deepcopy(self.correctness['report'])
        gate = verdict.get('cpu_gate_time')
        if gate and gate['seconds'] <= CPU_GATE_SECONDS:
            gate['limit_seconds'] = CPU_GATE_SECONDS  # what a gate run now would say, in the logs
        return {**deepcopy(timing['report']), **verdict,
                MARKER: {'checked_at': self.correctness['checked_at'], 'timed_at': timing['timed_at'],
                         'service_request_id': timing['report']['service_request_id']}}


async def reward_reference(variant, grade):
    """The latency an episode's reward compares with (metadata tirx_start_reference): the recorded one, or the
    group's timing when that is off the recorded one ('fresh'). Waits for the timing, so that all episodes of
    a group use the same. grade: the episode's StartGrade; without it, or a timing, the recorded one."""
    timing, reason = await grade.settled(capped=False) if grade is not None else (None, 'no shared timing')
    timed = timing['report']['latency_ms'] if timing else None
    fresh = timing is not None and 'off' in timing
    return {'source': 'fresh' if fresh else 'recorded', 'latency_ms': timed if fresh else variant.latency_ms,
            'recorded_ms': variant.latency_ms, 'timed_ms': timed, 'reason': timing['off'] if fresh else reason}


def counts_as_correct(config, variant, gate_log, directory=CORRECTNESS):
    """Whether an episode that starts from this variant (None: another episode, so no) counts the start
    kernel as correct from the beginning: "start_kernel_correct", by default true under the gate_log reward and
    false under the legacy log1p, which has no value for a start kernel. The committed correctness record is what
    says the kernel is correct, whether or not "start_kernel_pregraded" is on, so a variant without
    a passing one is refused."""
    enabled = config.get('start_kernel_correct', gate_log)
    if not isinstance(enabled, bool):
        raise ValueError('start_kernel_correct must be true or false')
    if enabled and not gate_log:
        raise ValueError('start_kernel_correct requires reward_formula gate_log')
    if not enabled or variant is None:
        return False
    record, reason = load_correctness(variant, directory)
    if record is None or record['report'].get('correct') is not True:
        raise ValueError(f'{variant.id} cannot count as correct from the beginning: '
                         f"{reason or 'its correctness check failed'} (rl/check_start_kernels.py)")
    return True


def shown_reference(variant, grade):
    """The latency an evaluate result states a kernel's speedup over the start kernel against: reward_reference's,
    without waiting for the group's timing (the recorded one until it is there)."""
    timing = grade.timing.result()[0] if grade is not None and grade.timing.done() else None
    return timing['report']['latency_ms'] if timing and 'off' in timing else variant.latency_ms


def configure(config, variant, image, runtime, output, directory=CORRECTNESS, group=None):
    """(StartGrade or None, the episode's tirx_start_grade record or None) for "start_kernel_pregraded" and the
    episode's start-kernel variant (None: not a start-kernel episode, so nothing to share). Begins the timing
    when this setup has none. output: where a timing request keeps its evidence. group: the episode's group,
    which shares one timing (begin_timing)."""
    enabled = config.get('start_kernel_pregraded', False)
    if not isinstance(enabled, bool):
        raise ValueError('start_kernel_pregraded must be true or false')
    correctness, missing = load_correctness(variant, directory) if variant is not None else (None, None)
    if missing:
        raise ValueError(f'Start kernel {variant.id} cannot start an episode: {missing} '
                         f'({directory.name}/{variant.sha256}.json); run rl/check_start_kernels.py for it first')
    if not enabled:
        return None, None
    if failed_kernels(directory):
        raise ValueError('Start kernels failed their correctness check (rl/check_start_kernels.py): '
                         f'{failed_kernels(directory)}; fix the checker or remove their variants and records')
    if variant is None:
        return None, None
    record = {'sha256': variant.sha256, 'used': False, 'reason': None}
    if 'task_worker.py' not in trusted_files(variant.task, variant.shape)[3]:
        return None, {**record, 'reason': 'the task has no staged measure'}
    now = evaluator_identity(variant, image, runtime)
    record.update(checked_at=correctness['checked_at'],
                  correctness_changed=sorted(part for part in now if correctness['evaluator'].get(part) != now[part]))
    url = config['judge_url']
    timing = begin_timing(Path(os.environ['TIRX_RL_RUNTIME']) / 'start-timings', variant, timing_identity(variant, image),
                          lambda: judge_versions(url), lambda: time_kernel(
                              variant, correctness['large_compile'], image, runtime, url,
                              output / f'{variant.id}-{uuid.uuid4().hex[:8]}'), group)
    return StartGrade(variant, correctness, timing, record), record


def requests_saved(metadata):
    """The judge requests an episode did not send because the stored grade answered them: one for each
    evaluate answered from it and, before b200-log1p-evaluation-v7, three for its triple when a final
    evaluation used it."""
    evaluates = sum(MARKER in c['report'] and 'evaluation_reused_from' not in c['report']
                    for c in metadata.get('tirx_candidates') or [])
    triples = [r for r in metadata.get('tirx_rechecks') or [] if (r.get('origin') or {}).get('phase') == PHASE]
    return evaluates + sum(len(r['report']['performance_score']['requests']) for r in triples)
