"""Deferred re-measure: a candidate left without a verdict by the judge, measured again later.

The judge host stalls in bursts of minutes to about 2.5 hours (2026-12-13/14: memory compaction on
the GPU's NUMA node during other tenants' memory surges, which no setting of ours fixes). A measure
in such a burst ends without a verdict for a reason that is ours, not the kernel's (deferrable), and
its quick retries (kcoral_evaluator, performance_reward.final_evaluation) come too soon to leave the
burst. Today that candidate stays ungraded; when it is the episode's only evidence, the episode is
excluded from training.

With the RL config's "deferred_remeasure", the episode's end (core.run_episode finalize) measures such
candidates again after the model's last turn, with backoff (delays_seconds), until a verdict or the
episode's horizon_seconds of deferral are spent. The model sees nothing different: its turns already
ended, and each candidate's tool result stays what it was (not_graded). Only the reward reads the later
verdict: a candidate that passes can become the incumbent the final rechecks score, one that fails with
a verdict counts as that failure, and a recheck slot left without a verdict is measured again the same
way. A limit the measure reaches while the candidate's kernel runs (a candidate_* phase) is not
deferred: that is the kernel's own time (kernel_timeout, -1 after two attempts) or already its verdict,
unless the judge's own counters show the host's memory stalled the worker (host_memory_pressure).

The first-correct boundary defers only its recheck slots, never other candidates: its kernel already
passed, and without a recheck verdict the acquisition would be excluded (2026-12-17, a 30 min burst
excluded five such episodes of one run). The optimization phase starts after that recheck, from the same
turns and tokens left; the deferral's waits are not counted as the model's time (episode_clock
'deferred_remeasure'; a wall-clock deadline is moved by them, generate.py), the episode's real-time cap
is extended by the deferral's own time (its waits and attempts), and the episode's end gets the horizon
the boundary's deferral did not use (remaining_horizon). The end's deferral comes after the model's
turns and is not recorded on the clock. A kernel whose recheck reaches no verdict within the
horizon still excludes the episode; one whose recheck fails with a verdict ends it as before.

The waits hold no judge slot or lease.
"""
import asyncio
import contextvars
import time

# Ungraded outcomes of the measure whose cause is ours: the worker's CPU limit or a kill, the judge
# discarding a result at teardown, kcoral's own request timeout, or a wall timeout in one of our own
# phases (kcoral_evaluator.own_phase_timeout).
DEFERRABLE_KINDS = {'gpu_worker_cpu_limit', 'gpu_worker_killed', 'gpu_worker_teardown', 'gpu_worker_timeout'}
DEFAULT_DELAYS = (120, 300, 600, 1200)
DEFAULT_HORIZON = 2400
DEFAULT_MAX_CANDIDATES = 2
# True while a deferred attempt runs: the judge client then sends it once, without its quick retries
# (kcoral_evaluator._evaluate), since the next deferred attempt is the retry.
DEFERRED = contextvars.ContextVar('deferred_remeasure', default=False)


# A CPU-limit kill in a candidate_* phase is the judge host's, not the kernel's, only when the judge's
# own counters (remote_executor memory_pressure) show all of the following over the measure sandbox:
# Its system microseconds per minor fault (its rusage) at least PRESSURE_US_PER_FAULT: 10x the healthy
# host (3-6 us), well below the stalls of 2026-12-17 (150-430 us: synchronous THP compaction failing
# 94% of the time on catalyst-fleet1).
PRESSURE_US_PER_FAULT = 50.0
# ...and at most MAX_US_PER_FAULT, ~5x the worst stall seen: its faults must account for its system
# time. Far more system time per fault is system work that is not page faults (driver calls, syscalls).
MAX_US_PER_FAULT = 2000.0
# Its system time above its user time (host_pressure_suspected): the stalled kills had ~4 s user and
# ~210 s system; a host thread spinning on a kernel that never finishes burns user time (87-89 s user
# and 1-3 s system in every v12 candidate_run kill).
# Host-wide (/proc/vmstat): direct compaction or direct reclaim stalled some allocation on the host
# while the sandbox ran (compact_stall or allocstall above zero).
# Host-wide (/proc/pressure/memory): every non-idle task on the host stalled on memory ("full") for at
# least PRESSURE_PSI_FULL_SHARE of the sandbox's working time (~40% in the 2026-12-17 bursts).
PRESSURE_PSI_FULL_SHARE = 0.05


def host_memory_pressure(report):
    """Whether this report is a CPU-limit kill of the measure step in a candidate_* phase that the
    judge host's memory pressure caused, by every condition above; else False. A report without the
    evidence (an older executor; /proc unreadable on the judge) is never one: ambiguous stays counted.

    Why a kernel cannot make one of these by itself. Every number is the trusted executor's, read
    outside the sandbox: the reaped sandbox tree's rusage (the kernel's accounting) and the host's
    /proc/vmstat and /proc/pressure/memory; the sandbox writes none of them. The per-process part alone
    could be shaped by host code that mixes cheap faults with fault-free system work (yielding,
    syscalls, driver calls), so it is never enough. What the sandbox cannot produce is the host-wide
    part: a page fault slow because reclaim or compaction stalls it needs the host short of free or
    unfragmented memory, and PSI "full" needs every non-idle task on the host stalled on memory at
    once. The sandbox is held to a 32 GiB address space (prlimit --as) on a host shared with other
    tenants (load 300-450 on 224 threads), so it can neither drain nor fragment the host's memory nor
    stall the other tenants' tasks. A kernel that hangs during such a burst can be excused this once,
    but nothing is granted: the attempt only stays ungraded and is measured again later (deferrable),
    when its hang is a user-time kill again and so kernel_timeout.

    The evidence covers the whole sandbox, not the candidate phase alone (the executor sees only the
    reaped tree). That is the case it is for: a stall in our own phases (trusted_plan) uses up the
    measure's shared CPU cap, and the kill then lands in the next candidate phase with almost no
    candidate CPU (task_worker.CpuBudget)."""
    if (report.get('failure_kind') != 'gpu_worker_cpu_limit' or report.get('worker_step') != 'measure'
            or not str(report.get('phase') or '').startswith('candidate_')):
        return False
    cpu, evidence = report.get('worker_cpu_seconds'), report.get('memory_pressure')
    if not isinstance(cpu, dict) or not isinstance(evidence, dict):
        return False
    try:
        user, system = float(cpu['user']), float(cpu['system'])
        faults, window = int(evidence['minflt']), float(evidence['window_seconds'])
        vmstat, psi = evidence['vmstat'], evidence['psi_us']
        stalls = int(vmstat.get('compact_stall', 0)) + int(vmstat.get('allocstall', 0))
        full = float(psi['full'])
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
    if system <= user or faults <= 0 or window <= 0:
        return False
    per_fault = system * 1e6 / faults
    return (PRESSURE_US_PER_FAULT <= per_fault <= MAX_US_PER_FAULT and stalls > 0
            and full / (window * 1e6) >= PRESSURE_PSI_FULL_SHARE)


def deferrable(report):
    """Whether this report is a measure without a verdict for one of our reasons (module docstring)."""
    from .performance_reward import failure_credit
    if report.get('numerically_correct') is not None or report.get('correct') or failure_credit(report) is not None:
        return False
    kind, phase = report.get('failure_kind'), str(report.get('phase') or '')
    if phase.startswith('candidate_'):
        return host_memory_pressure(report)
    if kind == 'gpu_timeout':
        return phase.startswith('trusted_')
    return kind in DEFERRABLE_KINDS


def infra_failure(report):
    """Whether this judge attempt failed for a reason the report shows is ours, so its time is not the
    model's (episode_clock 'judge_infra_failure'): a deferrable outcome (never a verdict, never a limit in
    a candidate_* phase, unless host_memory_pressure) that is a teardown discard by the judge, or a limit
    reached in one of our trusted_* phases, or a kill with mostly system time in the measure step (the
    judge host's driver under memory pressure), or a candidate_* kill the host's memory pressure caused
    (host_memory_pressure). kcoral's request timeout counts only with that same evidence. Anything else is
    ambiguous and stays the model's: a kill with no phase and mostly user time, or a kill while our build
    step compiles the model's own kernel (worker_step 'prepare'), where the pressure can be the kernel's."""
    if not deferrable(report):
        return False
    if report.get('failure_kind') == 'gpu_worker_teardown' or host_memory_pressure(report):
        return True
    return (str(report.get('phase') or '').startswith('trusted_')
            or (report.get('host_pressure_suspected') is True and report.get('worker_step') == 'measure'))


def parse(config):
    """The RL config's "deferred_remeasure" ({"delays_seconds", "horizon_seconds", "max_candidates"},
    each optional), or None when it is absent or false."""
    if config in (None, False):
        return None
    if config is True:
        config = {}
    if not isinstance(config, dict) or set(config) - {'delays_seconds', 'horizon_seconds', 'max_candidates'}:
        raise ValueError('deferred_remeasure must be true or an object of delays_seconds, horizon_seconds, '
                         'max_candidates')
    delays = config.get('delays_seconds', list(DEFAULT_DELAYS))
    horizon = config.get('horizon_seconds', DEFAULT_HORIZON)
    count = config.get('max_candidates', DEFAULT_MAX_CANDIDATES)
    if (not isinstance(delays, list) or not delays or not all(isinstance(d, (int, float)) and d > 0 for d in delays)
            or not isinstance(horizon, (int, float)) or horizon <= 0
            or type(count) is not int or count < 0):
        raise ValueError('deferred_remeasure: positive delays_seconds, a positive horizon_seconds and a '
                         'non-negative integer max_candidates')
    return {'delays_seconds': list(delays), 'horizon_seconds': horizon, 'max_candidates': count}


class Deferral:
    """One episode's deferred re-measures, sharing its horizon from the first one (start)."""

    def __init__(self, delays_seconds, horizon_seconds, max_candidates, now=None, sleep=None):
        self.delays, self.horizon, self.max_candidates = list(delays_seconds), horizon_seconds, max_candidates
        self._now = now or (lambda: time.monotonic())
        self._sleep = sleep or (lambda seconds: asyncio.sleep(seconds))
        self.deadline = None
        self.slept = 0  # seconds of backoff waits
        self.used = 0  # seconds of the deferral's own time: its waits and its attempts
        self.log = []

    def start(self):
        if self.deadline is None:
            self.deadline = self._now() + self.horizon

    async def repeat_all(self, attempts):
        """attempts: {label: attempt}, each attempt() a coroutine giving a report. After each delay in
        turn, while the next try starts within the horizon, every item still without a verdict is tried
        once (in order). Returns {label: its last report}, without the items no try reached."""
        self.start()
        reports, pending = {}, list(attempts)
        for delay in self.delays:
            if not pending or self._now() + delay > self.deadline:
                break
            began = self._now()
            await self._sleep(delay)
            self.slept += delay
            for label in list(pending):
                token = DEFERRED.set(True)
                try:
                    report = await attempts[label]()
                finally:
                    DEFERRED.reset(token)
                reports[label] = report
                self.log.append({'item': label, 'delay_seconds': delay, 'failure_kind': report.get('failure_kind'),
                                 'phase': report.get('phase'), 'correct': bool(report.get('correct')),
                                 'service_request_id': report.get('service_request_id')})
                if not deferrable(report):
                    pending.remove(label)
            self.used += self._now() - began
        return reports

    async def repeat(self, attempt, label):
        """repeat_all of one item: its last report, or None when no try fit in the horizon."""
        return (await self.repeat_all({label: attempt})).get(label)

    def summary(self):
        return {'delays_seconds': self.delays, 'horizon_seconds': self.horizon,
                'max_candidates': self.max_candidates, 'attempts': self.log,
                'slept_seconds': self.slept, 'used_seconds': round(self.used, 1)}


def remaining_horizon(config, earlier):
    """The deferred_remeasure config (parse) with the horizon the first-correct boundary's deferral
    (its summary, or None) left: one horizon per episode."""
    if not earlier:
        return config
    return {**config, 'horizon_seconds': max(0, config['horizon_seconds'] - earlier.get('used_seconds', 0))}
