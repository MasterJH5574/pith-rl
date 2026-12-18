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
way. A limit the measure reaches while the candidate's kernel runs (a candidate_* phase) is never
deferred: that is the kernel's own time (kernel_timeout, -1 after two attempts) or already its verdict.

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
# True while a deferred attempt runs, or a recheck retry (performance_reward.recheck_retries, a Deferral
# too): the judge client then sends it once, without its quick retries (kcoral_evaluator._evaluate),
# since the next attempt is the retry.
DEFERRED = contextvars.ContextVar('deferred_remeasure', default=False)


# RLIMIT_CPU is whole seconds and the sandbox tree's CPU time (its reaped rusage) includes bwrap and the
# time to die after the signal, so a kill the limit sent has at least its soft limit less this.
CPU_LIMIT_SLACK = 1.0


def cpu_limit_unconfirmed(report):
    """Whether this measure's CPU-limit kill (SIGXCPU, gpu_worker_cpu_limit) in a candidate_* phase came
    with less CPU time than the sandbox's soft limit as launched (the executor's cpu_limits [soft, hard]),
    so the limit cannot have sent it: host code the candidate runs can raise SIGXCPU itself. In a
    candidate phase the limit in force is never below the launched one (task_worker.CpuBudget gives the
    kernel phases the launched budget less only their own earlier CPU, and our phases' cap is above it).
    Such a kill is not a hang the kernel's CPU time shows (hang_phase: never kernel_timeout); it stays
    an ungraded gpu_worker_cpu_limit whose time is the model's, as a candidate-phase kill without a
    confirmed hang already was. Kills in our own phases or in no known phase keep their outcome, and a
    report without cpu_limits (an older executor) is never one."""
    if (report.get('failure_kind') != 'gpu_worker_cpu_limit' or report.get('worker_step') != 'measure'
            or not str(report.get('phase') or '').startswith('candidate_')):
        return False
    limits, cpu = report.get('cpu_limits'), report.get('worker_cpu_seconds')
    if not (isinstance(limits, list) and len(limits) == 2):
        return False
    try:
        used = float(cpu['user']) + float(cpu['system'])
    except (KeyError, TypeError, ValueError):
        return True  # limits recorded but no CPU split: nothing shows the limit was reached
    return used < limits[0] - CPU_LIMIT_SLACK


def deferrable(report):
    """Whether this report is a measure without a verdict for one of our reasons (module docstring)."""
    from .performance_reward import failure_credit
    if report.get('numerically_correct') is not None or report.get('correct') or failure_credit(report) is not None:
        return False
    kind, phase = report.get('failure_kind'), str(report.get('phase') or '')
    if phase.startswith('candidate_'):
        return False
    if kind == 'gpu_timeout':
        return phase.startswith('trusted_')
    return kind in DEFERRABLE_KINDS


def infra_failure(report):
    """Whether this judge attempt failed for a reason the report shows is ours, so its time is not the
    model's (episode_clock 'judge_infra_failure'): a deferrable outcome (never a verdict, never a limit in
    a candidate_* phase) that is a teardown discard by the judge, or a limit reached in one of our
    trusted_* phases, or a kill with mostly system time in the measure step (the judge host's driver under
    memory pressure); or a launch deadline the GPU check did not confirm. kcoral's request timeout counts
    only with that same evidence. Anything else is ambiguous and stays the model's: a kill with no phase
    and mostly user time, or a kill while our build
    step compiles the model's own kernel (worker_step 'prepare'), where the pressure can be the kernel's."""
    if report.get('failure_kind') == 'kernel_deadline':
        # A launch deadline the GPU check did not confirm (kcoral_evaluator.deadline_confirmed): the GPU
        # never began the launch, or failed its check after it. A confirmed one is the kernel's time.
        breach, canary = report.get('deadline') or {}, report.get('canary') or {}
        return breach.get('outcome') == 'not_started' or canary.get('ok') is not True
    if not deferrable(report):
        return False
    if report.get('failure_kind') == 'gpu_worker_teardown':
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
    """One episode's deferred re-measures, sharing its horizon from the first one (start).

    pending(report): whether an item is still without a verdict and is tried again (default deferrable;
    performance_reward.recheck_retries passes its own)."""

    def __init__(self, delays_seconds, horizon_seconds, max_candidates, now=None, sleep=None, pending=None):
        self.delays, self.horizon, self.max_candidates = list(delays_seconds), horizon_seconds, max_candidates
        self.pending = pending or deferrable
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
                if not self.pending(report):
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
