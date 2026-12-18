"""The episode's clock: wall time less the waits for our shared infrastructure.

An episode's time budget (RL config episode_seconds) is the model's time. Time an episode spends
waiting for infrastructure that every episode of the run shares is not the model's, so with the
config's "episode_clock": "model" it does not count:

- judge_slot     waiting for one of our client's kcoral slots (kcoral_evaluator.kcoral_slot;
                 rollout_timeline's judge_lock);
- judge_queue    kcoral's own queue and its exclusive GPU lease wait inside a completed request
                 (the service result's queue_ms and lease_wait_ms);
- judge_busy     a judge request refused as busy or dropped before any answer (nothing ran), and the
                 pause before it is resubmitted;
- sandbox_queue  a sandbox step waiting for free CPUs of the allocation (srun --exact pending): the
                 CPU gate's, a judge build's and the tool sandbox's start.
- deferred_remeasure  the backoff waits of a deferred re-measure at the first-correct boundary
                 (deferred_remeasure.py): the judge host was stalled, so the recheck waits for it.
- recheck_retry  a final recheck's retries of a slot left without a verdict for a reason of ours
                 (performance_reward.recheck_failure_ours): their waits and their judge requests, less
                 the waits already left out within them.
- judge_infra_failure  a judge attempt that ended without a verdict for a reason of ours
                 (deferred_remeasure.infra_failure: the judge's teardown discard, a limit in one of our
                 trusted phases, a measure-step kill with mostly system time; kcoral's request timeout
                 only with that same evidence), less the waits
                 already left out within it: the model's own evaluate calls and the rechecks alike. A
                 failure of the kernel (a verdict, a limit while it runs or is timed) or an ambiguous
                 one stays the model's time.
- cpu_gate_overrun  a CPU gate that overran the task's budget and was run again with more resources
                 (checked_evaluator.ESCALATION_SECONDS): the overrun attempt and the escalated run's
                 time beyond the budget, so the two cost the model the budget at most, as an
                 overrun did before.

The model's own work stays counted: generation, its commands, the CPU gate's (for an overrun, up to
the budget) and the judge's run time on its kernels, and its GPU runs. A hard cap on real time
(episode_wait_cap times episode_seconds) still ends an episode whose waits never end, as the wall
clock ends one today (termination 'wait_cap'): the best candidate so far is graded, demonstrated failures only give -1, and only an
episode with no candidate at all is excluded from training. A wait that reaches the cap raises
WaitCapExceeded once (core.run_episode ends the episode there); the clock is then disarmed, so the
final recheck of the best candidate is not cut short.

The clock of the running episode is a context variable (CLOCK), so the evaluator, the GPU runner and
the sandbox launcher, including their worker threads (asyncio.to_thread copies the context), record
their waits on it without being passed it.
"""
import collections
import contextvars
import threading
import time

WAIT_KINDS = ('judge_slot', 'judge_queue', 'judge_busy', 'sandbox_queue', 'cpu_gate_overrun', 'deferred_remeasure',
              'judge_infra_failure', 'recheck_retry')
# Real time an episode may take, as a multiple of episode_seconds, however long it waited.
DEFAULT_CAP_FACTOR = 2.0


class WaitCapExceeded(Exception):
    """The episode reached its hard cap on real time while waiting for shared infrastructure."""


class EpisodeClock:
    """Model time = real time since start, less the recorded infrastructure waits."""

    def __init__(self, seconds, cap_seconds=None, now=time.monotonic):
        if seconds <= 0 or (cap_seconds is not None and cap_seconds < seconds):
            raise ValueError('An episode clock needs a positive budget and a cap of at least that budget')
        self.seconds, self.cap_seconds, self._now = seconds, cap_seconds, now
        self.started = now()
        self.waits = collections.Counter()
        self.counts = collections.Counter()
        self.cap_reached = None  # real seconds when the cap was reached
        self._lock = threading.Lock()

    def exclude(self, kind, seconds):
        if kind not in WAIT_KINDS:
            raise ValueError(f'Unknown wait kind {kind!r}')
        if seconds and seconds > 0:
            with self._lock:
                self.waits[kind] += seconds
                self.counts[kind] += 1

    def real_seconds(self):
        return self._now() - self.started

    def excluded_seconds(self):
        with self._lock:
            return sum(self.waits.values())

    def model_seconds(self):
        # Waits overlap the real time they were measured in, so model time never runs backwards.
        return max(0.0, self.real_seconds() - self.excluded_seconds())

    def expired(self):
        """Whether the model's time budget is used up."""
        return self.model_seconds() >= self.seconds

    def capped(self):
        """Whether the real-time cap is reached (it stays reached once it was, disarmed or not)."""
        if self.cap_reached is None and self.cap_seconds is not None and self.real_seconds() >= self.cap_seconds:
            self.cap_reached = round(self.real_seconds(), 1)
        return self.cap_reached is not None

    def mark(self):
        """(real seconds, excluded seconds) now, for exclude_since."""
        return self.real_seconds(), self.excluded_seconds()

    def exclude_since(self, kind, mark):
        """Leave out the real time since mark, less the waits already left out in it."""
        real, excluded = mark
        self.exclude(kind, (self.real_seconds() - real) - (self.excluded_seconds() - excluded))

    def extend_cap(self, seconds):
        """Move the real-time cap by seconds the episode spent on a deferred re-measure or on recheck
        retries at its first-correct boundary (deferred_remeasure.py, performance_reward
        RECHECK_OURS_DELAYS), which neither the model nor its waits used."""
        if self.cap_seconds is not None and seconds and seconds > 0:
            self.cap_seconds += seconds
            if self.cap_reached is not None and self.real_seconds() < self.cap_seconds:
                self.cap_reached = None

    def check_cap(self):
        """Raise WaitCapExceeded at the cap, once: the episode then ends and grades its best candidate."""
        if self.capped() and not self.disarmed:
            self.disarmed = True
            raise WaitCapExceeded(f'The episode reached its cap of {self.cap_seconds:.0f} s of real time '
                                  f'({self.excluded_seconds():.0f} s of it waiting for shared infrastructure)')

    disarmed = False

    def disarm(self):
        """No more WaitCapExceeded: the episode is ending (its final recheck runs to completion)."""
        self.disarmed = True

    def record(self):
        return {'budget_seconds': self.seconds, 'cap_seconds': self.cap_seconds, 'cap_reached': self.cap_reached,
                'real_seconds': round(self.real_seconds(), 1), 'model_seconds': round(self.model_seconds(), 1),
                'excluded_seconds': {k: round(v, 1) for k, v in sorted(self.waits.items())},
                'excluded_counts': dict(sorted(self.counts.items()))}


CLOCK = contextvars.ContextVar('tirx_episode_clock', default=None)


def exclude(kind, seconds):
    """Record a wait on the running episode's clock (none: nothing to do)."""
    clock = CLOCK.get()
    if clock is not None:
        clock.exclude(kind, seconds)


def check_cap():
    """Raise WaitCapExceeded when the running episode is past its real-time cap."""
    clock = CLOCK.get()
    if clock is not None:
        clock.check_cap()


def service_waits(result):
    """Seconds kcoral itself queued a completed request: its queue and its GPU lease wait."""
    get = result.get if isinstance(result, dict) else lambda name, default=None: getattr(result, name, default)
    return ((get('queue_ms', None) or 0) + (get('lease_wait_ms', None) or 0)) / 1e3
