"""Live progress of the rollout in flight, reported as each training episode finishes.

The trainer logs nothing until a step's update, hours into a 128K rollout. generate.generate is
wrapped by track(): every training episode that finishes (never an evaluation one) updates this
process's counts for the rollout being generated, which a background thread then

  * logs to W&B (when this process has a run) under rollout_progress/*, on its own x-axis
    rollout_progress/wall_time (Unix seconds), apart from the trainer's train/step and rollout/step;
  * writes to rollout-progress.json in the checkpoint root (args.save; TIRX_ROLLOUT_PROGRESS_FILE
    overrides the path), atomically (a temporary file in the same directory, fsync, os.replace).

Between episodes the thread rewrites the file and logs to W&B every TIRX_ROLLOUT_PROGRESS_HEARTBEAT
seconds (default 120; event "heartbeat"). A monitor reading the file can then tell a dead or hung
rollout process (updated_at older than a few heartbeats) from a stalled rollout (fresh heartbeats,
in_flight > 0, seconds_since_progress past the episode time cap).

The rollout and its start are the ones RolloutManager.generate sets (sample_hooks.current_rollout).
Counts restart when it changes. Under the fully-async rollout an episode counts toward the rollout
being collected when it finishes, so finished can pass total there (the surplus is queued for the
next step). Outcomes of a finished episode:
  graded     it has a terminal grade; passed when it verified a correct kernel (score failure_kind None);
  excluded   excluded from training (training.excluded_episode), counted by each failure kind;
  aborted    it returned an aborted sample (the fully-async worker resamples its group);
  error      its generate raised (the run stops).
ungraded is every finished episode that is not graded; ungraded_cause/<cause> counts them by cause
(excluded failure kinds, 'aborted', 'error_<exception type>'). A cancelled episode (run stop)
counts only as cancelled. final_read_retried counts the finished episodes whose last read of
kernel.py failed and was tried again, final_read_failed_twice those whose second try failed too (-1
without a correct kernel; core.finalize, reasons in tirx_terminal_read_failures). contract_refusals counts the source_contract refusals of the finished
episodes (candidates and tool results, contract_refusals.py) and contract_refusals_by_rule splits
them by the rule each message names, so a change to the contract can be judged on what it refused.

Reporting never changes the episode: track() returns or raises exactly what generate does, and
a failure here (W&B, the file) is logged as a warning and dropped. TIRX_ROLLOUT_PROGRESS=0 turns it off.
"""
import asyncio
import datetime
import functools
import json
import logging
import os
from pathlib import Path
import queue
import re
import socket
import threading
import time

from .contract_refusals import episode_refusals

logger = logging.getLogger(__name__)

PREFIX = 'rollout_progress/'
AXIS = PREFIX + 'wall_time'
FILE_NAME = 'rollout-progress.json'
VERSION = 1
DEFAULT_HEARTBEAT_SECONDS = 120.
COUNTS = ('finished', 'graded', 'passed', 'ungraded', 'excluded', 'aborted', 'errors', 'cancelled',
          'final_read_retried', 'final_read_failed_twice')


def enabled():
    return os.environ.get('TIRX_ROLLOUT_PROGRESS', '1') != '0'


def progress_path(args):
    """The progress file: TIRX_ROLLOUT_PROGRESS_FILE, else rollout-progress.json in args.save; None
    when neither is set."""
    explicit = os.environ.get('TIRX_ROLLOUT_PROGRESS_FILE')
    if explicit:
        return Path(explicit)
    root = getattr(args, 'save', None)
    return Path(root) / FILE_NAME if root else None


def write_atomic(path, record):
    """Replace path with record as JSON: a reader sees the old or the new file, never a partial one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    try:
        with open(temporary, 'w') as file:
            json.dump(record, file, indent=1, sort_keys=True)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def cause_key(cause):
    return re.sub(r'[^A-Za-z0-9_.-]', '_', str(cause))[:64] or 'unknown'


def _status_name(row):
    status = getattr(row, 'status', None)
    return getattr(status, 'name', status)


def episode_outcome(sample, result, error):
    """(outcome, passed, causes) of a finished episode; see the module docstring."""
    if error is not None:
        if isinstance(error, asyncio.CancelledError):
            return 'cancelled', False, []
        return 'error', False, [f'error_{type(error).__name__}']
    meta = getattr(sample, 'metadata', None) or {}
    rows = result if isinstance(result, list) else [result]
    excluded = meta.get('tirx_excluded')
    for row in rows:
        excluded = excluded or (getattr(row, 'metadata', None) or {}).get('tirx_excluded')
    if excluded is not None:
        return 'excluded', False, list(excluded.get('failure_kinds') or ['unknown'])
    if any(_status_name(row) == 'ABORTED' for row in rows):
        return 'aborted', False, ['aborted']
    score = meta.get('tirx_performance_score') or {}
    if score.get('reward') is None:
        return 'ungraded', False, ['no_grade']
    return 'graded', score.get('failure_kind') is None, []


def _current_rollout():
    try:
        from slime.rollout.sample_hooks import current_rollout
        return current_rollout()
    except Exception:  # noqa: BLE001 (an older slime without current_rollout)
        return None, None


def _rollout_step(args, rollout_id):
    if rollout_id is None:
        return None
    try:
        from slime.observability.metric_utils import compute_rollout_step
        return compute_rollout_step(args, rollout_id)
    except Exception:  # noqa: BLE001
        return rollout_id


class RolloutProgress:
    """This process's progress counts for the rollout in flight and the thread that reports them."""

    def __init__(self, heartbeat_seconds=None, clock=time.time, wandb_module=None, rollout=_current_rollout):
        if heartbeat_seconds is None:
            heartbeat_seconds = float(os.environ.get('TIRX_ROLLOUT_PROGRESS_HEARTBEAT', DEFAULT_HEARTBEAT_SECONDS))
        self.heartbeat_seconds = heartbeat_seconds
        self.clock = clock
        self.rollout = rollout
        self._wandb = wandb_module
        self._wandb_run = None
        self.lock = threading.Lock()
        self.items = queue.Queue(maxsize=1000)
        self.thread = None
        self.stopped = threading.Event()
        self.args = None
        self.key = None
        self.started_at = None
        self.counts = dict.fromkeys(COUNTS, 0)
        self.causes = {}
        self.contract = {}
        self.in_flight = 0
        self.last_progress = None
        self.last_episode = None
        self._warnings = {}

    # -- episode events (the episode's own thread; never raise) ------------------------------------

    def episode_started(self, args):
        try:
            with self.lock:
                self.args = args
                self.in_flight += 1
                self._sync(self.clock())
            self._ensure_thread()
        except Exception as error:  # noqa: BLE001
            self._warn('started', error)

    def episode_finished(self, args, sample, result, error, seconds):
        try:
            outcome, passed, causes = episode_outcome(sample, result, error)
            meta = getattr(sample, 'metadata', None) or {}
            now = self.clock()
            with self.lock:
                self.args = args
                self.in_flight = max(0, self.in_flight - 1)
                self._sync(now)
                if outcome == 'cancelled':
                    self.counts['cancelled'] += 1
                else:
                    self.counts['finished'] += 1
                    if outcome == 'graded':
                        self.counts['graded'] += 1
                        self.counts['passed'] += bool(passed)
                    else:
                        self.counts['ungraded'] += 1
                        bucket = {'excluded': 'excluded', 'aborted': 'aborted', 'error': 'errors'}.get(outcome)
                        if bucket is not None:
                            self.counts[bucket] += 1
                        for cause in causes:
                            self.causes[cause_key(cause)] = self.causes.get(cause_key(cause), 0) + 1
                    failures = len(meta.get('tirx_terminal_read_failures') or ())
                    self.counts['final_read_retried'] += failures > 0
                    self.counts['final_read_failed_twice'] += failures > 1
                    self.last_progress = now
                    for source, counts in episode_refusals(meta).items():
                        by_rule = self.contract.setdefault(source, {})
                        for name, count in counts.items():
                            by_rule[name] = by_rule.get(name, 0) + count
                trace = meta.get('tirx_trace_directory')
                self.last_episode = {
                    'outcome': outcome, 'passed': bool(passed), 'causes': causes, 'finished_at': now,
                    'wall_seconds': round(float(seconds), 3),
                    'generated_tokens': (meta.get('tirx_token_costs') or {}).get('generated_tokens'),
                    'task_id': meta.get('task_id'), 'trace': Path(trace).name if trace else None}
                record = self._record('episode', now)
            self._submit(record)
        except Exception as report_error:  # noqa: BLE001
            self._warn('finished', report_error)

    # -- state (under self.lock) -------------------------------------------------------------------

    def _sync(self, now):
        """Restart the counts when the process has moved to another rollout."""
        rollout_id, started = self.rollout()
        key = (rollout_id, started)
        if key != self.key:
            self.key, self.started_at = key, started if started is not None else now
            self.counts = dict.fromkeys(COUNTS, 0)
            self.causes = {}
            self.contract = {}
            self.last_progress, self.last_episode = self.started_at, None

    def _record(self, event, now):
        args = self.args
        rollout_id = self.key[0]
        total = None
        if getattr(args, 'rollout_batch_size', None) and getattr(args, 'n_samples_per_prompt', None):
            total = args.rollout_batch_size * args.n_samples_per_prompt
        return {
            'version': VERSION, 'event': event, 'updated_at': now,
            'updated_at_utc': datetime.datetime.fromtimestamp(now, datetime.timezone.utc).isoformat(timespec='seconds'),
            'host': socket.gethostname(), 'pid': os.getpid(), 'heartbeat_seconds': self.heartbeat_seconds,
            'rollout_id': rollout_id, 'rollout_step': _rollout_step(args, rollout_id),
            'rollout_started_at': self.started_at, 'elapsed_seconds': round(now - self.started_at, 3),
            'total': total, 'in_flight': self.in_flight, **self.counts, 'ungraded_by_cause': dict(self.causes),
            'contract_refusals': {source: sum(self.contract.get(source, {}).values()) for source in ('candidate', 'tool')},
            'contract_refusals_by_rule': {source: dict(self.contract.get(source, {})) for source in ('candidate', 'tool')},
            'last_progress_at': self.last_progress,
            'seconds_since_progress': round(now - self.last_progress, 3),
            'last_episode': dict(self.last_episode) if self.last_episode else None,
        }

    # -- reporting (the reporter thread) -----------------------------------------------------------

    def _ensure_thread(self):
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._run, name='tirx-rollout-progress', daemon=True)
                self.thread.start()

    def _submit(self, record):
        try:
            self.items.put_nowait(record)
        except queue.Full:
            self._warn('queue', 'the reporter is behind; dropped one progress record')

    def _run(self):
        while not self.stopped.is_set():
            try:
                record = self.items.get(timeout=self.heartbeat_seconds)
            except queue.Empty:
                with self.lock:
                    record = self._record('heartbeat', self.clock()) if self.key is not None else None
                if record is not None:
                    self.report(record)
                continue
            try:
                self.report(record)
            finally:
                self.items.task_done()

    def close(self):
        """Stop the reporter thread (tests; the rollout process just exits)."""
        self.stopped.set()
        if self.thread is not None:
            self.thread.join(timeout=self.heartbeat_seconds + 5)

    def report(self, record):
        """Write the file and log to W&B; each failure is a warning, never an error."""
        args = self.args
        try:
            path = progress_path(args)
            if path is not None:
                write_atomic(path, record)
        except Exception as error:  # noqa: BLE001
            self._warn('file', error)
        try:
            self._log_wandb(args, record)
        except Exception as error:  # noqa: BLE001
            self._warn('wandb', error)

    def _log_wandb(self, args, record):
        if not getattr(args, 'use_wandb', False):
            return
        wandb = self._wandb
        if wandb is None:
            import wandb
        run = wandb.run
        if run is None:
            return
        if self._wandb_run is not run:
            wandb.define_metric(AXIS)
            wandb.define_metric(PREFIX + '*', step_metric=AXIS)
            self._wandb_run = run
        wandb.log(wandb_metrics(record))

    def _warn(self, kind, error):
        count = self._warnings[kind] = self._warnings.get(kind, 0) + 1
        if count == 1 or count % 100 == 0:
            logger.warning('rollout progress (%s, %d times): %s', kind, count, error)


def wandb_metrics(record):
    """The W&B row of a progress record: rollout_progress/<name>, on the rollout_progress/wall_time axis."""
    metrics = {AXIS: record['updated_at']}
    for name in ('rollout_step', 'total', 'in_flight', 'elapsed_seconds', 'seconds_since_progress', *COUNTS):
        if record.get(name) is not None:
            metrics[PREFIX + name] = record[name]
    for cause, count in record['ungraded_by_cause'].items():
        metrics[f'{PREFIX}ungraded_cause/{cause}'] = count
    for source, count in (record.get('contract_refusals') or {}).items():
        metrics[f'{PREFIX}contract_refusals/{source}'] = count
    for source, by_rule in (record.get('contract_refusals_by_rule') or {}).items():
        for name, count in by_rule.items():
            metrics[f'{PREFIX}contract_refusal_rule/{source}/{cause_key(name)}'] = count
    episode = record.get('last_episode')
    if record['event'] == 'episode' and episode:
        metrics[PREFIX + 'episode_wall_seconds'] = episode['wall_seconds']
        if episode.get('generated_tokens') is not None:
            metrics[PREFIX + 'episode_generated_tokens'] = episode['generated_tokens']
    return metrics


PROGRESS = RolloutProgress()


def track(generate, progress=None):
    """Report each training episode of generate (args, sample, sampling_params, evaluation=False)
    to progress (default PROGRESS); its result, exception and signature are generate's own."""

    @functools.wraps(generate)
    async def tracked(args, sample, sampling_params, evaluation=False):
        reporter = progress or PROGRESS
        if evaluation or not enabled():
            return await generate(args, sample, sampling_params, evaluation=evaluation)
        reporter.episode_started(args)
        began = time.monotonic()
        try:
            result = await generate(args, sample, sampling_params, evaluation=evaluation)
        except BaseException as error:
            reporter.episode_finished(args, sample, None, error, time.monotonic() - began)
            raise
        reporter.episode_finished(args, sample, result, None, time.monotonic() - began)
        return result

    return tracked
