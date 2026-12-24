"""The driver's side of a batch that failed the alignment check (--held-batch-path, called by train.py).

The trainer keeps the batch and returns; no rank waits inside a collective, the engines go on with the next groups.
The driver then writes an alert, saves the weights of the updates made so far, and waits for a decision:

  <TIRX_ALIGNMENT_DIR>/rollout-<r>/alert.json     what failed, by how much, until when it waits and where the evidence
                                                  is. `state` is saving, waiting, applying, continued, stopped or
                                                  interrupted; `updated_at` moves every minute while it waits.
  <TIRX_ALIGNMENT_DIR>/rollout-<r>/held-batch.npz the batch's per-token values (alignment_batch.save_values)
  <TIRX_ALIGNMENT_DIR>/rollout-<r>/decision.json  the answer, written whole and then renamed into place
                                                  (setup/tirx-b200/rl/decide_alignment.py does it):
    {"id": <the alert's id>, "action": ..., "by": ..., "reason": ...} with one of
    "accept"  and "limits": {limit: number, ...}: train on it if it passes under these; "scope": "run" keeps them for
              the batches after it, else they are this batch's. When it does not pass they are pending
              (`pending_run_limits` in the alert): only a later accept of this batch still puts them in force;
    "drop"    and "episodes": [...]: leave these out, then check again;
    "skip"    make no update with this batch and go on;
    "stop"    end the run cleanly.
A refused decision changes nothing. After one that was applied but left the batch failing, the alert says why under a
new id, and its drops and limits still count for the next: decisions on one batch add up. Without an answer in time
the run stops, or skips the batch (alignment_policy.hold_options); it
never skips two batches in a row by itself.

Once the weights are written, keep-checkpoint names them, whatever fails later in the save. A stop leaves the weights
and the optimizer of every update made, as a committed checkpoint whose unconsumed groups include the held one;
keep-checkpoint tells the launch scripts not to delete it.
TIRX_ALIGNMENT_DIR is on shared storage (node_local_output.sh); a run without it uses its own output directory.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from .alignment_policy import change, hold_options

POLL_SECONDS = 10
BEAT_SECONDS = 60
SAY_SECONDS = 300
STALE_SECONDS = {'waiting': 5 * BEAT_SECONDS, 'saving': 3600}  # nothing moves updated_at during the save
ACTIONS = ('accept', 'drop', 'skip', 'stop')
KEEP = 'keep-checkpoint'  # in the run's output directory
STOPPED = 'alignment-stop.json'
_skipped = []  # rollouts skipped without an answer


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def stopped_result(output, start, updates):
    """driver-result.json of a run that ended by decision at a held batch or by engine_weights.settle, or None. Its
    weights are saved and its exit is clean, but it is no passed run. start: the updates made before this attempt; updates: those the run was for."""
    path = Path(output) / STOPPED
    if not path.exists():
        return None
    alert = json.loads(path.read_text())
    done = [json.loads(path.read_text()).get('status')
            for path in Path(output).glob('steps/rollout-*/optimizer-completed-rank-0.json')]
    return {'status': 'stopped', 'cause': alert.get('cause', 'a batch failed the alignment check'),
            'checkpoint_step': alert['weights']['step'],
            'optimizer_updates_requested': updates, 'optimizer_updates_completed': start + done.count('completed'),
            **{key: alert.get(key) for key in ('rollout_id', 'failures', 'decision', 'weights', 'values', 'report')}}


def checked(value, alert):
    """The decision in `value` for this alert, or ValueError."""
    if not isinstance(value, dict) or value.get('action') not in ACTIONS:
        raise ValueError(f'a decision is an object with an action of {", ".join(ACTIONS)}')
    if value.get('id') != alert['id']:
        raise ValueError(f'the decision is for {value.get("id")!r}, not for {alert["id"]!r}')
    if value.get('scope', 'batch') not in ('batch', 'run') or (value.get('scope') == 'run' and value['action'] != 'accept'):
        raise ValueError('scope is "batch", or "run" with accept')
    if value['action'] == 'accept':
        if not value.get('limits'):
            raise ValueError('accept needs the limits to accept the batch under')
        change(alert['policy'], value['limits'])
    if value['action'] == 'drop':
        episodes = value.get('episodes')
        if not isinstance(episodes, list) or not episodes or not all(type(e) is int for e in episodes):
            raise ValueError('drop needs "episodes", a list of episode numbers')
    return value


def answerable(alert, path, now):
    """ValueError unless the run of `alert` still beats and no answer to it is pending in `path`."""
    age = now - alert['updated_at']
    if age > STALE_SECONDS.get(alert['state'], 0):
        raise ValueError(f'the run last wrote its alert {age:.0f} s ago (state {alert["state"]}): it no longer waits')
    if not path.exists():
        return
    pending = path.read_bytes()
    if hashlib.sha256(pending).hexdigest() == alert.get('refused_file'):
        return
    try:
        current = json.loads(pending).get('id') == alert['id']
    except (ValueError, AttributeError):
        current = True
    if current:
        raise ValueError(f'an answer is pending in {path}: {pending[:300]!r}')


class Hold:
    """The alert of one held batch, in the shared directory and the run's own output."""

    def __init__(self, output, rollout_id, now=time.time):
        self.output, self.now = Path(output), now
        self.shared = Path(os.environ.get('TIRX_ALIGNMENT_DIR') or self.output / 'alignment') / f'rollout-{rollout_id}'
        self.local = self.output / 'steps' / f'rollout-{rollout_id}'
        self.local.mkdir(parents=True, exist_ok=True)
        self.seen = None  # the last decision file's bytes, taken or refused
        self.alert = {'rollout_id': rollout_id, 'decision_file': str(self.shared / 'decision.json'), 'history': []}

    def update(self, **fields):
        self.alert.update(fields, updated_at=self.now())
        write(self.local / 'alignment-alert.json', self.alert)
        try:  # shared storage may be full or away: the next beat tries again
            self.shared.mkdir(parents=True, exist_ok=True)
            write(self.shared / 'alert.json', self.alert)
            values = self.alert.get('values')
            if values and not (self.shared / 'held-batch.npz').exists():
                shutil.copyfile(values, self.shared / 'held-batch.tmp')
                (self.shared / 'held-batch.tmp').replace(self.shared / 'held-batch.npz')
        except OSError as error:
            print('Alignment alert not written to shared storage:', repr(error), flush=True)

    def read(self):
        """The decision, None without a valid one."""
        try:
            text = (self.shared / 'decision.json').read_bytes()
        except OSError:
            return None
        if text == self.seen:
            return None
        self.seen = text
        try:
            return checked(json.loads(text), self.alert)
        except (ValueError, KeyError, TypeError) as error:
            print('Alignment decision refused:', error, flush=True)
            self.update(refused=str(error), refused_file=hashlib.sha256(text).hexdigest())
            return None

    def wait(self, seconds, sleep):
        """The decision, or None when none came in time."""
        deadline = self.now() + seconds
        self.update(state='waiting', deadline=deadline)
        beat = said = -float('inf')
        while True:
            decision = self.read()
            if decision is not None:
                return decision
            now = self.now()
            if now >= deadline:
                return None
            if now - said >= SAY_SECONDS:
                print(f'HELD {self.alert["id"]}: {"; ".join(self.alert["failures"])}. Waiting {deadline - now:.0f} s more '
                      f'for {self.alert["decision_file"]}', flush=True)
                said = now
            if now - beat >= BEAT_SECONDS:
                self.update()
                beat = now
            sleep(min(POLL_SECONDS, deadline - now))


class WeightSaver:
    """Saves the weights as they are before rollout_id's update, for a run that may end here.

    save_weights(model_saved=, on_model_saved=) returns the checkpoint's step, or None when the weights are still
    those the run started from. It calls on_model_saved(step) once the weights are written; model_saved: an earlier
    call got that far, and those weights must not be written again."""

    def __init__(self, args, output, rollout_id, save_weights):
        self.args, self.rollout_id, self.save_weights = args, rollout_id, save_weights
        self.keep = output / KEEP if Path(args.save).is_relative_to(output) else None
        self.written = {}

    def model_saved(self, step, **fields):
        self.written.update(step=step, root=str(self.args.save), node=os.uname().nodename)
        if self.keep is not None:
            write(self.keep, {**self.written, **(fields or {'incomplete': 'no rollout state or commit yet: weights only'})})

    def save(self):
        from .one_step import prune_checkpoints

        if not self.written:
            prune_checkpoints(self.args, self.rollout_id - 1, saving=True)
        step = self.save_weights(model_saved=bool(self.written), on_model_saved=self.model_saved)
        if step is None:
            return {'step': None, 'note': 'no update yet: the weights are those the run started from'}
        self.model_saved(step, complete=True)
        return dict(self.written)


def settle(args, rollout_id, results, *, train_held, save_weights, sleep=time.sleep, now=time.time):
    """Settle the batch that the trainer holds. True: trained or skipped, go on. False: the run ends here.

    results: what the training ranks returned. train_held(decision) has them apply it and returns the same again.
    save_weights: see WeightSaver."""
    output = Path(os.environ['TIRX_RL_OUTPUT'])
    seconds, no_answer = hold_options()
    hold = Hold(output, rollout_id, now)
    run = f'{os.environ.get("SLURM_JOB_ID", "local")}.{os.environ.get("SLURM_STEP_ID", "0")}'
    keep = output / KEEP
    weights, saver = None, WeightSaver(args, output, rollout_id, save_weights)
    standing = {'episodes': [], 'limits': {}, 'run_limits': {}}  # of the decisions applied to this batch so far

    def held():
        return next((result for result in results if result), None)

    def describe(**fields):
        found = held()
        hold.update(id=f'{run}-rollout-{rollout_id}-check-{found["check"]}', since=now(),
                    **{key: found.get(key) for key in ('check', 'failures', 'measured', 'policy', 'policy_versions',
                                                       'episodes', 'report', 'values')}, **fields)

    try:
        describe(state='saving', no_answer={'after_seconds': seconds, 'action': no_answer})
        print(f'HELD {hold.alert["id"]}: {"; ".join(hold.alert["failures"])}. Saving the weights.', flush=True)
        try:
            weights = saver.save()
        except Exception as error:  # the wait is still worth it; a stop tries again
            weights = {**saver.written, 'error': repr(error)}
            print('Weights not saved while the batch is held:', repr(error), flush=True)
        hold.update(weights=weights)
        while True:
            decision = hold.wait(seconds, sleep)
            automatic = decision is None
            if automatic:
                action = 'stop' if rollout_id - 1 in _skipped else no_answer
                decision = {'id': hold.alert['id'], 'action': action, 'by': f'no answer within {seconds / 60:g} minutes'}
            decision = {**decision, 'check': hold.alert['check'], 'at': now()}
            hold.alert['history'].append({'failures': hold.alert['failures'], 'decision': decision})
            hold.update(state='applying', decision=decision, refused=None)
            print('Alignment decision:', json.dumps(decision), flush=True)
            if decision['action'] != 'stop':
                results = train_held({**decision, 'standing': standing})
                if held() is None:
                    if automatic:
                        _skipped.append(rollout_id)
                    hold.update(state='continued')
                    keep.unlink(missing_ok=True)
                    if saver.written and not getattr(args, 'commit_checkpoints', False):
                        # The next save on this node replaces the checkpoint; no commit may name it then.
                        (Path(args.save) / 'checkpoint-commit.json').unlink(missing_ok=True)
                    return True
                if not any(result and result.get('error') for result in results):
                    standing = {'episodes': sorted({*standing['episodes'], *decision.get('episodes', [])}),
                                'limits': {**standing['limits'], **decision.get('limits', {})},
                                'run_limits': {**standing['run_limits'],
                                               **(decision.get('limits', {}) if decision.get('scope') == 'run' else {})}}
                describe(standing=standing, pending_run_limits=standing['run_limits'])
                if not automatic:
                    hold.update(refused=f'after {decision["action"]} the batch still fails: {"; ".join(hold.alert["failures"])}')
                    continue
                hold.alert['history'].append({'failures': hold.alert['failures'], 'decision': 'stop: the batch cannot be skipped'})
            if 'error' in weights:
                weights = saver.save()
            hold.update(state='stopped', weights=weights)
            write(output / STOPPED, hold.alert)
            return False
    except BaseException as error:
        # A dead actor interrupts the driver (actor_watch.py), Slurm ends it, or a rank failed.
        hold.update(state='interrupted', error=repr(error), weights=weights)
        raise
