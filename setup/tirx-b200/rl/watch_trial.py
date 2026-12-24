"""Watch a training trial from the login node: print what it reaches and an ALERT for what looks wrong.

It reads the heartbeats that trial_step.sh writes to <results>/heartbeat/ (run_heartbeat.py) and, with
--wandb-python, the run's own W&B history. It starts, stops and changes nothing. Alerts, each printed when it begins:
  heartbeat   a node has not written for 10 minutes (preempted, killed, or shared storage is full)
  start       no episode has started 90 minutes after the first heartbeat
  engine      all engine GPUs idle for 20 minutes while episodes are in flight
  trainer     all trainer GPUs idle for 15 minutes inside a train or save phase
  log         the console silent for 30 minutes and no fresh rollout progress record
  rollout     no episode finished for 100 minutes with some in flight (an episode's limit is 90 minutes of the
              model's time)
  save        a save that runs for 20 minutes (it took 6), or has not grown for 5
  wandb       no W&B record 30 minutes after the first episode, none for 30 minutes later on, or no train/step
              20 minutes after the first training phase ended
  held        a batch failed the alignment check and waits for a decision (examples/tirx_agent/alignment_hold.py)
Exit status: 0 when the driver and the checkpoint check passed, 1 when the run ended otherwise.

usage: watch_trial.py <checkout>/workspace/async-pithtrain/<job>.<step> [--wandb-run NAME --wandb-python PYTHON]
         [--every SECONDS] [--once]
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

MINUTE = 60
TRAIN_PHASES = {'actor_train', 'train', 'save_model', 'update_weights'}
WANDB_QUERY = '''
import json, sys, wandb
run = wandb.Api(timeout=60).run("PithRL/tirx-b200-rl/" + sys.argv[1])
print(json.dumps({"state": run.state, "last": run.summary.get("_timestamp"), "train_step": run.summary.get("train/step")}))
'''


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def wandb_state(python, name):
    """The run's state, last record and last train/step; {} when it does not exist yet, None without an answer."""
    environment = dict(os.environ, WANDB_BASE_URL='https://api.forge.coreweave.com', WANDB_SILENT='true')
    try:
        done = subprocess.run([python, '-c', WANDB_QUERY, name], env=environment, capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode:
        return {} if 'ould not find' in done.stderr or '404' in done.stderr else None
    return json.loads(done.stdout.splitlines()[-1])


class Watch:
    def __init__(self):
        self.first = self.first_episode = self.train_ended = None
        self.since = {}  # condition -> when it began
        self.active = set()  # alerts already printed
        self.reached = set()
        self.saved = (0, None)  # checkpoint bytes, when they last grew

    def lasts(self, name, holds, now):
        """How long the condition has held, in seconds."""
        if not holds:
            self.since.pop(name, None)
            return -1
        return now - self.since.setdefault(name, now)

    def update(self, nodes, wandb, now, held=()):
        """The lines to print for the heartbeats {0: trainer, 1: engine}, the W&B state (None: not asked) and the
        alerts of held batches."""
        lines, alerts = [], {}
        trainer, engine = nodes.get(0) or {}, nodes.get(1) or {}
        beats = {node: beat for node, beat in nodes.items() if beat}
        if beats and self.first is None:
            self.first = min(beat['time'] for beat in beats.values())
        progress, console = trainer.get('progress') or {}, trainer.get('console') or {}
        running, saving = set(console.get('running', [])), 'save_model' in console.get('running', [])
        in_flight = progress.get('in_flight', 0)

        def reach(name, holds, text):
            if holds and name not in self.reached:
                self.reached.add(name)
                lines.append(text)
        if progress and self.first_episode is None:
            self.first_episode = now
        reach('episodes', progress, 'the first episodes started')
        finished = progress.get('finished', 0)
        reach(('finished', progress.get('rollout_id')), finished, f'rollout {progress.get("rollout_id")}: first episode finished')
        training = bool(running & TRAIN_PHASES)
        if training:
            self.reached.add('training')
        elif 'training' in self.reached and self.train_ended is None:
            self.train_ended = now
        reach('train', training, 'the first training phase started')
        checkpoint = trainer.get('checkpoint') or {'bytes': 0, 'complete': False}
        if checkpoint['bytes'] != self.saved[0] or self.saved[1] is None:
            self.saved = (checkpoint['bytes'], now)
        reach('saving', checkpoint['bytes'], 'the checkpoint save started')
        reach('saved', checkpoint['complete'], f'the checkpoint is written: {checkpoint["bytes"] / 2**30:.0f} GiB')

        for alert in held:
            name = f'held {alert["id"]}'
            if alert['state'] in ('saving', 'waiting'):
                text = '; '.join(alert['failures']) + f'. Decide in {alert["decision_file"]}'
                if alert.get('deadline'):
                    text += time.strftime(' by %H:%MZ', time.gmtime(alert['deadline']))
                alerts[name] = text + f', else {alert["no_answer"]["action"]} (decide_alignment.py)'
            decided = (alert.get('decision') or {}).get('action')
            reach((name, alert['state'], decided), alert['state'] in ('continued', 'stopped', 'interrupted'),
                  f'{name}: {alert["state"]} after {decided}')
        for node in (0, 1):
            beat = nodes.get(node)
            if self.first is not None and now - (beat or {}).get('time', self.first) > 10 * MINUTE:
                alerts[f'heartbeat of node {node}'] = 'silent for over 10 minutes'
        if self.first is not None and self.first_episode is None and now - self.first > 90 * MINUTE:
            alerts['start'] = 'no episode has started in 90 minutes'

        def idle(beat):
            return bool(beat.get('gpus')) and all(use == 0 for use, _ in beat['gpus'])
        if self.lasts('engine', idle(engine) and in_flight > 0, now) > 20 * MINUTE:
            alerts['engine'] = f'all GPUs idle for over 20 minutes, {in_flight} episodes in flight'
        # A save copies to the disk with the GPUs at rest: it has its own limits below.
        if self.lasts('trainer', idle(trainer) and training and not saving, now) > 15 * MINUTE:
            alerts['trainer'] = f'all GPUs idle for over 15 minutes in {sorted(running & TRAIN_PHASES)}'
        progress_age = now - progress.get('updated_at', 0)
        if console.get('age', 0) > 30 * MINUTE and progress_age > 10 * MINUTE:
            alerts['log'] = f'console silent for {console["age"] // 60} minutes; last line: {console["last"][-160:]}'
        if self.lasts(('rollout', progress.get('rollout_id'), finished), in_flight > 0, now) > 100 * MINUTE:
            alerts['rollout'] = f'no episode finished in 100 minutes, {in_flight} in flight'
        if self.lasts('save', saving, now) > 20 * MINUTE:
            alerts['save'] = 'running for over 20 minutes'
        elif saving and not checkpoint['complete'] and now - max(self.saved[1], self.since['save']) > 5 * MINUTE:
            alerts['save'] = f'no growth for 5 minutes at {checkpoint["bytes"] / 2**30:.0f} GiB'
        if wandb is not None and self.first_episode is not None:
            last = wandb.get('last')
            reach('wandb', last, 'W&B has the first records')
            if now - max(self.first_episode, last or 0) > 30 * MINUTE:
                alerts['wandb'] = 'no record for over 30 minutes'
            reach('wandb train', wandb.get('train_step') is not None, 'W&B has the first train/step')
            if self.train_ended and wandb.get('train_step') is None and now - self.train_ended > 20 * MINUTE:
                alerts['wandb train'] = 'no train/step 20 minutes after the first training phase'
        lines += [f'ALERT {name}: {text}' for name, text in alerts.items() if name not in self.active]
        lines += [f'cleared: {name}' for name in sorted(self.active - set(alerts))]
        self.active = set(alerts)
        return lines


def ending(results):
    """(passed, text) once the trainer node's step script has ended (trial_step.sh writes exit-node0 last), else None."""
    if not (results / 'exit-node0').exists():
        return None
    driver, check = read(results / 'driver-result.json'), read(results / 'checkpoint-verification.json')
    if driver and driver.get('status') == 'stopped':
        return False, (f'ended: stopped by the alignment check at rollout {driver["rollout_id"]}: '
                       f'{"; ".join(driver["failures"])}. Weights: {driver["weights"]}, checkpoint check {(check or {}).get("status")}')
    passed = bool(driver and driver.get('status') == 'passed' and check and check.get('status') == 'passed')
    return passed or (driver or {}).get('status') == 'dry_run', f'ended: driver {(driver or {}).get("status")}, checkpoint {(check or {}).get("status")}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('--wandb-run')
    parser.add_argument('--wandb-python')
    parser.add_argument('--every', type=float, default=120)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if bool(args.wandb_run) != bool(args.wandb_python):
        parser.error('--wandb-run and --wandb-python go together')
    watch, silent = Watch(), 0
    while True:
        now, end = time.time(), ending(args.results)
        nodes = {node: read(args.results / f'heartbeat/node{node}.json') for node in (0, 1)}
        wandb = wandb_state(args.wandb_python, args.wandb_run) if args.wandb_run and end is None else None
        held = [alert for path in sorted(args.results.glob('alignment/rollout-*/alert.json')) if (alert := read(path))]
        for line in watch.update(nodes, wandb, now, held) if end is None else [end[1]]:
            print(time.strftime('%H:%MZ', time.gmtime(now)), line, flush=True)
        if end is not None:
            sys.exit(0 if end[0] else 1)
        # Both nodes silent for an hour: the step is gone without publishing (its 30 s after SIGTERM were too short).
        silent = silent + args.every if watch.first and all(
            now - (beat or {'time': watch.first})['time'] > 10 * MINUTE for beat in nodes.values()) else 0
        if silent > 60 * MINUTE:
            print('The step is gone and published nothing', flush=True)
            sys.exit(1)
        if args.once:
            print(json.dumps({node: beat and {**beat, 'age': round(now - beat['time'])} for node, beat in nodes.items()}, indent=1))
            return
        time.sleep(args.every)


if __name__ == '__main__':
    main()
