"""The driver's side of the check that the engines hold the trainer's weights (--engine-weight-check-path, with
TIRX_CHECK_ENGINE_WEIGHTS=1, launch_trial.py's default; slime/backends/pithtrain_utils/engine_weight_check.py compares).

Every sync leaves engine-weights/v<version>.json in the run's output: what was compared, by name what did not match,
how often the weights were sent, and the seconds it took. When the second transfer does not match either, the engines
stay paused, the weights are saved as at a held batch (alignment_hold.WeightSaver) and the run stops cleanly.

This holds for an engine that is alive but failing or stuck. When the server process dies, actor_watch.py interrupts
the driver within seconds, also during such a save: the run ends with its last checkpoint and nothing newer."""
import os
from pathlib import Path

from .alignment_hold import STOPPED, WeightSaver, write


def log(args, rollout_id, report):
    if rollout_id >= 0 and (getattr(args, 'use_wandb', False) or getattr(args, 'use_tensorboard', False)):
        from slime.observability import logging_utils
        from slime.observability.metric_utils import compute_rollout_step
        logging_utils.log(args, {
            **{f'rollout/engine_weights/{key}': float(report[key]) for key in (
                'ok', 'attempts', 'compared', 'engine_seconds', 'trainer_seconds', 'sync_seconds')},
            'rollout/step': compute_rollout_step(args, rollout_id)}, step_key='rollout/step')


def settle(args, rollout_id, report, *, save_weights):
    """True: go on. False: the run ends here. rollout_id: the last one trained, before the first one at the start."""
    output = Path(os.environ['TIRX_RL_OUTPUT'])
    directory = output / 'engine-weights'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'v{report["weight_version"]}.json'
    write(path, {**report, 'rollout_id': rollout_id})
    if report['ok']:
        again = '' if report['attempts'] == 1 else f' at the second attempt; the first: {"; ".join(report["first_failures"])}'
        log(args, rollout_id, report)
        print(f'Engine weights v{report["weight_version"]}: {report["compared"]} tensors equal{again}', flush=True)
        return True
    print(f'STOP: the engines do not hold weights v{report["weight_version"]}: {"; ".join(report["failures"])}. '
          'Saving the weights.', flush=True)
    weights = WeightSaver(args, output, rollout_id + 1, save_weights).save()
    write(output / STOPPED, {'cause': 'the engines do not hold the trainer\'s weights', 'state': 'stopped',
                             'rollout_id': rollout_id, 'failures': report['failures'], 'weights': weights,
                             'report': str(path)})
    try:  # after the save, and no reason for the driver not to record the stop
        log(args, rollout_id, report)
    except Exception as error:
        print('The failed weight check was not logged:', repr(error), flush=True)
    return False
