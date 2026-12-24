"""Load a training run's final checkpoint back and compare it with the step-0 weights it started from.

One rank per trainer GPU, after the run's own processes have stopped (cluster_one_step_pithtrain.sh,
TIRX_VERIFY_CHECKPOINT=1). The model, the optimizer and the scheduler are built as the trainer builds them
(pithtrain_config.make_cfg) and filled by pithtrain_utils/checkpoint.py, the loader a resumed run uses. Then:
  - every weight is finite, and none stayed as it was before the load (NaN);
  - no weight moved from step 0 by more than the run's Adam updates can move it, so none is another weight's data;
  - some weights did move, unless every update was skipped;
  - every optimizer state counts the run's updates, its moments are finite, and the schedule is at the saved step.
usage: torchrun ... check_saved_checkpoint.py --checkpoint <root> --step0 <root> --driver-result <json> --output <json>
"""
import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def compare(reference, loaded, lr, updates):
    """(problems, largest move, number of moved values) of one weight. An Adam update with betas (0.9, 0.98) moves a
    value by at most about its learning rate; twice that, and float32 rounding, is the bound."""
    import torch

    if not torch.isfinite(loaded).all():
        return ['not finite'], float('nan'), 0
    if loaded.numel() == 0:
        return [], 0., 0
    move = (loaded.float() - reference.float()).abs()
    bound = 2 * lr * updates + 1e-6 * reference.float().abs()
    return ['moved too far'] if (move > bound).any() else [], move.max().item(), int((move > 0).sum())


def main():
    parser = argparse.ArgumentParser()
    for name in ('checkpoint', 'step0', 'driver-result', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor
    from pithtrain.contexts import distributed, training, logging as pith_logging
    from pithtrain.modules.checkpoint import find_checkpoint
    from pithtrain.modules.distributed import setup_distributed
    from pithtrain.modules.training import setup_training
    from examples.tirx_agent.pithtrain_config import make_cfg
    from slime.backends.pithtrain_utils.checkpoint import load_checkpoint

    logging.basicConfig(level=logging.INFO)
    pith_logging.stdout = logging.getLogger('verify-checkpoint')
    started = time.monotonic()
    driver = json.loads(args.driver_result.read_text())
    updates = driver['optimizer_updates_completed']
    # A run that stopped at a held batch saved an earlier step than its last.
    step = driver.get('checkpoint_step', driver['optimizer_updates_requested'])
    cfg = make_cfg()
    setup_distributed(cfg)
    model_path = Path(os.environ['TIRX_HF_CHECKPOINT'])
    cfg.training.model = cfg.training.hf_import_path = model_path  # hf_import_path: skip the random initialization
    cfg.training.micro_batch_size, cfg.training.global_batch_size = 1, distributed.dp_size
    cfg.training.max_steps = step
    with torch.device('cuda'):
        setup_training(cfg)

    def local(tensor):
        return tensor.to_local() if isinstance(tensor, DTensor) else tensor

    def load(root, at):
        with torch.no_grad():
            for parameter in training.model.parameters():
                local(parameter).fill_(float('nan'))
        load_checkpoint(root, at)

    problems = []
    newest = find_checkpoint(args.checkpoint)
    if newest != step:
        raise RuntimeError(f'The newest checkpoint under {args.checkpoint} is of step {newest}, not {step}')
    load(args.step0, find_checkpoint(args.step0))
    reference = {name: local(p).detach().clone() for name, p in training.model.named_parameters()}
    load(args.checkpoint, step)
    largest, moved, values = 0., 0, 0
    for name, parameter in training.model.named_parameters():
        found, move, count = compare(reference[name], local(parameter).detach(), cfg.training.lr, updates)
        problems += [f'{name}: {problem}' for problem in found]
        largest, moved, values = max(largest, move), moved + count, values + local(parameter).numel()
    states = 0
    for optimizer in training.optimizers:
        for parameter in (p for group in optimizer.param_groups for p in group['params']):
            state = optimizer.state.get(parameter)
            if not state:
                problems.append('a parameter has no optimizer state')
                continue
            states += 1
            if int(state['step']) != updates:
                problems.append(f'an optimizer state is at step {int(state["step"])}, not {updates}')
            if not all(torch.isfinite(local(state[key])).all() for key in ('exp_avg', 'exp_avg_sq')):
                problems.append('an optimizer moment is not finite')
    problems += [f'a schedule is at step {scheduler.last_epoch}, not {step}'
                 for scheduler in training.schedulers if scheduler.last_epoch != step]
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, {'problems': problems[:20], 'problem_count': len(problems), 'largest_move': largest,
                                      'moved': moved, 'values': values, 'optimizer_states': states})
    if updates and not sum(rank['moved'] for rank in gathered):
        gathered[0]['problems'].append('no weight moved')
        gathered[0]['problem_count'] += 1
    failed = any(rank['problem_count'] for rank in gathered)
    if dist.get_rank() == 0:
        report = {'status': 'failed' if failed else 'passed', 'step': step, 'updates': updates,
                  'elapsed_seconds': round(time.monotonic() - started, 1), 'ranks': gathered}
        args.output.write_text(json.dumps(report, indent=2))
        print('Checkpoint check:', json.dumps(report), flush=True)
    dist.barrier()  # setup_distributed destroys the process group at exit
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
