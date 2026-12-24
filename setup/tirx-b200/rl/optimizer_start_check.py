"""One optimizer update on the starting checkpoint, saved: does the run's Adam start at step 0 on the real model?

One rank per trainer GPU (optimizer_start_check.sh). The model, optimizer and schedule are the trainer's
(pithtrain_config.make_cfg), loaded and saved through slime/backends/pithtrain_utils/checkpoint.py as the actor does.
The gradients are a constant, not a batch's, so that Adam's first update has to move every weight by the learning
rate; as its second it would move them by 0.74 of it. check_saved_checkpoint.py then loads the result back.
usage: torchrun ... optimizer_start_check.py --step0 <root> --checkpoint <root> --driver-result <json> --output <json>
"""
import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main():
    parser = argparse.ArgumentParser()
    for name in ('step0', 'checkpoint', 'driver-result', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor
    from pithtrain.contexts import distributed, training, logging as pith_logging
    from pithtrain.modules.distributed import setup_distributed
    from pithtrain.modules.training import setup_training
    from examples.tirx_agent.pithtrain_config import make_cfg
    from slime.backends.pithtrain_utils.checkpoint import load_checkpoint, save_checkpoint

    logging.basicConfig(level=logging.INFO)
    pith_logging.stdout = logging.getLogger('optimizer-start')
    started = time.monotonic()
    cfg = make_cfg()
    setup_distributed(cfg)
    cfg.training.model = cfg.training.hf_import_path = Path(os.environ['TIRX_HF_CHECKPOINT'])
    cfg.training.micro_batch_size, cfg.training.global_batch_size = 1, distributed.dp_size
    cfg.training.max_steps = 1
    with torch.device('cuda'):
        setup_training(cfg)

    def local(tensor):
        return tensor.to_local() if isinstance(tensor, DTensor) else tensor

    def steps():
        return sorted({int(state['step']) for optimizer in training.optimizers for state in optimizer.state.values()})

    load_checkpoint(args.step0, 0)
    after_load = {'optimizer_steps': steps(), 'schedule_steps': [s.last_epoch for s in training.schedulers]}
    loaded_at = time.monotonic()
    # float32 near zero resolves a move of 1e-6; a large weight does not, so only small ones are measured.
    before = {name: local(p).detach().clone() for name, p in training.model.named_parameters()}
    for parameter in training.model.parameters():
        parameter.grad = torch.full_like(parameter, 1e-3)
    for optimizer, scheduler in zip(training.optimizers, training.schedulers, strict=True):
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
    moves = [((before[name] - local(p).detach())[before[name].abs() < 0.1] / cfg.training.lr).double()
             for name, p in training.model.named_parameters()]
    moves = [move for move in moves if move.numel()]
    move = sum(m.sum().item() for m in moves) / sum(m.numel() for m in moves)
    after_update = {'optimizer_steps': steps(), 'schedule_steps': [s.last_epoch for s in training.schedulers],
                    'mean_move_in_learning_rates': move}
    del before, moves
    updated_at = time.monotonic()
    save_checkpoint(args.checkpoint, 1)
    ok = (after_load == {'optimizer_steps': [], 'schedule_steps': [0]} and after_update['optimizer_steps'] == [1]
          and after_update['schedule_steps'] == [1] and abs(move - 1) < 0.02)
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, {'ok': ok, 'after_load': after_load, 'after_update': after_update})
    ok = all(rank['ok'] for rank in gathered)
    if dist.get_rank() == 0:
        report = {'status': 'passed' if ok else 'failed', 'ranks': gathered,
                  'seconds': {'load': loaded_at - started, 'update': updated_at - loaded_at,
                              'save': time.monotonic() - updated_at}}
        args.output.write_text(json.dumps(report, indent=2))
        args.driver_result.write_text(json.dumps({'optimizer_updates_completed': 1, 'optimizer_updates_requested': 1}))
        print('Optimizer start:', json.dumps(report), flush=True)
    dist.barrier()
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
