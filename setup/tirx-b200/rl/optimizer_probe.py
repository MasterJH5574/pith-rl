"""Construct the real PP=4 optimizer without rollouts, backward or optimizer steps."""
import json
import hashlib
import os
from pathlib import Path
import pickle
import random
import resource
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

from slime.utils.arguments import parse_args
from slime.backends.megatron_utils.initialize import init
from slime.backends.megatron_utils.model import initialize_model_and_optimizer


def main():
    phase = 'construct'
    for candidate in ('save', 'restore'):
        flag = '--recovery-' + candidate
        if flag in sys.argv:
            if phase != 'construct':
                raise ValueError('Select one initial-checkpoint recovery phase')
            phase = candidate
            sys.argv.remove(flag)
    args = parse_args()
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    if (world, args.pipeline_model_parallel_size, args.tensor_model_parallel_size,
            args.context_parallel_size) != (4, 4, 1, 1):
        raise ValueError('Optimizer probe requires four ranks, PP=4, TP=CP=1')
    if not args.optimizer_cpu_offload or args.optimizer_offload_fraction != 1:
        raise ValueError('Require full CPU optimizer offload')
    if args.num_rollout != 1:
        raise ValueError('Use the real one-update configuration to construct its optimizer')
    output = Path(os.environ['TIRX_RL_OUTPUT'])
    output.mkdir(parents=True, exist_ok=True)
    suffix = '' if phase == 'construct' else '-' + phase
    path = output / f'optimizer-probe{suffix}-rank-{rank}.json'
    report = {'status': 'starting', 'rank': rank, 'optimizer_steps': 0,
              'phase': phase,
              'purpose': 'initial optimizer/checkpoint validation; no rollout, backward or update'}
    path.write_text(json.dumps(report, indent=2) + '\n')
    started = time.monotonic()
    try:
        if phase != 'construct' and (args.async_save or args.no_save_optim or args.no_save_rng):
            raise ValueError('Recovery requires synchronous full-state save')
        if phase == 'restore' and (args.no_load_optim or args.no_load_rng or args.finetune):
            raise ValueError('Recovery requires full-state restore from the saved checkpoint')
        torch.cuda.set_device(local_rank)
        args.rank, args.local_rank, args.world_size = rank, local_rank, world
        dist.init_process_group('nccl', rank=rank, world_size=world,
                                device_id=torch.device('cuda', local_rank))
        init(args)
        models, optimizer, scheduler, iteration = initialize_model_and_optimizer(args, 'actor')
        if optimizer is None or scheduler is None or iteration != 0:
            raise ValueError('Expected an initialized optimizer at the original checkpoint')
        if phase != 'construct':
            if phase == 'save':
                # Make saved RNG state differ from a fresh seeded startup so
                # equality on restore demonstrates loading, not just reseeding.
                random.random()
                np.random.random()
                torch.rand(17)
                torch.rand(17, device='cuda')
                report['rng_advanced_before_save'] = True
            digest = hashlib.sha256()
            for model_index, model in enumerate(models):
                for name, param in model.named_parameters():
                    digest.update(f'{model_index}:{name}:{param.dtype}:{tuple(param.shape)}'.encode())
                    flat = param.detach().reshape(-1)
                    # Bounded transfers avoid duplicating the full model in RAM.
                    for chunk in flat.split(2**20):
                        digest.update(chunk.view(torch.uint8).cpu().numpy().tobytes())
            report['parameter_sha256'] = digest.hexdigest()
            report['scheduler'] = scheduler.state_dict()
            rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().numpy().tobytes(),
                   torch.cuda.get_rng_state().cpu().numpy().tobytes())
            report['rng_sha256'] = hashlib.sha256(pickle.dumps(rng)).hexdigest()
            if phase == 'save':
                from slime.backends.megatron_utils.model import save
                report.update(stage='saving_initial_checkpoint',
                    host_rss_before_save_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                path.write_text(json.dumps(report, indent=2) + '\n')
                save(0, models, optimizer, scheduler)
                dist.barrier()
            else:
                saved = json.loads((output / f'optimizer-probe-save-rank-{rank}.json').read_text())
                if saved['status'] != 'passed':
                    raise ValueError('Initial save did not complete on this rank')
                if not saved.get('rng_advanced_before_save'):
                    raise ValueError('Recovery requires deliberately advanced saved RNG state')
                for key in ('parameter_sha256', 'scheduler', 'rng_sha256'):
                    if json.loads(json.dumps(report[key])) != saved[key]:
                        raise ValueError('Fresh-process checkpoint restore differs: ' + key)
                report['fresh_process_restore_verified'] = True
        report.update(loaded_iteration=iteration, optimizer_type=type(optimizer).__name__,
            parameters=sum(p.numel() for model in models for p in model.parameters()),
            optimizer_parameter_devices={}, optimizer_state_bytes={})
        # Inspect actual tensors without saving/copying a second checkpoint.
        # Lazy Adam moments may not exist until the first real step; report that
        # explicitly instead of treating construction as full-step memory proof.
        state = optimizer.state_dict()
        seen = set()
        def visit(value):
            if isinstance(value, torch.Tensor):
                identity = (str(value.device), value.data_ptr())
                if identity not in seen:
                    seen.add(identity)
                    key = str(value.device)
                    report['optimizer_state_bytes'][key] = report['optimizer_state_bytes'].get(key, 0) + value.numel() * value.element_size()
            elif isinstance(value, dict):
                for item in value.values(): visit(item)
            elif isinstance(value, (list, tuple)):
                for item in value: visit(item)
        visit(state)
        # DistributedOptimizer.state_dict() intentionally omits parameter
        # states. Inspect the underlying optimizer too; an empty metadata dict
        # alone is not evidence that moments are absent.
        for component in getattr(optimizer, 'chained_optimizers', [optimizer]):
            visit(component.optimizer.state)
        for group in optimizer.param_groups:
            for param in group['params']:
                key = str(param.device)
                report['optimizer_parameter_devices'][key] = report['optimizer_parameter_devices'].get(key, 0) + param.numel()
        report.update(status='passed', peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            peak_host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitation='No optimizer step; lazy moment allocation and step peak remain unmeasured')
        dist.barrier()
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        path.write_text(json.dumps(report, indent=2) + '\n')
        if dist.is_initialized(): dist.destroy_process_group()


if __name__ == '__main__':
    main()
