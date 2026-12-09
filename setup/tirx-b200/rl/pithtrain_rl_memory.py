"""Peak memory and time of the PithTrain RL step for Qwen3.8-27B at pp1 x cp8 (one node).

Random weights (memory and time do not depend on them). --samples sequences of --length tokens
(response --response tokens each), one per micro-batch as context parallelism requires, run
through slime's own path: get_microbatches, the no-grad replay with make_log_prob_objective (the
guard's input), then one training step with make_policy_objective (fused log_prob under context
parallelism) and the AdamW step. Rank 0 writes <out> with per-phase peaks over ranks.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', type=Path, required=True, help='Config source only')
parser.add_argument('--cp', type=int, default=8)
parser.add_argument('--samples', type=int, default=4)
parser.add_argument('--length', type=int, default=32760)
parser.add_argument('--response', type=int, default=16000)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()

from pithtrain.contexts import distributed, training
from pithtrain.modules.distributed import DistributedCfg, setup_distributed
from pithtrain.modules.optimizer import clip_grad_norm
from pithtrain.modules.training import TrainingCfg, make_adamw_optimizer, make_constant_scheduler, setup_training

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from slime.backends.pithtrain_utils.data import get_microbatches  # noqa: E402
from slime.backends.pithtrain_utils.loss import make_log_prob_objective, make_policy_objective  # noqa: E402
from slime.backends.pithtrain_utils.step import run_microbatches  # noqa: E402
from examples.tirx_agent.pithtrain_config import prepare  # noqa: E402

cfg = SimpleNamespace(distributed=DistributedCfg(), training=TrainingCfg())
cfg.distributed.pipeline_parallel_size = 1
cfg.distributed.context_parallel_size = args.cp
setup_distributed(cfg)
t = cfg.training
t.model = args.checkpoint
t.sequence_length = 32768
t.micro_batch_size = 1
t.global_batch_size = args.samples * distributed.dp_size
t.max_steps = 2
t.lr = 1e-6
t.optimizer = make_adamw_optimizer
t.scheduler = make_constant_scheduler
# The dense model is built whole, sharded by the RL recipe's prepare, and left uninitialized:
# the weights are set below or do not matter for what is measured.
t.prepare = prepare
t.hf_import_path = Path(t.model)
with torch.device('cuda'):
    setup_training(cfg)
model = training.model
setup_gib = torch.cuda.memory_allocated() / 2**30

g = torch.Generator().manual_seed(dist.get_rank() // args.cp)  # same samples on every cp rank
vocab = 248000
rollout = {'tokens': [], 'total_lengths': [], 'response_lengths': [], 'loss_masks': [], 'advantages': []}
for _ in range(args.samples):
    rollout['tokens'].append(torch.randint(1, vocab, (args.length,), generator=g).cuda())
    rollout['total_lengths'].append(args.length)
    rollout['response_lengths'].append(args.response)
    rollout['loss_masks'].append((torch.rand(args.response, generator=g) > 0.5).int().cuda())
    rollout['advantages'].append(torch.randn(args.response, generator=g).cuda())
slime_args = argparse.Namespace(
    pithtrain=cfg, rollout_temperature=1.0, log_probs_chunk_size=128, entropy_coef=0.0,
    use_rollout_logprobs=True, eps_clip=0.2, eps_clip_high=0.2, eps_clip_c=None, calculate_per_token_loss=False)
own = [dist.new_group([r]) for r in range(dist.get_world_size())][dist.get_rank()]
indices = [[i] for i in range(args.samples)]
record = {'cp': args.cp, 'samples': args.samples, 'length': args.length, 'response': args.response,
          'setup_gib_rank0': setup_gib}


def phase(name, fn):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    retries = torch.cuda.memory_stats().get('num_alloc_retries', 0)
    start = time.monotonic()
    out = fn()
    torch.cuda.synchronize()
    stats = torch.tensor([torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30,
                          time.monotonic() - start,
                          torch.cuda.memory_stats().get('num_alloc_retries', 0) - retries], device='cuda')
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    record[name] = {'peak_gib': stats[0].item(), 'reserved_gib': stats[1].item(), 'seconds': stats[2].item(),
                    'alloc_retries': int(stats[3].item())}
    if dist.get_rank() == 0:
        print(name, record[name], flush=True)
    return out


def replay():
    mbs = get_microbatches(slime_args, rollout, indices, torch.device('cuda'))
    model.eval()
    with torch.no_grad():
        outs = run_microbatches(model, mbs, make_log_prob_objective(slime_args, own), train=False)
    logps = []
    for (i,), mb, values in zip(indices, mbs, outs):
        full = torch.zeros(args.response, device='cuda')
        full[mb.objective_inputs.response_token_index] = values.float()
        dist.all_reduce(full, group=distributed.cp_group)
        logps.append(full)
    return logps


def train():
    mbs = get_microbatches(slime_args, rollout, indices, torch.device('cuda'))
    model.train()
    run_microbatches(model, mbs, make_policy_objective(slime_args, own, args.cp), train=True)
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(1.0 / args.samples)
    norm = clip_grad_norm(model, 1.0)
    for optimizer, scheduler in zip(training.optimizers, training.schedulers, strict=True):
        optimizer.step(); optimizer.zero_grad(set_to_none=True); scheduler.step()
    return norm


try:
    logps = phase('replay', replay)
    rollout['rollout_log_probs'] = [lp.clamp(max=0) for lp in logps]
    norm = phase('train_step', train)
    record['grad_norm'] = float(norm)
    phase('train_step_2', train)
    record['status'] = 'ok'
except torch.OutOfMemoryError as error:
    record['status'] = 'oom'
    record['error'] = str(error)[:300]
    print('OutOfMemoryError', record, flush=True)
    import os
    if dist.get_rank() == 0:
        args.out.write_text(json.dumps(record, indent=1))
    os._exit(2)
if dist.get_rank() == 0:
    args.out.write_text(json.dumps(record, indent=1))
    print(json.dumps(record), flush=True)
dist.barrier()
