"""GPU check: the PithTrain RL objectives under context parallelism agree with cp_size 1.

Run once per layout on a small dense Qwen3.5 config, then compare the two JSON records:
    torchrun --nproc-per-node 1 pithtrain_cp_equivalence.py --cp 1 --out a.json --model <config dir>
    torchrun --nproc-per-node 2 pithtrain_cp_equivalence.py --cp 2 --out b.json --model <config dir>
    python pithtrain_cp_equivalence.py --compare a.json b.json

Weights are filled from a generator seeded by parameter name, so both launches hold the same model
whatever the sharding. Each launch records the no-grad replay log-probs of one sample's response
(through slime's get_microbatches and make_log_prob_objective, assembled over the cp group as the
actor does), the policy objective's summed metrics over the cp group, and every parameter's full
gradient after one step of make_policy_objective. cp_size 1 uses slime's chunked log-softmax and
cp_size > 1 PithTrain's fused log_prob kernel, so the comparison also covers that swap.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser()
parser.add_argument('--cp', type=int)
parser.add_argument('--model', type=Path)
parser.add_argument('--out', type=Path)
parser.add_argument('--length', type=int, default=301)
parser.add_argument('--response', type=int, default=201)
parser.add_argument('--clip', type=float, default=1e6,
                    help='PPO clip range; the default never clips, so near-boundary tokens cannot flip between layouts')
parser.add_argument('--fused-cp1', action='store_true',
                    help='At cp_size 1, route through the fused log_prob path too (isolates the kernel swap)')
parser.add_argument('--lm-head-scale', type=float, default=1.0,
                    help='Scale the LM head so the distribution is peaked and a misaligned target shows up as nats')
parser.add_argument('--compare', nargs=2, type=Path)
args = parser.parse_args()

if args.compare:
    a, b = (json.loads(p.read_text()) for p in args.compare)
    import math
    lp_a, lp_b = a['log_probs'], b['log_probs']
    diffs = [abs(x - y) for x, y in zip(lp_a, lp_b, strict=True)]
    report = {'log_prob_max_abs_diff': max(diffs), 'log_prob_mean_abs_diff': sum(diffs) / len(diffs),
              'argmax_agreement': sum(x == y for x, y in zip(a['argmax'], b['argmax'], strict=True)) / len(a['argmax'])}
    for key in a['metrics']:
        x, y = a['metrics'][key], b['metrics'][key]
        report[f'metric_{key}_rel'] = abs(x - y) / max(abs(x), 1e-12)
    # Per parameter: the gradient norm and its projection on a name-seeded random direction.
    norms_a = [a['grads'][k][0] for k in sorted(a['grads'])]
    norms_b = [b['grads'][k][0] for k in sorted(a['grads'])]
    proj_a = [a['grads'][k][1] for k in sorted(a['grads'])]
    proj_b = [b['grads'][k][1] for k in sorted(a['grads'])]
    worst = min(1 - abs(x - y) / max(x, 1e-12) for x, y in zip(norms_a, norms_b, strict=True))
    cosine = (sum(x * y for x, y in zip(proj_a, proj_b)) /
              math.sqrt(sum(x * x for x in proj_a) * sum(y * y for y in proj_b)))
    report['grad_norm_worst_agreement'] = worst
    report['grad_projection_cosine'] = cosine
    ok = (report['log_prob_max_abs_diff'] < 0.05 and report['log_prob_mean_abs_diff'] < 5e-3
          and all(v < 2e-2 for k, v in report.items() if k.startswith('metric_') and 'clipfrac' not in k)
          and worst > 0.98 and cosine > 0.999)
    report['status'] = 'passed' if ok else 'failed'
    print(json.dumps(report, indent=1))
    sys.exit(0 if ok else 1)

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, distribute_tensor

from pithtrain.contexts import distributed, training
from pithtrain.modules.distributed import DistributedCfg, setup_distributed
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
t.model = args.model
t.sequence_length = 512
t.micro_batch_size = 1
t.global_batch_size = distributed.dp_size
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

# Same weights in every launch: a full tensor per parameter from a name-seeded generator, sharded.
with torch.no_grad():
    for name, param in model.named_parameters():
        seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
        g = torch.Generator(device='cuda').manual_seed(seed)
        full_shape = param.full_tensor().shape if isinstance(param, DTensor) else param.shape
        if name.endswith('A_log'):
            full = torch.rand(full_shape, generator=g, device='cuda') * 2.0
        elif 'norm' in name and param.dim() == 1:
            full = 1.0 + 0.05 * torch.randn(full_shape, generator=g, device='cuda')
        else:
            full = 0.02 * torch.randn(full_shape, generator=g, device='cuda')
            if 'lm_head' in name:
                full = full * args.lm_head_scale
        full = full.to(param.dtype)
        if isinstance(param, DTensor):
            param.to_local().copy_(distribute_tensor(full, param.device_mesh, param.placements).to_local())
        else:
            param.copy_(full)

g = torch.Generator().manual_seed(7)
vocab = 64
tokens = torch.randint(1, vocab, (args.length,), generator=g)
mask = (torch.rand(args.response, generator=g) > 0.15).int()
rollout_data = {
    'tokens': [tokens.cuda()], 'total_lengths': [args.length], 'response_lengths': [args.response],
    'loss_masks': [mask.cuda()], 'advantages': [torch.randn(args.response, generator=g).cuda()],
}
slime_args = argparse.Namespace(
    pithtrain=cfg, rollout_temperature=1.0, log_probs_chunk_size=64, entropy_coef=0.0,
    use_rollout_logprobs=True, eps_clip=args.clip, eps_clip_high=args.clip, eps_clip_c=None, calculate_per_token_loss=False)
import dataclasses


def batches():
    mbs = get_microbatches(slime_args, rollout_data, [[0]], torch.device('cuda'))
    if args.cp == 1 and args.fused_cp1:
        for mb in mbs:
            inputs = mb.objective_inputs
            (start, length), = inputs.response_spans
            mb.objective_inputs = dataclasses.replace(
                inputs, response_positions=torch.arange(start, start + length, device='cuda'),
                response_token_index=torch.arange(length, device='cuda'))
    return mbs


groups = [dist.new_group([r]) for r in range(dist.get_world_size())]
own = groups[dist.get_rank()]

# Replay, assembled over the cp group as the actor does.
microbatches = batches()
model.eval()
argmax_holder = []


def argmax_objective(model_outputs, objective_inputs):
    # The predicted token at each response position: in a peaked model it agrees between layouts
    # wherever positions line up, whatever the bf16 noise, and almost nowhere if they do not.
    (logits,) = model_outputs
    rows = logits.squeeze(0)
    if objective_inputs.response_positions is not None:
        rows = rows[objective_inputs.response_positions]
    else:
        (start, length), = objective_inputs.response_spans
        rows = rows[start:start + length]
    argmax_holder.append(rows.argmax(-1))
    return make_log_prob_objective(slime_args, own)(model_outputs, objective_inputs)


with torch.no_grad():
    (values,) = run_microbatches(model, microbatches, argmax_objective, train=False)
(argmax,) = argmax_holder
if args.cp > 1:
    full_argmax = torch.zeros(args.response, dtype=torch.long, device='cuda')
    full_argmax[microbatches[0].objective_inputs.response_token_index] = argmax
    dist.all_reduce(full_argmax, group=distributed.cp_group)
    argmax = full_argmax
if args.cp > 1:
    full = torch.zeros(args.response, device='cuda')
    full[microbatches[0].objective_inputs.response_token_index] = values.float()
    dist.all_reduce(full, group=distributed.cp_group)
    replay = full
else:
    replay = values.float()
# Behavior log-probs a little off the replay, so the PPO ratio and clipping are exercised.
rollout_data['rollout_log_probs'] = [(replay + 0.1 * torch.randn(args.response, generator=g).cuda()).clamp(max=0)]

microbatches = batches()
model.train()
(metrics,) = run_microbatches(model, microbatches, make_policy_objective(slime_args, own, args.cp), train=True)
keys = sorted(metrics)
summed = torch.stack([metrics[k].float() for k in keys])
dist.all_reduce(summed, group=distributed.cp_group)
grads = {}
for name, param in model.named_parameters():
    if param.grad is None:
        continue
    grad = param.grad.full_tensor() if isinstance(param.grad, DTensor) else param.grad
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    direction = torch.randn(grad.shape, generator=torch.Generator(device='cuda').manual_seed(seed), device='cuda')
    grads[name] = (grad.float().norm().item(), (grad.float() * direction).sum().item())
if dist.get_rank() == 0:
    record = {'cp': args.cp, 'log_probs': replay.tolist(), 'argmax': argmax.tolist(),
              'metrics': {k: v.item() for k, v in zip(keys, summed, strict=True)}, 'grads': grads}
    args.out.write_text(json.dumps(record))
    print(json.dumps({'cp': args.cp, 'metrics': record['metrics'], 'num_grads': len(grads)}), flush=True)
dist.barrier()
