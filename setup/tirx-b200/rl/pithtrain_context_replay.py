"""Replay diagnostic kernel contexts through BatchBuilder and frozen PithTrain (the PithTrain arm).

The counterpart of megatron_context_replay.py: the same capture validation, the same
strict alignment report per context and per episode (recorded) and the same batch alignment check. The
trainer log-probs come from the PithTrain backend's own path: slime's get_microbatches (one context
per packed micro-batch, no cross-context packing) and make_log_prob_objective, through a
forward-only DualPipeV step of the exact HF checkpoint at pp1, FSDP over the launched ranks.
Every rank replays the same contexts (FSDP gathers need all ranks in step); rank 0 writes the report.

Run with torchrun on 8 GPUs: FSDP keeps fp32 master parameters, so one GPU cannot hold 27B.
Inputs: TIRX_REPLAY_INPUT (contexts.json), TIRX_PITHTRAIN_REPLAY_OUTPUT (directory), --checkpoint.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from examples.tirx_agent.probability_alignment import POLICY, alignment_report  # noqa: E402


def validated_rows(manifest, checkpoint):
    """The capture checks of megatron_context_replay.py, unchanged."""
    from slime.utils.types import Sample

    if manifest['checkpoint'] != checkpoint or manifest.get('status') != 'passed':
        raise ValueError('Capture did not pass or checkpoint differs')
    rows = []
    for index, context in enumerate(manifest['contexts']):
        row = Sample(index=index, group_index=0, rollout_id=0, tokens=context['tokens'],
            response_length=context['response_length'], loss_mask=context['loss_mask'],
            rollout_log_probs=context['rollout_log_probs'], weight_versions=context['weight_versions'],
            reward=None, status=Sample.Status.TRUNCATED)
        row = Sample.from_dict(json.loads(json.dumps(row.to_dict())))
        row._validate_response_metadata_lengths()
        if set(row.weight_versions) != {'frozen-checkpoint-smoke'}:
            raise ValueError('Missing or mixed frozen policy provenance')
        if any(m not in (0, 1) for m in row.loss_mask):
            raise ValueError('Nonbinary action mask')
        if any(p != 0 for p, m in zip(row.rollout_log_probs, row.loss_mask, strict=True) if not m):
            raise ValueError('Observation tokens carry behavior probabilities')
        rows.append(row)
    return rows


def build_batch(rows, manifest):
    from slime.data.batch_builder import BatchBuilder

    batch = BatchBuilder(SimpleNamespace(custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None, reward_key=None,
        advantage_estimator='grpo', rewards_normalization=False)).convert(rows)
    if batch['tokens'] != [r.tokens for r in rows] or batch['loss_masks'] != [r.loss_mask for r in rows]:
        raise ValueError('BatchBuilder changed contexts or masks')
    if batch['rollout_log_probs'] != [r.rollout_log_probs for r in rows]:
        raise ValueError('BatchBuilder changed rollout probabilities')
    total = sum(sum(mask) for mask in batch['loss_masks'])
    if total != manifest['generated_tokens'] or batch['rollout_mask_sums'] != [total] * len(rows):
        raise ValueError('Episode-level action accounting changed')
    return batch, total


def rollout_data_for(batch, index, device):
    """The tensor form get_microbatches reads, for one context."""
    import torch

    tokens = torch.tensor(batch['tokens'][index], dtype=torch.long, device=device)
    return {'tokens': [tokens], 'total_lengths': [len(batch['tokens'][index])],
            'response_lengths': [batch['response_lengths'][index]],
            'loss_masks': [torch.tensor(batch['loss_masks'][index], dtype=torch.int, device=device)],
            'rollout_log_probs': [torch.tensor(batch['rollout_log_probs'][index], dtype=torch.float32, device=device)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--sequence-length', type=int, help='Default: context_tokens of TIRX_RL_CONFIG, else 32768')
    parser.add_argument('--log-probs-chunk-size', type=int, default=128)
    parser.add_argument('--cp', type=int, default=int(os.environ.get('TIRX_REPLAY_CP', '1')),
                        help='Context parallel size of the replay: the training layout (8 for pp1 x cp8)')
    args = parser.parse_args()
    if args.sequence_length is None:
        from examples.tirx_agent.async_steps import training_context
        config = os.environ.get('TIRX_RL_CONFIG')
        args.sequence_length = training_context(config) if config else 32768

    import torch
    import torch.distributed as dist
    import logging
    from pithtrain.contexts import distributed, training, logging as pith_logging
    from pithtrain.modules.distributed import DistributedCfg, setup_distributed
    from pithtrain.modules.hf_loader import load_hf_into_model
    from pithtrain.modules.training import TrainingCfg, make_adamw_optimizer, make_constant_scheduler, setup_training
    from slime.backends.pithtrain_utils.data import get_microbatches
    from slime.backends.pithtrain_utils.loss import make_log_prob_objective
    from slime.backends.pithtrain_utils.step import run_microbatches
    from examples.tirx_agent.pithtrain_config import prepare

    source = Path(os.environ['TIRX_REPLAY_INPUT'])
    output = Path(os.environ['TIRX_PITHTRAIN_REPLAY_OUTPUT']) / 'trainer'
    output.mkdir(parents=True, exist_ok=True)
    rank0 = int(os.environ.get('RANK', '0')) == 0
    report = {'status': 'starting', 'stage': 'context_validation', 'optimizer_updates': 0,
              'trainer': 'pithtrain', 'layout': None, 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'alignment_policy': POLICY.copy(), 'contexts': []}
    started = time.monotonic()

    def save():
        if rank0:
            (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')

    save()
    try:
        manifest = json.loads(source.read_text())
        rows = validated_rows(manifest, args.checkpoint)
        report.update(coverage_complete=True, checkpoint=args.checkpoint,
            capture_deterministic_inference=manifest.get('deterministic_inference', False),
            capture_disable_radix_cache=manifest.get('disable_radix_cache', False),
            capture_cuda_graph=manifest.get('cuda_graph', False),
            capture_tp_size=manifest.get('tp_size', 1),
            capture_infrastructure_error=manifest.get('infrastructure_error'),
            capture_episode_interrupted=manifest.get('episode_interrupted', False),
            capture_sglang_version=manifest.get('sglang_version'))
        batch, total = build_batch(rows, manifest)
        if rank0:
            (output / 'batch.json').write_text(json.dumps(batch, indent=2))

        report['stage'] = 'checkpoint_load'; save()
        logging.basicConfig(level=logging.INFO)
        pith_logging.stdout = logging.getLogger('pithtrain-context-replay')
        cfg = SimpleNamespace(distributed=DistributedCfg(), training=TrainingCfg())
        cfg.distributed.pipeline_parallel_size = 1
        cfg.distributed.context_parallel_size = args.cp
        setup_distributed(cfg)
        t = cfg.training
        t.model = Path(args.checkpoint)
        t.sequence_length = args.sequence_length
        t.micro_batch_size = 1
        t.global_batch_size = distributed.dp_size
        t.max_steps = 1
        t.lr = 0.0
        t.optimizer = make_adamw_optimizer
        t.scheduler = make_constant_scheduler
        # The dense model is built whole and sharded by the RL recipe's prepare; the HF load fills it.
        t.prepare = prepare
        t.hf_import_path = Path(args.checkpoint)
        with torch.device('cuda'):
            setup_training(cfg)
        load_hf_into_model(Path(args.checkpoint), training.model)
        report['layout'] = {'pp': distributed.pp_size, 'cp': distributed.cp_size, 'fsdp': dist.get_world_size(),
                            'packing': 'one context per micro-batch; cu_seqlens as in training'}
        own = dist.new_group([dist.get_rank()]) if dist.get_world_size() > 1 else dist.group.WORLD
        replay_args = SimpleNamespace(rollout_temperature=1.0, log_probs_chunk_size=args.log_probs_chunk_size,
            pithtrain=SimpleNamespace(training=SimpleNamespace(sequence_length=args.sequence_length)))
        objective = make_log_prob_objective(replay_args, own)
        training.model.eval()
        episode_trainer, episode_behavior, per_context = [], [], []
        for index, context in enumerate(manifest['contexts']):
            report.update(stage='probability_replay', current_context=index); save()
            microbatches = get_microbatches(replay_args, rollout_data_for(batch, index, distributed.device),
                                            [[0]], distributed.device)
            with torch.no_grad():
                outputs = run_microbatches(training.model, microbatches, objective, train=False)
            replay = outputs[0].float()
            if distributed.cp_size > 1:
                # Each rank scored the response tokens its zigzag blocks hold; assemble as the actor does.
                full = torch.zeros(len(batch['rollout_log_probs'][index]), device=replay.device)
                full[microbatches[0].objective_inputs.response_token_index] = replay
                dist.all_reduce(full, group=distributed.cp_group)
                replay = full
            if not rank0:
                continue
            original = torch.tensor(batch['rollout_log_probs'][index], device=replay.device)
            mask = torch.tensor(batch['loss_masks'][index], device=replay.device, dtype=torch.bool)
            if replay.shape != original.shape or not torch.isfinite(replay).all():
                raise ValueError('Invalid replay shape or probabilities')
            ratios = (replay[mask] - original[mask]).exp()
            outside = (ratios < .8) | (ratios > 1.2) | ~torch.isfinite(ratios)
            action_trainer, action_behavior = replay[mask].tolist(), original[mask].tolist()
            alignment = alignment_report(action_trainer, action_behavior)
            per_context.append((replay.cpu(), original.cpu(), mask.cpu().int()))
            episode_trainer.extend(action_trainer)
            episode_behavior.extend(action_behavior)
            evidence = {'trainer_logprobs': replay.tolist(), 'action_ratios': ratios.tolist(),
                'alignment': alignment, 'response_length': len(replay), 'kind': context['kind'],
                'action_tokens': mask.sum().item(), 'masked_tokens': (~mask).sum().item(),
                'ratio_min': ratios.min().item(), 'ratio_max': ratios.max().item(),
                'outside_0_8_to_1_2': outside.sum().item()}
            (output / f'context-{index}.json').write_text(json.dumps(evidence, indent=2))
            report['contexts'].append({k: v for k, v in evidence.items() if k not in ('trainer_logprobs', 'action_ratios')})
            save()
        if rank0:
            report['episode_alignment'] = alignment_report(episode_trainer, episode_behavior)
            failed = (any(c['alignment']['status'] != 'within_budget' for c in report['contexts'])
                      or report['episode_alignment']['status'] != 'within_budget')
            # The batch alignment check admits, as in the guard; the strict budget stays recorded.
            from examples.tirx_agent.one_step import batch_alignment_decision
            trainer_lp, behavior_lp, masks = zip(*per_context)
            verdict = batch_alignment_decision({'rollout_ids': [0] * len(per_context),
                'log_probs': list(trainer_lp), 'rollout_log_probs': list(behavior_lp), 'loss_masks': list(masks)})
            report.update(strict_budget_failed=failed, batch_alignment=verdict)
            failed = verdict['status'] != 'within_budget'
            if failed:
                raise ValueError('Frozen probability mismatch: retained per-token evidence; do not train')
            report.update(status='passed', stage='complete', generated_tokens=total)
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        save()


if __name__ == '__main__':
    main()
