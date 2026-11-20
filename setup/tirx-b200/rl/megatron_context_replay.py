"""Replay diagnostic kernel contexts through BatchBuilder and frozen Megatron."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
from megatron.core.enums import ModelType
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.training.training import get_model

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools'))
from convert_hf_to_torch_dist import get_args
from slime.backends.megatron_utils.initialize import init
from slime.backends.megatron_utils.model_provider import get_model_provider_func
from slime.backends.megatron_utils.hf_to_megatron import load_hf_weights
from slime.backends.megatron_utils.loss import get_log_probs_and_entropy
from examples.tirx_agent.generate import policy_versions, validate_sampling
from examples.tirx_agent.probability_alignment import POLICY, alignment_report


def main():
    from slime.utils.types import Sample
    from slime.data.batch_builder import BatchBuilder

    args = get_args()
    source = Path(os.environ['TIRX_REPLAY_INPUT'])
    output = Path(os.environ['TIRX_MEGATRON_SMOKE_OUTPUT']) / 'trainer'
    output.mkdir(parents=True, exist_ok=True)
    report = {'status': 'starting', 'stage': 'context_validation', 'optimizer_updates': 0,
              'qwen_gdn_backend': getattr(args, 'qwen_gdn_backend', 'fla'),
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'alignment_policy': POLICY.copy(), 'contexts': []}
    started = time.monotonic()
    def save():
        (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    save()
    try:
        manifest = json.loads(source.read_text())
        coverage_complete = manifest.get('status') == 'passed'
        report['coverage_complete'] = coverage_complete
        if manifest['checkpoint'] != args.hf_checkpoint or not coverage_complete:
            raise ValueError('Capture did not pass or checkpoint differs')
        report.update(checkpoint=args.hf_checkpoint,
            capture_deterministic_inference=manifest.get('deterministic_inference', False),
            capture_disable_radix_cache=manifest.get('disable_radix_cache', False),
            capture_cuda_graph=manifest.get('cuda_graph', False),
            capture_tp_size=manifest.get('tp_size', 1),
            capture_infrastructure_error=manifest.get('infrastructure_error'),
            capture_episode_interrupted=manifest.get('episode_interrupted', False))
        rows = []
        episode_trainer, episode_behavior, per_context = [], [], []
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
        # No fabricated reward or normalization: these are ungraded diagnostic rows.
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
        (output / 'batch.json').write_text(json.dumps(batch, indent=2))
        torch.cuda.set_device(0)
        dist.init_process_group('nccl', rank=0, world_size=1, device_id=torch.device('cuda', 0))
        init(args)
        report['stage'] = 'checkpoint_load'; save()
        models = get_model(get_model_provider_func(args), ModelType.encoder_or_decoder, wrap_with_ddp=False)
        load_hf_weights(args, models, args.hf_checkpoint)
        model = models[0]
        model.eval()
        for index, context in enumerate(manifest['contexts']):
            tokens = torch.tensor(batch['tokens'][index], device='cuda', dtype=torch.long)
            seq = len(tokens)
            cu = torch.tensor([0, seq], device='cuda', dtype=torch.int32)
            packed = PackedSeqParams(cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=seq,
                max_seqlen_kv=seq, qkv_format='thd')
            report.update(stage='probability_replay', current_context=index); save()
            with torch.no_grad():
                logits = model(input_ids=tokens.unsqueeze(0), position_ids=None, attention_mask=None,
                    labels=None, packed_seq_params=packed)
                _, values = get_log_probs_and_entropy(logits.float(),
                    args=SimpleNamespace(rollout_temperature=1., log_probs_chunk_size=128, allgather_cp=False),
                    unconcat_tokens=[tokens], total_lengths=[seq],
                    response_lengths=[batch['response_lengths'][index]])
                replay = values['log_probs'][0]
                original = torch.tensor(batch['rollout_log_probs'][index], device='cuda')
                mask = torch.tensor(batch['loss_masks'][index], device='cuda', dtype=torch.bool)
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
                    'alignment': alignment,
                    'response_length': len(replay), 'kind': context['kind'],
                    'action_tokens': mask.sum().item(), 'masked_tokens': (~mask).sum().item(),
                    'ratio_min': ratios.min().item(), 'ratio_max': ratios.max().item(),
                    'outside_0_8_to_1_2': outside.sum().item()}
                (output / f'context-{index}.json').write_text(json.dumps(evidence, indent=2))
                report['contexts'].append({k: v for k, v in evidence.items() if k not in ('trainer_logprobs', 'action_ratios')})
                del logits, values, replay, original, ratios, tokens
            save()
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
        report.update(status='passed',
            stage='complete', generated_tokens=total,
            layout='one independent attention context per forward; no cross-context packing')
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        save()
        if dist.is_initialized(): dist.destroy_process_group()


if __name__ == '__main__':
    main()
