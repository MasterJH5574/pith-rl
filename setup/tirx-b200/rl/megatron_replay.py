"""Replay exact SGLang tokens through the frozen trainer; never update weights.

This short-prefix diagnostic precedes the kernel/tool/compaction replay gate.
It does not by itself authorize an optimizer update.
"""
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


def main():
    args = get_args()
    source = Path(os.environ['TIRX_REPLAY_INPUT'])
    output = Path(os.environ['TIRX_MEGATRON_SMOKE_OUTPUT'])
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {'status': 'starting', 'stage': 'input_validation',
              'scope': 'short-prefix replay only; kernel/tool/compaction gate remains required',
              'generation_path': str(source), 'generation_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'checkpoint': args.hf_checkpoint, 'optimizer_updates': 0}

    def save():
        (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')

    save()
    try:
        generation = json.loads(source.read_text())
        prior = json.loads(source.with_name('result.json').read_text())
        if prior['status'] != 'passed' or prior['checkpoint'] != args.hf_checkpoint:
            raise ValueError('Require successful generation from the identical checkpoint')
        request, response = generation['request'], generation['response']
        validate_sampling(request['sampling_params'])
        if policy_versions(response['meta_info']) != {'frozen-checkpoint-smoke'}:
            raise ValueError('Unexpected generation weight version')
        prompt = request['input_ids']
        sampled = response['meta_info']['output_token_logprobs']
        ids = prompt + [entry[1] for entry in sampled]
        if not prompt or not sampled or any(type(token) is not int for token in ids):
            raise ValueError('Missing or invalid exact token IDs')
        if args.world_size != 1 or args.tensor_model_parallel_size != 1 or args.pipeline_model_parallel_size != 1:
            raise ValueError('This diagnostic requires one GPU')
        torch.cuda.set_device(0)
        dist.init_process_group('nccl', rank=0, world_size=1, device_id=torch.device('cuda', 0))
        init(args)
        report['stage'] = 'checkpoint_load'; save()
        models = get_model(get_model_provider_func(args), ModelType.encoder_or_decoder, wrap_with_ddp=False)
        if len(models) != 1:
            raise ValueError('Expected a single model chunk')
        load_hf_weights(args, models, args.hf_checkpoint)
        model = models[0]
        model.eval()
        tokens = torch.tensor(ids, device='cuda', dtype=torch.long)
        seq = len(ids)
        cu = torch.tensor([0, seq], device='cuda', dtype=torch.int32)
        packed = PackedSeqParams(cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=seq,
                                 max_seqlen_kv=seq, qkv_format='thd')
        report['stage'] = 'probability_replay'; save()
        with torch.no_grad():
            logits = model(input_ids=tokens.unsqueeze(0), position_ids=None, attention_mask=None,
                           labels=None, packed_seq_params=packed)
            # Use the trainer's actual target shifting and response extraction.
            _, replay_outputs = get_log_probs_and_entropy(logits.float(),
                args=SimpleNamespace(rollout_temperature=1.0, log_probs_chunk_size=128, allgather_cp=False),
                unconcat_tokens=[tokens], total_lengths=[seq], response_lengths=[len(sampled)])
            replay = replay_outputs['log_probs'][0]
            original = torch.tensor([entry[0] for entry in sampled], device='cuda', dtype=torch.float32)
            if replay.shape != original.shape or not torch.isfinite(replay).all() or not torch.isfinite(original).all():
                raise ValueError('Misaligned or nonfinite replay probabilities')
            ratios = (replay - original).exp()
            outside = (ratios < 0.8) | (ratios > 1.2) | ~torch.isfinite(ratios)
        evidence = {'input_ids': prompt, 'output_ids': ids[len(prompt):],
                    'action_mask': [0] * len(prompt) + [1] * len(sampled),
                    'rollout_logprobs': original.tolist(), 'trainer_logprobs': replay.tolist(),
                    'ratios': ratios.tolist()}
        (output / 'probabilities.json').write_text(json.dumps(evidence, indent=2) + '\n')
        report.update(tokens=len(sampled), prompt_tokens=len(prompt), ratio_min=ratios.min().item(),
                      ratio_max=ratios.max().item(), outside_0_8_to_1_2=outside.sum().item(),
                      max_abs_logprob_difference=(replay-original).abs().max().item())
        if outside.any():
            raise ValueError('Frozen trainer/rollout probability mismatch; inspect probabilities.json')
        report.update(status='passed', stage='complete')
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        save()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
