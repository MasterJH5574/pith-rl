"""Frozen Megatron log-probabilities for an arbitrary token list (diagnostic; never updates).

Input (TIRX_REPLAY_INPUT): JSON with "tokens" (list of ints). Output: result.json and
logprobs.json with log p(tokens[i+1] | tokens[:i+1]) for every position, computed with the
same model construction, weight loading and trainer log-prob helper as megatron_replay.py.
Used as the known-good reference for backend comparisons (e.g. PithTrain vs HF).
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


def main():
    args = get_args()
    source = Path(os.environ['TIRX_REPLAY_INPUT'])
    output = Path(os.environ['TIRX_MEGATRON_SMOKE_OUTPUT'])
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {'status': 'starting', 'scope': 'frozen token log-probabilities; diagnostic only',
              'input_path': str(source), 'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'checkpoint': args.hf_checkpoint, 'optimizer_updates': 0}

    def save():
        (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')

    save()
    try:
        ids = json.loads(source.read_text())['tokens']
        if len(ids) < 2 or any(type(token) is not int for token in ids):
            raise ValueError('Expected at least two integer token IDs')
        if len(ids) > args.seq_length:
            raise ValueError(f'{len(ids)} tokens exceed --seq-length {args.seq_length}')
        if args.world_size != 1 or args.tensor_model_parallel_size != 1 or args.pipeline_model_parallel_size != 1:
            raise ValueError('This diagnostic requires one GPU')
        torch.cuda.set_device(0)
        dist.init_process_group('nccl', rank=0, world_size=1, device_id=torch.device('cuda', 0))
        init(args)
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
        with torch.no_grad():
            logits = model(input_ids=tokens.unsqueeze(0), position_ids=None, attention_mask=None,
                           labels=None, packed_seq_params=packed)
            # Treat every token after the first as a response token.
            _, outputs = get_log_probs_and_entropy(logits.float(),
                args=SimpleNamespace(rollout_temperature=1.0, log_probs_chunk_size=128, allgather_cp=False),
                unconcat_tokens=[tokens], total_lengths=[seq], response_lengths=[seq - 1])
            logprobs = outputs['log_probs'][0].float()
        if logprobs.shape[0] != seq - 1 or not torch.isfinite(logprobs).all():
            raise ValueError('Misaligned or nonfinite log-probabilities')
        (output / 'logprobs.json').write_text(json.dumps({'tokens': ids, 'logprobs': logprobs.tolist()}) + '\n')
        report.update(status='passed', positions=seq - 1, mean_nll=-logprobs.mean().item())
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
