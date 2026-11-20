"""One-GPU, exact-checkpoint forward/backward gate. No optimizer or RL update."""
import json
import os
from pathlib import Path
import time
import sys

import torch
import torch.distributed as dist
from megatron.core.enums import ModelType
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.training.training import get_model

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from convert_hf_to_torch_dist import get_args
from slime.backends.megatron_utils.initialize import init
from slime.backends.megatron_utils.model_provider import get_model_provider_func
from slime.backends.megatron_utils.hf_to_megatron import load_hf_weights


def main():
    args = get_args()
    output = Path(os.environ['TIRX_MEGATRON_SMOKE_OUTPUT'])
    output.mkdir(parents=True, exist_ok=True)
    report = {'status':'starting', 'purpose':'exact checkpoint forward/backward; no policy update'}
    def save():
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    save()
    started = time.monotonic()
    try:
        torch.cuda.set_device(0)
        assert args.world_size == 1 and args.tensor_model_parallel_size == args.pipeline_model_parallel_size == 1
        config = json.loads((Path(args.hf_checkpoint) / 'config.json').read_text())['text_config']
        assert (config['hidden_size'], config['num_hidden_layers'], config['intermediate_size'],
                config['linear_num_key_heads'], config['linear_num_value_heads']) == (5120,64,17408,16,48)
        report.update(checkpoint=args.hf_checkpoint, device=torch.cuda.get_device_name(0),
                      text_config=config, stage='distributed_init')
        save()
        dist.init_process_group('nccl', rank=0, world_size=1, device_id=torch.device('cuda',0))
        init(args)
        report['stage'] = 'model_build'; save()
        models = get_model(get_model_provider_func(args), ModelType.encoder_or_decoder, wrap_with_ddp=False)
        assert len(models) == 1
        report['stage'] = 'checkpoint_load'; save()
        load_hf_weights(args, models, args.hf_checkpoint)
        model = models[0]
        model.eval()  # Dropout disabled, gradients still enabled.
        report['parameters'] = sum(p.numel() for p in model.parameters())
        seq = 128
        tokens = (torch.arange(seq, device='cuda').reshape(1,seq) * 17 + 100) % 20000
        cu = torch.tensor([0,seq], device='cuda', dtype=torch.int32)
        packed = PackedSeqParams(cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=seq,
                                 max_seqlen_kv=seq, qkv_format='thd')
        report['stage'] = 'forward'; save()
        logits = model(input_ids=tokens, position_ids=None, attention_mask=None, labels=None, packed_seq_params=packed)
        assert logits.shape == (1,seq,args.padded_vocab_size), logits.shape
        assert torch.isfinite(logits).all()
        labels = tokens.roll(-1, dims=1)
        loss = torch.nn.functional.cross_entropy(logits[:,:-1].float().reshape(-1,logits.shape[-1]), labels[:,:-1].reshape(-1))
        report.update(stage='backward', loss=float(loss.detach()))
        save()
        loss.backward()
        gradients = []
        missing = []
        for name, p in model.named_parameters():
            if not p.requires_grad: continue
            grad = p.grad if p.grad is not None else getattr(p, 'main_grad', None)
            if grad is None: missing.append(name); continue
            if not torch.isfinite(grad).all(): raise ValueError('Nonfinite gradient: ' + name)
            gradients.append((name, float(grad.float().norm())))
        if missing: raise ValueError('Missing parameter gradients: ' + str(missing))
        if not gradients or not any(norm > 0 for _,norm in gradients):
            raise ValueError('No nonzero gradients')
        torch.save({'tokens':tokens.cpu(), 'logits':logits.detach().cpu(), 'loss':float(loss.detach()),
                    'gradient_norms':gradients}, output / 'forward-backward.pt')
        torch.cuda.synchronize()
        report.update(status='passed', stage='complete', gradient_tensors=len(gradients),
            max_memory_bytes=torch.cuda.max_memory_allocated(), elapsed_seconds=time.monotonic()-started)
    except BaseException as error:
        report.update(status='failed', error=repr(error), elapsed_seconds=time.monotonic()-started)
        raise
    finally:
        save()
        if dist.is_initialized(): dist.destroy_process_group()


if __name__ == '__main__':
    main()
