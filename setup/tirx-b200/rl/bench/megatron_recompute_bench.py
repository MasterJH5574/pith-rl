"""Throughput and memory of Megatron training steps for Qwen3.8-27B (random init, no checkpoint I/O).

Counterpart of pith-train validation/recompute_sweep.py: one packed sequence of --seq-length tokens
per GPU-equivalent (global batch = world size sequences), full recompute, BF16, Adam step included.
One warm-up step, then BENCH_TIMED_STEPS (3) timed steps; the median (max over ranks) is reported. The loss is Megatron's vocab-parallel cross entropy on random
labels (labels passed to GPTModel), summed over every position, as the sweep's loss scores every
position. Writes <BENCH_OUTPUT>/<BENCH_TAG>.json from global rank 0.

Run with torchrun inside the Megatron container, with slime's Megatron flags (see
megatron_recompute_bench_inner.sh). Not a training script: never loads or saves a checkpoint.
"""
import os

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import json
from pathlib import Path
import time

import torch
import torch.distributed as dist

from slime.utils.arguments import parse_args
from slime.backends.megatron_utils.initialize import init
from slime.backends.megatron_utils.model import setup_model_and_optimizer


def main():
    args = parse_args()
    rank, local_rank, world = (int(os.environ[name]) for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    torch.cuda.set_device(local_rank)
    args.rank, args.local_rank, args.world_size = rank, local_rank, world
    dist.init_process_group('nccl', rank=rank, world_size=world, device_id=torch.device('cuda', local_rank))
    init(args)

    from megatron.core import mpu
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.pipeline_parallel import get_forward_backward_func

    output = Path(os.environ['BENCH_OUTPUT'])
    tag = os.environ['BENCH_TAG']
    length = args.seq_length
    dp = mpu.get_data_parallel_world_size()
    # One sequence per GPU-equivalent: world sequences per step, spread over dp replicas.
    microbatches = world // dp
    model, optimizer, _ = setup_model_and_optimizer(args, 'actor')
    setup_gib = torch.cuda.memory_allocated() / 2**30
    generator = torch.Generator(device='cuda').manual_seed(1000 + mpu.get_data_parallel_rank())
    cu_seqlens = torch.tensor([0, length], dtype=torch.int32, device='cuda')
    packed = PackedSeqParams(cu_seqlens_q=cu_seqlens, cu_seqlens_kv=cu_seqlens, max_seqlen_q=length,
                             max_seqlen_kv=length, qkv_format='thd')

    def forward_step(data_iterator, chunk):
        tokens = torch.randint(0, args.vocab_size, (1, length + 1), device='cuda', generator=generator)
        out = chunk(input_ids=tokens[:, :-1], position_ids=None, attention_mask=None,
                    labels=tokens[:, 1:].contiguous(), packed_seq_params=packed)

        def loss_func(per_token):
            loss = per_token.float().sum() / length
            return loss, {'loss': loss.detach()}
        return out, loss_func

    def step():
        for chunk in model:
            chunk.zero_grad_buffer()
        optimizer.zero_grad()
        torch.cuda.synchronize(); dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        get_forward_backward_func()(forward_step_func=forward_step, data_iterator=iter(()), model=model,
                                    num_microbatches=microbatches, seq_length=length, micro_batch_size=1,
                                    decoder_seq_length=length, forward_only=False)
        torch.cuda.synchronize()
        backward_seconds = time.monotonic() - start
        backward_peak = torch.cuda.max_memory_allocated() / 2**30
        ok, grad_norm, _ = optimizer.step()
        torch.cuda.synchronize()
        total = time.monotonic() - start
        return {'forward_backward_seconds': backward_seconds, 'step_seconds': total, 'update_ok': bool(ok),
                'grad_norm': float(grad_norm) if grad_norm is not None else None,
                'forward_backward_peak_gib': backward_peak,
                'step_peak_gib': torch.cuda.max_memory_allocated() / 2**30,
                'reserved_peak_gib': torch.cuda.max_memory_reserved() / 2**30}

    first = step()
    timed = [step() for _ in range(int(os.environ.get('BENCH_TIMED_STEPS', '3')))]
    second = sorted(timed, key=lambda r: r['step_seconds'])[len(timed) // 2]  # the median step
    seconds = torch.tensor([r['step_seconds'] for r in timed], device='cuda')
    dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
    peaks = torch.tensor([max(r['step_peak_gib'] for r in timed), max(r['reserved_peak_gib'] for r in timed),
                          first['step_peak_gib'], seconds.median().item()], device='cuda')
    dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
    if rank == 0:
        record = {'tag': tag, 'length': length, 'world_size': world, 'dp': dp,
                  'tp': mpu.get_tensor_model_parallel_world_size(), 'pp': mpu.get_pipeline_model_parallel_world_size(),
                  'microbatches_per_replica': microbatches, 'setup_gib_rank0': setup_gib,
                  'first_step_rank0': first, 'second_step_rank0': second,
                  'timed_step_seconds_max_rank': seconds.tolist(),
                  'max_rank_second_step_peak_gib': peaks[0].item(), 'max_rank_reserved_peak_gib': peaks[1].item(),
                  'max_rank_first_step_peak_gib': peaks[2].item(), 'max_rank_step_seconds': peaks[3].item(),
                  'tokens_per_second_per_gpu': length / peaks[3].item()}  # world sequences over world GPUs
        output.mkdir(parents=True, exist_ok=True)
        (output / f'{tag}.json').write_text(json.dumps(record, indent=1))
        print('BENCH_RESULT ' + json.dumps(record), flush=True)
    dist.barrier()


if __name__ == '__main__':
    main()
