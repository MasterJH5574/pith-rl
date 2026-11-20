"""Model FLOPs and MFU of Qwen3.8-27B training per token (H200 dense BF16 peak 989.4 TFLOPS).

Forward FLOPs per token at sequence length L (causal, one packed sequence):
  linear  2 * P_matmul, P_matmul = 25.62e9 (all projections and the LM head, no embedding):
          MLP 64 x 3 x 5120 x 17408 = 17.11e9; full attention 16 x 104.9e6 = 1.68e9 (gated q
          5120x12288, k/v 5120x1024 each, o 6144x5120); GDN 48 x 115.8e6 = 5.56e9 (qkv 5120x10240,
          z 5120x6144, a/b 5120x48 each, out 6144x5120); LM head 5120 x 248320 = 1.27e9
  softmax attention 16 layers x 2 matmuls x 2 x 24 heads x 256 x L/2 (causal mean context)
  GDN chunked delta rule (chunk 64, 128x128 head state) ~1.5e5 per token per value head:
          48 layers x 48 heads x 1.5e5 = 0.35e9
Training model FLOPs = 3 x forward (recompute excluded, as MFU conventionally does);
hardware FLOPs with full recompute = 4 x forward.
usage: mfu.py LENGTH TOKENS_PER_SECOND_PER_GPU
"""
import sys

PEAK = 989.4e12
P_MATMUL = 64 * 3 * 5120 * 17408 + 16 * (5120 * 12288 + 2 * 5120 * 1024 + 6144 * 5120) \
    + 48 * (5120 * 10240 + 5120 * 6144 + 2 * 5120 * 48 + 6144 * 5120) + 5120 * 248320


def forward_flops(length: int) -> float:
    return 2 * P_MATMUL + 16 * 2 * 2 * 24 * 256 * length / 2 + 48 * 48 * 1.5e5


def mfu(length: int, tokens_per_second_per_gpu: float) -> tuple[float, float]:
    f = forward_flops(length)
    return 3 * f * tokens_per_second_per_gpu / PEAK, 4 * f * tokens_per_second_per_gpu / PEAK


if __name__ == '__main__':
    length, rate = int(sys.argv[1]), float(sys.argv[2])
    model, hardware = mfu(length, rate)
    print(f'P_matmul {P_MATMUL / 1e9:.2f}e9, forward {forward_flops(length) / 1e9:.1f} GFLOP/token, '
          f'MFU {model:.1%}, HFU (with recompute) {hardware:.1%}')
