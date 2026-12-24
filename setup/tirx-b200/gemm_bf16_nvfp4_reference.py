"""Oracle of gemm_bf16_nvfp4 at 2048x4096x4096 (Llama 3.1 8B's 4096x4096 projections, 2048 tokens):
compressed_weight_gemm.py's cases, reference and tolerance."""
from compressed_weight_gemm import nvfp4

globals().update(nvfp4(2048, 4096, 4096, 'gemm_bf16_nvfp4_b200_2048_4096_4096_v1'))
