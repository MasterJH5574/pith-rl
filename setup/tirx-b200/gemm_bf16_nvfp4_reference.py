"""Oracle of gemm_bf16_nvfp4 at 1024x4096x4096 (Llama 3.1 8B's 4096x4096 projections, 1024 tokens):
compressed_weight_gemm.py's cases, reference and tolerance."""
from compressed_weight_gemm import nvfp4

globals().update(nvfp4(1024, 4096, 4096, 'gemm_bf16_nvfp4_b200_1024_4096_4096_v1'))
