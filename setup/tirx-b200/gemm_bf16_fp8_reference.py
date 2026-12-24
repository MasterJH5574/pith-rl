"""Oracle of gemm_bf16_fp8 at 1024x8192x5120 (FlashInfer's mm_bf16_fp8 benchmark, a query projection of
Cosmos3-Super): compressed_weight_gemm.py's cases, reference and tolerance."""
from compressed_weight_gemm import fp8

globals().update(fp8(1024, 8192, 5120, 'gemm_bf16_fp8_b200_1024_8192_5120_v1'))
