"""Oracle of gemm_bf16_fp8 at 1024x3584x3584 (Qwen2.5 7B's query projection, 1024 tokens): compressed_weight_gemm.py's
cases, reference and tolerance."""
from compressed_weight_gemm import fp8

globals().update(fp8(1024, 3584, 3584, 'gemm_bf16_fp8_b200_1024_3584_3584_v1'))
