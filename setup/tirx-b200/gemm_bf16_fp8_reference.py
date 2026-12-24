"""Oracle of gemm_bf16_fp8 at 512x3584x3584 (Qwen2.5 7B's query projection, 512 tokens): compressed_weight_gemm.py's
cases, reference and tolerance."""
from compressed_weight_gemm import fp8

globals().update(fp8(512, 3584, 3584, 'gemm_bf16_fp8_b200_512_3584_3584_v1'))
