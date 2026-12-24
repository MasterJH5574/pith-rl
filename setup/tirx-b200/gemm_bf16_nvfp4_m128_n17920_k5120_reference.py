"""Shape m128_n17920_k5120 of gemm_bf16_nvfp4: one branch of Phi-4's gated MLP, hidden 5120 to 17920, on 128
decode tokens. compressed_weight_gemm.py's cases, reference and tolerance."""
from compressed_weight_gemm import nvfp4

globals().update(nvfp4(128, 17920, 5120, 'gemm_bf16_nvfp4_b200_128_17920_5120_v1'))
