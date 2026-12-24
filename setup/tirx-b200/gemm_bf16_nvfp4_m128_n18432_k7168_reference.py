"""Shape m128_n18432_k7168 of gemm_bf16_nvfp4: DeepSeek-V3's dense MLP up projection, hidden 7168 to 18432, on 128 decode
tokens. compressed_weight_gemm.py's cases, reference and tolerance."""
from compressed_weight_gemm import nvfp4

globals().update(nvfp4(128, 18432, 7168, 'gemm_bf16_nvfp4_b200_128_18432_7168_v1'))
