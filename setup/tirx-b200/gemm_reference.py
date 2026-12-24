"""Oracle of the gemm task at 128x128x128: gemm_oracle.py's cases, reference and tolerance."""
from gemm_oracle import oracle

globals().update(oracle(128, 'gemm_bf16_b200_open_nt_128_stable_harness_v13'))
