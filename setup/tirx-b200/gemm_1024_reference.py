"""Oracle of the gemm task at 1024x1024x1024: gemm_oracle.py's cases, reference and tolerance."""
from gemm_oracle import oracle

globals().update(oracle(1024, 'gemm_bf16_b200_open_nt_1024_stable_harness_v13'))
