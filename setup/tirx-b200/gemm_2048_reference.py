"""Oracle of the gemm task at 2048x2048x2048: gemm_oracle.py's cases, reference and tolerance."""
from gemm_oracle import oracle

globals().update(oracle(2048, 'gemm_bf16_b200_open_nt_2048_stable_harness_v13'))
