"""Independent CPU oracle and cases for a skinny decode GEMM (GEMV-like): few rows of A times a
large weight B.

C = A @ B.T with row-major BF16 operands and FP32 accumulation:

    A  bfloat16 [M, K]  row-major (the M activation rows)
    B  bfloat16 [N, K]  row-major (K contiguous)
    C  bfloat16 [M, N]  C[m, n] = bf16( sum_k A[m, k] * B[n, k] )

M = 16, N = 16384, K = 4096: the task set's row (M 1-16, N 4096-16384, K 4096) at its largest
point, where reading the 128 MiB B once from HBM keeps an optimal kernel near 17 us.

The math, tolerance and cases are those of gemm_mlp (same K, so the same gamma_K), imported from
gemm_mlp_reference: |C - ref| <= 0.5 BF16 ULP(|ref| + E) + E, E = 2 gamma_K sum_k |products|
against an exact float64 reference, and bit-exact bf16(ref) wherever every FP32 partial sum is
exact.
"""
from gemm_mlp_reference import (FACTOR, GAMMA_K, TOLERANCE, UNIT, allowed_error, assess, bf16_gemm_cases,  # noqa: F401
                                reference)
from oracle_common import bf16_nan

M, N, K = 16, 16384, 4096
TASK_ID = 'gemv_decode_bf16_b200_16_16384_4096_v1'
ENTRY = 'gemv_decode'
BUFFERS = (('A', (M, K), 'bfloat16', 'input'), ('B', (N, K), 'bfloat16', 'input'),
           ('C', (M, N), 'bfloat16', 'output'))
SHAPE = {'M': M, 'N': N, 'K': K, 'operation': 'C = A @ B.T', 'layouts': 'A [M,K], B [N,K], C [M,N] row-major'}


def initial_outputs(inputs, expected):
    """NaN everywhere: a skipped write can never pass."""
    return {'C': bf16_nan((M, N))}


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    return bf16_gemm_cases(seed, M, N, K)


def numsim_case():
    return next((name, inputs) for name, inputs in cases(0) if name == 'random_1')


def torch_reference(A, B, C):
    """Torch BF16 GEMM with FP32 accumulation (cuBLAS on the GPU; FP32 matmul on the CPU): the
    timing baseline and a cross-check."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if A.is_cuda:
        return {'C': torch.matmul(A, B.T)}
    return {'C': (A.float() @ B.float().T).to(torch.bfloat16)}
