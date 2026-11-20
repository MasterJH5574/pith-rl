# Reuse of the public factory, unchanged:
#   /opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/tirx_kernels/gemm/fp16_bf16_gemm.py
# (installed: /opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/fp16_bf16_gemm.py)
# C = A @ B.T, A(M,K) B(N,K) C(M,N) contiguous row-major, bf16 in/out, fp32
# accumulation, sm_100a. Pinned public factory for this exact task shape.
from tirx_kernels.gemm.fp16_bf16_gemm import make_kernel

gemm = make_kernel('bf16', 128, 128, 128, backend_config={'cuda': {'arch': 'sm_100a'}})
