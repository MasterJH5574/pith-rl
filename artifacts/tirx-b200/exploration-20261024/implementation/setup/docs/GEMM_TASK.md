# B200 native BF16 GEMM task

C=A@B, contiguous row-major BF16 inputs/output, FP32 tensor-core accumulation,
M=N=K=128. Target CUDA sm_100a. The trusted reference is native_reference.py.
Its single CTA uses four warps, explicitly allocated tensor memory, BF16 MMA
descriptors, two K stages, completion barriers and tensor-memory load fences.
B is transposed only while copying into shared memory; the external input stays
row-major (K,N). Preserve these operations and the mathematical contract.

Copy /opt/tirx-docs/local/native_reference.py into /workspace/kernel.py, then
change its native K-stage schedule. Unrolling its two-stage ko loop is one
supported edit. A qualifying source must independently pass all numerical
cases AND produce changed generated tcgen05 MMA call sites. The emitted CUDA
has a shared inline helper, so the evaluator counts calls in the kernel body,
excluding the helper definition. Copies, comments and renaming are ineligible.
A speedup is optional. This is a guided schedule experiment, not a claim of
unguided kernel authorship or a peak-performance GEMM.

Use evaluate, inspect its observation, then submit a correct eligible candidate.
The controller snapshots sources and hashes, selects the fastest eligible
correct candidate, and rechecks its exact bytes in a fresh evaluator process.
The model cannot modify the trusted evaluator or its reference.
