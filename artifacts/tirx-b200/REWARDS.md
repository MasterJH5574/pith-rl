# Current B200 reward

The [v2 promotion report](reward-validation-20261103/README.md) defines the new final scoring path for the two calibrated tasks. The [implementation](../../examples/tirx_agent/performance_reward.py) uses a fixed reference and median of three fresh checks. Unsupported tasks keep v1.

## Legacy reward (v1)

For the historical v1 GEMM and attention runs, instruction selection is unrestricted. A correct scalar
kernel is eligible; lack of `tcgen05` does not cause rejection.

`examples/tirx_agent/core.py::compute_reward` gives -1 for an incorrect or
ineligible result. A correct eligible result with valid positive timings gets:

```
1 + clip(log2(reference_latency / candidate_latency), -0.5, 1.0)
```

Thus correct but slow kernels receive at least +0.5, and the maximum is +2.
Correct Qwen scalar kernels receive positive rewards without tensor-core MMA. Eligibility includes the supported native ABI and independent
CPU checks. Correctness additionally requires GPU numerical tests and a fresh
same-source final check. Timing and instruction counts are distinct diagnostics.

Compilation and checker milestones are recorded, but they do not receive separate
shaped rewards. This remains an illustrative bounded reward, not a validated RL
recipe. RL experiments are deferred. Attention uses a Torch timing baseline and GEMM uses a native TIRx baseline;
reward magnitudes across tasks are not directly comparable. Historical strict-MMA rewards are preserved
in their sealed studies and are not pooled with v4 results.

