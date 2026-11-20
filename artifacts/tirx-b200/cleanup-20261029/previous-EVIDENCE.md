# Current evidence

The current unrestricted 128³ BF16 NT GEMM study is complete: 25 scored API
rollouts and six local Qwen3.8-27B rollouts. Start with its
[results](harness-qwen38-20261026/README.md) and
[detailed trace analysis](harness-qwen38-20261026/evidence.md).

Three Qwen kernels pass nine numerical cases and a fresh same-source recheck;
none contains tensor-core MMA. Two successes use the neutral coding profile and
one uses the historical local control. All use our own local controller.
See the [trace map and cleanup verification](baseline-cleanup-20261026/README.md)
and [current code/status](../../examples/tirx_agent/README.md).

Previous versions of this document and the implementation are preserved in the
pre-cleanup backup. Their strict-MMA results describe older task versions, not the
current baseline. No larger reliability batch, attention rollout, or RL training
result is claimed here.
