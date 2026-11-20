# Evidence map

The [current report](../../examples/tirx_agent/README.md) summarizes observations
across rounds. Detailed measurements remain in their dated studies:

- [Qwen GEMM reliability and Qwen/DeepSeek attention](planned-tests-20261026/README.md).
- [Native OpenAI and DeepSeek-through-Codex attention](codex-attention-20261029/README.md),
  including independent rechecks, emitted PTX and the resumed native session.
- [DeepSeek GEMM harness/profile comparison](harness-qwen38-20261026/README.md)
  and its [failure analysis](harness-qwen38-20261026/evidence.md).
- [KDA coding-agent comparison](../kda-trace-analysis/README.md).
- [Cleanup validation](cleanup-20261029/README.md): operator fixtures, not new rollouts.

Use the [review guide](../../setup/tirx-b200/README.md) to locate source, model
observations, sampled generations and independent reports. Distinguish model-
observed milestones from later operator audits, and completed trials from
budget/infrastructure interruptions. Earlier strict-MMA studies have different
acceptance rules and must not be pooled with unrestricted results.
