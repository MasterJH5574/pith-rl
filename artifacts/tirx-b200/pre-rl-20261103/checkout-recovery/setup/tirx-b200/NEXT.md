# Recommended next experiments

The reliability and attention pilots are complete. See the
[current findings](../../examples/tirx_agent/README.md). No new rollout batch or
RL experiment is running. These are recommendations, not measured results.

1. **Measure optimization after correctness.** Keep the no-starter task and public
   knowledge base. Once a candidate passes, give the agent a fixed additional
   generated-token budget and measured latency feedback. Ask it to improve speed
   while preserving correctness; do not prescribe tcgen05. Retain the best
   independently rechecked candidate if a later edit fails. Start with Qwen and
   DeepSeek through our controller, plus a small native Codex reference arm.
   Current prompts and controllers stop at correctness, so implementing this
   requires an explicit new experiment mode; it is not enabled by this cleanup.

2. **Include a workload where tensor-core setup can pay off.** Use the already
   supported 1024³ GEMM alongside the small task. Record reference reuse because
   the zoo contains a direct solution. A larger attention task without a direct
   match would follow only after validating its oracle and checker coverage.
   Measure first-correct and best-correct latency, instruction families in emitted
   PTX, total generated tokens including failures, and numerical regressions.
   MMA presence alone is not the success metric.

3. **Confirm reliability before training.** Freeze the cleaned source, runtime,
   corpus, prompts and sampling settings for the next batch. Compare matched
   trials within each model; do not attribute differences between native OpenAI
   and shared-tool DeepSeek solely to the harness. Preserve infrastructure
   interruptions separately. Inspect where repairs stall before deciding whether
   the next investment should be better tooling, a stronger model, or training.

RL stays deferred. The decision to revisit it should depend on correct candidate
yield, measurable performance improvement and a useful reward distribution—not
only the number of generated drafts. We do not yet have evidence that the current
reward will support successful learning.
