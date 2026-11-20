# Before RL integration: Qwen rollout group and probability replay

[Current project handoff and resumption plan](../HANDOFF.md)

No optimizer, trainer, paid API, or weight updates. Local inference, CPU/GPU
checking, normalization and probability replay run without importing Slime,
Megatron, or SGLang. The intended training backend remains a later independent
compatibility test; passing reference replay would not establish trainer parity.

**Initial result before the evaluator repair:** 16/20 independently verified, two demonstrated invalid, two ungraded.
The current rule correctly withheld the entire group. Review found a concrete
failure in each ungraded case; with those two adjudications only, the same group
would yield seven distinct correct-kernel performance bands, spanning 6.72 to
1,176.67 µs. There is useful variation; resolving missing grades matters.
The local trace audit matched all 821 calls and 485,839 sampled tokens.

The subsequent [evaluator repair and tested group](../evaluator-adjudication/README.md) resolves both missing labels on these original source files. All 20 now have advantages.

## Real archived acquisition group

We selected consecutive seeds **100–119** of the earlier Qwen3.8-27B
no-starter GEMM reliability batch, before regrading. All 20 have the same initial
token prefix, sampling configuration, prompt, image and budget except for seed
and output location. The old policy stopped at first correctness. The study
rechecks exact archived source bytes through the current isolated CPU gate and
the dedicated B200 judge; eligible winners get three fresh checks under v2.
There are no substitutions for unsuccessful siblings. This is evidence about
acquisition under the old sampling environment, **not a fresh two-phase
optimization group**. The current evaluator can differ from what the actor saw.

[Group outcomes and live advantages](group-result.json) · [concise comparison](summary.json)
· [regrading driver](group.py) · [all-episode token/mask audit](trace-audit.json).

Keep the official normalization result separate from the independent failure
review. Seed 107's exact source [fails CUDA compilation](compile-seed-107.json)
with an unknown thread scope. Seed 102 [compiles](compile-seed-102.json) but
declares a 32×32 accumulator and unconditionally indexes its first dimension
by a 512-thread index. At thread 32, column 0, the flat offset is 1,024 in an
allocation of 1,024 elements. The [emitted store](seed-102-dump.cu) preserves
that address. See the [witness](seed-102-witness.json) and
[reproducible check](bounds_witness.py). Neither kernel was GPU-executed.
These establish concrete source failures but do not change what the live CPU
gate reported. The reviewed calculation is diagnostic, not a trainer label or
a change to the normalization rule. No failures were removed from the group.

## Frozen Qwen probability replay

Ran BF16 teacher forcing on the actual frozen 27B model on CPU using stored
generation input IDs and the one-token causal shift, first without and then
with the original temperature/top-k/top-p transformations. Checked sampled
positions against the original loss masks and old log probabilities. Used
two seeds, four B200-generated actions including post-tool context, 842 sampled
tokens, prefixes up to 9,439 tokens. Across these probes median new/old ratio
was 1.000 (5th–95th percentiles approximately 0.938–1.060); **14/842** were
outside 0.8–1.2. One action token with old probability 3.88% was removed from
the recomputed support (ratio zero). That band is a diagnostic, not a certified
acceptance threshold. CPU fallback kernels vs CUDA FLA and cached generation
vs full forward are both differences; these tests do not isolate their causes.

In a separate same-CPU control, 96 genuinely sampled tokens were replayed at
the same weights. Raw, unwarped logits put 12 outside the diagnostic band;
matching the original sampling convention put zero outside. The recomputed
set of allowed tokens nonetheless changed at one position. Restricting to the
recorded support also gave zero outside in this small control. Freezing a
support set is a separate policy/objective choice, not a silent fix.

[Frozen model file hashes and template reconstruction](identity.json) ·
[software and backend](replay-runtime.json) · [replay script](replay.py) ·
[first two actions](frozen-replay.json) · [longer and second-seed actions](extended-replay.json)
· [same-backend control](cpu-control.json). The current tool description differs
by one token from the archived rendering; using the archived tool schema
reproduces the first input and the first post-tool input exactly.

## Remaining standalone GPU work

A bounded queue uses one **idle** local B200 at a time, excluding the known bad
device and the external judge. It waits up to 24 hours for each stage and stops
on errors without resampling. [Fresh results](FRESH-RESULTS.md) · [independent audit](fresh-audit/README.md) · [live queue status](queue-status.json);
[runner](kernel_queue.py); [kernel queue source manifest](checkout-adjudicated-sha256.json).
The fresh stages use a separate source snapshot without importing training
infrastructure. Scheduled order:

1. Frozen-probability replay is now deferred until integration. The attempted standalone GPU stage failed on import before evaluating a model and is removed from the kernel queue.
2. Collect 20 independent, full-history Qwen GEMM episodes. Every sibling begins
   in a fresh workspace; one policy snapshot, seeds 401–420, same sampler. Up to
   65,536 generated tokens for acquisition, then up to 32,768 for optimization
   if a winner exists. Preserve one terminal score. Report improvement over each
   verified incumbent, unique sources, gradability, and post-tie reward levels.
3. Compare full vs compact histories from three archived first-correct GEMM
   workspaces, same remaining budget including summary tokens.
4. Collect a separate 20-sibling attention group. Do not pool tasks or count
   acquisition/continuation forks as independent siblings.

[Fresh GEMM specification](fresh-gemm-spec.json) · [attention specification](fresh-attention-spec.json)
· [standalone group collector](../../../setup/tirx-b200/run_pre_rl_group.py).
The two-phase collection path has been exercised with a controlled model and
judge fixture; that is a wiring check, not model-performance evidence.

## Integration handoff

Freeze prompt, tool rendering, weights, sampling transformations, masks, reward
version, and the complete episode IDs. Diagnose ungradable cases without
converting missing coverage to numerical failure. Read the fresh group's
performance spread separately from its correctness yield. Once the trainer is
updated, recompute probabilities on these same records without an optimizer,
including near-cutoff tokens, before considering a policy update.
