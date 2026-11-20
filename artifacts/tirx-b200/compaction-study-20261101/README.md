# Compaction study: findings and limits

The subagent completed an **offline feasibility and trace audit**, not a rollout
experiment. It made no model calls, GPU evaluations, or controller changes for
compaction. The later continuation-runner reviews were separate work.

Across 24 older Qwen reliability traces, 19 stopped at first correctness and five
at the turn limit; none stopped at the context limit. Median archived active
context was **59,381 tokens**. A deterministic illustrative packet containing
task context, an evidence index, exact best source, and the last two tool events
had a median content size of **6,182 tokens**, about 90% smaller. These are content
estimates, not equivalent model requests: earlier reference reads and other facts
were omitted, and message wrappers/new optimization instructions were not fully
counted. No semantic-fidelity or behavioral benefit has been demonstrated.

The seed-110 and seed-122 examples passed source-hash and report-link integrity
checks. That establishes identity of retained evidence, not completeness of the
summary. A model has not consumed either packet.

## Proposed mechanism

At a completed evaluation boundary, retain the full original trajectory and
working files, then start a new active-context segment containing:

- The same task, constraints, coding instructions, and optimization objective.
- Exact best/current source identities and accessible files, with independent
  correctness and latency records.
- A short index of changes, failures, and unresolved questions, scoped to the
  exact source, shape, dtype, layout, and configuration.
- Recent complete tool exchanges and pointers to archived details/references.

Do not carry rules across tasks or episodes. A failed configuration is evidence
about that tested configuration, not a universal limitation. Model explanations
remain hypotheses; only evaluator records establish correctness and performance.
An online packet must distinguish model-visible feedback from fuller internal
logs, so it does not silently add evidence the original model never received.

## Engineering requirement

The current local controller uses one token sequence both as active model context
and as the immutable trajectory used for alignment checks. Deleting history in
place would corrupt that contract. Compaction needs **separately recorded context
segments**, preserving original generations, loss masks, log probabilities,
call/result pairs, and source/report provenance. Never compact an unfinished
generation or a pending tool call. Carry one generation budget across segments.

Start with deterministic factual extraction to avoid a second-model confound. If
model-written summaries are later tested, archive their inputs/outputs, charge
their tokens, and check claims. This remains inference-only until a segmented
training-data contract is explicitly designed.

## What to test

Pair full history and compact history from the same first-correct state, with the
same workspace, tool set, feedback configuration, objective, and additional
generation budget. Measure best verified latency versus generated tokens, input
tokens/prefill time, repeated failures, forgotten constraints, and summary cost.
Ensure both arms have enough context room; otherwise extra available budget is a
different mechanism from improved reasoning.

Smaller context might lower input cost and permit longer optimization, but might
also erase useful knowledge. It does not by itself imply fewer generated tokens,
better kernels, or an explanation for Qwen's observed MMA failures.

Details: [design](design.json), [size audit](size-audit.json),
[integrity checks](integrity-check.json), [audit script](audit.py).

## RL design follow-up

[GRPO integration, literature comparison, pseudocode and loss masks](RL-DESIGN.md)
now specifies a possible segmented training contract. It is a design only; the
compaction comparison and RL implementation remain unstarted.
