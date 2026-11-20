# Evidence and interpretation

All twelve episodes are complete: none reached verified native compilation
or GPU correctness. The [round report](README.md) and [per-run table](results.md)
record all outcomes; this file explains the failures and diagnostic findings.
Sampled outcomes and engineering replays are kept separate throughout.

## A workable adaptation was lost during execution

Coder-30B seed 50 wrote its first draft on turn 8, at **8,411 generated tokens**.
That action alone generated 7,922 tokens: it regenerated a large reference-based
file instead of copying the file and editing a few lines. The draft added a
128-shape configuration and changed both tile counts to `max(1, ...)`.

The [actual-input audit](reference-exposure-audit.json) identifies a specific
information gap. Its `cat` of the reference was truncated at line **274**;
the next read began at line **300**. The declaration of `smem_full_cta0` at
line **276** never entered the first-draft model input, while two later uses
did. The per-observation model-input cap was 4,096 tokens, separate from the
131K global window. The controller did supply a truncation warning. Regenerating the file from
that partial view required reconstructing unseen code; an exact filesystem
copy would have preserved it without consuming model context. This supports a
retrieval/editing failure, rather than a claim that the model simply omitted a
definition it had definitely read.

Its first Synccheck call rejected the submission interface. The model then
replaced the candidate with other implementations, including generic TIR loops,
and eventually submitted an unchanged reference wrapper at the unsupported
128 shape. It did not obtain a successful checker result or GPU result.

Three separate, explicitly non-sampled replays establish what this means:

| Replay | Changes | Observed result |
|---|---|---|
| Remove unused host boilerplate | Remove Torch/benchmark imports and helper, plus the unused Thor branch | Still rejected: the host dtype/configuration code also lies outside the accepted factory interface |
| Specialize host factory | BF16/two-byte elements, select the model's 128 configuration directly, remove unreachable host validation; keep the model's device body and tensor-map prelude byte-for-byte unchanged | Passes the source contract, then tracing fails with undefined `smem_full_cta0` |
| Apply the model's edits to an exact reference copy | Start from the pinned public reference; apply the model's own 128 configuration and both `max(1, ...)` expressions; perform the same host specialization | Both checkers clean, all nine GPU cases pass, and a fresh recheck with different random inputs passes |

The successful replay preserves the public reference's device body and
tensor-map prelude byte-for-byte. Its shape configuration and tile-count edits
come from the sampled first draft, not from the older private ceiling-division
control. This is evidence that the model found a viable adaptation recipe but
failed to execute it faithfully and repair its errors. It is **not** a sampled
success, and it does not retroactively change the rollout's reward or milestones.

Review the [original draft](diagnostics/coder30-first-draft/original.py),
[host-normalized failure](diagnostics/coder30-first-draft/specialized/result.json),
[successful exact-copy kernel](diagnostics/coder30-first-draft/exact-copy/kernel.py),
[recorded transformation](diagnostics/coder30-first-draft/exact-copy/adaptation.json),
and [both GPU results](diagnostics/coder30-first-draft/exact-copy/result.json).
The [complete diagnostic archive](diagnostics/coder30-first-draft/evidence.tar.gz)
contains 79 files, all read back and checked against its
[manifest](diagnostics/coder30-first-draft/manifest.json).

The source contract creates an extra obstacle to adapting the zoo. An exact
pinned reference copy gets special handling; an edited copy is checked as a
general native factory. Consequently, previously accepted host imports, dtype
construction, configuration lookup and benchmarking helpers can become errors
after an otherwise small kernel edit. Supporting native tensor-map setup did
not remove all of this packaging work. This is a concrete environment gap,
although the failed normalized replay also proves that packaging was not the
only problem in the sampled draft.

## Valid tool calls are only the first step

The known malformed Harmony arguments are covered by the grammar: historical
replay accepts 44 valid calls and rejects the four previously malformed ones.
Constrained episodes retain the original sampled IDs and log probabilities;
completed constrained trajectories are replayed through the archived grammar.
There is no post-generation JSON repair.

This does not guarantee a useful command, a valid source file, or a correct
kernel. Each completed run's `diagnostics.json` separately records nonzero
shell exits, model-side checker errors and output truncation. These are distinct
from malformed tool arguments and independent numerical outcomes.
`python_tracebacks` also records Python failures hidden by a successful shell
pipeline exit, such as `python ... 2>&1 | head`; exit status alone undercounts
those failures.

Coder-Next seed 50 illustrates the difference. Its draft reached a native PTX
API error: a `tcgen05.alloc` instruction lacked required modifiers. The model
looked up the reference allocation instruction, but then spent the remaining
turns searching other instructions and files without repairing that draft.
There were no malformed calls. The reference was accessible and was consulted;
the missing step was a focused edit followed by another check.

Coder-Next seed 52 generated **46,346 tokens**, including seven full-file
rewrites. It cycled through accidental recursion, missing parameter annotations,
a missing factory return caused by indentation, and an un-emitted register
scope. Its calls were syntactically valid, but it never invoked the official
checkers or evaluator. Reading the reference and fixing local errors did not
produce a reliable incremental edit/check loop. This is an additional editing
failure, separate from the truncated reference read in Coder-30B seed 50.

The [guide-exposure audit](guide-exposure-audit.json) verifies that the no-GPU
notice, host-import cleanup guidance and final export metadata note all reached
the actual model inputs in the three inspected guide reads. The guide itself
was not silently cut off in those cases. File availability, delivered context
and demonstrated comprehension are separate questions.

Improved GPT-OSS seed 51 read the corrected guide but later attempted a direct
CUDA/Torch test inside the CPU-only development container. The guide explicitly
states that this container has no GPU and provides checker commands plus the
independent evaluator. The trial searched for alternate allocation APIs rather
than using those routes. Installing CPU Torch for reference imports therefore
does not, by itself, teach the model the intended evaluation workflow.

The helper was actually exercised in two improved GPT-OSS runs. Seed 51
successfully used `apply_patch` to add its first file at turn 40. Seed 52 made
six patch calls: the first rejected nonmatching context; four smaller updates
succeeded; the final attempt targeted an installed reference outside
`/workspace` and was rejected by the documented path boundary. Its wrapper
then failed Synccheck with `Factory requires native DSL functions`. The
editor fixed command availability and supported incremental edits, but it did
not resolve the accepted submission structure or the model's repair strategy.
The other seven improved runs did not call it.

Across all twelve episodes, models issued **18 Synccheck, two PTX-dump and one
NumSim commands**, and **zero Racecheck commands**. Every issued checker/dump
attempt failed before a successful native compilation. Merely counting tool
invocations would overstate actual harness progress.

## Budgets and stopping

`--draft-by-turn 12` supplies prompt guidance. It does not force a file write,
stop generation, provide code, or change reward. An early draft turn can still
contain thousands of generated tokens, as Coder-30B's first action demonstrates.
The `source_written` milestone records a file snapshot; it does not certify
that the file is runnable or compilable. Tool observations include the current
turn and remaining budget, so the models were given progress information as
well as the soft deadline. The improved GPT-OSS trials still drafted late.

The active-context budget is 131,072 tokens. The 8,192-token generation setting
is a chunk size with exact-prefix continuation, not the total episode output
limit. Generated-token counts, active-context size, model turns and termination
reason are separate fields in every milestone report. A model can also submit
early: Coder-30B seed 50 ended at turn 35 despite a known failure, with about
42K active-context tokens. That was its submission decision. Coder-30B seed 52 also submitted early,
at tool turn 41 with 25,022 generated tokens and 48,994 active-context tokens.
Its Synccheck, PTX-dump and NumSim attempts stopped at factory validation or
zero-grid errors; none reached a successful compiler or simulator result.
Two long actions continued across the 8,192-token chunk boundary correctly.

Ten of twelve episodes ended at the 48-turn cap; two Coder-30B episodes
submitted early. All active contexts were below 83,933 tokens. Across the
matrix, output generation ranged from 7,228 to 46,346 tokens per episode.
The Coder-Next seeds 50 and 51 ended at the 48-turn cap with about
37K and 39K active tokens, respectively. Those outcomes do not support blaming
a short context window. They also do not prove that a longer turn budget could
never help: the tested conclusion is bounded to these configurations and budgets.

## Comparison with the existing Codex baseline

The [separate Codex baseline](../codex-baseline-20261025/README.md) reached
native compilation at **4,856 generated tokens** and GPU correctness at
**5,986**, after a first source at 4,300. It used a small one-CTA design and
repaired two concrete PTX/DSL memory-access errors, then ran Synccheck, Racecheck,
NumSim and the independent evaluator. The completed local traces show a weaker
transition from relevant reading to a runnable draft and focused repairs, even
when all tool arguments parse.

The Coder-30B replay narrows the interpretation: at least one local proposal
contained useful shape-adaptation logic. The gap is not simply an absence of
all relevant kernel knowledge. Faithful editing, responding to truncation and
compiler errors, navigating the accepted factory interface, and deciding when
to test are all part of the observed gap. Codex also encountered truncated
reads in its run, but recovered by narrowing queries.

That baseline used the older frozen image and a different model, system prompt
and tool transport. The new local arms additionally differ in native templates,
reasoning mode and checkpoint defaults. These traces support behavioral
comparisons and concrete environment fixes; they do not isolate a numerical
"coding fine-tuning advantage" or prove that one tool improvement alone would
close the gap.

## Backend checks precede capability conclusions

Coder-30B passed chunked-prefill equivalence and a real 131K-context probe.
Coder-Next exposed an installed Transformers 5.3.0 limitation: its recurrent
state is reused for one-token decoding, but reset for multi-token continuation
chunks. Creating the hybrid cache explicitly removed an initial cache error but
did not fix that semantic problem; the comparison probe rejected the result.
That prefill mode is now explicitly rejected by the exploration runner.

Ordinary 131K prefill then exhausted one B200's memory in the MoE temporary
tensors. Batching only the token-independent expert computation in groups of
8,192 fixed that memory issue while retaining full-prefix attention and
recurrent processing. A 16,401-token full-model comparison produced identical
logits; the 131K-context and short decoding checks also passed. Failed preflights
are infrastructure evidence, not failed kernel-generation trials.

See the [backend notes and reports](backend-validation/notes.json). Effective
model settings are archived. The three explicit sampling parameters are shared,
but other checkpoint defaults differ: Coder-30B uses repetition penalty 1.05.
The models also differ in tokenizer, reasoning mode, native tool format and
inference kernels. This is a comparison of complete agent configurations,
not an isolated experiment on the effect of coding fine-tuning.

No RL training or reward changes were made. Future training on constrained
trajectories must replay the same grammar when computing the relevant policy
probabilities; ordinary unmasked probabilities are not interchangeable.

## Next experiment suggested by this evidence

1. Provide an **on-demand public-reference export** that satisfies the same
   factory interface before adaptation. Mechanically remove irrelevant host
   boilerplate without supplying the 128-shape solution or preloading a starter.
   The current distinction between an accepted unchanged copy and a rejected
   lightly edited copy creates avoidable packaging work.
2. Expose explicit file-copy, bounded-read and exact-patch tools. A bounded read
   should return line numbers and the next unread line, so a truncated read
   does not silently become a gap in the model's reconstruction. Keep original
   sampled actions and report editing errors directly.
3. Test a guided early compile/check phase as a separate condition. The soft
   deadline is not enforcement, and successful editing is not successful
   compilation. Consider returning a failed submission as feedback while budget
   remains, rather than ending the episode on that action.

These are proposed follow-ups, not interventions applied to the recorded
trials. The independent correctness suite should remain unchanged. First test
whether these changes increase verified compilable/correct outcomes; do not
reinterpret engineering repairs or checker invocations as sampled successes.
