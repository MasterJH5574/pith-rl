# Learnings from continued optimization

Six no-starter acquisitions were each forked into latency-only and latency-plus-
profiling continuations, with up to 32,768 additional generated tokens per arm.
All 12 continuations finished with a rechecked correct incumbent. See
[measurements](STATUS.md) and [source-linked audit](completed-results-audit.json).
There were three pairs per model on one 128³ BF16 GEMM task; these are exploratory
results, not a broad model ranking.

## What changed our understanding

**Stopping at first correctness concealed optimization capability.** All six
DeepSeek continuations improved latency; five ended with `mma.sync`, although all
three acquisition kernels lacked MMA. No instruction family was required. This
demonstrates the combined effect of an explicit optimization objective, more
inference budget, and a verified starting checkpoint. It does not isolate those
factors or test RL/reward adaptation.

**A first working MMA kernel is only one milestone.** DeepSeek 303's latency arm
obtained a correct MMA kernel around 20.35 µs, then tested launch/tile changes to
reach about 2.06 µs. Its commands increased the number of CTAs and reduced the
work per CTA, with intermediate numerical evaluations. Instruction presence
alone would miss most of this improvement. None of the final kernels uses
`tcgen05`; this tiny task does not establish that TCGEN05 is the best choice.

**Successful reference use is more than discovery.** DeepSeek read GDN/KDA
implementations and the PTX fragment-layout documentation, checked generated code,
ran NumSim/SyncCheck/RaceCheck, and evaluated successive configurations. Qwen 303
also read PTX and attempted MMA, but its NumSim mismatch led to extensive checker
inspection and a self-written CPU simulation; the GPU then confirmed 16,349 of
16,384 output elements failed. It restored the verified SIMT kernel near budget
exhaustion. The useful improvement target is converting evidence into a small,
independently tested repair, not merely encouraging more documentation reads.

**Some failures are environmental.** Qwen 301's profiling branch used its budget
investigating compilation/synchronization and never explicitly called evaluate
in continuation. Terminal evaluation rejected its draft because the checker did
not support vectorized loops. That is incomplete checking, not proof that the
kernel is numerically wrong; the draft also had unresolved synchronization
questions. Its failure cannot be cleanly attributed to model capability.

**Counters are useful evidence, but not a proven default improvement.** Profiling
was faster in two DeepSeek pairs and approximately tied in the third. For Qwen it
was faster in one pair and worse in two; the latter retained unchanged source.
Keep latency-only as the control. Test concise, source-matched counters on demand
or after a stalled improvement, without automatically prescribing an optimization.

**The remaining gap was not a hard context-window cutoff.** No continuation hit
the context limit. Five Qwen branches exhausted their generation budget; DeepSeek
used 17.7–28.4k tokens. Larger context alone is not an evidenced remedy. These
observations do not exclude distraction or prefill costs from lengthy history.

The DeepSeek numerical failures in this comparison came from deliberate
computation-free timing probes, not evidence of repairing broken MMA layouts.
The correctness-gated evaluator appropriately withheld benchmark latency from
those probes. Any future calibration facility should report a separately labeled
trusted measurement rather than treating an invalid GEMM as a valid candidate.

## Next steps, in order

1. Improve diagnostic clarity first: distinguish checker unsupported/incomplete,
   compile failure, and numerical failure; reproduce the vectorized-loop case.
   Offer a concise path to a small compile/NumSim/GPU probe before a large rewrite.
   Preserve correctness checks and the best verified source. No hard draft deadline
   or MMA requirement is justified by these results.
2. Run one controlled compaction comparison from the same first-correct checkpoints:
   full history versus a factual compact handoff, both with latency-only feedback,
   identical workspaces and 32,768 additional generated tokens. Reuse these
   checkpoints as an engineering pilot; use fresh acquisitions for confirmation.
   Count all summary generation and keep the original evidence immutable.
3. After that comparison, measure trusted SIMT, MMA and TCGEN05 implementations
   across larger GEMM shapes. Select a task where the measured performance gap
   makes advanced instructions useful, then test whether models discover them
   organically. Keep instruction choice unrestricted and assess latency, not
   instruction count. Test alternative profiling presentation separately.

Compaction is an untested intervention; see the separate
[offline study summary](../compaction-study-20261101/README.md).

## Diagnostic follow-up

Recommendation 1 is implemented and regression-tested; see the
[environment-fix report](../environment-friction-20261101/README.md). The archived
Qwen vectorized draft also contained an invalid barrier scope and misaligned
shared-memory vector stores. Manually correcting both passed the independent GPU
suite. This is a diagnostic reconstruction, not additional model success.
Recommendations 2 and 3 remain on hold at the user's request.
