# Reward revision: decision and validation plan (2026-11-03)

Outcome: [v2 selected and validated for the two calibrated tasks](reward-validation-20261103/README.md). The remainder records the original plan; [current scoring](REWARDS.md). This plan precedes any
compaction implementation. The [GRPO normalization design](compaction-study-20261101/RL-DESIGN.md#frozen-v1-decisions-2026-11-03-design-only) and
[summary prompt](../../setup/tirx-b200/prompts/compaction-v1.txt) are settled
independently of the raw reward. No inference or RL run is required for replay.

## Evidence

[Per-outcome replay](optimization-20261101/reward-replay.csv) uses the 12
final rechecked correct reports from the 128³ GEMM optimization study. Each
row references its original file and source hash. There are six acquisitions
forked into paired continuations, not 12 independent GRPO siblings.

- Current reward: 11 at the +2 ceiling (6.78–19.07× reference speed), one at
  the +0.5 floor (0.033×). A single threshold of 5% latency improvement over
  this same reference would likewise lump the 11 together. This comparison
  is not a reproduction of CUDA Agent's two-baseline reward.
- Proposed natural log(1 + speedup): 0.0328–2.9992. This restores ordering
  but does not show that every difference is real.
- Noise check: take all correct eligible */*/evaluations/preflight-*.json in
  that study, deduplicate by (service instance, request ID), and group the
  ratio baseline_ms / latency_ms by source SHA. There are 64 measurements,
  41 distinct sources, 16 measured more than once. Across the repeated
  sources, median max/min minus one is 0.38%; maximum is 9.82%. These are
  observed ranges with unequal repeat counts, not a confidence interval or
  a transferable tolerance. Reference timing variation is included.

## Why compare two reward families

[Kevin §3.2](https://arxiv.org/html/2507.11948v1) scores correct kernels by
speedup plus a correctness bonus; it reports undesirable behavior from
rewarding intermediate milestones. [CUDA Agent](https://cuda-agent.github.io/static/pdf/CUDA_Agent_Arxiv_Version.pdf)
uses discrete margins over two references to reduce outlier influence and
easy-task bias. [Dr. Kernel §3](https://arxiv.org/html/2602.05885v1) emphasizes
trustworthy execution checks and isolated timing. These motivate a correctness
gate, noise-aware comparison and a threshold comparator; none validates our
particular scalar transform or a universal 5% margin.

## Revision plan and release gate

1. Keep acquisition and optimization metrics separate: correctness yield,
   fastest independently rechecked latency and cost remain reported in raw
   units. For the primary reward candidate use R = ln(1 + T_ref / T_candidate)
   for a verified eligible kernel; -1 for a gradable episode with no valid
   candidate. Choose the fastest verified snapshot, then score its fresh
   recheck. ABI violations and demonstrated kernel failures are failures;
   infrastructure faults or unadjudicated checker coverage are not numerical
   evidence. If they make the outcome ungradable, retry the exact evaluation
   or withhold the group and report the reason, rather than replacing a
   hard sibling with a newly sampled one. Keep raw timing and provenance.
2. Replay GEMM acquisition and attention outcomes separately, including
   failures and repeated measurements. Compare the current curve, log1p and
   a discrete alternative with pre-declared per-task reference milestones.
   Choose milestones/calibrate timing noise on calibration data; hold out
   whole sources/checkpoints for validation. Report coverage, saturation,
   distinct scores beyond noise, and within-task advantage variation on actual
   matched groups when available. Do not simulate independent GRPO groups
   from forks or pool different tasks/models.
3. Before adopting the score, calibrate repeat timing per task on the fixed
   device/protocol. Use paired median timings for borderline comparisons; if
   repeats do not resolve the difference, tie their performance credit under
   a fixed calibrated rule. Repeated copies of identical code must not get
   systematic preference. Check ordering of clear wins, reject invalid/faulty
   results and timing outliers, and ensure no all-correct/all-equivalent group
   gets unit-scale advantages from timing jitter alone. No instruction,
   compilation, summary, or extra-evaluation bonus.
4. Promote log1p only if it preserves material verified wins across supported
   tasks and passes those noise and failure checks; otherwise use calibrated
   milestones or revise the timing protocol before promotion. Version the
   selected raw reward and calibration alongside historical v1 results, and
   validate it in the evaluator before implementing minimal inference compaction.
   An offline decision is not proof of RL learning.
