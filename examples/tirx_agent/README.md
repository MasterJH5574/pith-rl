# TIRx rollouts: findings and current status

[November 10 runtime update and resumed pre-RL study](../../artifacts/tirx-b200/rc0-20261110/README.md). The historical results below remain unchanged.

Updated October 29, 2026. **No-starter kernel generation works through our
controller. Reliable fast kernels and RL learning remain unproven.**

The tested tasks are BF16 `A @ B.T` (128³) and causal sliding-window attention
(S=128, D=64, window=17), with FP32 accumulation. These are small custom tasks,
not a full official TIRx benchmark. Agents start with an empty workspace, can
search/copy public examples, and stop at the first verified correct kernel.
There is no required instruction family or minimum speedup.

## Results

Each denominator counts independent rollouts, not candidate drafts within one
rollout. MMA counts refer to correct kernels, not mentions in source comments.

| Model / harness | Task | Correct / rollouts | Correct kernels using MMA |
|---|---|---:|---:|
| Qwen3.8-27B / our controller | GEMM | 19/24 | 1/19, tcgen05 |
| Qwen3.8-27B / our controller | Attention | 3/5 | 0/3 |
| DeepSeek Flash / our controller, neutral profile | GEMM | 5/5 | 0/5 |
| DeepSeek Flash / Codex, shared tools | GEMM | 4/5 | 0/4 |
| DeepSeek Flash / DeepSeek Harness, shared tools | GEMM | 5/5 | 0/5 |
| DeepSeek Flash / our controller | Attention | 5/5 completed* | 0/5 |
| DeepSeek Flash / Codex, shared tools | Attention | 3/3 | 0/3 |
| OpenAI gpt-6-astra / native Codex | Attention | 3/3† | 0/3 |

*One separate budget-interrupted DeepSeek attempt is retained; the five
completions span two runtime images. †One native Codex session was interrupted
and resumed with the same candidate. The earlier unrestricted native Codex GEMM
probe also passed with a scalar kernel. Qwen has only been tested through our
controller. Small samples and differing settings prevent a universal ranking.

Evidence: [GEMM harness comparison](../../artifacts/tirx-b200/harness-qwen38-20261026/README.md),
[Qwen reliability and attention](../../artifacts/tirx-b200/planned-tests-20261026/README.md),
[native/shared Codex attention](../../artifacts/tirx-b200/codex-attention-20261029/README.md).

## Lessons

- **The environment was part of the original gap.** Runnable references, CPU
  Torch, native tool formatting, editing support, visible diagnostics, failed
  submission feedback and terminal evaluation made repair possible. Supporting
  factories/host tensor-map setup and removing mandatory tcgen05 admitted valid
  solutions. Several changes occurred together; we cannot assign each a causal
  success-rate improvement.
- **More drafts did not necessarily mean learning.** Older checkpoints repeatedly
  failed on BF16 stores, unavailable APIs, zero-sized launch grids and submission
  structure. Some failures were interface friction; others persisted after clear
  feedback. The newer tested Qwen checkpoint succeeds, but its five GEMM and two
  attention failures still exhausted the turn budget. Tool improvements do not
  guarantee sufficient model capability.
- **Reference discovery now happens.** Copying the directly matching 1024 GEMM
  verified the evaluation flow; adapting its coupled tile/launch constraints to
  128 was harder. Qwen's tcgen05 success adapted that public reference. Attention
  agents reused API/conversion patterns and wrote scalar algorithms instead.
- **First correctness and performance are different endpoints.** All eight correct
  direct-controller attention kernels and all six new Codex attention kernels
  were scalar. Scalar implementations still vary greatly in parallelism and
  latency. Stopping immediately at correctness offers little evidence about
  whether a model can discover faster mappings or MMA during optimization.
- **Token comparisons must include failures and runtime differences.** On GEMM,
  direct/minimal and Codex means were 12,120 versus 12,012 generated tokens among
  successes, both 4/5; all output per success was 21,328 versus 29,193. The longer
  neutral profile achieved 5/5 at 19,922 and remains the default. On attention,
  the closest recovered-image comparison is 13,203 direct versus 12,947 Codex,
  based on only two versus three runs. No statistically established harness gap.
- **The KDA archive is a different experiment.** It shows sustained reference
  study, API probes, numerical prototypes and repair across a much larger task
  and budget. Only its first agent begins without a candidate; later agents
  inherit work. It cannot isolate a model or harness advantage over our pilots.
  [KDA analysis](../../artifacts/kda-trace-analysis/README.md).

Correct scalar kernels are eligible for correctness-plus-speed reward; failures
still receive −1. Intermediate milestones are diagnostics, not shaped rewards.
No RL training has been validated. Local trajectories retain sampled IDs/log
probabilities; API traces provide behavioral evidence, not on-policy RL samples.

## Read next

- [Recommended next experiments](../../setup/tirx-b200/NEXT.md): optimize after
  correctness, then test a larger workload; RL remains deferred.
- [Review guide and reproduction](../../setup/tirx-b200/README.md): code, prompts,
  model environment, evaluator and trace reading order.
- [Cleanup record and validation](../../artifacts/tirx-b200/cleanup-20261029/README.md).
  Historical trials remain sealed; cleaned defaults use separately pinned runtimes.
