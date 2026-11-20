# Attention: Codex instruction-choice pilot, October 29

## Completed results

**All six new trials reached correctness; none of the first correct kernels uses
MMA.** All six passed an independent nine-case GPU check. Native trial 3 required
resuming the same session after a process interruption; it is not a third
uninterrupted run. No trial was replaced or optimized after correctness.

| Attention model / harness | Correct episodes | MMA among correct | Evidence |
|---|---:|---:|---|
| DeepSeek Flash / Codex, shared tools (new) | 3/3 | 0/3 | [summary](deepseek-summary.json), [full study summary](summary.json) |
| OpenAI gpt-6-astra / native Codex (new) | 3/3, one resumed | 0/3 | [native summary](native-summary.json) |
| DeepSeek Flash / our controller (prior) | 5/5 completed, plus separate budget interruption | 0/5 | [prior study](../planned-tests-20261026/README.md) |
| Qwen3.8-27B / our controller (prior) | 3/5 | 0/3 | [prior study](../planned-tests-20261026/README.md) |

“MMA” here covers emitted `tcgen05.mma`, `mma.*` (including `mma.sync`), and
`wgmma.*`, rather than only the evaluator's narrower tcgen05 flag. Saved PTX for
all six new kernels has none of these instructions and does contain scalar FMA.
The successful older attention kernels' generated CUDA/PTX were also inspected.
This table is attention only. In the separate Qwen GEMM batch, **1/19 correct
kernels uses tcgen05**: [seed 110 source](../planned-tests-20261026/qwen-reliability/seed-110/kernel.py)
and [PTX](../planned-tests-20261026/qwen-reliability/seed-110/model-kernel.ptx).
That episode adapted a public tensor-core GEMM reference, including correcting
its small-shape launch. The earlier unrestricted native Codex GEMM probe was
scalar too. No new DeepSeek-harness arm was run in this attention pilot.

## What the traces show

1. **Changing the harness did not produce a tensor-core first solution in this
   pilot.** All three DeepSeek/Codex candidates assign an entire row to one
   thread. Native OpenAI runs 1 and 3 do the same; run 2 uses a CTA per row,
   shared score storage and a barrier. These are algorithmically valid but
   materially different parallel mappings, despite all being scalar.
2. **The agents did study the corpus.** DeepSeek consulted the wiki, RMSNorm,
   BF16 conversion examples and KDA/softmax code. It reused low-level load/store
   and conversion patterns rather than adapting a tensor-core attention kernel.
   Native agents likewise read the public APIs and constructed a small direct
   implementation. The candidate source edits show scalar implementations;
   there was no observed authored MMA candidate followed by a scalar fallback.
   Merely reading a file that contains MMA is not an MMA implementation attempt.
3. **Much of the repair work was integration work.** DeepSeek repaired pointer
   annotations, constants and submission/export compatibility, and used checker
   and compilation feedback. Native agents had to build their own test drivers:
   target scopes, checker input types, numerical-reference self-checks, and the
   local/remote package boundary all caused repairs. Native run 3 initially
   imported a package absent on the remote service, then uploaded the needed
   inspection code. The correct kernel itself remained its first draft.
4. **Instruction family is an incomplete performance measure.** The three new
   DeepSeek/Codex scalar kernels measured 233.6, 341.6 and 222.3 microseconds.
   Prior direct-controller scalar kernels ranged from about 2.8 to 148.5
   microseconds; these span two runtime images. There is no evidence here that
   using Codex automatically improves speed. No native-arm timing claim is made.
5. **This experiment measures first correctness, not ability to optimize.**
   Both prompts stop at correctness and have no minimum speed requirement.
   On a small 128-row, 17-key-window task, a scalar implementation is a plausible
   low-complexity first choice. The common stopping rule is a plausible reason
   for the shared behavior, not a demonstrated causal result. These observations
   do not establish an inability to implement MMA or equality of model capability.

The next informative experiment would give every model the same additional
optimization budget after correctness, expose measured latency, and ask it to
improve speed without prescribing instructions. Track latency improvement,
reference reuse, and the first appearance of MMA. A larger attention/GEMM case
would then test a workload with more opportunity to amortize tensor-core setup.
Neither optimization phase nor RL training has been started.

## Tokens and cost

DeepSeek/Codex generated **8,004 / 15,521 / 15,315** tokens, mean **12,947**.
The prior direct-controller mean is 17,533 over five completed episodes, but
only two used this recovered image: their mean is **13,203**. The closest
available comparison is therefore about **2% fewer** generated tokens through
Codex, based on just three versus two runs. This is not evidence of statistical
equivalence, and the completed-success mean excludes the preserved earlier
budget interruption. Provider/proxy accounting gives a conservative total cost
of **$1.1042** for the three new DeepSeek runs, below the $3 cap.

Native runs 1 and 2 reported 10,667 and 13,023 output tokens for the full episode,
including validation code and final reporting. Native run 3's original process
interrupted before all usage was recorded, so no complete token total is claimed.
Different model tokenizers and native/shared validation work also prevent a
clean cross-model token-efficiency interpretation.

## Review the evidence

- DeepSeek [run 1 source](deepseek-codex-01/bridge/kernel.py),
  [run 2 source](deepseek-codex-02/bridge/kernel.py),
  [run 3 source](deepseek-codex-03/bridge/kernel.py).
  Each directory contains `raw-session.jsonl`, the evaluator's `bridge/recheck.json`,
  and `instruction-audit/kernel.ptx` plus its audit report.
- Native [run 1 source](native-01/workspace/candidates/candidate_001/kernel.py),
  [run 2 source](native-02/workspace/candidate_01/kernel.py),
  [run 3 source](native-03/workspace/candidates/candidate_001/kernel.py).
  Each directory contains the complete saved workspace, CLI/raw-session logs,
  `independent-recheck.json` and `instruction-audit/summary.json`.
- Independent rechecks used the same nine-case task oracle, BF16-rounded CPU
  references, atol=rtol=0.01, input preservation, finite/complete outputs and
  output guards. Runs 1 and 2 replay the unchanged agent-exported host libraries.
  Run 3 had saved CUDA/PTX but no host library; its unchanged, hash-checked source
  was independently recompiled on the same GPU service with the same compile
  pipeline. That distinction is recorded in its audit.
- [Native interruption record](native-03/interruption.json): runner exit 120,
  empty stderr, exact cause undetermined. The filesystem had been nearly full,
  but no disk-error message was captured. Original trace/workspace are preserved;
  `resume-*` files record continuation of the same candidate without operator
  kernel changes or solution feedback.
- [Binary recheck utility](check_native_binary.py),
  [source recheck utility](check_native_source.py),
  [PTX audit](audit_native_ptx.py), [summary builder](summarize_study.py).
  Initial operator replay attempts failed because nested byte arguments were
  unsupported; the corrected adapter serializes the case packet as one argument.
  Those logs remain preserved and are not model failures.

## Original study design

Three independent trials per arm, all without a starter or an instruction-family
requirement. Task: BF16 causal sliding-window attention, S=128, D=64, window=17,
FP32 accumulation, score scale=1/8, atol=rtol=0.01. Stop at first compiled,
GPU-verified correct kernel. No performance optimization phase is requested.

- **DeepSeek Flash through Codex:** low reasoning effort, same shared tools,
  prompt, 48-call budget, 131072 context setting and independent evaluator as the
  direct-controller attention pilots; recovered image `db24a1590226…`.
- **OpenAI Codex directly:** `gpt-6-astra`, high reasoning effort, ordinary terminal
  and editing tools plus upstream TIRx skills and native kcoral client. No custom
  MCP, evaluator interface, submission ABI or starter. The agent designs and runs
  its numerical checks; those reports and artifacts require independent audit.

This is an exploratory instruction-choice comparison, not a full factorial test
of model capability or a controlled token-efficiency benchmark. The native arm
also changes tools, reasoning setting, budgets and validation procedure. Three
runs cannot establish a reliable probability of choosing tensor cores.

[Manifest](manifest.json) · [native prompt](native-prompt.txt) ·
[study status](study-status.json) · [DeepSeek status](deepseek-status.json) ·
[native runner](run_native.py) · [shared-tool runner](run_deepseek.py).
The arms run serially to avoid GPU-lock waits consuming a model's tool timeout.
DeepSeek has a $3 study cap and 100000 generated-token cap per run. The old
budget-interrupted study remains unchanged. Artifacts are preserved under this
new directory; no completed episode is silently resampled.

Primary endpoint: emitted MMA family in the **first verified correct kernel**,
checked against source/compiled artifact identity. Also inspect whether a run
attempted MMA before falling back, what references it read, and why it selected
its implementation. Source mentions of `tcgen05`, comments, example files and
unused kernel helpers are not evidence of executed MMA.

Existing context: [previous completed attention/GEMM study](../planned-tests-20261026/README.md).
The closest matched direct-controller comparator consists of two DeepSeek runs
on the recovered image; three earlier direct runs used the original image.
Their first-correct instruction-family observation is available across all five,
but timing/token comparisons must retain that environment distinction.

The native Python environment was freshly installed under `/var/tmp` from the
pinned harness/development requirements after the earlier `/tmp` runtime damage.
The [CPU checker probe](native-env-probe.json) passed both SyncCheck and RaceCheck.
Public skills/corpus come from the archived native-run skill package; no prior
solutions or operator-written validation kernels enter the model workspaces.
The shared launcher and terminal audit differ from their source snapshot only
in the private Docker socket location. Codex provider overrides follow the
[official configuration documentation](https://learn.chatgpt.com/docs/config-file/config-advanced).
