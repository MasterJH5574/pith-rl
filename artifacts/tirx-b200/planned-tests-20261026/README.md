# October 26 follow-up experiments

This study contains a completed **native OpenAI Codex first-correctness probe**,
a completed **24-seed Qwen GEMM reliability batch**, and completed **five attention
pilots per model** (DeepSeek and Qwen). RL training remains deferred. The launch
and recovery notes below retain the history; the completion summary is current.

## Completed rollout status

All planned model runs are complete: Qwen GEMM **19/24**, Qwen attention **3/5**,
and DeepSeek attention **5/5 completed episodes correct**, all DeepSeek successes
passing fresh rechecks. DeepSeek generated 17,533 tokens per completed success
on average; all five attention kernels have no tensor-core MMA in their reports.
The budget-interrupted attempt remains separate. The last two completions used
the validated rebuilt sandbox, so this is not five runs of one immutable image.
See [DeepSeek summary](attention-deepseek/summary.json). The subsequent
[October 29 Codex comparison and trace analysis](../codex-attention-20261029/README.md)
adds three DeepSeek/Codex and three native OpenAI/Codex attention successes; none
uses MMA. One native run required resuming after interruption. No additional
rollout batch is queued; RL remains deferred.

## October 28 resume status

The background Qwen queue completed: **19/24 GEMM episodes correct**, and
**3/5 attention episodes correct**. The five GEMM and two attention failures
hit the turn limit. Of the correct GEMM kernels, seed 110 uses native
`tcgen05.mma.cta_group::2.kind::f16`; the other 18 have no tensor-core MMA in
the evaluator report. All three correct Qwen attention kernels are scalar.
See [completed-run summary](completed-before-resume-20261028.json),
[seed 110 source](qwen-reliability/seed-110/kernel.py),
[emitted PTX](qwen-reliability/seed-110/model-kernel.ptx) and
[verified result](qwen-reliability/seed-110/result.json).

DeepSeek attention runs 01–03 all passed fresh rechecks. Run 04 was interrupted
by the **local conservative $2 proxy cap**, not provider account exhaustion;
its partial trajectory remains separate from completed episodes. The cap is
extended to $4 total on the same ledger to finish a fresh replacement and run 05.
A replacement is not a continuation of the interrupted context.

GPUs 4 and 5 were idle and passed actual CUDA allocation/synchronization probes
on October 28. No additional local-model runs are needed for the planned batch.
Restarting DeepSeek found missing files in the old Docker layers (`/bin/sh`
could not execute), so no model request was sent by that restart. The runtime was rebuilt in a separate private daemon from pinned package versions
and the archived corpus. SyncCheck, RaceCheck and all nine GPU attention cases
passed in the rebuilt image. Both `run-04-recovered` and `run-05` completed with correct kernels and fresh rechecks. Rebuilt-image results are identified separately; the
original image and completed study artifacts are unchanged. Current recovery
logs are in [runtime-recovery-20261028](runtime-recovery-20261028), and the
[resume record](resume-20261028.json) retains the budget/retry decision.
See [recovery validation](runtime-recovery-20261028/validation.json),
[recovered image manifest](runtime-recovery-20261028/recovered-manifest.json),
and [live recovery status](runtime-recovery-20261028/status.json).
The active private Docker socket is
`unix:///var/tmp/ruihangl-b200-recovery/run/docker.sock`; the isolated recovery
checkout is `/var/tmp/ruihangl-b200-recovery/checkout`. The original `/tmp`
daemon and damaged image are retained for diagnosis and are not used by these
resumed episodes.

The original launch notes below describe the October 26 setup, not current
completion status.

## Native Codex: first correct kernel is scalar

A fresh Codex CLI run used OpenAI `gpt-6-astra`, high reasoning, ordinary terminal
and file tools, and the upstream TIRx skills. It had no custom MCP bridge,
controller, evaluator/submission ABI, starter kernel, or instruction mandate.
The task was BF16 128³ `A @ B.T`, FP32 accumulation, stopping at first correctness.
The GPU was accessed through the native kcoral client.

Its **first candidate, v001, compiled and passed ten numerical cases** with exact
agreement against both CPU and GPU FP32 references rounded to BF16. Input
preservation, complete outputs, guards, repeatability, SyncCheck and RaceCheck
passed. The emitted PTX contains **zero tcgen05, mma.sync or wgmma instructions**;
it uses scalar FP32 FMA. The source computes one output dot product per thread.

| Milestone | Cumulative generated tokens | Elapsed upper bound |
|---|---:|---:|
| First candidate source | 2,559 | 72 s |
| First successful native compilation | 3,366 | 100 s |
| First GPU-verified correctness | 5,871 | 164 s |

Tokens include reported reasoning and the model response dispatching the relevant
tool. Times are tool-completion bounds, not instrumented compiler timestamps.
The full run used 8,874 output tokens including final inspection/report writing.
This is one clean run, with an agent-written numerical suite and native Codex
context settings, not a matched statistical controller comparison.

The agent explicitly chose an independent dot product to avoid shared memory and
barriers. It repaired an incorrect module import, compiler target scoping and
Torch-vs-NumPy checker inputs without changing its kernel algorithm. First
correctness is therefore not evidence that a model will discover tensor-core
optimization. A separate performance phase, preferably also on larger GEMM,
would test that question without making an instruction family mandatory.

Review: [prompt](native-codex-clean/prompt.txt),
[kernel](native-codex-clean/workspace/candidates/v001/kernel.py),
[PTX](native-codex-clean/workspace/candidates/v001/artifacts/kernel.ptx),
[GPU result](native-codex-clean/workspace/candidates/v001/artifacts/remote_result.json),
[checker reports](native-codex-clean/workspace/candidates/v001/artifacts),
[agent report](native-codex-clean/workspace/README.md),
[raw session](native-codex-clean/raw-session.jsonl),
[audited summary](native-codex-clean/summary.json),
[audit script](analyze_native_clean.py).
Both native attempts, complete session traces, outputs, package versions and the
installed skill corpus are saved in the verified
[durable archive](native-codex-complete.tar.gz)
([SHA-256](native-codex-complete.sha256)).

An earlier attempt is retained in [native-codex](native-codex/summary.json). It
also produced a scalar correct kernel, but login-shell startup injected an old
TVM source tree and broke TIRx-lite/checkers. It is **not counted as a clean
baseline**. CPU Torch was installed in the native harness environment, and the
repeat used an empty `ZDOTDIR` plus empty `PYTHONPATH` to load pinned installed
packages. The [clean checker probe](native-env-clean-probe.json) passed both
checkers before the repeat. The successful run needed no custom kernel contract.

The older OpenAI Codex tensor-core result used our custom tools and explicitly
required tensor-core instructions; it does not answer this unrestricted question.
Likewise, previous Qwen results came from our controller only: we have not run
Qwen through Codex or DeepSeek Harness. Previous unrestricted DeepSeek successes
through all three integrations were scalar.

## Testing status and GPU scheduling

- [Qwen queue status](qwen-queue-status.json): the frozen GEMM batch runs first,
  followed by attention seeds 200–204. [Queue supervisor](run_qwen_queue.py).
- [GEMM seed 100](qwen-reliability/seed-100/result.json) passed correctness in
  11,544 generated tokens. This is **one completed episode**, not a reliability
  estimate. It is scalar and slow (~1.18 ms); success does not imply performance.
- [DeepSeek attention status](attention-deepseek/status.json): five sequential
  direct-controller runs, with a $2 study cap and 100,000 generated tokens per
  episode. [Supervisor](run_attention_deepseek.py), [API ledger](attention-deepseek/proxy/ledger.json).

GPUs are shared and availability changes during preflight. We only launch local
inference after idle/process checks; the known unusable GPU is excluded. The
first seed used GPU4. Subsequent preflight rejections are preserved separately
and may be retried only before an episode starts. Completed model failures are
never resampled. The remote B200 judge is separate and shared via a file lock.
A `running` queue stage can include model-hash verification before inference;
consult the seed directory/log for actual episode progress.

The unchanged GEMM batch runs from
`/tmp/ruihangl-b200/reliability-20261026/frozen-checkout`, reconstructed from root
HEAD plus the previous after-cleanup source archive. Current source adds attention
and intentionally fails that older frozen source-hash check.

## Attention task and validation

Single-head BF16 causal sliding-window attention: S=128, D=64, window=17 including
the current row, score scale 1/8, FP32 accumulation. No starter, specific reference
hint, instruction mandate or speedup gate. Related public zoo implementations
remain available. This is a separate small task, not an official benchmark score.

[Manifest](attention-manifest.json) pins the image, source hashes, models' planned
runs and settings. [Source overlay](attention-source.tar.gz) applies over the
[tracked base repository](attention-base-repo.tar.gz). The pilots run from an
isolated snapshot, not the changing main checkout. The same provider-neutral
profile, 48 tool-call budget and 131,072 context setting are used; DeepSeek has
low reasoning effort and Qwen its native thinking protocol.

Validation passed **58 unit tests** and the independent NumPy float64 oracle
agreed with Torch across nine semantic cases. An operator-written positive kernel
passed both CPU checkers, NumSim and all GPU cases. Six compiled negative variants
were rejected: wrong window, full causal, noncausal, wrong K indexing, missing
output and mutated input. These fixtures are never exposed to rollout agents.

Evidence: [unit tests](attention-unit-tests.log),
[positive checked evaluation](attention-validation/known-correct-01-result.json),
[NumSim](attention-validation/numsim-probe.json),
[GPU negatives](attention-validation/gpu-validation-summary.json).
The initial DeepSeek launch failed before any API request because the isolated
snapshot omitted the tracked `slime` package. The base repository was restored;
[that preflight attempt](attention-deepseek-preflight-failed/CAUSE.txt) is retained.

Inspect the [task prompt](../../../setup/tirx-b200/prompts/attention-causal-window.txt),
[model tool documentation](../../../setup/tirx-b200/docs/ATTENTION.md),
[independent oracle](../../../setup/tirx-b200/attention_reference.py),
[GPU worker](../../../setup/tirx-b200/attention_worker.py), and
[task integration](../../../examples/tirx_agent/explore_b200.py).
Timing uses a straightforward Torch FP32 masked-attention reference; it is not an
optimized attention performance baseline. Five runs per model will be a pilot,
not proof of broad cross-task reliability.
