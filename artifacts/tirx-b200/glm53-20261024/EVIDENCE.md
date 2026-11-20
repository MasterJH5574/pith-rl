# GLM-5.3-Flash no-starter trials

Neither completed trial produced an eligible kernel. The larger-budget trial did
write native TIRx-lite code and emit PTX containing `tcgen05.mma`, then invoked
both checkers. Both stopped with a `cp.async` destination-alignment error. Its
context was exhausted before another repair; no GPU evaluation occurred.

These are outcomes for the pinned runtime, task, authoring contract and budgets
below, not a universal claim about this model's ability. Neither trial received
a task-specific starter. Public library examples were searchable references.
No operator supplied a kernel, repaired its workspace, or replaced a sampled action.

## Completed trials

| Run | Native reasoning / seed | Context / allowed turns | Recorded generations | Outcome |
|---|---|---|---|---|
| [First trial](runs/glm53-no-starter-47-chunked/actions.md) | Max / 47 | 32,768 / 48 | 28 | Context limit; no kernel written |
| [Refined trial](runs/glm53-no-starter-48-progress/actions.md) | Low / 48 | 65,536 / 64 | 45 | Native PTX emitted; both checkers stop on alignment error; context limit |

The first trial used 890 initial prompt tokens, 9,847 sampled tokens and 22,031
tool-observation tokens, in 2,419.32 seconds. It read the exploration guide,
public TIRx GEMMs, TIRx-lite APIs, the Colfax Blackwell tensor-memory article,
and descriptor/MMA/TMEM-load patterns, but never produced the draft requested
by turn 8.

The refinement added visible remaining-budget counters, used actual native Low
reasoning, and doubled the context allowance. It used 901 prompt tokens,
24,477 sampled tokens and 40,158 observation tokens, in 6,212.90 seconds.
It made 27 recorded knowledge-base commands. This exploratory comparison changes
several settings and the seed; it does not isolate a causal effect of any one change.

## What the refined trial actually did

At turn 22 it wrote its [first native candidate](contract-diagnostic/initial-kernel.py),
using explicit TMA, tcgen05 MMA and tensor-memory instructions, then called the
PTX dump tool. The [rejection](contract-diagnostic/model-dump-report.json) came
from the declared authoring contract: it supplied helper functions and a host
argument instead of the required single inline export.

The model read the contract but initially misinterpreted it as forbidding
arguments to `@txl.kernel(...)`. A [fixture recheck](contract-diagnostic/decorator-validation.json)
against the exact validator snapshot confirms those arguments are accepted.
An independent isolated CPU probe of the original draft, with the authoring
filter bypassed, also found a native API error: parameter `a` lacked an annotation.
The [probe output](contract-diagnostic/stdout.log) and [configuration](contract-diagnostic/probe-config.json)
are operator diagnostics; they caused no GPU execution, reward or model-visible feedback.

The model then replaced TMA host setup with a manual shared-memory copy path.
It consulted a Blackwell block-sparse-attention kernel's `cp.async` sequence,
wrote a new draft at turn 35, and iterated using dump errors. It removed nested
helpers and a list comprehension, repaired symbolic Python control flow and an
indentation error, restored a missing lane variable, and replaced an implicit
shared-memory load rejected by TIRx-lite's low-level IR checker with an explicit load.

Turn 44 successfully [dumped PTX](runs/glm53-no-starter-48-progress/model-kernel.ptx)
containing tcgen05 MMA. The [dump report](runs/glm53-no-starter-48-progress/model-dump-report.json)
and [last source](runs/glm53-no-starter-48-progress/last_kernel.py) agree on SHA-256
`e31a7863a36dfdf7c520f85f74001926df8646a13f4e1699b7c651d6cb2ac2dc`.
This establishes actual model-authored low-level code and PTX emission, not a
correct GEMM or a measured GPU execution.

At turn 45 the model explicitly invoked both
[Synccheck](runs/glm53-no-starter-48-progress/model-synccheck-report.json) and
[Racecheck](runs/glm53-no-starter-48-progress/model-racecheck-report.json).
Both returned `error` with an `engine_error` finding: the `cp.async` destination
requires 16-byte alignment on lane 0. This is an execution/alignment failure,
not a reported data race. No further generation followed because the context
was full. The model never called `evaluate` or `submit`, so there is no GPU
correctness or timing result for this candidate.

## Runtime and trajectory validation

The local FP8 checkpoint is revision `eb9eb208eb0d988989d07a6a12d0fdeb5f52574a`,
with 328,337,455,672 bytes of weight files. [Identity and hashes](identity.json)
and [package versions](environment-freeze.txt) identify the model and runtime.
Transformers 5.20.2 loads it across two B200s. The loader preserves 68 BF16 gate
projection tensors through a module rename. The completed runs' loading reports
contain no missing, unexpected or mismatched keys and no loading errors.
The pinned FP8 inference-kernel revision is recorded in the identity file.

Serial weight loading and expandable CUDA allocations avoid transient memory
peaks. Chunked prefill with 1,024-token chunks avoids the full-prompt sparse
attention memory failure described below. A [2,065-token probe](runs/glm53-no-starter-47-chunked/chunked-prefill-probe.json)
compared one greedy output token with and without chunking: the top token
matched and KL divergence was about 7.27e-7. Maximum absolute logit difference
was about 0.8984. This is a limited numerical sanity check, not bitwise
equivalence. The first two actions matched the earlier unchunked pilot, then
sampling diverged; these are distinct runs rather than an exact replay.

The first run's historical `run_config.json` says `reasoning_effort: high`, but
that launcher option originally applied only to Harmony. Its actual GLM prompt
used the cached template's **Max** default. Initial input IDs and the archived
controller are authoritative. The refined run passes **Low** explicitly;
[template checks](reasoning-control-validation.json) and
[live prompt verification](progress-live-validation.json) confirm the setting
and the model-visible budget counters. The generic Qwen thinking toggle does
not disable reasoning in this GLM template.

Independent audits verified every original sampled token, behavior log
probability and loss mask, command/action alignment, and all native tool-response
boundaries: [27 boundaries in the first trial](runs/glm53-no-starter-47-chunked/audit.json)
and [44 in the refinement](runs/glm53-no-starter-48-progress/audit.json).
The [full archive](trajectories.tar.gz) contains all seven terminal GLM runs,
including setup failures, process logs and per-run implementation snapshots.
All 657 archived file members were decompressed and checked against
[raw-source SHA-256 hashes](archive-member-sha256.json).

## Excluded setup attempts and pilot

| Run suffix | Reason |
|---|---|
| `47` | CUDA device unavailable during a three-device load; no generation |
| `47-retry` | Offline versioned FP8 kernel cache miss; no generation |
| `47-verified` | Transient weight-conversion memory failure; no generation |
| `47-serial-load` | Eight-generation pilot stopped after detecting a duplicated GLM observation-role delimiter |
| `47-native` | Corrected native boundary; 12 generations, then full-prefill OOM near 17,000 input tokens; no kernel |

None counts as a model-capability failure. Original records are preserved.
The known corrupt boundary is rejected by the [negative audit](negative-native-boundary-check.json).
The corrected OOM pilot passed token alignment and 11 native-boundary checks
before its runtime failure. GLM samples `<|observation|>` as its stopping
delimiter, so the controller appends only the tool-response body.

See the [combined study summary](combined-study-summary.json) for cross-model
outcomes and the [reproduction guide](../../../setup/tirx-b200/README.md) for commands.
