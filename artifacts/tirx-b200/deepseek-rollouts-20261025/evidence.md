# Evidence and interpretation

The study started October 25, 2026 in America/New_York; raw UTC timestamps are
October 26. The provider's `/models` endpoint identifies `deepseek-flash` as
DeepSeek-V4.1-Flash. The [provider table](https://api-docs.deepseek.com/quick_start/pricing/)
currently maps that alias to V4.1-Flash-1017, but individual responses report
the alias rather than an immutable deployment revision. That limits claims of
exact reproducibility across later API runs.

## Fixed experiment

The task is BF16 128×128×128 C=A@B.T, FP32 accumulation, native sm_100a tcgen05
MMA and TMEM. Each isolated workspace starts empty, with public TIRx/PTX/kernel
references available through ordinary shell searches. The neutral guide names
no GEMM implementation or 1024 invocation. No exporter or forced draft deadline
was added. Failed submissions produce repair feedback while budget remains.

All nine attempts share image
`sha256:916d6dbdb6e73bbeceb01134297307a4072adba1e8d36ecbc0d7a063ca0a6b97`,
the same three task tools, 4096-token observation cap measured with the pinned
GPT-OSS tokenizer, and the existing independent B200 judge. The judge's CPU
checks run separately from the model's own development checks. GPU requests
are serialized through the existing judge lock. Success stops search and runs
a fresh GPU recheck on immutable bytes; there is no performance optimization
requirement. Both GPU requests must pass all nine cases and preserve inputs.

The shared hard budget is 48 **task-tool calls**. DeepSeek requests use reasoning
`high`, a 32768-token per-response output cap, provider-default temperature
(reported as 1.0), and no seed. Context is set to 131072. The direct controller
checks reported input/output against that limit; Codex also has a 120000-token
compaction threshold. None of the six Codex sessions compacted, and none of the
DeepSeek requests exceeded the context setting or ended incomplete.

The direct API loop is a separate evaluation adapter around the same MCP tools
and evaluator. It does not fabricate token IDs/logps to pass API data through
the tokenwise Slime controller. It preserves the provider's native reasoning
items and tool-call IDs. DeepSeek sometimes returned multiple calls despite
`parallel_tool_calls=false`; those calls ran serially and each counted toward
48. All 115 transitions between direct-controller requests were checked for
exact preservation of prior history, reasoning and paired tool results.

Codex 0.164.0 supplies its own model-dependent instructions and tool presentation;
the direct controller uses a short system instruction and the same task prompt.
Consequently, this compares agent setups, not an isolated scheduler implementation.
There are no human kernel edits or observations injected mid-episode.

## Milestones

The cells below are **generated tokens / elapsed seconds** at the first observed
milestone. A file write is not proof of a valid implementation: early files in
several trials were factory probes or copied reference source. Native compilation
means a successful PTX dump containing tcgen05 MMA. Correctness means the first
independent nine-case GPU success; every listed success also passed its fresh
recheck. Times include tools/checkers and possible judge contention. File writes
combined with checks are observed at command completion, so source timing is an
upper bound rather than the exact filesystem-write instant.

| Run | First source file | First native compile | First GPU correct | Task calls |
|---|---:|---:|---:|---:|
| Codex neutral 1 | 4,425 / 150 | 4,425 / 150 | 5,340 / 404 | 21 |
| Codex neutral 2 | 3,697 / 132 | 3,918 / 144 | 5,209 / 401 | 19 |
| Codex neutral 3 | 3,848 / 135 | 4,686 / 165 | 5,633 / 414 | 21 |
| DeepSeek + Codex 1 | 15,076 / 124 | 16,679 / 141 | 17,004 / 396 | 39 |
| DeepSeek + Codex 2 | 2,061 / 22 | 11,021 / 223 | 11,132 / 346 | 20 |
| DeepSeek + Codex 3 | 5,592 / 57 | 12,246 / 235 | 12,357 / 359 | 18 |
| DeepSeek direct 1 | 2,267 / 27 | 26,927 / 181 | 32,736 / 472 | 46 |
| DeepSeek direct 2 | 38,241 / 269 | — | — | 48 |
| DeepSeek direct 3 | 30,444 / 194 | 31,837 / 215 | 32,972 / 382 | 45 |

[summary.json](summary.json) contains total input/output/reasoning/cache usage,
maximum request context, source hashes and per-run links. Each run's
`analysis.json` joins the timestamped milestones to provider response IDs and
cumulative reported usage. Native API usage is independently retained in
[the ledger](api/ledger.json). Model-generated controller polling tokens, where
present, count toward the milestone; final explanatory messages after correctness
are excluded from the correctness milestone but included in episode totals.

## What the successful traces show

All three Codex baselines discovered the GEMM reference by task call 4 and wrote
small 58–69-line single-CTA kernels. One passed the first native compilation;
the other two made localized PTX/DSL repairs before passing. This re-establishes
the Codex result without the old guide's named-reference and 1024 hints.

DeepSeek through Codex found the reference by calls 5, 3 and 3:

- Attempt 1 wrote a 125-line single-CTA implementation. It fixed a forbidden
  generator expression, the `gptr` shape spelling, and a BF16 conversion register
  type based on actual checker/compiler feedback. It then passed SyncCheck,
  RaceCheck, NumSim, GPU numerics and recheck.
- Attempts 2 and 3 first tried the public factory at 128 and observed its zero
  launch-grid failure. They copied/adapted the implementation, changed the tile
  configuration and clamped the M tile count to at least one, then repaired
  factory/host dtype issues. Their final 591- and 552-line kernels retain native
  two-CTA MMA and tensor-map setup. Both pass every gate. This is the reference
  adaptation behavior the earlier local trials failed to complete.

DeepSeek direct attempt 1 found the reference by call 7, tried it at 128, and
later wrote a smaller implementation. NumSim reported that warp 1 accessed TMEM
row 64 outside its allowed lanes. The model inspected generated PTX and the
mapping, corrected the warp row offset, reran NumSim successfully, and then
passed both CPU checkers and the GPU judge. This is concrete use of the harness
to repair semantics, beyond merely invoking a tool or importing a factory.

DeepSeek direct attempt 3 found the reference by call 6 and wrote a 137-line
single-CTA kernel. It repaired a `KTileView.ptr_to` signature error and implicit
shared loads rejected by the low-level IR contract. It explicitly ran PTX dump
and SyncCheck. It did **not** explicitly invoke RaceCheck or NumSim; the trusted
evaluation still independently ran both required CPU checkers before GPU tests.
Thus voluntary use of every harness tool is not uniform even among successes.

The [first direct success](runs/deepseek-direct-r1/analysis.json),
[reference adaptation](runs/deepseek-codex-r3/analysis.json) and
[second direct success](runs/deepseek-direct-r3/analysis.json) retain the exact
commands, findings, repairs and source hashes.

## Why the direct failure matters

[DeepSeek direct attempt 2](runs/deepseek-direct-r2/analysis.json) found the GEMM
reference by call 5. It could access the installed APIs, reference source, PTX
table, factory contract and harness. It continued researching through call 46
and did not create `/workspace/kernel.py` until call 47. Its first NumSim attempt
could not load the kernel: the low-level IR contract rejected 12 implicit shared
loads. At call 48 it edited the loads but tried an ad hoc Python import of
`factory_contract` from `/workspace`; that import failed because `/opt` was not
on that process's module path. The documented absolute-path harness command
remained available. This was not a missing Torch installation or API outage.

The hard call budget then ended the episode. No native compilation or GPU
numerical evaluation was reached. This was **not an early submission** and not
context exhaustion: 42,421 generated tokens, maximum request input 106,774,
maximum input plus output 110,954, and no API truncation. The last edited source
was not independently tested after budget exhaustion, so no claim is made that
it would or would not work with additional calls.

Attempt 3 encountered the same category of implicit-load rejection at call 40,
repaired it, and compiled by call 42. That contrast makes time left for testing
and repair a plausible contributor. It does not prove that an arbitrary draft
deadline or larger budget would guarantee success. Four truncated observations
occurred in the failed run, but successful runs also had truncation; there is
no isolated evidence that truncation caused this failure.

## What can and cannot be concluded

**Model/backend choice matters.** A contemporary hosted open-model family
succeeds in the task environment where the earlier GPT-OSS/Coder matrix had no
native compilation. DeepSeek + Codex attempts 2/3 succeeded with maximum input
contexts of about 56K/65K and 11K/12K generated tokens to correctness. Larger
context or more generation alone cannot explain the entire improvement.
However, model version, hosted serving, native tool protocol, sampling and the
neutral guide differ from the historical local runs. This is not a pure
weights-only causal comparison.

**Agent setup also matters.** Holding DeepSeek's alias and task environment fixed,
Codex succeeded in all three attempts with 11K–17K generated tokens to correctness;
the direct controller needed about 33K in its successes and failed once after
42K. Codex's system instructions, tool exposure and history construction differ,
so the result motivates an ablation rather than identifying one magic prompt.
The direct loop is demonstrably capable; it is less efficient in this pilot.

**The KB is accessible and useful.** All runs found relevant reference code.
Both reference adaptation and a smaller original kernel succeeded. A specialized
reference export is not a prerequisite. Compiler/checker feedback can guide
repairs; the remaining failure is not evidence that all such rewards or signals
are useless. No RL update or reward-shaping experiment was performed here.

**Keep the current result as the baseline.** The next focused change should test
earlier compile/check feedback during research in the direct loop, with the same
task, tool budget, model and no named reference. Keep any forced-draft deadline
as a separate ablation. For local RL, first establish serving parity for the
cached DeepSeek checkpoint; these API traces lack behavior logps and sampled IDs.

## Validation, cost and preservation

Connection/model discovery and a two-turn native tool echo passed. A live bridge
preflight verified empty workspace, continued execution after a missing-source
submission, and refusal to execute an extra command after the call cap. A
zero-dollar proxy preflight rejected generation before any upstream request;
unauthorized model names were also rejected before billing.

All 220 paid API responses completed. Their saved usage matches the ledger,
and all direct-controller reasoning/tool history transitions were verified.
No API response hit the output cap. All eight successful source hashes match
both GPU reports, whose request IDs are distinct and whose nine cases pass.
All six Codex sessions have zero compactions. [audit.json](audit.json) records
context maxima, preservation checks and the credential scan.

The account reports $36.00 before and $35.64 after. At the published peak rates
with the reported cache hits, usage estimates $0.358548612; this is not an invoice.
The cap deliberately charged every input token as an uncached peak-priced token,
giving a conservative $3.2104521 bound, still below $10. Pending/unknown requests
would retain a worst-case reservation; none remain. See [spending.json](spending.json).

The [complete archive](trajectories.tar.gz) is verified member by member against
[trajectory-manifest.json](trajectory-manifest.json). Expanded records under
`runs/`, `api/` and `source/` remain directly reviewable. Provider credentials,
model weights, image binaries and disposable build caches are excluded.
