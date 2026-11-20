# Codex baseline and GPT-OSS reference-use comparison

The fresh Codex run produced a correct **128³ BF16 A @ B.T** kernel. Native
CUDA/PTX compilation succeeded at **4,856 generated tokens / 2m 59.9s**;
the independent B200 judge first passed at **5,986 tokens / 7m 28.7s**.
All nine GPU cases passed, followed by a fresh request with different random
inputs. The agent stopped without performance optimization.

Read the [kernel](kernel.py), [complete task-command trace](trace.txt),
[first GPU result](first-correct.json), [fresh recheck](recheck.json), and
[machine-readable milestone summary](summary.json).

| Milestone | Codex generated tokens | Elapsed from task start | Task tool call |
|---|---:|---:|---:|
| First source observed | 4,300 | 2m 35.3s | 13 |
| First native compilation | 4,856 | 2m 59.9s | 15 |
| Synccheck clean | 5,061 | 3m 47.1s | 16 |
| Racecheck clean | 5,333 | 4m 45.3s | 17 |
| NumSim permutation probe passes | 5,519 | 5m 26.0s | 18 |
| First independent GPU correctness | 5,986 | 7m 28.7s | 19 |
| Entire run, including recheck and final response | 6,181 | 7m 51.1s | 20 total |

The final submit call only acknowledged completion; it did not optimize or
evaluate another candidate. First source is observed after the combined
write-and-dump command, so its wall time is an upper bound on file creation.
Compilation means successful native CUDA/PTX emission containing tcgen05 MMA,
not Python syntax checking. GPU compilation/execution is independently
confirmed at the correctness milestone.

## What made open-book 1024³ pass

The main improvement was making an existing answer usable through our task and
interface. It was not a new ability to discover an obscure reference.

1. **The task now matches the reference.** The old task required 128³ A@B;
   the successful reuse condition requires 1024³ A@B.T. The public BF16 factory
   directly supports the latter. Changing both layout and size removed genuine
   adaptation work. This is a substantially easier task, not a controlled
   before/after test of only infrastructure fixes.
2. **The reference imports and its program structure is accepted.** CPU Torch
   is installed; the native factory export is supported; harmless `__all__`
   metadata no longer rejects a valid program. The strongest isolated evidence
   is the [unchanged rejected wrapper replay](../reuse-rollouts-20261024/validation/metadata-result.json):
   it passes after the validator fix without any kernel change. Earlier GPT-OSS
   had already found the factory but hit the export contract and missing Torch
   ([old actions](../gptoss-20261024/runs/gptoss-no-starter-46-medium/actions.md)).
3. **The guide gives a direct route to reuse.** The open-book task does not name
   a kernel, but its guide names the closest BF16 reference and includes a
   two-line factory/export recipe. The model reads that guide at turn 2, studies
   the reference at turns 3–6, and writes the wrapper at turn 8. This is an
   empty workspace with highly useful public guidance, not unassisted search.
4. **The verification loop works.** The model calls Synccheck, Racecheck, PTX
   dump and NumSim before the GPU judge. From source at 2,089 generated tokens
   to correctness at 2,319 takes only another 230 generated tokens. Installed
   and documented reference sources are also pinned to identical bytes, removing
   an earlier inconsistency. We have not isolated that consistency fix's causal
   contribution with an ablation.

See the [open-book trace](../reuse-rollouts-20261024/runs/reuse-open-book50-fixed/trace.txt)
and [earlier round report](../reuse-rollouts-20261024/README.md). Model weights
and outcome reward did not change, but reasoning effort, seed, prompt and budgets
differ from the older trial. The successful reuse run uses roughly 20k active
context tokens, so its success cannot reasonably be attributed to needing the
new 131k window.

## Why GPT-OSS failed 128³ while Codex succeeded

| Behavior | GPT-OSS-120B adaptation | Codex baseline |
|---|---|---|
| Reference access | Reads public GEMM; identifies zero tile counts | Reads same GEMM; probes factory at 1024 and 128 early |
| Study to first file | First file at 25,213 tokens, about 33m 25s | First file at 4,300 tokens, about 2m 35s |
| Editing | Four malformed calls; later ineffective and overbroad sed edits | Writes a small native implementation; two localized repairs |
| First actual candidate | Unchanged factory at unsupported shape; zero grid | One-CTA implementation; first failure is a concrete DSL API misuse |
| Agent-issued diagnostics | No separate dump/sync/race/NumSim calls | All four tools used; all eventually pass |
| Final result | Two unusable files; no native compilation or GPU evaluation | Third source version compiles; first GPU candidate passes |
| Stop | 48-turn cap; 28,666 generated tokens; about 40m 38s | First correct kernel; 6,181 generated tokens for complete run |
| Context | 77,905 active tokens of 131,072 | Maximum request input 70,149; no compaction |

**GPT-OSS did study.** The issue is not that references were hidden or ignored.
It identified the zero-grid problem early, then spent most of its remaining
budget failing to turn the proposed adaptation into an executable artifact.
Its four malformed tool calls used **18,744 of 28,666 generated tokens (65.4%)**.
Each JSON body has an extra closing bracket; deleting that single bracket makes
the arguments parse in a read-only audit. The largest call uses 12,500 tokens
across an 8,192-token chunk and a continuation: it was not cut off by context
exhaustion. A much shorter probe has the same formatting error, so size alone
does not explain it.

That does **not** mean fixing JSON would make these kernels correct. The first
call invokes unavailable `apply_patch`; another contains a literal `+gemm =`
left over from patch syntax; another is an incomplete placeholder. The later
successful file writes still fail: unchanged factory → zero grid, then copied
source with malformed insertions → `IndentationError`. The controller supplied
remaining-turn/context feedback, but the model did not recover in time.
[Parse audit](gptoss-format-audit.json),
[original trace](../reuse-rollouts-20261024/runs/reuse-adaptation50-fixed/trace.txt).

**Codex converted the reference into a small testable design.** It reused the
public kernel's BF16 shared-memory descriptors, tcgen05 instructions and TMEM
epilogue concepts, but wrote a 128×128 one-CTA implementation with four warps,
cooperative global/shared copies and eight K=16 MMA steps. It did not receive
or discover our private minimal ceiling-division control. It does not use TMA;
for this size, its simpler copy path suffices.

It read the PTX manual, TIRx-lite implementation and debugging skill, then
actually traced a draft. The first error was `txl.assign destination must be
a local scalar element`. It replaced stores with explicit PTX stores. The next
error identified two forbidden high-level global loads; it replaced them with
`ptx.ld.global_.b16`. The resulting source compiled and passed every subsequent
check without further algorithm changes. The three source versions are in
[drafts](drafts/); full commands and feedback are in [trace.txt](trace.txt).

This is the useful connection to the KDA traces: purposeful reference reading,
an executable probe, a bounded draft, then concrete feedback-driven repairs.
Codex also encountered truncated reads and incorrect paths, but recovered by
narrowing queries. Perfect retrieval was not necessary; productive recovery was.

## What the experiment does and does not isolate

This was one fresh **Codex CLI 0.164.0 / gpt-6-astra / high reasoning** run, not a
model named GPT-5-Codex and not a fork of this conversation. It used the exact
GPT-OSS 128³ task text plus MCP transport/stop instructions. No candidate file
was preloaded, no solution was injected mid-run, and its audited calls only
used tool discovery, TIRx MCP tools and waits. Host shell, web and delegation
were disabled or forbidden and none were used.

The development image is the same frozen image used by all three final GPT-OSS
conditions: `sha256:de20f824524fd03ab61f885630382f0e888159f9f0cd341d52815b02e3b688cb`.
The public GEMM hash is
`e702b681575deb6b288e7df9a073c90354d255db85e27a4233cba42eff4990db`.
The [frozen guide](frozen-guide.md) hash is
`7026994ef7918e89eb35ddce26454a2bb713f04d677d63e46af7c4253fe58df2`.
Codex therefore still saw the overstated smaller-schedule advice and stale
historical paths. It did not get the post-freeze documentation corrections.
The independent evaluator used the same checked native-factory path and B200
service; CPU work ran in the CPU-only container.

The evidence supports a gap in **agent execution, repair and adaptation under
the tested configurations**. It does not isolate model intelligence from the
serving stack: Codex has a different system prompt, tokenizer and native
code-mode/MCP transport; GPT-OSS emits Harmony tool-call JSON through our custom
controller. Both expose run_command/evaluate/submit, but they are not identical
interfaces. A matched tool-format ablation is needed before assigning the
malformed-call gap entirely to model capability.

Context capacity was not the binding limit. Both runs stayed below their
configured 131,072-token windows; Codex's effective limit was 124,518 and no
compaction happened. GPT-OSS hit its explicit turn limit. Codex's bridge only
reported a 48-call budget rather than enforcing the same model-turn cap; however,
the entire run used 20 task calls and 38 API responses, so success did not depend
on exceeding 48. Increasing context alone would not fix the observed failure.
These single trials demonstrate feasibility and failure modes, not success rates.

## Implications for the next controlled test

1. Keep open-book 1024³ as a reference-access/evaluator smoke test. Separate its
   pass rate from adaptation ability; copy success does not establish kernel
   synthesis or useful RL reward variation on a harder task.
2. Prioritize reliable file edits and tool arguments: use the corrected guide's
   copy-and-small-edit workflow, then test schema-constrained tool decoding if
   supported. Preserve original sampled IDs/log probabilities; do not silently
   repair invalid calls and present the repaired action as model behavior.
3. Encourage an early executable probe and first draft, with enough turns left
   for compilation and diagnostic repair. Measure parse success, first-source
   cost, first-compilation cost and GPU correctness separately. Repeated broad
   reading is not a substitute for these milestones.
4. Run multiple seeds with the same task and frozen sources while changing one
   factor at a time: corrected documentation/workflow, tool serialization, then
   model. Keep the original run as the control. Do not make longer context the
   first intervention based on these results.

For RL, the Codex trajectory demonstrates reachable compilation and correctness
milestones without a supplied starter. It does not show GPT-OSS already has
enough positive probability mass for outcome-only RL. Resolve execution failures
and measure success diversity before treating this as a viable training recipe.

## Measurement, reproduction and durable evidence

[analyze.py](analyze.py) joins immutable bridge events to Codex's per-response
`token_usage_record` entries by timestamp, verifies cumulative totals against
the CLI final usage, and checks source hashes and two distinct successful GPU
requests. [Usage records](usage.json) and [per-tool costs](tool-costs.json) retain
the calculation. Reasoning tokens are already included in output tokens.
Codex reported 1,890,092 cumulative processed input tokens, of which 1,827,072
were cached; these repeated prefixes are neither generated output nor context
size. Tokens across model tokenizers are not strictly equivalent units.

The [launcher](../../../setup/tirx-b200/run_codex_baseline.py) and
[MCP bridge](../../../setup/tirx-b200/codex_baseline_bridge.py) implement the run.
The archive includes exact copies used at launch and the [full CLI settings](run-config.json).
The launcher currently has a fixed output directory and refuses to overwrite it;
choose a new `OUT` before rerunning. It requires the recorded local Python,
Docker image and B200 service. Codex JSON execution follows its
[official evaluation documentation](https://developers.openai.com/blog/eval-skills).

An earlier attempt was blocked by MCP approval configuration before any model
task command executed. It is retained under `control/approval-blocked-session`
with an exclusion record, not counted as a capability failure. Transport/auth
preflights are also separate. The successful run exited normally and its own
container was removed; [cleanup evidence](cleanup.json).

[trajectories.tar.gz](trajectories.tar.gz) contains **153 files / 760,192 compressed
bytes**: raw Codex session and usage, CLI events, exact prompts/configuration,
every task command and observation, all three candidate versions, captured
diagnostics, both GPU evaluations and trusted evaluator sources, implementation
copies, and excluded preflights. No authentication file was copied. The
[manifest](trajectory-manifest.json) records every member hash;
[export.py](export.py) read every archived member back and verified its bytes.
Archive SHA-256: `8d1a40cb6cd302982189c3cdd74d2b899e8e5a79dc1fb071719002b81b558469`.

To audit without `/tmp`, extract the archive into a fresh directory and run
`python analyze.py --run /path/to/extracted/run`. This recomputes the three
derived JSON reports beside the analyzer. Run `sha256sum -c SHA256SUMS` from this
directory to verify the published artifacts. The archive resides on `/raid`,
independent of temporary runtime storage; it is a durable local copy, not an
off-machine replica. Previous sealed archives are unchanged.
