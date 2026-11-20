# Real KDA coding-agent traces versus our B200 GEMM trials

Analysis of the supplied September 26 archive, performed October 24, 2026.

[Follow-up audit: why our context ended, which GEMM examples the models read,
and which environment restrictions are ours](followup/README.md).

**The opening Claude session writes a complete KDA implementation without a supplied candidate and reaches a full correctness pass. It takes 218,307 reported output tokens to the first draft and 327,112 to the first observed full pass, including thinking. Our longest local no-starter GEMM episode generated 24,477 tokens.** This demonstrates that open-book generation without a designated starter can work in the real coding-agent environment. It does not establish that our local checkpoints can do it, or isolate which environment/model differences matter most.

One correction to the premise: our GLM trial **did emit native tcgen05 PTX**. It failed CPU execution checks on alignment and never reached GPU numerical evaluation. That is weaker evidence than the real agent's successful `.compile()` through ptxas, and much weaker than numerical correctness, but it is progress beyond merely writing source. [Our current evidence](../tirx-b200/EVIDENCE.md) separates these stages.

## What this archive represents

This is **one continuous KDA optimization run with four agent handoffs**, not four independent no-starter experiments. Only F1 begins without a task candidate. C1, F2 and C2 inherit working kernels, logs and search notes. The snapshot ends while C2 is still active.

The task is KDA forward on B200: B=1, T=8192, H=96, K=V=128, with both output and recurrent final state checked. It is a substantially different workload from our fixed 128×128 GEMM. The [archived prompt](task-prompt.txt) permits reference study and a `setup(data, B, T, H) -> callable` interface, including host allocation/compilation and multiple native kernels. It forbids alternate frameworks from doing production computation and specifies a locked remote benchmark.

The [initial directory inspection](evidence/F1-call-0002.txt) finds no task candidate. However, “no starter” does not mean “no relevant implementation knowledge”: the agent reads FLA's KDA algorithm, GDN prefill code/design notes and FlashAttention examples. The prompt bans selected exact-target TIRx implementations while allowing these references. The observed reads support open-book authorship, not independent invention from the recurrence alone. The snapshot is not a complete audit of enforcement of every banned path.

## First-run milestones and cost

Counts below are cumulative **reported output tokens**, including thinking, deduplicated by API message ID. Times are elapsed from the first F1 record. A tiny API probe is distinguished from a complete task candidate; diagnostic success is distinguished from official correctness.

| First observed milestone | Elapsed | Output tokens | Of which thinking | Evidence |
|---|---:|---:|---:|---|
| Tiny TIRx primitive/API probe compiles; not a KDA solution | 29m 11s | 136,114 | 114,752 | [Probe](evidence/F1-call-0066.txt) |
| Complete KDA candidate written | 45m 08s | **218,307** | 172,025 | [Write record](evidence/F1-call-0071.json), [exact first draft](first-candidate.py) |
| Candidate compiles through ptxas, T=256/H=2 specialization | 45m 43s | **219,633** | 172,174 | [Compile result](evidence/F1-call-0074.txt) |
| First observed small GPU diagnostics: NaNs/large errors | 47m 32s | 227,601 | 174,820 | [Failure](evidence/F1-call-0086.txt) |
| Small GPU numerical probes pass after repair | 55m 02s | 259,179 | 198,710 | [Diagnostic results](evidence/F1-call-0089.txt) |
| Full T=8192/H=96 specialization compiles | 64m 42s | 292,502 | 214,653 | [ptxas result](evidence/F1-call-0125.txt) |
| Synccheck and Racecheck both clean at T=320/H=1 | 65m 32s | 295,919 | 216,494 | [Checker results](evidence/F1-call-0130.txt) |
| Full-shape standard numerical diagnostic succeeds | 66m 42s | 298,393 | 217,924 | [Diagnostic](evidence/F1-call-0133.txt) |
| **Official 10/10 workloads and private holdout pass** | **72m 49s** | **327,112** | **235,463** | [Complete benchmark log](evidence/F1-call-0141.txt) |

The first full pass is 0.736778 ms against a 1.051349 ms baseline, **1.4270×**. This is the task's recorded judge verdict, including its tolerances, stress cases and holdout; it is not a new independent GPU rerun. A baseline-only 10/10 result earlier in the session is excluded.

The first draft is 1,062 lines. It already uses a persistent CTA per head, 16 warps, chunked recurrence, TMA, TMEM, tcgen05 MMA, mma.sync Gram computations, explicit barriers and specialized warp roles. It is not a naive scalar implementation gradually converted into a tensor-core kernel. The first compile repair is small: `keep_alive(buffer)` becomes `keep_alive(buffer.data)`. Numerical and synchronization repairs then take much more work. The saved `first-candidate.py` is the **initial buggy version**, not the later passing frontier member.

Async jobs can finish before the agent reads their logs. These times mean “by first observed evidence,” and tokens spent on other work while waiting are included. They are not exact device-job completion times or a minimal token budget needed for success.

## Handoffs and later optimization

Model names and reasoning effort are copied from the archive metadata, not inferred from branding.

| Phase | Recorded model, effort | Duration | Output tokens | Thinking/reasoning subset | Starting point and observed outcome |
|---|---|---:|---:|---:|---|
| F1 | Claude `claude-fable-5-1`, max | 1h 57m 43s | 447,605 | 297,278 | No candidate initially; first full pass, later **1.9363×** |
| C1 | Codex `gpt-5.6-sol`, max | 13h 09m 41s | 1,089,179 | 446,436 | Inherits F1 frontier; improves best recorded result to **2.1982×** |
| F2 | Claude `claude-fable-5-1`, max | 2h 20m 26s | 636,288 | 409,234 | Inherits C1 frontier; improves best recorded result to **2.3162×** |
| C2 | Codex `gpt-5.6-sol`, max | 2h 40m 23s captured | 187,658 | 73,410 | Inherits F2 frontier; still exploring when snapshot ends |

The total captured output is **2,360,730 tokens**. This is mostly optimization after correctness, not the cost of getting the first correct kernel. Supporting logs: [F1 later pass](evidence/F1-call-0161.txt), [C1 benchmark](evidence/C1-call-2142.txt), [F2 benchmark](evidence/F2-call-0215.txt), [F2 frontier admission and confirmation metadata](evidence/F2-call-0252.txt), [C2 inherited frontier](evidence/C2-call-0004.txt).

C1 has 16 recorded context compactions; C2 has two. They preserve kernels and evidence on disk, read handoff notes and continue optimization. These are large continuing searches. The archive cannot answer how Codex would perform from an empty candidate directory, or whether Claude beats Codex: they enter at different stages, run for different durations and inherit each other's improvements. Timing variation also exists; a later rerun of an inherited kernel is not automatically a model-induced regression.

## What the agents actually do with the harness

**Low-level programming is substantive.** Before writing the candidate, F1 inspects the installed PTX API signatures and compiles a tiny native probe. The draft directly uses tensor-core, tensor-memory and async transfer mechanisms. Later experiments change dataflow, warp scheduling, register usage and instruction sequences. [PTX API inspection](evidence/F1-call-0053.txt), [first kernel](first-candidate.py), [full-shape ptxas resources](evidence/F1-call-0125.txt).

**Reference retrieval is tied to a concrete implementation.** F1 reads the [GDN design sketch](evidence/F1-call-0024.txt) and [implementation](evidence/F1-call-0025.txt), [PTX tcgen05 documentation](evidence/F1-call-0042.txt), and [FLA KDA chunk driver](evidence/F1-call-0063.txt). It builds a [CPU numerical model of the algorithm](evidence/F1-call-0064.txt) before implementing the production kernel. This provides a way to separate algebra errors from GPU implementation errors. The CPU model is a diagnostic, not a substitute for the submitted native kernel.

**Checkers cause code repairs.** Small GPU tests initially run before both checkers are clean, so this is not our current gate ordering. F1 subsequently gets race findings at a multi-chunk shape, reads the [async-proxy race semantics](evidence/F1-call-0115.txt) and [canonical wait/store ordering](evidence/F1-call-0116.txt), makes [fence/protocol edits](evidence/F1-call-0117.txt), iterates again, and obtains [clean Synccheck and Racecheck results](evidence/F1-call-0130.txt). The clean report covers 514,516 semantic memory accesses. Passing one tool or one short shape is not treated as proof of complete correctness.

**NumSim is used numerically, not just mentioned.** C1 runs a reciprocal-inverse-decay variant through NumSim and records output/state error metrics with `numsim=clean comparison=clean diagnostics=0`. Another packed-f16x2 experiment also gets a clean numerical comparison before a full benchmark. [First result](evidence/C1-call-0395.txt), [later result](evidence/C1-call-0411.txt).

**Profiling guides performance work after correctness.** The first actual IKET capture is after F1's first full pass. C1 uses [IKET per-warp/per-stage timings](evidence/C1-call-0014.txt) and [NCU counters](evidence/C1-call-0022.txt). F2 moves work onto auxiliary warps and pipelines the Gram loop; its [frontier record](evidence/F2-call-0252.txt) connects the improvement to reduced measured chunk period and repeated official benchmarks. Profiling was useful for optimization; this trace does not support making NCU use a prerequisite for the first correct kernel.

**Device debugging is also present.** C1's [Compute Sanitizer memcheck](evidence/C1-call-1308.txt) returns zero errors for one T=2048 diagnostic. That is evidence for that run, not a blanket guarantee for every variant. Agents also make tool mistakes: C2 initially profiles an initialization kernel, [corrects the NCU kernel filter](evidence/C2-call-0025.txt), then removes the misleading report. Tool use must be judged by the resulting evidence, not invocation counts.

The observable pattern is: study a related algorithm and API → build an executable numerical/protocol probe → write a substantial candidate → inspect concrete failure output → repair → run the locked full judge → profile and preserve passing variants. This describes actions and artifacts; it does not infer hidden reasoning from inaccessible thinking text.

## Comparison with our local trials

| Dimension | Real KDA run | Our current GEMM study |
|---|---|---|
| Generated-token expenditure | F1: 218k draft, 327k first full pass | Seven completed no-starter runs: 2,205–24,477 tokens each |
| Context | Reported F1 request input reaches 574k by draft and 771k by first full pass; Codex later compacts | Configured 32,768–65,536 context; no compaction in these episodes |
| Individual generations | One F1 pre-draft response reports 59,152 output tokens, including 58,003 thinking | Usually at most 8,192 new tokens per generation |
| Submission interface | Host factories, setup, allocation/descriptors, closure, multiple own native kernels permitted | One inline native kernel export; arbitrary host helpers/factories rejected |
| Development feedback | CPU algorithm model, tiny compile probes, small GPU diagnostics, native checkers, NumSim; later profiling | Public docs and native dump/checkers used; no successful numerical feedback in no-starter episodes |
| Continuity | Persistent scratch/frontier files, Git, memory, compaction, cross-agent handoffs | Bounded per-episode context and turns |
| Outcome | Full correctness followed by iterative speedups | Five no candidate; one invalid wrapper; one native PTX candidate blocked by alignment |

Our best GLM trial's **entire** output budget used is about 1/8.9 of F1's expenditure before its first draft, and 1/13.4 before its first full pass. These are expenditure ratios across different tokenizers/tasks, not recommended budget multipliers or controlled causal estimates. Even excluding F1's thinking subset, its first-draft output is 46,282 tokens and first-full-pass output is 91,649; the gap remains substantial.

Our models did read the knowledge base. The strongest GLM run also authored tcgen05 code and iterated on compilation. The difference is not simply that “they read docs and we did not.” It is how far the read → implement → test → repair cycle progresses before termination. Our successful example-assisted synchronization and race-repair controls already show that some local models can use concrete feedback once a workable candidate exists. See [our harness-use evidence](../tirx-b200/EVIDENCE.md) and [exact local trial metrics](local-trials.csv).

The real first candidate's factory/setup structure would fail our present source contract even if its GPU work were correct. This does not prove that the same flexibility is necessary for GEMM. It does mean our current results measure a restricted task/interface, not general use of the full TIRx development environment. Likewise, different numerical tolerances and workload complexity prevent interpreting the table as a model leaderboard.

## What this changes for RL and the next experiment

The archive supports **keeping no-starter generation as a serious target**, while rejecting the inference that our seven failures prove a starter is intrinsically necessary. It also does not show that merely increasing local token limits will solve the problem: capability, task, prompt, interface, runtime and feedback all differ.

The most informative next experiment is a strong coding agent on **our exact GEMM task**, with no starter and the same correctness judge. First measure it under our current export contract; then vary development flexibility and continuation budget separately. Record source/ABI acceptance, PTX emission, ptxas compilation, checker status, safe GPU execution and numerical correctness as distinct milestones. Capture tokens to each stage, rather than only terminal success and total tool calls. This analysis has not launched that experiment.

For the rollout implementation, the evidence motivates compact task-relevant retrieval, persistent scratch artifacts, a supported small numerical-probe path, and continuation that preserves code and failure state. Exposing the needed host setup through a trusted adapter could reduce API friction without letting submitted code replace the judge. Retain the trusted safety gate; the archived agent's earlier GPU diagnostics are a workflow difference, not a reason to remove it. If compaction is introduced for RL, preserve the actual token/log-probability/mask history and distinguish sampled summaries from environment-generated context.

The real trace gives a concrete reason to record partial progress: its own eventual success passes through compile failure, NaNs and race findings. Our current reward maps all seven no-starter runs to **-1**, including GLM's PTX progress. That offers no task-reward ranking within an all-failure group. [The existing reward analysis](../tirx-b200/REWARDS.md) proposes independently verified milestone credit; it remains unimplemented and unvalidated. A compilation bonus could supply variation, but compilation alone can be gamed and is not evidence of useful computation. Keep correctness dominant and evaluate whether the curriculum actually increases transitions to correct kernels.

These archived API sessions are useful expert demonstrations and repair examples. They are not directly on-policy trajectories for training our local models: the snapshot does not supply those models' sampled token IDs/log-probabilities, and some reasoning is unavailable as text. For a curriculum, extract verified code/failure/repair segments and reproduce them under the target task and harness; do not label every intermediate candidate successful just because the session later succeeds.

## Accounting, provenance and reproduction

- Source: `~/kda-flame-chase-20260926T213958Z.tar.gz`, SHA-256 `c52f452676a2cd34ed94331f725bf0b4bf95b26d0ab84912889468118ac3b0a6`. All 15 entries in the archive's checksum manifest verified. The original archive was not changed.
- Raw backend JSONL is used rather than the timeline's potentially truncated arguments. Selected evidence files preserve original source filename, 1-based line numbers, timestamps, inputs and outputs. Archived commands are text only; none were executed.
- Claude repeats the same usage on multiple streamed blocks. Count each `message.id` once; summing assistant records would overcount. Output already includes the thinking subset. Two malformed Claude records have intact, independently parseable usage objects; recovering only those objects adds 378 tokens to F1 and 727 to F2. These records occur after the first-correct milestone. Four other malformed lines are in C1. Codex per-response sums exactly match its final cumulative thread counters, so its recorded usage totals remain accounted for.
- Counts are provider-reported, not retokenizations or verified token IDs. F1's 327,112 output tokens to correctness include 235,463 thinking and 91,649 other output tokens. They do not include tool-returned text as generated output.
- Input sums include repeated prefixes: **36,905,567 processed input tokens** by the first full pass, of which **36,144,453** are reported cache reads. Across all sessions, processed input is **581,828,281**. These are neither unique trajectory lengths nor context-window sizes. Cache writes/reads need separate treatment for monetary cost; no dollar estimate is made.
- Milestone accounting checks both first and last streamed-block positions. All listed milestones have identical lower/upper counts. Asynchronous work still makes these observed costs, not minimal costs.
- This is one successful selected run, with an unfinished final phase. It supplies no success-rate denominator, controlled model comparison or proof that every claimed frontier improvement is reproducible today. No current GPU rerun was performed.

Recompute the data and selected evidence with Python's standard library:

```bash
python3 artifacts/kda-trace-analysis/analyze.py \
  --archive ~/kda-flame-chase-20260926T213958Z.tar.gz
```

[Analysis script](analyze.py), [machine-readable summary](summary.json), [milestone CSV](milestones.csv), [session CSV](sessions.csv), and [local-trial comparison](local-trials.csv). The narrative is separately authored; the script recomputes its source metrics and verifies source hashes and counters.
