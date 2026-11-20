# Reference reuse after the KDA comparison

This round uses **A @ B.T**, with an initially empty kernel workspace and an
open-book knowledge base. The 1024³ task permits direct reuse of the public
BF16 GEMM; 128³ separately measures adaptation. It does not relabel older A@B
results or claim that copying a reference demonstrates independent kernel design.

The explicit-reference and open-book 1024³ runs both pass all nine GPU cases
and fresh rechecks. The 128³ adaptation run ends at its turn limit with two
failed candidates and no GPU evaluation. [Reproduction](../../../setup/tirx-b200/README.md) and
[matched launcher](run-matrix.sh) describe the current settings.

## Completed rollout observations

All token counts below are cumulative **generated tokens**, including reasoning,
not active-context size. CPU-tool milestone times, when present in JSON, are
request times; independent evaluation costs are recorded after its completion.

| Condition | Source written | Compiled | Correct on GPU | Total generated | Tool tokens | Agent-issued harness tools |
|---|---:|---:|---:|---:|---:|---|
| Explicit reuse, seed 50, fixed interface | 4,003 | 4,063 | 4,063 | 4,126 | 18,854 | Evaluator only; no separate checker calls |
| Open-book reuse, seed 50, fixed interface | 2,089 | 2,239 | 2,319 | 2,352 | 16,929 | Synccheck, Racecheck, PTX dump, NumSim |
| 128³ adaptation, seed 50, fixed interface | 25,213 | Not reached | Not reached | 28,666 | 48,220 | Evaluator only; no separate checker calls |
| Explicit pilot, seed 49 | 3,521 | 3,679 | 3,767 | 3,808 | 18,358 | Synccheck, Racecheck, PTX dump, NumSim |

The pilot is separate from the final matched comparison. These successful
programs reuse the [public native kernel](../../../setup/tirx-b200/zoo_reference.py); they do not independently implement
its tcgen05/TMA/TMEM algorithm. The default workspace contains no starter.
The open-book prompt does not name a particular kernel, but the KB guide points
to the closest reference and documents its factory interface.
There is one trial per condition in the final comparison; this establishes
observed behavior, not a reliable success-rate estimate or prompt ranking.

Inspect the [explicit-reuse source](runs/reuse-explicit-reuse50-fixed/kernel.py),
[open-book source](runs/reuse-open-book50-fixed/kernel.py),
[open-book trace](runs/reuse-open-book50-fixed/trace.txt), and
[adaptation trace](runs/reuse-adaptation50-fixed/trace.txt).

### What failed in the adaptation trial

The model studied the public GEMM, correctly identified zero tile counts, and
searched other kernels and DSL helpers. It then spent substantial output on
rewriting the reference into tool calls. Four calls had malformed JSON, including
an extra closing bracket. One complete model turn used 12,500 generated tokens
across two chunks; the [audit](runs/reuse-adaptation50-fixed/audit.json) verifies
that the 8,192-token cap resumed without inserting or removing context.
Those malformed calls did not create source files.

The first actual file appeared at 25,213 generated tokens: the unchanged public
factory invoked at 128³. Candidate 1 failed tracing with `grid dimension 0 must
be positive, got 0`. The model later used `cp`, but its `sed` replacement did not
change the tile-count expression. Its configuration insertion matched two
unintended locations outside the dictionary, causing `IndentationError` in
[the final source](runs/reuse-adaptation50-fixed/last_kernel.py). It also never
appended a `gemm` export to that copied file. Candidate 2 failed Python parsing,
before the custom-factory restrictions or GPU judge could be exercised.

Thus this is **two produced, unusable candidate files**, plus earlier substantial
source text trapped in malformed calls—not a run that never emitted any code,
and not a numerical failure of a compiled kernel. Reward remained -1. It stopped
at 48 model turns (49 generation chunks), with 77,905 active-context tokens,
well below 131,072, after 2,437.56 seconds. It did not exhaust context or the
5,400-second timeout. Increasing context alone would not remove that stop.

The successful 1024³ reuse and the passing 128³ engineering adaptation below
rule out a blanket conclusion that a starter is necessary. This trial instead
exposes weak execution and repair behavior, with misleading guidance and stale
KB paths contributing to the detours. It does not isolate their causal effect
or establish that the model can independently complete the 128³ adaptation.

An initial seed-50 run was interrupted after its correct factory wrapper was
rejected solely for harmless `__all__` metadata. It is excluded from model
capability outcomes. The [exact rejected source](validation/metadata-kernel.py)
passes both CPU checkers and all nine GPU cases with the corrected validator:
[replay result](validation/metadata-result.json), [full replay evidence](validation/metadata-evidence.tar.gz).
Imports with aliases, literal shape constants, keyword arguments and literal
export metadata are now handled semantically. No kernel-code change was needed.
The interrupted raw archive includes an inference chunk that finished after
cancellation; it is explicitly distinguished from the consumed Sample prefix
and excluded from training.

The model repeatedly tried an unavailable `apply_patch` shell command, despite
the prompt stating that it should use heredocs or Python. It recovered with
`cat`. It also spent unnecessary turns reading whole reference sections or
checking other files to resolve export-interface uncertainty. These are actual
agent-behavior weaknesses; they did not prevent reference reuse once the
interface accepted the valid program. No inference weights or reward changed.

## Implemented and verified

- **Reference interface:** unchanged public factory import or complete source
  copy; custom native factories with helper functions, pointer annotations and
  tensor-map host setup. The numerical judge owns allocation, compilation and
  invocation. Arbitrary Python host callbacks and multi-kernel launch bundles
  remain unsupported.
- **Consistent knowledge base:** the archived public source and executable GEMM
  module previously differed. They now match byte-for-byte, checked at image
  build and episode startup. The GPU judge receives the same pinned source.
  [Previous mismatch](validation/previous-reference-mismatch.json).
- **Harness feedback:** executable Synccheck, Racecheck, PTX dump and a NumSim
  asymmetric permutation probe. Parameter names/shapes come from the candidate.
  Both tcgen05 CTA groups are accepted. An IR adapter preserves all arguments
  when translating newer typed tensor-map encodes to the installed checker's
  packed spelling; unknown operations and incomplete analysis remain failures.
- **Budget handling:** a per-generation length cap resumes the exact token prefix
  without inserting an observation or executing an incomplete call. Original
  IDs, behavior log probabilities and masks remain intact. Reports distinguish
  generated, tool and active-context tokens, and record source snapshots and
  stage costs. [Backend probe](validation/context-probe.json): 131,071 input
  tokens plus one decoded token, finite scores, 76.82 seconds, 84,937,012,736
  bytes peak GPU memory. The checkpoint's configured limit is 131,072.

The unchanged reference passes both CPU checkers, native compilation, the exact
NumSim probe and all nine independent B200 GPU cases. A custom factory extracted
from the public implementation, with unrelated benchmark/host-library code
removed, also passes both checkers and all nine GPU cases. This is an engineering
control, not a separately sampled coding-agent baseline.

- [Reference GPU result](validation/reference-result.json)
- [Custom factory source](validation/custom_factory.py) and [GPU result](validation/custom-result.json)
- [NumSim result](validation/numsim-report.json), [PTX compilation](validation/dump-report.json), [emitted PTX](validation/reference.ptx)
- [Negative controls](validation/negative-controls.json): valid 128³ passes;
  wrong A@B layout fails GPU correctness; synchronization and data-race faults
  fail CPU preflight.
- [CPU tests](validation/unit-tests.log): 39 passed.
- [Complete engineering evidence](validation/complete-evidence.tar.gz), including
  source snapshots, isolated evaluator envelopes and development failures.
- [Exact source used in the frozen comparison](validation/tested-source.tar.gz),
  [source hashes](validation/source-sha256.json) and [image identity](validation/image.json).

## What the 128³ engineering control establishes

The public kernel does **not** require a new smaller-tile algorithm for this
shape. Starting from the custom BF16 factory above, retaining its default
configuration and rounding up both M/N tile counts produces a correct 128³
kernel with the existing two-CTA schedule. The wrapper also specializes dtype
handling and removes unrelated host-library/benchmark code to fit the current
factory boundary; this is not a claim that the full submitted file differs by
only two lines from the zoo file.

- [128³ adapted source](validation/ceil-128-kernel.py)
- [Both clean checkers and nine passing GPU cases](validation/ceil-128-result.json)
- [NumSim](validation/ceil-128-numsim.json), [PTX dump](validation/ceil-128-dump.json),
  [complete control evidence](validation/ceil-128-evidence.tar.gz)

This control was not provided to the model. The frozen guide overstated the
need for a smaller schedule/layout, and the model spent time considering a new
single-CTA implementation. Its searches also encountered obsolete
`tirx_kernels.basic.*` paths in `bench_suite/baseline.json`. The guide in the
working tree now corrects the schedule claim and identifies that historical
file. It also recommends copying a source file and making small scripted edits
instead of regenerating unchanged code inside a large JSON argument. These are
**post-freeze documentation corrections**; the matched rollouts
all use the same earlier guide, preserved in the tested-source archive. The
public reference corpus itself remains unchanged.

The validation scripts in `validation/` are manual B200/environment checks, not
CI tests. They intentionally refer to the recorded local runtime and fresh
output directories. Use new output directories when rerunning.

## Budget and interpretation limits

Context compaction is not enabled. The active window is still an episode limit;
this implementation does not silently truncate training data or claim the
million-token cumulative work budget seen in KDA. A future compacted controller
must retain immutable original generations, create explicit context segments
with sampled-vs-summary provenance, and train each segment against its actual
inference prefix. Concatenating compacted segments into today's single-prefix
Slime Sample would misrepresent behavior log probabilities.

Outcome reward is unchanged. Stage reports are diagnostics, not new reward
terms. A correct reference reuse establishes that the model can use available
knowledge under this interface; it does not establish novel kernel design,
performance optimization or useful within-prompt reward variation for RL.
The KDA traces remain a workflow comparison, not a matched model benchmark.

The useful KDA lesson is to turn reference study into executable probes and
repairs. The successful open-book run now does that: it imports a real factory,
checks synchronization and races, emits PTX, runs NumSim and reaches the locked
GPU judge. It does not need to reimplement tcgen05/TMA/TMEM to make useful use
of those facilities. The remaining host-interface differences and lack of
context compaction still matter for larger, multi-kernel workloads like KDA.

## Trace archive and audit

[Complete trajectories](trajectories.tar.gz) retain original sampled IDs,
behavior log probabilities, masks, every generation chunk and tool observation,
source snapshots, evaluator evidence, configuration and implementation copies.
[The manifest](trajectory-manifest.json) lists every raw file and SHA-256;
[the exporter](export.py) reads every archived member back and compares its
bytes against that manifest. [Matched settings](matched-settings.json) verify
that the final three conditions used the same checkpoint, sampling, seed,
budgets, image and inference GPU. Readable results and traces are under `runs/`.

The interrupted interface-debugging run is retained with an explicit exclusion
record, including its unconsumed generation after cancellation. The pilot is
also retained separately. Neither is silently mixed into the final comparison.
The older [sealed complete backup](../trajectory-backups/20261024T184322Z/README.md)
is unchanged. Both archives reside on `/raid`, independently of temporary runtime
directories; this is a durable local copy, not an off-machine replica.
