# B200 generation and harness-use evidence — 2026-10-24

**The old result was a prescribed one-line edit. The new local Qwen3.8-27B
experiments did not produce a kernel without a starter, but did demonstrate
model-driven diagnosis and repair of a synchronization bug with the harness.**

The practical fallback for this checkpoint and these budgets is an example-assisted
workflow. This is not proof that a starter is necessary for stronger models or
that this model cannot succeed with a different retrieval policy or larger budget.
No training or performance improvement is claimed.

## What was provided

The October 23 prompt included the entire native kernel and explicitly requested
`T.serial(2)` → `T.unroll(2)`. The evaluator also required that edit's structure.
The model's four actions were copy, edit, evaluate and submit. It did not search
the knowledge base or invoke Synccheck/Racecheck. Those checks were external.
The source already contained low-level `T.ptx`/`tcgen05` operations supplied by us.
See the [historical report](exploration-20261024/EVIDENCE-20261023.md).

The new no-starter condition begins without `kernel.py` or a task-specific
example. It supplies C=A@B, BF16 inputs/output, FP32 accumulation, shape 128³,
sm_100a, the mathematical FP32 reference, an ABI, and tools. The hidden timing
reference stays in the evaluator. General public library examples are searchable:
this is open-book generation without a designated starter, not a ban on examples.
The separate example control supplies a working kernel. The repair diagnostic
supplies a faulty one, without disclosing the bug location or fix.

## Model and completed runs

The local checkpoint is `/raid/catalyst/models/Qwen3.8-27B`, cached revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, with a `qwen3_5` architecture.
Torch 2.10.0+cu130 / Transformers 5.3.0 perform real sampled generation, with
original token IDs, behavior log probabilities and masked tool observations.
The first pilot used Torch attention fallbacks; later trials used FLA 0.6.0.
Qwen3-8B was not used for these trials. Other caches, including gpt-oss-120b,
were inventoried but not inference-tested; see [inventory](exploration-20261024/model-inventory.json)
and [checkpoint identity](exploration-20261024/model-identity.json).

| Condition | Seed / thinking | Context / turns allowed | Turns used | Result |
|---|---|---|---|---|
| [No starter](exploration-20261024/runs/qwen38-no-starter-42/actions.md) | 42 / on | 32,768 / 24 | 21 | Context exhausted; no kernel |
| [No starter](exploration-20261024/runs/qwen38-no-starter-43-retry/actions.md) | 43 / on | 49,152 / 40 | 36 | Context exhausted; no kernel |
| [No starter, draft requested by turn 8](exploration-20261024/runs/qwen38-no-starter-focused-44/actions.md) | 44 / off | 32,768 / 32 | 25 | Deadline ignored; context exhausted; no kernel |
| [Working example control](exploration-20261024/runs/qwen38-example-44/actions.md) | 44 / off | 32,768 / 32 | 5 | Copied example; checks and GPU evaluation passed |
| [Faulty-example repair](exploration-20261024/runs/qwen38-debug-example-44/actions.md) | 44 / off | 32,768 / 32 | 24 | Diagnosed and repaired; checks and GPU evaluation passed |

The focused no-starter and working-example control used the same model, seed,
sampling parameters, image, context/turn budget and draft instruction. Their
condition-specific prompt and availability of the example differ. These are a
small set of bounded trials, not an estimate of general model success rates.
The no-starter trials spent 24,391 / 35,059 / 29,495 tokens on observations and
produced no candidate or checker invocation. Their failure is an observable
research-without-implementation loop, not a numerical or compiler rejection.
The first pilot's original `generation_limit` label is preserved; its total
context was exactly full. The controller now distinguishes this as `context_limit`.

## What the model actually did with the harness

**Low-level instructions.** The successful sources contain explicit tcgen05
MMA, TMEM allocation/load/deallocation and mbarrier operations. These originated
in the supplied examples; independent authorship of a native GEMM is unproven.
In the repair diagnostic, turn 22 invoked the dump tool and searched the emitted
[PTX](exploration-20261024/runs/qwen38-debug-example-44/model-kernel.ptx) for tcgen05.
This includes actual MMA, commit, TMEM load and wait instructions.

**Knowledge base.** The old image had missing materialized PTX/manual and repository
resources despite their indexes. The new image contains the PTX ISA and a kernel
checkout pinned to `b7c4a6c38db20d430a96c7d18feda356d516d147`; the
[corpus manifest](exploration-20261024/corpus-manifest.json) records the manual hash.
The model read public B200 GEMM code, TIRx-lite APIs and PTX TMEM semantics in
no-starter runs. In the repair run it searched kernel/barrier examples and the
installed `mbarrier_wait` implementation after seeing failures. Reading extensively
was not sufficient for generation, but targeted lookup accompanied a valid repair.

**Synccheck/Racecheck.** The working-example control invoked both itself at turn 3.
The diagnostic ran both on the faulty example at turn 2: both reported deadlock.
It inspected structured reports, initially copied the still-faulty source at turn 6,
and observed failures again. After further lookup it changed the wait phase from
constant `0` to `ko` at turn 21. Both checks became clean. `ko` is valid for this
fixed two-iteration loop; this is not a general arbitrary-length phase counter.
See the [repair diff](exploration-20261024/runs/qwen38-debug-example-44/repair.diff),
[initial failure](exploration-20261024/runs/qwen38-debug-example-44/model-initial-synccheck.json)
and [clean result](exploration-20261024/runs/qwen38-debug-example-44/model-synccheck-report.json).
No operator supplied the repair or replaced a sampled action.

## Independent validation, failures and limits

The [repaired kernel](exploration-20261024/runs/qwen38-debug-example-44/kernel.py), SHA256
`f1ac0f5a6fe23d76704177f322c5c6820a249653ebabdfe7571b31c8c2eb4239`, passed all nine
GPU cases and a fresh immutable-source recheck on the existing kcoral B200.
Its final latency was 30.68608 µs versus 30.69664 µs for the reference: effectively
tied. [Full result](exploration-20261024/runs/qwen38-debug-example-44/result.json).

All six recorded runs, including the infrastructure failure, pass independent
token/prefix/logprob/mask audits. Successful runs also pass source-hash, best-candidate
and fresh-request checks. There are 29 passing CPU unit tests; real fixtures verify
a good kernel, rejection of a deadlock before GPU launch, and TIRx-lite pointer ABI
compilation. CPU checker results are exact-input/configuration evidence, not a
universal proof. Clean trusted CPU checks can be reused for identical source bytes
within an episode; GPU final rechecks remain fresh. The declarative source boundary
still limits Python authoring and does not constitute a hardened hostile-code service.

Setup failures are retained: initial Transformers 5 tokenization returned a mapping
rather than IDs (fixed explicitly); one seed-43 launch failed when `/raid` filled
during inference compilation (excluded from model-capability results); flat-pointer
ABI support was corrected before attributing any rejection to the model. The episode
container stays nonroot, CPU-only and offline; GPU execution stays in fresh isolated
kcoral workers. Other workloads were not stopped or reset.

[Reproduction](../../setup/tirx-b200/README.md) and [machine-readable summary](exploration-20261024/summary.json)
record the configurations and outcomes. The earlier storage limitation is resolved:
`exploration-20261024` is now a real directory on the repository filesystem,
including its complete [trajectory archive](exploration-20261024/trajectories.tar.gz)
(about 4 MB). The temporary copy is retained as well. The archive contains every
generation, command log, source snapshot and evaluation, including failures.
Existing historical episode artifacts remain in the repository. The new study has
its own SHA256SUMS.
