# Transfer handoff: kernel-agent RL integration

The user asked to commit/push all related PithRL work and package this context
so they can resume on another machine. This document supersedes older planning
notes where they say RL integration is deferred. It records results, not merely
intended work. No policy update has run.

## First actions on the destination

1. Clone/fetch `mlc-ai/pith-rl`, branch `codex/tirx-rl-integration`. Read root
   `AGENTS.md`, this document, and `artifacts/tirx-b200/HANDOFF.md`.
2. The ZIP includes a repository snapshot and lossless compressed raw-artifact
   parts. Verify `SHA256SUMS` in the handoff directory. Reassemble/extract the
   artifact archive with the supplied restore script only if the raw evidence
   is needed. Reports/code are directly readable without extraction.
3. Check the source host's pre-RL queue before resuming those episodes elsewhere.
   It was left running; the archive is a dated snapshot, not a live mirror.
4. Establish a permanent runtime, actual model weights, and a B200 judge on the
   destination. Paths and localhost services in these scripts are host-specific.
   Follow the runtime section below. Do not use arbitrary unreserved GPUs.
5. Run the exact-checkpoint Megatron smoke. Then validate SGLang generation and
   weights, actual-trainer probability replay, and the one-step RL plumbing.
   Do not skip these gates based on CPU tests or earlier inference results.

## User decisions and boundaries

- Use Megatron first; explicitly test the exact Qwen3.8-27B checkpoint before RL.
- Implement dense PithTrain model support in parallel, then consider switching
  only after its GPU/distributed/checkpoint parity passes.
- Base integration on latest PithRL main, reusing the existing async loop,
  scheduling, checkpointing and weight synchronization. No large redesign.
- Start with existing 128³ BF16 GEMM (`A @ B.T`), causal window attention
  (S=128,D=64,window=17), and other already-established tasks if useful.
- One optimizer step is the first objective, not a long training campaign.
- No task synthesis or RL algorithm research now. No new task collection.
- Empty workspace/no starter kernel. Public zoo and documentation remain
  discoverable. No mandatory tcgen05/MMA eligibility rule; reward measured speed.
- Failures must be visible. Demonstrated invalid is -1; infrastructure or
  unsupported evaluator coverage is unknown, not a negative kernel reward.
- Preserve failed/interrupted trajectories and avoid silently replacing a
  sibling. The user accepted withholding the group until adjudication.
- The root checkout is the main repo. Preserve permanent environments/artifacts
  outside /tmp. The user values concise findings, clickable paths and honest
  boundaries between test results and planned work.

## Current root state and implemented work

Branch `codex/tirx-rl-integration`, base `af9d7892` from origin/main (latest when
work began). Earlier root was detached at `38ba1967`; there were no tracked user
edits to overwrite. All study material had previously been untracked.

`examples/tirx_agent/generate.py` replaces the obsolete prototype integration
hook. It reuses the established neutral coding instructions, native tools,
16 GiB disposable CPU sandbox/4 GiB workspace, known task prompt, first-correct
phase and continued optimization, and the verified final reward. Each SGLang
request/response is retained with exact IDs/logprobs. Missing or mixed policy
versions fail closed. Unknown grades raise `UngradedEpisode`, which stops the
existing async worker rather than silently requeuing a different sibling.

`examples/tirx_agent/training.py` exports one framework Sample per logical
attention context, sharing the original rollout_id/group identity and final
score. It preserves sampled summary tokens, including rejected summaries,
and verifies all tokens/masks/logprobs/policy provenance. Copied notes and tool
observations are masked context. No target is reconstructed from decoded text.
The reward postprocessor groups by the independent episode, not by context
segment, and rejects missing siblings, conflicting grades and second whitening.

`core.py` / `compaction.py` preserve continuation after a first-phase compaction,
summary policy metadata, and cumulative generation budgets. A single Checkpoint
object spans both phases. Existing forced compaction at the first-correct
continuation boundary remains; ordinary within-phase trigger is 80% after at
least three completed exchanges. Only one compaction attempt per episode.
`workflow.py` shares the unchanged phase objectives with the study runner.
The frozen running study checkout is unaffected by these root edits.

`setup/tirx-b200/rl/config.json` is a proposed initial training configuration:
32,768 context tokens, acquisition 48 turns/65,536 generated tokens, optimization
64 turns/32,768 generated tokens, compaction enabled. These are caps, not a
claim that 98k generated tokens fit in a single context. Actual feasibility,
yield and memory still require a dry run. Full-support temperature1/top_p1/no
 top-k is required initially; historical inference sampling is unchanged.
`prepare_data.py` materializes the two existing prompts and metadata JSONL.

`megatron_smoke.py`, `run_megatron_smoke.sh`, `megatron_env.sh` prepare the exact
27B HF-weight load, 128-token forward and finite/nonzero-gradient backward on
one idle GPU with no optimizer. The CLI imports/--help were checked; actual
execution was not. `wait_for_smoke.py` is an optional bounded 24-hour idle-GPU
watcher, **not started**; its excluded UUIDs are specific to the old machine.

There is no finished one-step training launcher yet. The adapter has not been
run end-to-end through SGLang/actual trainer. The Megatron wrapper currently
exposes the smoke's fixed single-rank environment; adapt it for real Ray /
distributed training rather than reusing rank0/world_size1 for all workers.
It also does not yet bind the Docker client/socket into the trainer image;
that is needed by the trusted controller for nested disposable sandboxes.

Validation: 37 CPU contract tests passed (23 new TIRx tests +14 framework Sample
 tests), plus54 controller/reward/environment regressions. New test registered
in `.github/workflows/pr-test.yml.j2` and generated YAML. These tests cover real
Sample tool masks, accepted/rejected actual compaction with continuation,
exact sampled-token accounting, unique-episode normalization, provenance,
unknown grades and invalid sampler configuration. See
`artifacts/tirx-b200/rl-integration-20261112/` for logs and supporting records.

## PithTrain parallel branch

Separate worktree on source host:
`/raid/user_data/ruihangl/pith-train-qwen38-support`, branch
`codex/qwen38-27b-support`, base `543b1c9b` (PithTrain v0.1.4). Original checkout
and shared environments were untouched. A portable patch including previously
untracked files is in `rl-integration-20261112/pithtrain/qwen38-support.patch`;
apply to that base. `base-commit.txt` records the full hash. Reverse applicability
was checked against the agent worktree. Do not assume the separate branch is
published: its work is included in the PithRL handoff patch.

Implemented dense Qwen35 model (checkpoint advertises qwen3_5/qwen3_5_text),
text_config dispatch, HF↔DCP and streaming mapping. All851 text tensors match
actual checkpoint headers:26,895,998,464 parameters.348 vision/MTP tensors are
intentionally excluded. Exact GDN geometry is16 key/48 value heads, each128
wide. Existing kernels support32 value heads, so the new operator tiles into
32-head calls with a padded tail; guards remain intact.

14 CPU tests pass: tiny HF full-model logits and all-parameter gradients using
CPU reference operators,48-head tiling gradients, checkpoint round trips,
full27B meta shapes/partitions, shared MoE normalization/rotary regression and
imports. Shared correctness fixes align L2 normalization epsilon with HF/FLA
and retain odd-length CP1 rotary positions. GPU kernel parity, compiled
backward, packed isolation, CP/PP/FSDP, actual-weight inference and optimizer
execution remain untested. The source host's PithTrain .venv has Torch2.10,
older than latest main's required>=2.13/CUDA13.2. Read the copied
`QWEN38_SUPPORT_HANDOFF.md` for exact commands and limitations before proceeding.

## Frozen recipe and framework mapping

Reward version `b200-log1p-median3-v2`: re-evaluate the immutable fastest verified
candidate three times; median timing gives `log1p(fixed_reference_ms/median_ms)`.
Need at least a stable neighboring pair within5%. Unknown timing or evaluator
coverage gets no grade. Demonstrated invalid gets-1. Calibrated references:
GEMM .03903743982315064ms; attention .07753599882125854ms.

Normalize once over20 complete sibling episodes of same task/policy/config.
Canonicalize repeated source hashes, tie speeds within5% total-width bins,
compute `(r-mean)/(population_std+1e-6)`. All tied⇒zero advantages. Missing one
reward withholds all20. Every sampled token in all contexts of an episode
receives that episode's advantage; episode loss normalization must count the
combined trainable tokens, so segments do not overweight an episode.

Existing `--custom-generate-function-path` can return list[Sample];
`--custom-reward-post-process-path` handles unique-episode normalization.
BatchBuilder already has rollout_id/rollout_mask_sums; scheduler counts unique
rollout IDs. Existing fully-async worker catches exceptions and exposes error.
Its outer aborted-group check does not recurse nested Samples, which is why
this initial adapter raises on unknown rather than returning nested ABORTED.

Next checks: serialized/packed contexts through actual BatchBuilder; equal
 episode weighting; initial policy freeze and admission control so the20
siblings finish under v0; no optimizer until frozen replay aligns.
Use existing `train.py`, save model+optimizer+consumed-data state after one
update, synchronize v1, small generation probe, then stop. An all-zero group
is a plumbing result, not evidence of useful learning. No historical mixed
runtime or stale-policy data should be used as the fresh training batch.

Frozen replay means scoring the exact sampled tokens in their original
attention contexts under identical frozen trainer/rollout weights. Ratios
should be near1 before any policy update. A historical GPU-rollout/CPU-replay
probe had14/842 ratios outside[.8,1.2], including one zero; no actual trainer
bug was established. That test is not clearance for current Megatron/SGLang.

## Pre-RL study left running on source host

Read `artifacts/tirx-b200/rc2-20261112/STATUS.md`, `monitor-status.json` and
`queue-status.json`; archived status is only a transfer-time snapshot.
At2026-11-13 02:10 UTC: GEMM4/7 complete,3first-correct,3graded; seed422 in
optimization (generation036). Compaction0/6arms, attention0/20. QueuePID160933,
workerPID161041. tmux sessions `tirx-rc2-queue`, `tirx-rc2-monitor`, private
Docker supervisor `tirx-docker-supervisor`. GPU1 UUID
`GPU-25d36d99-2b4e-4094-9962-872bc92151de` is reserved by this study. GPU6 UUID
`GPU-e56ad157-72b3-2e86-4cd9-5769dc1f229c` was excluded as unhealthy.
All other local GPUs had active processes. Do not interpret low utilization
as availability or kill other users' processes.

Queue order: remaining GEMM418–424, then3matched full/compact continuations
from original verified parents301-resumed/302/303, then20attention episodes.
It runs its own frozen `rc2-20261112/checkout`; root changes do not affect it.
`study_queue.py` naming avoids shadowing Python's stdlib `queue` module.
Do not rerun completed studies. Earlier rc0 seeds406–416 completed;417 stopped
when the judge changed to rc2 and was separately adjudicated under rc2, not
fabricated as rc0 completion. Seed405 was interrupted by Docker daemon loss;
no exact first-correct workspace existed, so it remains ungraded. Separate
runtime/task IDs prevent mixing these into one normalized GRPO group.

## Runtime on the source host / destination prerequisites

Permanent root `/raid/user_data/ruihangl/pith-rl-runtime`:
- `rl-integration-20261112/megatron.sif`:18GiB, image
  `slimerl/slime:nightly-dev-20261007a-cu129`. Imports succeeded: Torch2.11cu129,
  Transformers5.12.1, SGLang.5.15.post1, Ray2.59, TransformerEngine2.18.
  CUDA suffix required; unsuffixed tag absent. Source image manifest is saved.
  GPU libraries need Apptainer `--nv` even for importing TE without GPU work.
  Permanent writable home/cache fixes image assumptions about /home/ruihangl.
- `rc2-20261112/`: native CPU environment, compiler/harness source, wheels,
  `native.lock`, task image export `task-images.tar` (~13GB), SHA256SUMS.
- `inference-20261101/`: Torch2.10cu130/Transformers5.3 used by pre-RL.
- `docker-data/`, `docker-run/`: private Docker, not a transferable API endpoint.
- Model weights `/raid/catalyst/models/Qwen3.8-27B`; obtain identical checkpoint
  on destination. Existing archive manifests hold model/runtime provenance.

These large installed environments/model weights are **not in the context
ZIP or Git artifact bundles**. They already have permanent local copies; copy
or reconstruct them separately. This is not a portable bootable runtime.
Avoid copying credential files (.zshrc/API keys). No DeepSeek key is needed
for the initial Qwen local RL smoke.

Current evaluator: TIRx0.1.0rc2, FFI.1.16, harness e7e4c8af7,
kcoral.1.2rc1, zoo.1.3rc1. `setup/tirx-b200/runtime.json` pins immutable
Docker image IDs. Current server is localhost8901 (bound locally); on a new
machine it must be restarted or explicitly forwarded. Judge B200 UUID
`aff76307-71d5-37df-fd90-83fe611b5e73` is pinned in reward identity; changing
judge hardware requires a deliberate new identity/calibration check, not
silently deleting the guard. Share the judge lock among clients.
`runtime-env.sh` recreates its /tmp lock directory; it contains no evidence.

rc2 quick validation passed earlier:82controller/recovery+7native checks,
known-good GEMM/attention all9GPU cases each plus3timings, wrong-transpose
negative control and3freshparentrechecks. Actual worker compiler version is
checked even if cached health is stale. This migration was an environment
repair; don't re-run the whole history. Public GEMM bytes were unchanged
betweenrc0andrc2, although the older pre-rc0 zoo did not directly cover128³.

## Main scientific findings to retain

- Early no-starter weak-model runs struggled before compilation; submission
  restrictions and poor tool handling contributed, so failures were not all
  proof of deficient GPU reasoning. Clearer tools, broader legitimate program
  structure, discoverable references and agnostic instructions helped.
- Open-book1024control established correct reference reuse. Shape128adaptation
  required understanding coupled tiles/launch geometry, not just finding code.
- Historical Qwen3.8-27B through our controller:19/24first-correct GEMM, one
  tcgen05; attention3/5, allscalar. Early3correctQwenkernels hadzero tcgen05,
  which is an earlier subset, not a contradiction.
- DeepSeek Flash worked through multiple harnesses. Minimal direct controller
  vs Codex GEMM:~12.1kvs12.0k generated tokens per success, both4/5; longer
  neutral coding profile5/5 at~19.9k. Keep success and cost denominators together;
  no claim of universal equivalence from these small cohorts.
- KDA coding agents studied APIs/algorithms, prototyped CPU numerics, compiled
  small probes, then wrote sophisticated kernels. Access and tool/prompt support
  matter alongside capability. Coding-agent behavior is not a hard guarantee
  of immediate tcgen05 adoption. Don't force an instruction family in reward.
- Continued optimization improved all6DeepSeekbranches and all3latency-only
  Qwenbranches;5DeepSeekended with mma.sync. Small matched profiling study did
  not establish consistent benefit over plain measured latency.
- Archived Qwen acquisition cohort100–119:16correct,4demonstratedinvalid,
  zero ungraded after evaluator repair,7speedbands. Two expensive scalar
  intermediate drafts passed all9cases; invalid assumption was not reward.
- Offline compaction survey: none of24reliabilitytraces reached context limit;
  scripted boundary reduced79141→3693tokens. These do not demonstrate better
  autonomous kernels. Fresh matched pairs are still pending in the queue.
- Compacting does not create20new tasks per segment. Each original episode
  retains identity across contexts; normalization stays over20episodes.
  Summary produced by current policy is an action, gets same final advantage,
  and consumes budget even if rejected. New logical attention context can be
  separate rows or correctly packed; physical layout remains a trainer choice.

Read the prior detailed evidence via root HANDOFF links rather than treating
these small historical cohorts as a current end-to-end RL readiness claim.
