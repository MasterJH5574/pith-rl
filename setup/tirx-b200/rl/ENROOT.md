# Enroot rollout execution

## Current release migration — November 16, 2026

See the [stable migration report](../../../artifacts/tirx-b200/stable-20261116/README.md)
for current pins, validation and the resume plan. The restored B200 service now
executes CUDA successfully; probability replay remains a separate unresolved
gate. The dated statuses below are historical, including their queue and node IDs.

The authorized single-update work is tracked in the
[November 16 resume report](../../../artifacts/tirx-b200/resume-20261116/README.md).
The trusted training-container bridge now mounts a private `/etc` extracted
from its immutable image, with host account/network files and the existing
Slurm configuration. This prevents another Enroot startup's shadow hook from
replacing live account-file mountpoints. The concurrent-start regression and
real isolated-worker controls passed. These trusted-controller mounts are not
exposed to generated kernel commands; the promoted executor files are unchanged.
The private directory is writable so startup can rebuild its CUDA linker cache
after NVIDIA driver mounts become visible. Without that refresh, Triton could
not locate `libcuda.so.1`; actual SGLang generation passed after the repair.

## Latest status — November 13, 20:08 EST

The nine isolated controls and full remote B200 evaluator suite are complete
and passed. Both known-good tasks passed their numerical cases and three-timing
reward checks; the deliberately incorrect attention kernel was rejected.
Megatron smoke 3052314.63 also passed exact-checkpoint forward/backward with
755 gradient tensors and 106.33 GiB peak GPU allocation; no optimizer update ran.

Next is `sglang_smoke.py`, using the same image and exact checkpoint. Its server
flags passed an installed-parser check in a CPU-only Slurm step. The deferred
launcher was started with `--mode sglang --verified-holder-step 3006977_37.0`
and is blocked by the separate PithTrain profiling step 3006977_37.65. Status:
Toothless `workspace/sglang-queue/status.json`. It will request one idle GPU
after that step ends; all job execution remains inside PithSim array 3006977.
Generation/logprob/version evidence will be saved under cluster
`workspace/sglang-smoke/<allocation>.<step>/`. This smoke does not establish
trainer replay parity or readiness for an optimizer update by itself.

## Latest status — November 13, 10:16 EST

**15:10 EST status check:** remote evaluator step 3050647.12 completed
successfully at about 10:28 EST. Both known-good tasks passed CPU safety, B200
correctness and three-timing reward checks; the deliberately incorrect attention
kernel was rejected. `results.json` has `passed: true`, and the cluster SUCCESS
marker exists. The copied remote-evaluator evidence is now complete.

At this check, all elements of PithSim 3006977 were PENDING, with no running
steps. The Toothless Megatron launcher process was alive and waiting for an
allocation. This is a deferred local request, **not a pending Slurm job**;
it reserves no resources or scheduler priority and is invisible to another
agent inspecting only Slurm. No successful Megatron forward/backward run exists.

All nine isolated controls passed in **3050647.1**, including GEMM/attention
compilation and the actual CPU-gate RPC. Production configuration was promoted
as `rc2-enroot-5423c8384cc7`; current executor hashes match that record. The
image SHA-256 is `5423c8384cc7e5731882120fbb5808aebca06c623be1513b733f61028789218d`.
Evidence and manifests are copied under
`artifacts/tirx-b200/cluster-20261112/tirx-enroot/{controls-3050647-1,promoted}/`.
Older incomplete-validation notes below are historical.

The next integration check, **3050647.12**, runs promoted Enroot CPU safety
checks followed by remote B200 correctness and three independent timings for
each known-good task, then a deliberately wrong attention control. Its tunnel
health check passed against the pinned B200 service. Results live at
`workspace/runtime/remote-validation-3050647-12/results.json` on the cluster.
GEMM completed CPU safety, GPU correctness and three independent eligible
timings with a valid reward at 10:18 EST; attention and the negative control
were still running. Partial evidence is copied to
`artifacts/tirx-b200/cluster-20261112/remote-evaluator/`.
No policy generation or optimizer update is part of this check.

The local Megatron GPU smoke is deferred via
`defer_cpu_validation.py --mode megatron`; its status is in Toothless
`workspace/megatron-queue/status.json`. The launcher explicitly waits for other
GPU-reserving steps to finish. Merely omitting `--overlap` proved insufficient:
Slurm granted step 3050647.14 while the existing step 3050647.0 still reserved
16 GPUs. We canceled our smoke during model construction; it did not complete
checkpoint loading, forward/backward validation or an optimizer update. Its
logs are preserved. The corrected launcher stops on preemption rather than
racing the other experiment's restart on a new allocation.

Enroot is the selected Docker-free backend. The user pointed to the cluster's
`$HOME/scripts/build.sh`, which demonstrates importing, building and exporting
images and launching them through Slurm/Pyxis. It mounts home and shared storage
for trusted training; do not reuse those mounts for generated kernel commands.
The shared script and cluster configuration have not been modified.

## Execution boundary

`EnrootEnvironment` starts a dedicated CPU-only step in the existing authorized
allocation. It requests two CPUs and the specified memory, uses `lowprio`, and
requests no GPUs. The worker refuses to start without a finite step-level memory
cgroup. Each episode has a private, size-limited tmpfs workspace. Each command
gets a fresh PID, network, IPC and mount namespace around `enroot start` while
sharing only that episode's workspace. Background processes cannot persist
between commands; files persist. A timeout kills the command namespace and
leaves the workspace available for the next tool call.

The profile replaces Enroot's default mounts and hooks. It mounts no host home,
shared dataset/checkpoint directory, GPU device, host shared memory, socket or
credential. The runtime and trusted launcher are readonly. The final entry
drops all capabilities, enables no-new-privileges, installs process/address-space/
file/CPU limits, and applies seccomp rules preventing namespace creation,
remounts and CPU-affinity expansion. Aggregate memory is enforced by Slurm;
CPU affinity is inherited and cannot be widened. Network access to the B200
judge belongs to the controller, outside this sandbox.

Tool commands run under `/bin/bash -c`. A private read-only loader directory,
`/run/tirx-loader` on `LD_LIBRARY_PATH`, holds NVIDIA's stub `libcuda.so.1`
(`lib64/stubs/libcuda.so`, never `cuda/compat`'s real driver) and the toolkit's
`libcudart.so.13`, `libnvrtc.so.13` and `libnvJitLink.so.13`; the worker
rejects any other library or target.

The judge's build step (`judge_prepare` RPC) runs the trusted B200 worker's
`prepare` step for each evaluation in a separate fresh worker and a fresh
sandbox laid out as the judge's: read-only `/opt/trusted`, writable `/work`,
UID 65534 (Enroot starts unprivileged in a user namespace mapping only that
ID), the judge's prlimit values, and NVIDIA's stub `libcuda` plus `libcudart`
alone on a private loader path. The candidate's tool workspace is not visible.
The judge then only loads, tests and times the exported libraries. On first use
Enroot creates the empty mountpoints `/work` and `/opt/trusted` in the rootfs,
as it does for `/opt/tirx-exec.py`.

CPU preflight uses a separate fresh worker/workspace. Worker or independent
startup-probe failure raises `SandboxInfrastructureError`; it does not become a
negative reward. The existing Docker backend remains the default for old runs;
there is no unrestricted host-shell fallback.

### Prebuilt NumSim cache (sandbox image v3)

A sandbox's first synccheck/racecheck used to build the NumSim engine from
scratch, twice (`analysis-core`, then `analysis`). That cost about 185 s of
every CPU gate, and the same for the model's own checker calls.
`build_sandbox_image.sh` now runs `prebuild_numsim_cache.py` on the build
container after the additions are installed. That step runs the production gate
command (`enroot_worker.GATE_COMMAND`) on `controls/gemm.py`, with a read-only
rootfs and the exact sandbox environment (`enroot_worker.sandbox_environment`).
It then runs the model's `harness_check.py numsim`, which the probe tool also
runs, so its plain `python` feature set is the third prebuilt dependency build.
It stores `cargo-target/` and `dependencies/` at `/opt/tirx-numsim-build`, with
a manifest of file hashes, the CPU identity and the CPU model. The manifest is
pinned in `/opt/task-provenance.json`, and `/opt/sandbox-additions.json`
records the build node and size.

At startup, before the ready line, every worker (gate and episode) copies that
cache into its empty tmpfs at `/workspace/.cache/tirx-numsim/build`. The copy
goes ahead only if the manifest hash matches its provenance entry and the CPU
identity matches. The worker hashes every file as it writes it. On any mismatch
(for example, a node with a different CPU from the build node), it removes the
copy and the sandbox builds cold, as before. Each `run` and `cpu_gate` result
carries `numsim_cache.cache_hit`, which is false when a dependency build was new
or replaced. The gate also writes `preflight-NNN.timing.json` and a
`tirx-gate-cache` stderr line. An executor with `"numsim_prebuilt": false`
passes `--cold-numsim`; only validation uses it. The CPU gate grades no kernel in
a cold sandbox, so the launchers refuse a node where sandboxes would start cold
(`localize_rootfs.require_prebuilt`).
`validate_numsim_prebuilt.sh <candidate>` compares cold and prebuilt checks.

### Replacing the harness (sandbox image v4)

A revision with `base_revision` and `harness` in `sandbox-additions.json`
layers on that revision's image instead of installing the additions again.
`build_sandbox_image.sh` then needs `TIRX_HARNESS_SOURCE`, a clean checkout of
the pinned commit, mounted read-only into the build container.
`install_sandbox_harness.py` builds the wheel offline with the image's own
toolchain, as `install_tirx_runtime.sh` built the base one. It checks every
wheel file against the commit's Git blobs, reinstalls by the old RECORD, and
updates `/opt/wheels`, `/opt/harness-commit.txt`, the records and the
provenance. It also drops the base's prebuilt NumSim cache, whose dependency
keys depend on the harness, so the prebuild step rebuilds it.
`compare_image_trees.py` accepts only the recorded harness bytes, and
`promote_enroot_runtime.py` expects the revision's harness commit.
This path does not run `check_numsim_frontend.py`: on an image with the patched
TIRx (`release.json` `patched_note`), the layered harness must contain 655409d.
Sandbox image v5 (CUDA 13.4) does not layer. Its base build compiles the
harness at `release.json` `harness_commit`, and `check_numsim_frontend.py`
checks the installed NumSim frontend. See `../CUDA134-MIGRATION.md`.

## Verified here

`validate_enroot_worker.py` ran fixed trusted commands in CPU-only Slurm steps.
It covered readonly runtime, hidden host sentinel/GPU/socket, zero active and
bounding capabilities, isolated networking/processes, blocked remounts and
nested namespaces, fixed CPU affinity, a 16 MiB storage cap, a lowered process
limit, persistent artifacts, timeout recovery, and workspace snapshots through
the actual controller adapter and a separate nested Slurm step. The restricted
worker exited cleanly. These are manual infrastructure tests: they require
Slurm/cgroups, unprivileged namespaces and a prepared image, so they are not
registered in the generic CPU CI matrix.

The smoke used the already-verified Megatron image's extracted filesystem to
exercise execution. It **does not validate the TIRx compiler/checker runtime**.
Do not mark the actual task runtime validated until its pinned compiler, FFI,
harness, Cargo cache, docs and CPU gates pass known-good and negative-control
checks. No model-generated commands or RL updates have run through this backend.

Reproduce inside a CPU-only Slurm step on the node holding the extraction:

```bash
uv run --no-project --python workspace/runtime/controller-venv/bin/python \
  python setup/tirx-b200/rl/validate_enroot_worker.py --adapter \
  --rootfs /tmp/pith-rl-tirx-enroot-4688-3044484/megatron \
  --output workspace/runtime/enroot-rollout/worker-validation.json
```

The temporary rootfs location is allocation/node specific. Rediscover IDs after
preemption; the immutable `.sqsh`, results and model remain in shared feature
storage. Small evidence is copied to `artifacts/tirx-b200/cluster-20261112/enroot-rollout/`.

## Task image build and interrupted validation — November 13

The pinned CPU task image has been reconstructed and exported to shared storage:
`workspace/runtime/tirx-enroot/tirx-8810d87c3333a1e9fbe6c9f40e7be67fc9e6fd9203d2c988c842d2e8dd612260.sqsh`.
Its SHA-256 is the suffix in that filename. It contains TIRx 0.1.0rc2,
FFI 0.1.16, harness commit `e7e4c8af7675f66476b9b593452aed9e1a90eebc`,
the pinned CPU dependencies, public references and the NumSim Cargo dependency
cache. The trusted build verified the public GEMM source and primed NumSim with
a disposable control. Rollout Cargo now runs offline. This is a new image
identity, not the original handoff Docker image.

The first isolated attempt exposed an uncached dynamic NumSim dependency;
the rebuilt image addresses that. The next attempt failed at nested Slurm
startup because of an inherited CPU binding; the launcher now explicitly asks
for core binding. The subsequent attempt was preempted before its first result.
**The nine isolated task controls have not passed, and no production manifest
has been promoted.** Allocations 3044484, 3046603, 3046634 and 3046673 have been
interrupted/requeued during this work. A further retry in allocation 3046680
was preempted at 05:04:54 UTC on November 13. These are infrastructure interruptions,
not failed kernel grades.

Resume in a CPU-only step of the currently running PithSim array element:

```bash
TIRX_REUSE_BUILT_IMAGE=1 bash setup/tirx-b200/rl/prepare_and_validate_tirx.sh
```

This verifies the saved image checksum, extracts into feature-owned shared
storage (retaining a completion marker), runs positive and negative controls
through the real worker, and writes production manifests only after all gates
pass. Failed/incomplete extraction is recreated. Results remain under
`workspace/runtime/tirx-enroot/controls-<allocation>-<step>/`.
The core-binding fix and shared extraction retry still require successful
cluster validation. The Megatron image also lacks `srun`: a tested Slurm client
and configuration bridge is still required before launching these workers from
the training container. The existing host-controller smoke does not establish
that integration.

The latest host-controller regression selection completed before that last
preemption: 59 tests across `test_core`, `test_environment`, and
`test_performance_reward` passed. The following training contract rerun was
interrupted; its earlier 25-test pass remains the latest complete result.
Local Python syntax, shell syntax and `git diff --check` also passed. These do
not replace the outstanding isolated task controls.

## Activation after task-runtime validation

### Queued CPU validation request

At the user's request, a detached Toothless launcher was started on November 13
at 05:08 UTC. Its initial confirmed state was `WAITING_FOR_ARRAY`, array 3006977,
with no Slurm step ID yet. Inspect Toothless
`workspace/validation-queue/status.json` for its current state and
`launcher.pid` for the process ID before starting any duplicate launcher.
`defer_cpu_validation.py` checks availability every 30 seconds, launches
`queued_cpu_validation.sh` in a running array element, and retries explicit
preemption failures. It stops after success or a non-preemption failure.
No GPU work is queued. This request covers controller/training CPU contracts
and the isolated task controls; it does not implement the outstanding training
container Slurm bridge. Cluster logs are saved under
`workspace/runtime/tirx-enroot/queued-<allocation>-<step>/run.log`, with detailed
control results under `controls-<allocation>-<step>/`.

### November 13 retry and training-controller bridge

The first deferred request failed before tests because its non-login shell
could not find `uv` (allocation 3046684, step 2). The queued script now explicitly
adds `$HOME/.local/bin` to PATH and saves its exit status. Retry step **3046684.6**
passed all 59 controller regressions and 25 training contracts, then started the
isolated controls. The safe shared-memory control passed synchronization and
race checking, and the race and divergent-barrier negative controls produced
the expected findings (3/9 controls passed as of 06:15 UTC). Check the live queue status and control results for later progress;
this statement does not promote the full task runtime.

The training-container Slurm gap described above is now addressed and manually
validated. Set `TIRX_TRAINING_SLURM=1` for the trusted Enroot training controller.
The wrapper mounts the host's matching Slurm client/plugins, needed libraries,
configuration and Munge socket, and forwards the Slurm job identity and rollout
configuration. It starts in the repository directory so nested Slurm steps
do not inherit an inaccessible `/root` working directory. Generated-kernel
workers receive none of those extra mounts.

`probe_training_slurm.sh` passed a real nested Slurm launch followed by an
`EnrootEnvironment` round trip from the training image: artifact persistence,
timeout/recovery, hidden Munge socket and GPU device, and clean worker exit.
Evidence is in `workspace/runtime/slurm-bridge-3046684-*/adapter.json`; steps 15
and 18 passed, with no worker stderr on the final repeat. Small copies are under
`artifacts/tirx-b200/cluster-20261112/training-slurm/`. This tests transport/execution, not a real
model rollout or GPU checkpoint compatibility.

### CUDA compiler repair — November 13, 09:32 EST

Step 3046684.6 finished seven controls successfully and passed GEMM's two
safety checks, then failed `gemm/dump`: `/usr/local/cuda/bin/nvcc` was absent.
The reconstructed Ubuntu-based image omitted the CUDA toolkit that the original
Docker base supplied. This is an image-build defect, not a bad kernel.

The builder now imports the original pinned CUDA 13.2 base digest
`f9492f2eea77fbc3d0c14fa8738f35946b42da72917bf5959d284ca39b4f209a`, extracts
its toolkit into the task image, and tests PTX compilation for `sm_100a` before
export. Compiler version/hash evidence is included in task provenance. The
worker PATH exposes the compiler, and validation checks its presence before
running the control suite. The queued script rebuilds unless a CUDA-ready
receipt matches the image checksum. Existing image and failed-run evidence
remain distinct from this rebuilt runtime.

A retry was launched as step **3050647.1**. All 59 controller regressions and
25 training contracts passed again. The `sm_100a` compiler probe, trusted
harness build checks and image export passed; a fresh extraction and full
isolated control rerun follow. Read `workspace/validation-queue/status.json`
for later status; the task runtime is not yet claimed validated.
The launcher now captures the complete job log, including errors, rather than
only the final `srun` exit code. No GPU job was submitted.

### Runtime configuration (after successful promotion)

Set `TIRX_SANDBOX_BACKEND=enroot` and `TIRX_ENROOT_CONFIG` to a controller-owned
JSON manifest. It must contain a distinct `runtime_id`, `validated: true`, the
shared host `python` path, `state_directory`, and `tasks`. Each task entry has
`rootfs` and `source_image` matching the pinned task image. An optional `node`
constrains a node-local extraction; omit it only when the rootfs is available
on every eligible node. `enroot` defaults to `/usr/bin/enroot`. The rootfs must
contain Python 3, libseccomp, standard command utilities, the task tools, an
empty/comment-only `/etc/fstab`, and a writable-mount destination `/workspace`.
Preserve the source-image identity when exporting/importing the runtime; do not
label a rebuilt or changed image as one of the original immutable images.

Forward the manifest path and `SLURM_JOB_ID` into rollout workers. The effective
manifest is saved with each episode, separately from model/task provenance.
Start a fresh cohort when changing runtime; do not mix historical groups.
Workspace snapshots are capped at 64 MiB excluding Cargo and `.cache`, and
oversized snapshots stop with an infrastructure error. Command observations and
logs retain bounded output rather than an unbounded stream. Full TIRx rollout
promotion remains gated on the task-specific checks above.

### November 13, 23:12 EST — SGLang repaired and passed; replay deferred

SGLang 3052314.68 successfully loaded/warmed the checkpoint but failed to
serialize Transformers' default `BatchEncoding` result. The smoke now requests
`return_dict=False` and validates flat integer token IDs, matching the existing
production rollout behavior. Retry **3052314.69 passed** with 59 prompt tokens,
21 generated tokens, finite aligned logprobs and frozen policy-version metadata.
Small evidence for both runs is in
`artifacts/tirx-b200/cluster-20261112/sglang-smoke/`.

The next short-prefix frozen Megatron replay is prepared using the exact saved
SGLang IDs and the trainer's real response-logprob calculation. Its local
launcher is waiting for PithTrain experiment **3006977_37.71** (eight GPUs).
This is a deferred request, not yet a Slurm job. See
`workspace/replay-queue/status.json`; the launcher automatically submits under
array 3006977 after other experiment steps finish. Only the independently
verified heartbeat 3006977_37.0 is exempted. It stops on preemption or failure.
Per-token evidence will be saved under `workspace/replay-smoke/<job>.<step>/`.
Ratios outside [0.8,1.2] fail this preliminary diagnostic. Kernel conversations,
tool masks and compaction replay remain required even if this short test passes.
No optimizer update has occurred.

### November 14, 00:48 EST — short-prefix frozen replay passed

Attempt 3052314.76 completed model forward but the diagnostic misread the
trainer helper's `(empty_tensor, outputs)` return as a dictionary. Corrected
unpacking matches the trainer's existing callers. Retry **3052314.77 passed**:
21/21 token ratios within [0.8,1.2], range 0.8926656–1.0252107, maximum absolute
logprob difference 0.1135433, 76.96 seconds. Both attempts' evidence is retained
in `artifacts/tirx-b200/cluster-20261112/replay-smoke/`.

The queue status is now `SUCCEEDED`. Future failed smoke statuses also include
the underlying result and console tail. No optimizer update ran. Fresh kernel
conversations, tool masks and compaction contexts still need the broader GPU
replay gate; that next validation is not yet submitted.

### November 14 — broader kernel-context validation prepared

The `contexts` mode in the deferred launcher captures a fresh diagnostic GEMM
conversation with real Enroot commands and checked B200 evaluation, six turns
and a 12k generated-token cap. It forces an early compaction after three
complete exchanges, requiring an accepted summary, resumed generation and tool
mask coverage. Ungraded traces are retained without fabricated rewards.

After stopping SGLang, the same GPU loads frozen Megatron and replays each
attention context separately through Sample serialization, BatchBuilder and
actual trainer logprobs. It verifies masks and whole-episode denominators,
retains per-token ratios and fails outside [0.8,1.2]. There is no optimizer.
Status: `workspace/contexts-queue/status.json`; outputs:
`workspace/contexts-smoke/<job>.<step>/{capture,trainer}/`.
A run-local executor configuration verifies validated source hashes and shared
rootfs identity, then uses the current allocated node instead of the obsolete
node pin. Persistent promoted manifests remain intact.
