# B200 rollout handoff — November 4, 2026

**Resume the pre-RL experiments after the split-TIRx migration.** The repo root is the main project. The migration is an environment repair. The original question is whether a no-starter coding policy can first produce a correct kernel and then improve its verified speed, including after a compacted context. The independent unit is one rollout episode. Several drafts, tool calls or context segments within it still count as one episode.





## Sandbox image v5 (CUDA 13.4) is live — November 23

**Status:** `stable010-enroot-f88de8880414` is the live executor, re-activated on November 24 at 04:09Z for `ruihang/six-task-run` `c4b28799` (the RL deploy `~/pith-rl/tirx-rl-pithtrain`, `.source-commit`). All six tasks are active (`tasks.jsonl` has 6 rows). The executor files are those of `cd9d721f` (`enroot_worker.py` `cb201413…`, `enroot_environment.py` `49aa2a79…`, `enroot_entry.py` `acfb99a8…`). Only the registry tasks' `task_files` pins (their task JSONs) and `config.json` changed; `config.json` gains `low_context_tokens` 4096, `turn_generation_tokens` 6144 and `observation_lines` 120. The deploy's files from `293a3ba5` are in `~/pith-rl/deploy-backups/pre-six-task-c4b28799/`, and the live validated files from before are in `validated-backups/pre-six-task-c4b28799`. Evidence: candidate `candidates/v5-f88de8880414-six-task-c4b28799` (13/13 controls, step 3612866.2045), activation 3612866.2298 (`validate_worker_scheduling.sh`, `TIRX_ACTIVATE_CANDIDATE=1`), and re-promotion from Weka 3612866.2439, which names the Weka image and shared extraction. The first activation attempt (3612866.2147) failed closed: one silu_and_mul judge request hit `gpu_worker_cpu_limit` three times, with 65–83 s of system CPU time on the judge against about 12 s at calibration. The retry an hour later ran at about 9 s. Judge round trips (2298 / 2439), latency in µs and reward: GEMM v10 7.46–7.58 / 7.52–7.62, 1.837 / 1.838; attention v7 28.11–28.13 / 27.9–28.1, 1.620 / 1.621; silu_and_mul 16.53–16.56 / 16.61–16.62, 0.695 / 0.693; add_rmsnorm 10.72–10.75 / 10.74–10.82, 0.706 / 0.704; mxfp8 6.56–6.62 / 6.62–6.66, 0.688 / 0.686; nvfp4 3.87 / 3.84–3.86, 0.693 / 0.695; wrong attention rejected both times. The v5 image went live on November 23 (step 3488876.1907); its pre-v5 deploy files are in `~/pith-rl/deploy-backups/pre-v5-07bed335/`. Details are in [CUDA134-MIGRATION.md](../../setup/tirx-b200/CUDA134-MIGRATION.md).
- Image `f88de8880414c05f…` (with the task registry) at `workspace/runtime/tirx-enroot/tirx-f88de888….sqsh`, shared extraction `validated-rootfs/validated-f88de8880414`.
- New cohort: GEMM `…_stable_harness_v10` (`reference_ms` 0.0398395) and attention `…_stable_harness_v7` (0.1140475). Never normalize a group that mixes them with v9/v6 or earlier.
- Not passed: `compare_judge_build.py`. The judge's own build differs from ours because the kcoral host still has only `/usr/local/cuda-13.2`. Production sends our build to `measure`, so only the judge-side-build fallback is affected. Fixing it needs the kcoral side.
- The registry tasks still need steps 2–5 of [REGISTRY_TASKS.md](../../setup/tirx-b200/rl/REGISTRY_TASKS.md). The image carries them.
- Roll back the six-task executor (to the cd9d721f executor and `293a3ba5` deploy): `bash setup/tirx-b200/rl/repromote_from_weka.sh --rollback /mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/runtime/tirx-enroot/validated-backups/pre-six-task-c4b28799`, then in `~/pith-rl/tirx-rl-pithtrain`: `tar -xf ~/pith-rl/deploy-backups/pre-six-task-c4b28799/files.tar`, `xargs rm -- < ~/pith-rl/deploy-backups/pre-six-task-c4b28799/added-files.txt`, `cp ~/pith-rl/deploy-backups/pre-six-task-c4b28799/source-commit-before .source-commit`. Do both together, because the old pins name the old task JSONs and the old config lacks the keys `generate.py` now reads.
- Roll back the registry-controls executor (to the November 23 v5 executor): `bash setup/tirx-b200/rl/repromote_from_weka.sh --rollback /mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/runtime/tirx-enroot/validated-backups/pre-registry-cd9d721f` (any shell), then in `~/pith-rl/tirx-rl-pithtrain`: `tar -xf ~/pith-rl/deploy-backups/pre-registry-cd9d721f/files.tar`, `xargs rm -- < ~/pith-rl/deploy-backups/pre-registry-cd9d721f/added-files.txt`, `cp ~/pith-rl/deploy-backups/pre-registry-cd9d721f/source-commit-before .source-commit`. Do both together: the old executor pins the old executor files. `validated-backups/repromote-3612866.1780` holds the state after the first activation (node 817), the same executor.
- Roll back to v5 on /tmp (not useful): `repromote_from_weka.sh --rollback …/validated-backups/repromote-3488876.1907`. Roll back to v4: `bash setup/tirx-b200/rl/repromote_from_weka.sh --rollback /mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/runtime/tirx-enroot/validated-backups/v4-before-v5-3488876.1873`, then restore the deploy's files with `tar -xf ~/pith-rl/deploy-backups/pre-v5-07bed335/files.tar -C ~/pith-rl/tirx-rl-pithtrain`, remove the files in `added-files.txt` if needed, and write `9a1c5d91` back to `.source-commit`. The v4 executor pins the old executor files.

## Task registry and four CPU-only tasks (`ruihang/task-registry`) — November 23

**Status:** built and tested locally (CPU only), never run on the cluster or the judge.
- The registry (`setup/tirx-b200/tasks`, `examples/tirx_agent/task_registry.py`) drives GEMM and attention unchanged. `test_task_registry.py` pins their prompts, task IDs, trusted files, judge identity and calibration.
- New tasks, status `cpu_only`: SiLU-and-mul, fused add+RMSNorm, MXFP8 quantize and NVFP4 quantize. Each has a CPU oracle, a judge worker and a guide. A run refuses them until they are calibrated.
- CPU-gate budget per task: clamp(4 × the reference kernel's warm-cache gate time, 600, 1800) s. Measure it with `rl/measure_cpu_gate_budget.sh`. Unmeasured tasks keep 600 s.
- The image, executor, promotion and judge tables accept registry tasks. This needs image v5, because `harness_check.py` and `rl/install_task_registry.py` change the image, and `enroot_worker.py`/`enroot_environment.py` change `execution_sha256`.

**Remaining:** the cluster/judge steps are in [REGISTRY_TASKS.md](../../setup/tirx-b200/rl/REGISTRY_TASKS.md):
1. v5 build and promotion;
2. a control kernel per task;
3. the budget measurement;
4. the FlashInfer cross-check of the MXFP8/NVFP4 oracles;
5. calibration.

**Open decision:** a new task's `reference_ms` is the control's median latency or the Torch baseline's.

## Resumable async run (`ruihang/async-resume`) — November 22

**Status:** built and tested locally (CPU only), never run on the cluster. Based on `ruihang/two-groups-on-split` 8de0a49e. It changes none of the three executor files. Why: the lowprio partition preempts the 30-step async run often, and its checkpoints lived in node-local /tmp with no way to resume (the 18:48 UTC preemption after step 6 lost everything). Each save also drained the groups in flight (346 s save, then ~22 min idle).

**What changes:**
- **Saves never drain** (`--save-without-drain`, always on in `run_async_pithtrain.sh`). The fully-async worker keeps an untouched copy of every admitted group's prompts until training takes the group. A save pauses admission only and records all of those groups, in flight or finished, as unconsumed (`consumers.fully_async.pending`), next to the data cursor. A restore regenerates them first, then reads on from the cursor. Each prompt is trained exactly once across attempts; the trained groups are behind the cursor and not in `pending`.
- **Durable checkpoint root** (`--checkpoint-root`, `TIRX_CHECKPOINT_ROOT`; slime `--commit-checkpoints`, PithTrain only). The root must resolve under `/mnt/weka/`. With a root, every update saves unless `--save-every` says otherwise. Each save writes `torch-dcp/<step>` (model, optimizer, scheduler, and each rank's CUDA RNG state; the CPU, Python and numpy generators are not saved) and `rollout/global_dataset_state_dict_<rollout>.pt` (fsynced by its writer). When both have returned, the driver fsyncs them and atomically publishes `checkpoint-commit.json`: file sizes, hashes of `.metadata` and the rollout state, the serving weight version, `num_rollout`, slime's initial-configuration fingerprint and the batch shape (rollout and global batch size, samples per prompt, save interval). Only then does it delete the previous step. So there is always one committed checkpoint, and two (~600 GB) for a moment during a commit. The optimizer guard no longer prunes in this mode.
- **One attempt per root.** The driver holds `<root>/attempt.lease` (created with O_EXCL, not flock, holding job.step@host:pid; mtime refreshed every minute) for the attempt's lifetime. It releases the lease on exit, including Slurm's SIGTERM. Another attempt refuses the root while the heartbeat is under 10 minutes old, then takes over. An attempt that has lost its lease neither commits nor deletes. After a SIGKILL, a relaunch within 10 minutes fails with "held by …": wait, or delete the lease once that job step is confirmed gone.
- **Resume** (`--resume`, `TIRX_RESUME=1`). With a commit under the root, `--load` becomes the root. The actor loads exactly the committed step, never a newer uncommitted one, and continues the weight version from the commit (the startup sync publishes step + 1). The rollout manager restores the cursor and the pending groups. Without a commit yet, the run starts from `--pithtrain-load`. The driver checks only rollouts from the committed step on, and the run still trains `--steps` updates in total (final probe version N + 1). A new run refuses a root that holds a commit. A resume refuses another configuration, batch shape (e.g. a different `--groups-in-flight` or `--save-every`) or step count. It also refuses a commit of the final step: a preemption after the last save but before the final weight sync and probe cannot be relaunched. Training is complete then, and the committed checkpoint holds the final policy; only the post-update probe is missing. The batch builder has no state outside straw, and MIS has no state across steps.

**Launch (fresh, or after any preemption: the same command):**

```bash
python3 setup/tirx-b200/rl/defer_cpu_validation.py --array 3006977 --expected-allocation <alloc> \
  --verified-holder-step <holder> --mode async-pithtrain --steps 30 \
  --checkpoint-root /mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/async-checkpoints/<run> --resume \
  --nodes <node0>,<node1> --pithtrain-load <step-0 root> --context-result <group-alignment.json>
```

**First cluster check:** `--steps 3` on a fresh root (saving every update). Kill the srun after step 2's `checkpoint-commit.json` appears, then rerun the same command. Expect:
- `console.log`: `Resuming from committed step 2`;
- `driver-result.json`: `resumed_from_step: 2`, `weight_version: "4"`;
- `steps/rollout-2` with `max_staleness` 0, and its group index is the one in flight at the kill;
- one `torch-dcp/00000003` under the root afterwards, and no `attempt.lease` once the run ends.

## Two rollout groups in flight (`ruihang/two-groups`) — November 20

**Status:** built and tested locally (torch-free tests, plus the torch tests on CPU), never run on the cluster. The branch is `codex/tirx-rl-integration` 5365f311 plus this work. It changes none of the three executor files, so the live `validated/executor.json` (image v3) still matches.

**What changes with `--groups-in-flight 2`** (default 1 keeps the run above unchanged):
- **slime's knobs only.** The fully-async worker keeps `sglang_server_concurrency × engines / 20` groups in flight and stops admitting while as many finished groups wait. Main sizes that pool to one step's batch, so G = 2 means `--sglang-server-concurrency 40`, `--rollout-batch-size 2` and `--global-batch-size 40`. Each optimizer step trains on both groups, one step per rollout as before. Keeping 2 in flight while a step trains on one would make the lag grow, since the pool stays full while steps take one group each.
- **Staleness:** slime has no limit of its own; the pool size sets it. With 2 groups, a group usually starts while the previous step's pair trains, so it trains one policy behind. If the other slot finishes two groups first (it laps this one), it trains two behind. Each step's verdict now checks `max_staleness ≤ G` (`async_steps.staleness_bound`) and that the step trained exactly G groups; either problem fails the step.
- **Guard:** the alignment guard needs all 20 × G episodes. Its group-level thresholds apply to the whole 40-episode batch.
- **`BoundedGroupDataSource`** admits `--num-rollout × --rollout-batch-size` groups: 6 for 3 steps. With `gemm.jsonl`, that is the GEMM row six times; `tasks.jsonl` gives one GEMM and one attention group per step.
- **Per-step outputs:**
  - `steps/rollout-<r>/driver-result.json` has `groups: [2r, 2r+1]`, `timelines` (one entry per group, with `sandbox_nodes`), `staleness_bound` and `problems`.
  - `rollout-timeline.json` is `{groups: [{group, episodes}, …]}`.
  - Checkpoints are unchanged: one per save, the earlier one deleted.
- **Sandboxes on both nodes:** `TIRX_SANDBOX_SLOTS` defaults to `24,24` with two groups (since 2026-12-23 `0,24`, node 1 only, with one).
  - Node 1 localizes and verifies the same image into the same `/tmp` path before it joins Ray. The head starts the driver only after node 1 joins, so a failed localization ends the step.
  - Node 0 writes `placement.nodes` into the run's `executor.json`.
  - `environment.make_environment` sends every sandbox to the node with the most free slots: tool sandboxes, CPU gates and the local judge builds (`judge_build.py` now goes through it). Long-lived tool sandboxes alternate between the nodes, and short ones fill whichever has room. Each sandbox writes `placement.json` in its log directory.
  - Every sandbox keeps its state (mountpoints and small files) on its own node's `/tmp`. Until 2026-12-23 node 1's was on Weka (`workspace/runtime/sandbox-state/`).
- **Per-node budget** (since 2026-12-23): the step has its own memory on each node, 300 GB for the engine and 1,500 GB for the trainer (800 GB with two groups); the header of `cluster_one_step_pithtrain.sh` has the arithmetic. Each node keeps 96 CPUs beside the step's 32. On node 1, SGLang's host memory and CPUs come from the GPU step's share. 48 slots carry 40 tool sandboxes and up to 8 short ones, the same ratio as one group on node 0 (20 + 4).
- **SGLang, TP8 Qwen3.8-27B:**
  - Full-attention KV is 16 layers × 1 KV head per rank (4 heads replicated over TP8) × 256 × K/V × bf16 = 16 KiB per token per GPU. 40 × 32k tokens is 20 GiB per GPU.
  - The linear-attention state is about 18 MiB per request per GPU, about 0.75 GiB for 40 requests.
  - At `--sglang-mem-fraction-static 0.8` an H200 has about 100 GB for these pools after weights, at least 4× the need. Decode batches of 40 slow each request somewhat.
  - Check the engine log's `max_total_num_tokens` (≥ 1.31M) and the running-request limit (≥ 40).
- **What limits throughput:** the judge. A group makes about 70–115 kcoral calls, so two groups make 140–230 per step, through the same 6-slot FIFO on one shared B200. Under the old 3-slot cap we measured about 50 calls/h, dominated by other tenants' queue. Sandboxes come next: the short gates and builds wait in srun once both nodes are full. SGLang has the most headroom.
- **srun time:** 480 + 240 × (N − 1) minutes, × 1.5 for two groups: 24 h for 3 steps. If the allocation ends sooner, Slurm ends the step at the allocation's end.

**Before launching:** as in the runbook below:
1. Let 3280666's current step finish.
2. Record the old checkpoint on 086, then delete it.
3. Sync this branch's pushed head to `~/pith-rl/tirx-rl-pithtrain`, only while nothing runs from it.
4. Check that both nodes have the same CPU model: node 0 prints it in `console.log` next to the rootfs path, node 1 in `worker-node1.log`. The prebuilt NumSim cache is keyed to the CPU model; a different model builds cold, which is correct but slower.

**3-step trial on 3280666** (node 0 = fs-mbz-gpu-086, node 1 = fs-mbz-gpu-266):

```bash
python3 setup/tirx-b200/rl/defer_cpu_validation.py --array 3006977 --expected-allocation 3280666 \
  --verified-holder-step 3006977_94.0 --mode async-pithtrain --steps 3 --groups-in-flight 2 \
  --nodes fs-mbz-gpu-086,fs-mbz-gpu-266 \
  --pithtrain-load /mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/pithtrain-checkpoints/qwen38-27b-step0 \
  --context-result /mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/pithtrain-contexts/3185709.122/group-alignment.json
```

It submits `TIRX_ASYNC_STEPS=3 TIRX_GROUPS_IN_FLIGHT=2 env -u SLURM_OVERLAP srun --jobid=3280666 … --nodelist=fs-mbz-gpu-086 … --mem=800G … cluster_async_pithtrain.sh <context result> <step-0 load> : … --nodelist=fs-mbz-gpu-266 … --mem=300G …` with the same script and arguments. **`memory-check` now refuses this two-group run**, also with `--sandbox-slots 24,16`, because each CPU gate gets 64 GB (the trainer node would need 24 × 32 + 2 × 64 = 896 GB and has 775 GB free). Two groups need more work first: only two 64 GB CPU gates fit on the trainer node at once, and a 16 GB judge build there cuts that to one. Until then use one group with the default slots `0,24`.

**Afterwards, check:**
- `driver-result.json`: `passed`, 3 updates, `weight_version: "4"`.
- Each step: `groups` has two entries, `problems: []` and `max_staleness ≤ 2`.
- `timelines[*].sandbox_nodes` shows both nodes.
- `console.log` has `Sandbox placement:` with both nodes.
- The engine log shows up to 40 running requests.
- Judge queue times (`kcoral_queue`, `judge_lock` in the timelines) compared with the one-group run, to confirm the judge is the limit.

## Asynchronous multi-step PithTrain run (`ruihang/tirx-pithtrain-async`) — November 20

**Status:** built and tested locally (torch-free tests only), never run on GPUs. The branch is the deployed base 0e9ddea7 (`ruihang/bounded-gate-output`), plus the length buckets (cherry-pick of 25bc07aa), plus this launcher. It changes none of the three executor files, so the live `validated/executor.json` still matches.

**What it runs:** `defer_cpu_validation.py --mode async-pithtrain --steps N` starts `cluster_async_pithtrain.sh` → `run_async_pithtrain.sh`.
- **Layout:** the PithTrain one-step's two nodes and everything `cluster_one_step_pithtrain.sh` does:
  - verification and the node-local task rootfs;
  - node-local outputs with copy-back to `workspace/async-pithtrain/<job>.<step>/`;
  - the judge liveness probe;
  - kcoral `X-KCoral-Client: tirx-rl` and the six FIFO slots (both in the unchanged client).
- **Async mode:** slime's fully-async worker plus the flags `ASYNC=1` sets in `parity/run-qwen3-30B-A3B-rl-pithtrain.sh`: `--no-offload-train`, expandable segments through `--train-env-vars`, and the NCCL weight broadcast. The trainer steps while the engine generates the next group. Three settings differ from `ASYNC=1`, and the driver refuses any other launch (`examples/tirx_agent/async_steps.py`):
  - `--flush-cache-interval 0` (main defaults to 1). A flushing sync aborts in-flight requests, and an aborted TIRx turn cannot resume: the episode would end ungraded and fail the run. So every sync pauses generation in place (PipelineRL; slime's in-place mode). An episode may then continue under the next policy. Each token keeps the log-prob of the policy that sampled it, and only this mode relaxes the one-policy-per-episode checks in `generate.py`/`training.py`.
  - The alignment policy (`--use-tis` with `mis.yaml`) on the trainer's own old log-probs, not `--use-rollout-logprobs`: slime refuses both at once. The batch-health guard runs on every rollout.
  - `--sglang-server-concurrency 20`. Main's rule is one step's worth of requests in flight (256 × 2 engines = 64 groups × 8). One TIRx step is one group of 20.
- **Staleness:** the worker keeps one group in flight and at most one finished group queued. Group k+1 starts when step k's group is collected and runs during step k's training and sync, so a group trains at most **one policy behind**. Each `steps/rollout-<r>/driver-result.json` records `max_staleness`; slime logs `rollout/staleness/*`.
- **Groups:** `BoundedGroupDataSource` is slime's dataset cursor, admitting exactly N groups and read-only, so a failed group is never replaced. It refuses task rows other than GEMM v9 / attention v6.
  - The default `--prompt-data` is `gemm.jsonl`: the one row again each step, as a new epoch.
  - `--prompt-data setup/tirx-b200/rl/tasks.jsonl` alternates GEMM and attention. Attention has never run in RL.
- **Checkpoints:** saved after the last update. With `--save-every K`, also after every K-th update, but only one is kept: after the update that precedes a save, rank 0 deletes the earlier checkpoints under `--save`. Never the step-0 `--load`.
  - An intermediate save snapshots slime's data source, which drains the group in flight first. The trainer waits for that group, so use K only when a mid-run checkpoint is worth that.
- **Outputs, per step:** traces in `train/group-<g>-episode-*`. In `steps/rollout-<r>/`:
  - the guard and optimizer files of the one-step;
  - `driver-result.json`;
  - `rollout-timeline.json` (or run `rollout_timeline.py <run> --group <g>`).

  The driver refreshes the per-step results every 5 minutes and at exit. The final `driver-result.json` requires N completed updates on all 8 ranks, every step passed, and weight version N + 1 on the engine.
- **Recompiles:** no `recompile_limit` override; PithTrain's 64 plus the length buckets. The actor logs `dynamo after rollout <r>: <n> unique graphs, <m> frames compiled` and reports `perf/dynamo_*`. Syncing this branch replaces the cluster PithTrain checkout's uncommitted `recompile_limit = 256` diagnostic in `actor.py`; copy it aside first if it is still wanted.

**Before launching:**
1. Let the running PithTrain one-step (3280666, started 23:45 UTC) finish. The launcher waits for the GPU steps on both nodes anyway.
2. **/tmp on node 0:** about 540 GB free, and a checkpoint is about 300 GB, so keep one checkpoint per node. The one-step leaves one at `fs-mbz-gpu-086:/tmp/tirx-run-3280666.<its step>/output/checkpoint`. Record its `checkpoint.json`/`checkpoint.sha256`, then delete it before the async run reaches its first save.
3. Sync this branch's pushed head to the cluster PithTrain checkout `~/pith-rl/tirx-rl-pithtrain`, only while nothing runs from it.

**First 3-step run** (from a local checkout of this branch; allocation 3280666 = array element 3006977_94):

```bash
python3 setup/tirx-b200/rl/defer_cpu_validation.py --array 3006977 --expected-allocation 3280666 \
  --verified-holder-step 3006977_94.0 --mode async-pithtrain --steps 3 \
  --nodes fs-mbz-gpu-086,fs-mbz-gpu-266 \
  --pithtrain-load /mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/pithtrain-checkpoints/qwen38-27b-step0 \
  --context-result /mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/pithtrain-contexts/3185709.122/group-alignment.json
```

Status is in `workspace/async-pithtrain-queue/status.json` and the launch log next to it. The srun time limit is 480 + 240 × (N − 1) minutes, so 16 h for N = 3.

**Afterwards, check:**
- `driver-result.json`: `passed`, `optimizer_updates_completed: 3`, `weight_version: "4"`, `steps: [passed ×3]`. `post-update-probe.json` shows version 4.
- Each `steps/rollout-<r>/driver-result.json`:
  - replay `passed` with its `batch_alignment` numbers;
  - 8/8 ranks completed, with the grad norm;
  - `groups: [r]`;
  - `max_staleness` ≤ 1 (0 for rollout 0).

  If the guard withholds a later step, compare its numbers with step 0's. Policy drift adds to the train/inference gap there.
- The rollout timeline per group, compared with the one-step's.
- The actor log's `dynamo after rollout` lines should stop growing after the first steps. There should be no `recompile_limit` warning.
- `checkpoint.json` on 086 should list one checkpoint, `torch-dcp/00000003`.
- As in the one-step:
  - `manifest.json` has runtime `stable010-enroot-cec8f62a1684`;
  - `numsim_prebuilt` is seeded;
  - the kcoral requests are measure-only;
  - the FIFO slot log shows a cap of 6 and client `tirx-rl`.

## Activation runbook: local judge build + sandbox image v3 (`ruihang/rollout-combined`) — November 20

**Status:** branch built, nothing deployed. It is integration 83847bdc plus the local build (eb019673…73777061, without the batching commit a92125b3) and image v3 (545344e6…1e010302). Run these steps in order to re-promote the executor once for both.

**Judge use:** steps 1 and 2 and the optional rehearsal 2b are CPU-only. Only 2b, 3 (`run_remote_validation.sh`) and 4 talk to the kcoral judge. Those steps need:
- `workspace/ssh/kcoral` and `workspace/ssh/known_hosts`;
- `workspace/runtime/controller-venv`;
- a writable `workspace/runtime` (slot locks, `kcoral-tickets/`).

**0. Sync** this branch's pushed head to the cluster checkout `~/pith-rl/tirx-rl-integration` (it has no `.git`). Do this only while no run is using that checkout. From then on, `cluster_one_step*.sh` refuse to start until step 3 has run: the executor files changed, so the live `execution_sha256` no longer matches. On the cluster, set:

```bash
cd ~/pith-rl/tirx-rl-integration
ALLOC=<running 3006977 element job ID>; NODE=<its node, which will also run the smoke>
COMMIT=<git rev-parse origin/ruihang/rollout-combined>
S="env -u SLURM_OVERLAP srun --jobid=$ALLOC --partition=lowprio --exact --nodes=1 --ntasks=1 --nodelist=$NODE --cpu-bind=cores --gres=none"
```

**1. Build v3** (CPU only). The base is the image the live `validated/executor.json` names, 9e07, checksum-verified; `TIRX_BASE_EXECUTOR` overrides it. Run this before step 3 changes that file.

```bash
$S --cpus-per-task=8 --mem=64G --time=240 --job-name=pith-rl/sandbox-build \
  env TIRX_REPO_COMMIT=$COMMIT TIRX_IMAGE_STORE=/tmp/pith-rl-sandbox-candidates-$(id -u)-$ALLOC \
  bash setup/tirx-b200/rl/build_sandbox_image.sh
C=$PWD/workspace/runtime/tirx-enroot/candidates/v3-<sha12 printed as "candidate … sha256:…">
```

- The NumSim prebuild runs `controls/gemm.py` for the CPU *of this node*. A sandbox on a node with another CPU model skips the cache and builds cold, which is correct but slow. So build on the rollout node itself, in 3006977. The B200 is the remote judge host, not a sandbox node.
- `build.json` records `numsim_prebuild.cpu_model`.

**2. Validate** (CPU only, same node):

```bash
$S --cpus-per-task=2 --mem=16G --time=480 --job-name=pith-rl/sandbox-validate \
  bash setup/tirx-b200/rl/validate_sandbox_candidate.sh "$C"
$S --cpus-per-task=2 --mem=16G --time=240 --job-name=pith-rl/numsim-validate \
  bash setup/tirx-b200/rl/validate_numsim_prebuilt.sh "$C"
```

- `validate_sandbox_candidate.sh` (`TIRX_CANDIDATE_PHASES=1,2,3` by default) runs four things:
  - the nine controls, which now also run `judge_prepare` on gemm and attention and must export `candidate.so`;
  - promotion into `$C/executor/`;
  - the additions smoke, which also checks that the loader's `libcuda.so.1` is the stub;
  - `validate_local_rootfs.sh`, and `validate_worker_scheduling.sh` without activation.
- `validate_numsim_prebuilt.sh` (optional `--concurrency N`, `--extra name=path[:task]`) needs the phase-1 executor. It also needs ≥ 2 + 4 × `sandbox_cpus` free CPUs and 64 GB on the node.
- Check that `summary.json` has identical cold and prebuilt reports and cache hits. This also confirms that `LD_LIBRARY_PATH=/run/tirx-loader`, now in `sandbox_environment`, leaves the dependency keys unchanged.

**2b. Optional rehearsal (judge):** rerun the local build's comparison on the v3 candidate. Calibration 3185709.357 was taken with the old executor files.
- `PREVIOUS_JUDGE_TREE` is a copy of the pre-sync checkout.
- This step runs about 50 judge requests, including both calibrations (nine each).

```bash
$S --cpus-per-task=2 --mem=16G --time=480 --job-name=pith-rl/judge-split \
  env TIRX_ENROOT_CONFIG=$C/executor/executor.json bash setup/tirx-b200/rl/validate_judge_split.sh <PREVIOUS_JUDGE_TREE> 2
```

**3. Re-promote once (judge).**

```bash
$S --cpus-per-task=2 --mem=16G --time=480 --job-name=pith-rl/worker-scheduling \
  env TIRX_VALIDATED_EXECUTOR=$C/executor/executor.json TIRX_ACTIVATE_CANDIDATE=1 TIRX_VALIDATION_SANDBOX_CPUS=4 \
  bash setup/tirx-b200/rl/validate_worker_scheduling.sh
```

The gate runs, in order:
1. unit tests;
2. `validate_enroot_worker.py`: bash, the four loader libraries, a failing `cuInit`, and the judge-build sandbox;
3. the concurrency check;
4. `validate_tirx_runtime.py`: the controls must pass `judge_prepare`;
5. `promote_enroot_runtime.py`: asserts `judge_prepare.artifact_sha256` has `candidate.so`, and checks the provenance, including the pinned NumSim manifest;
6. `run_remote_validation.sh`, through the judge;
7. activation: `TIRX_ACTIVATE_CANDIDATE=1` (d7a8f8f8) installs `task-runtime.json` and `config.json`, then makes the atomic rename of `validated/executor.json`. Previous copies and diffs go to `workspace/worker-scheduling/<job>.<step>/`.

The local build also needs:
- the image's `/usr/local/cuda-13.2/lib64/stubs/libcuda.so`, `libcudart.so.13`, `libnvrtc.so.13` and `libnvJitLink.so.13`; `check_loader` rejects a `compat/` target;
- unprivileged user namespaces on the node (the UID 65534 build sandbox);
- `harness-calibration.json` with the v9/v6 entries.

The judge side needs nothing: the workers are uploaded with each request.

**What changes in the validated config:**
- The runtime ID becomes `stable010-enroot-<v3 sha12>`. Images and `image_path` change to v3. `sandbox_cpus` comes from `TIRX_VALIDATION_SANDBOX_CPUS`; keep it equal to the live value, 4.
- The repo's `setup/tirx-b200/runtime.json` and `rl/config.json` still say 9e07. The cluster path reads `validated/`, so they don't block a run. Update them in a follow-up commit once the digest is known.
- **Placement:** with `TIRX_IMAGE_STORE` in `/tmp`, the activated `image_path` and `rootfs` are node- and allocation-local. Runs then work only on `$NODE` inside `$ALLOC`. Before using other nodes or a later allocation, stage the squashfs on Weka and re-promote.
- **Task IDs:** the cohort is GEMM `…_stable_harness_v9` and attention `…_v6`, with timer `tirx-harness-0.1.3-time-fn-v1`. These are already in `generate.TASK_IDS`, `rl/{gemm,attention}.jsonl` and `harness-calibration.json`. Never normalize a group that mixes them with v8/v5 or with 9e07-runtime episodes.
- `config.json` is rebuilt from the repo's `rl/config.json`. Check the step's `previous-config.json` diff for live-only edits.
- The PithTrain checkout (`pith-rl/tirx-rl-pithtrain`) must carry the same three executor files, or its launcher refuses to start.

**4. Post-activation smoke (judge):** run the first Megatron one-step on `$NODE`:

```bash
env -u SLURM_OVERLAP srun --jobid=$ALLOC --partition=lowprio --exact --nodes=1 --nodelist=$NODE --ntasks=1 \
  --cpus-per-task=32 --cpu-bind=cores --gres=gpu:8 --mem=1100G --time=360:00 --job-name=pith-rl/tirx-one-step \
  bash setup/tirx-b200/rl/cluster_one_step.sh <passed broad-replay result.json, as for 3185709.124>
```

Equivalently, run `defer_cpu_validation.py --mode one-step --context-result <…> --node $NODE --expected-allocation $ALLOC`. Then check:
- `manifest.json` has the new runtime ID;
- worker stderr has `numsim_prebuilt {"seeded": true…}`;
- `preflight-*.timing.json` has `numsim_cache.cache_hit: true`, with `checks` in seconds rather than ~185 s;
- the kcoral requests are measure-only, with compile and contract verdicts answered locally;
- the FIFO slot log shows a cap of 6 and `X-KCoral-Client: tirx-rl`. A gate MemoryError, if one occurs, is retried once and then rejected as `cpu_check_memory_exceeded`; it does not leave the run ungraded.

## Activating the local judge build (`ruihang/kcoral-local-build`) — November 20

**Status:** rebased onto 279131e3 (six-slot FIFO queue, client_timing). Not activated.
The judge-side bytes (`remote_executor.py`, the workers) and the executor files
(`enroot_entry.py`, `enroot_worker.py`, `enroot_environment.py`) are unchanged by the rebase.
So the earlier byte-identity check and calibration 3185709.357 still describe them; only the
client (`kcoral_evaluator.py`) was merged.

**Needed on Weka:**
- The repo at this branch, including `setup/tirx-b200/harness-calibration.json`.
- The current task image `runtime/tirx-enroot/tirx-9e07….sqsh` and its extraction with
  `.image-sha256`. The build and tool loaders take `/usr/local/cuda-13.2/lib64/stubs/libcuda.so`,
  `libcudart.so.13`, `libnvrtc.so.13` and `libnvJitLink.so.13` from it.
- `workspace/runtime/controller-venv` (kcoral client), `workspace/ssh/kcoral{,known_hosts}`,
  and a writable `workspace/runtime` for the slot locks and `kcoral-tickets/`.
- A re-promoted `workspace/runtime/tirx-enroot/validated/executor.json`. Its
  `execution_sha256` must match the three executor files, or `cluster_one_step*.sh` refuse
  to start. `runtime.json` and `rl/config.json` keep runtime ID `stable010-enroot-9e072008831c`.
- Nothing on the judge: the wrapper and workers are uploaded with every request.
- Each evaluation's build runs in its own sandbox step on the rollout node (`sandbox_cpus` CPUs, 16 GB), like the CPU gate.

**Validation, CPU-only steps in 3006977:**
1. Optional recheck after the rebase:
   `TIRX_ENROOT_CONFIG=<staged executor.json> validate_judge_split.sh <previous judge tree>`.
   It runs the unit tests, build identity, old-versus-new on the controls, and the remote
   validation. It also runs both calibrations and scores their triples. It activates nothing.
2. `validate_worker_scheduling.sh` is the gate that activates:
   - unit tests;
   - `validate_enroot_worker.py` (bash, loader contents, failing `cuInit`);
   - the concurrency check;
   - `validate_tirx_runtime.py` (its controls must export `candidate.so` through `judge_prepare`);
   - `promote_enroot_runtime.py`;
   - `run_remote_validation.sh`;
   - then the atomic rename of `validated/executor.json`.

**Task IDs:**
- `gemm_bf16_b200_open_nt_128_stable_harness_v9`: worker `0f752d01…`, reference `8a22e9de…`, 0.03984 ms.
- `attention_bf16_b200_causal_window_128_64_17_stable_harness_v6`: worker `8d53a72d…`, reference `f9d5b642…`, 0.1039995 ms.
- Timer `tirx-harness-0.1.3-time-fn-v1`, six CUPTI backends.
- Both are already in `harness-calibration.json`, `generate.TASK_IDS` and `rl/{gemm,attention}.jsonl`, and the hashes match the files.
- Never normalize a group that mixes v8/v5 and v9/v6 episodes.

**Sandbox image v2:** not required. The local build uses the existing 9e07 image's stub
libcuda. If v2 is adopted later, its only copy was lost, so it must be rebuilt:
- run `build_sandbox_image.sh`, then `validate_sandbox_candidate.sh`, on branch `ruihang/sandbox-image-v2`;
- the rebuild gets a new digest;
- v2 drops `cuda/compat`, so rerun this branch's build-identity check and `validate_enroot_worker.py` on it.

## One-step runs blocked by the judge and by Weka; judge and sandbox work ready — November 20, ~14:00 UTC

**Megatron one-step 3185709.124** (fast recipe, TP4, 3-slot cap):
- The rollout died at 3 h 15 min. kcoral answered one evaluation with HTTP 503 "server saturated": no worker slot freed within its 1800 s `worker_wait_timeout`.
- Timeline (`rollout_timeline.py`): 11/20 episodes done, 70 judge calls.

  | Part | Time |
  |---|---|
  | Generation | 3,111 s |
  | Tools | 10,793 s |
  | CPU gate | 4,641 s |
  | Judge (client view) | 58,061 s |
  | — kcoral queue | 14,890 s |
  | — lease wait | 8,033 s |
  | — lease held | 1,394 s |

- **Fix, ba38c1e6:**
  - A 503 becomes the busy condition that generate() retries until its deadline.
  - The cap is back at 3 until the server stops retiring a worker after every request; `--max-requests-per-worker 64` is recommended to the user.

**PithTrain one-step 3185709.259:**
- It started on the refreshed environment: PithTrain fedeb70 and tirx-kernels 0.1.3. Trainer init and weight sync passed.
- It died 37 s into the rollout on ENOSPC at about 05:43 UTC. The shared Weka quota was full because of other tenants, and it couldn't write ray-done, so the step hung until cancelled.
- The Megatron retry launcher was stopped too. Both relaunch once 1 GB writes succeed.
- `runtime/tirx-enroot/tirx-base.sqsh` is byte-identical (cmp) to `tirx-9e07….sqsh`. Hard-linking it would free 8.5 GB, but that is awaiting the user.

**Ready, not activated:**
- **Local judge build:** branch `ruihang/kcoral-local-build`, worktree `pith-rl-local-build`.
  - Our trusted sandbox compiles each candidate with the stub libcuda and libcudart; the output is byte-identical to the judge's builds.
  - The judge runs only the measure step; compile and contract verdicts are answered locally in 3–4 s with no judge request.
  - Old and new verdicts are equal.
  - New task IDs: GEMM v9, attention v6, with calibration.
  - The same branch runs tool commands under bash and puts a 4-library stub loader in tool sandboxes.
  - No lease-hold reduction is demonstrated under contention.
  - The apparent 3% attention speedup is judge-host drift: 28.6–28.75 µs before about 06:30 UTC, 27.7–27.8 µs after, identical old vs new back to back.
- **Sandbox image v2:** branch `ruihang/sandbox-image-v2`.
  - Candidate sha 338becb1…, layered on 9e07.
  - Adds time, xxd, bsdextrautils, file, jq, tree, bc, less and unzip; removes the compat driver; adds 89.6 MB of pinned reference sources and the CUDA guide.
  - Isolation, concurrency and controls pass.
  - The image is node-local only (441, allocation 3185709) until Weka has room.
- **kcoral fair lease scheduling patch:** `/home/ruihangl/Workspace/kcoral-fair-lease.patch` on kcoral f5a32c2.
  - Adds opt-in `--lease-policy fair`, `X-KCoral-Client`, optional tokens, and maintenance priority.
  - H200 test: short-client wait 3.93 → 1.86 s.
  - For the user to deploy.

## Sandbox image v2 candidate: validated, not activated — November 20, ~07:30 UTC

Candidate `sha256:338becb1a956…` (runtime `stable010-enroot-338becb1a956`) layers the approved
agent tools, the real-driver removal and pinned docs-only references onto the 9e07 image. The diff
shows only additions: 0 existing packages changed and 0 unexpected paths. The nine controls,
an in-sandbox smoke, `validate_local_rootfs.sh` and `validate_worker_scheduling.sh` passed
against a candidate executor, and the live runtime is unchanged. The squashfs is node-local on
441 because the shared quota is full. Activation needs the image staged on Weka and the
runtime-ID update in `runtime.json` and `config.json`. [Candidate record](sandbox-image-v2-20261120/README.md)

## Rollout speedup: fast recipe settled, judge is now the bottleneck — November 20, ~03:00 UTC

**Original group (run 121):** 11,516 s wall time, 44,475 episode-seconds:

| Part | Share | Notes |
|---|---|---|
| Generation | 47% | about 17 tok/s per request |
| Sandbox tools | 19% | |
| CPU gate | 16% | |
| Judge | 18% | |

Only 4 episodes could run at once.

**Changes, all on `codex/tirx-rl-integration`:**
- **Fast recipe** (2467cf83; the only recipe):
  - all 20 episodes run concurrently;
  - one TP engine per node (TP8 PithTrain, TP4 Megatron);
  - CUDA graphs and the radix cache on, which serves 82–85% of prompt tokens;
  - regular kernels.
- **Sandboxes:** 4 CPUs each (re-validated, 3092411.308) and node-local rootfs (16df5c36, validated in 3185709.170).
- **Judge client:** a 3-slot cap replaces our old client-side flock.

**Engine replay of run 121's requests** (environment gaps × 0.25):

| Layout | Group time | Slowest-episode generation |
|---|---|---|
| TP8 | 736 s | 182 s |
| 2 × TP4 | 735 s | 187 s |
| 4 × TP2 | 782 s | 262 s |
| 8 × TP1 | 880 s | 418 s |
| Megatron TP4 (SGLang 0.5.15) | 840 s | 348 s |

**Log-prob agreement, full-group PithTrain replay:**

| Recipe | Actions | Mean \|r−1\| | Outside [0.8, 1.2] | Extremes |
|---|---|---|---|---|
| Old | 341,861 | 1.70% | 0.363% | 5.3e-5 |
| Fast | 256,695 | 1.72% | 0.393% | 7.4e-5 |

Gates now accept a full-group replay (9de42eae). PithTrain gate report: `pithtrain-contexts/3185709.122/group-alignment.json`.

**Remaining bottleneck: the shared kcoral judge.**
- **Flock vs cap:** the flocked fast-recipe run waited at least 67,037 s on the lock. Under the 3-slot cap, judge throughput is about 50 calls/h instead of about 21.
- **Server-side analysis** (the user's kcoral agent): fair lease scheduling by tenant cuts our wait by 24–43%; worker reuse for our wrapper by another ~7%. Lease-free module upload makes our wait worse.
- **The in-kcoral two-step split** is parked on local branch `ruihang/kcoral-two-step`. Compile was a small part of our hold, and it adds a second lease wait.
- **Compiling on our side:** with NVIDIA's stub libcuda in the sandbox, our builds are byte-identical to the judge's. Being implemented on `ruihang/kcoral-local-build`; expected hold about 12 s instead of 14–15 s.
- **Fixed (branch `ruihang/rollout-next`):** `worker_cpu_seconds` (RUSAGE_CHILDREN) was always about 0 under bwrap,
  because it was read before the bwrap namespace init was reaped. `remote_executor._run_reaped` now reads it after
  the reap, so it reports the sandbox's real CPU time (a real-bwrap test measures 0.001 s before, >= 0.5 s after).
  `wall_seconds` and `marks` are unchanged. Values from earlier traces remain about 0.
- **Final-recheck reuse (branch `ruihang/rollout-next`):** when the optimization phase ends on the same bytes
  as an earlier complete, valid triple in the episode (same task ID and calibration), `final_evaluation` reuses
  that triple: no new kcoral requests, the same score, and `performance_score.rechecks_reused_from`
  {phase, termination, candidate_id, requests}. Any other case sends three fresh requests as before. Saves the
  ~42% of judge time spent re-measuring unchanged incumbents. `rollout_timeline.py` reports `reused_rechecks`
  apart from `judge_calls`.

**PithTrain RL env:** `pithtrain_dir` refreshed to ZeRO-3 branch fedeb70, with tirx-kernels 0.1.3. The previous copy is `~/pith-train/qwen38-dense-zero3-pre-fedeb70`.

## Megatron one-step under rollout-correction-v1: update trained, checkpoint save OOM — November 19, 20:44 UTC

**Run:** 3092411.209, on fs-mbz-gpu-518. Output in `workspace/one-step/3092411.209`.

**Guard: passed.**
- 319,677 actions; 0.29% of ratios outside [0.8, 1.2].
- 15 extreme tokens, left to slime's MIS in the loss rather than masked by the guard.

**Optimizer:** completed on all 4 ranks, gradient norm 1.128. Free GPU memory before the step was 69–96 GiB.

**Failure:** `save_checkpoint` ran out of memory on GPU 3.
- The fully reshardable optimizer state gathers each parameter-state tensor on the GPU: 27.42 GiB needed, 13 GiB free, 24.4 GiB reserved but unallocated.
- No checkpoint was written, and weight version 2 was not reached.

**Fix:** 09cda3ac adds `--distrib-optim-fully-reshardable-mem-efficient` (gloo groups are on), and the actor runs `empty_cache` before the save. Not yet verified on GPU.

**Retry:** after the rollout speedup work, using the fast rollout recipe.

**Rollout timing**, measured on 3092411.121 with `setup/tirx-b200/rl/rollout_timeline.py`. Group wall time 11,516 s, 44,475 episode-seconds:

| Part | Time | Share | Notes |
|---|---|---|---|
| Generation | 20,780 s | 47% | almost all decode, ~17 tok/s per request |
| Sandbox tools | 8,408 s | 19% | mostly `harness_check.py probe`, ~465 s each on 2 sandbox CPUs |
| CPU gate | 7,064 s | 16% | ~330 s per candidate |
| Judge | 8,164 s | 18% | our own flock 3,556 s, judge round-trips 4,608 s; actual GPU lease only 1,238 s |

**Concurrency:** with 4 slots, the median episode waited 3,900 s for one.

## Megatron one-step under mask-extremes-trial-v2: guard passed, optimizer step failed — November 19, 09:28 UTC

**Run:** 3092411.121; output in `workspace/one-step/3092411.121`.

**Guard: passed under the trial policy; v1 alone would have withheld.**
- 341,861 actions over 20 siblings.
- Group outside [0.8, 1.2]: 0.31%.
- Extreme tokens masked: 15 (4.4e-5).
- Per-episode mean |r−1|: 1.2–1.7%.

**Failure:** forward and backward ran. Then `optimizer.step()` failed on rank 3, the last of four PP stages, in the grad-norm all-reduce: NCCL `Failed to CUDA calloc 2097152 bytes`. No rank completed an update, and no checkpoint was written.

**Fix:** c4c4b748. The audited step runs gc and `torch.cuda.empty_cache()` before `optimizer.step()`, and records free, allocated and peak memory in `optimizer-call-rank-*.json`.

**Retry:** the same arguments as before, plus the launcher log `one-step-queue/launcher-20261119-optimizer-memory.log`. It is queued behind the PithTrain one-step, which holds both nodes.

## PithTrain RL arm: pp1 x cp8 on the dense ZeRO-3 engine, gate passed, one-step queued — November 19, 06:25 UTC

**slime PithTrain backend under context parallelism** (commit 505d5c32):
- One sample per micro-batch, zigzag blocks per rank, whole-sample denominators.
- The fused `pithtrain.operators.log_prob` kernel replaces the chunked log-softmax.
- Tests:
  - CPU: 53 pass.
  - GPU, small dense config: fused vs chunked log-probs exact. cp2 vs cp1 agrees in argmax on 96% of a peaked model's positions, against about 0.4% if misaligned. bf16 log-prob differences are about 0.01 nats mean.

**Memory** (27B, 8 H200s, 4 sequences of 32,760 tokens, slime's objective):
- One-update step peak: 98.7 GiB.
- Steady-state step peak (AdamW moments resident): 123.8 GiB.
- About 2.5 s per sequence. Evidence: `workspace/pithtrain-rl-memory/3092411.124`.

**Step-0 DCP checkpoint:** `workspace/pithtrain-checkpoints/qwen38-27b-step0/torch-dcp/00000000` (51 GB, milestone input; keep).

**Gate on SGLang 0.5.20** (`workspace/pithtrain-contexts/3092411.135`): **passed under mask-extremes-trial-v2.** v1 failed, recorded as v1_failed.
- Coverage complete.
- Episode: 16,000 actions, mean |r−1| 1.86%, outside 0.30%, 4 extremes masked (2.5e-4).
- Earlier captures .76, .81 and .133 were rejected because the compaction summary did not land. The cause is the diagnostic early trigger (0.30): too little history dropped for a 1.6k-token note. At 0.40 the episode never reached compaction. The passing run used trigger 0.36, 8 turns, budget 16000, seed 20261122.

**Launcher:**
- `cluster_one_step_pithtrain.sh`: one 2-node step, node 0 the Ray head with the 8-GPU trainer and the driver, node 1 a Ray worker with 2 GPUs for the engines.
- Queued with `defer_cpu_validation.py --mode one-step-pithtrain --nodes fs-mbz-gpu-441,fs-mbz-gpu-518 --alignment-trial mask-extremes-trial-v2`. Status in `workspace/one-step-pithtrain-queue/`.
- It waits for the Megatron trial step on 518.
- The two-node Ray bring-up is untested until this run.

## Dense ZeRO-3 DualPipeV v1 implemented — November 19

- **Branch:** PithTrain `ruihang/qwen38-dense-zero3` (pushed to the fork, no PR), on upstream main 808237e:
  - 7630ee0: shared qwen35_moe fixes;
  - c8a3175: dense model, without our 16/48 tiling (upstream #138 handles any grouping);
  - 61084ae: `DenseZero3DualPipeV`;
  - 832c050: validation.
- **Design decisions:**
  - pairs run backward then forward, and the last rank's first step-4 forward is deferred;
  - dense units use dedicated NCCL groups for all-gather and reduce-scatter, because they queued ahead of the CP exchanges;
  - no recompute;
  - MoE paths unedited.
- **27B pp1 x cp8:**

| Run | Time | Peak |
|---|---|---|
| 8k, 1 micro-batch | 0.85 s/sequence | 63.3 GiB (plain FSDP: 1.46 s) |
| 32k, 1 micro-batch | 1.96 s | 112.6 GiB |
| 32k, 4–8 micro-batches | clean step 2.2 s / median 3.5–4.0 s | 127.7 GiB at loss chunk 512, allocator retries |

  At loss chunk 2048 with several micro-batches it runs out of memory.
- **Next:** slime PithTrain backend with CP>1 and PithTrain's fused `log_prob` operator, the step-0 DCP checkpoint, a two-node launcher (trainer node plus engine node), the replay gate on SGLang 0.5.20, then the PithTrain one-step under the trial policy. A background agent is on it.

## Alignment investigation and trial policy — November 19, ~05:20 UTC

*Cleanup, November 19:* the investigation's options (`--fla-native`, `--sglang-batch-invariant`, `--unfused-te-diagnostic`, `--layer-probe-spec`, `--round-residual-diagnostic`, `--fp32-lm-head`, `--qk-rounding-diagnostic`, `--allow-incomplete-replay`), their env vars and probe scripts are removed from the code. The single client-side judge lock (`PITH_TIRX_JUDGE_LOCK`) and the idle wait (`PITH_TIRX_JUDGE_REQUIRE_IDLE`) are replaced by a fixed cap of 3 kcoral requests in flight (`kcoral-slot-{0,1,2}.lock` in `$TIRX_RL_RUNTIME`).

**The compared value.** For each sampled action token: SGLang's sampling-time log-prob (temperature 1, full softmax) against the trainer's teacher-forced log-prob of the same token. ratio = exp(trainer − SGLang).

**Findings**
- **Frameworks (slime 79aa41a, miles fa13e2e, verl 2dc537b; IcePop, TIS, MiniMax-M1, GSPO, Ring-linear):**
  - none gates on "every token in [0.5, 2]";
  - they handle mismatch in the loss: TIS truncation, or MIS/IcePop masking (slime `icepop_function`; the miles MIS preset is [0.5, 2] plus a 1e-4 veto);
  - health is judged on batch means and trend.
- **miles on this same model:** reports `train_rollout_logprob_abs_diff` 0.010 at step 0 for dense Qwen3.8-27B. Ours is 0.014–0.017.
- **miles true on-policy** is bitwise, but only for dense Qwen3-0.6B/4B.
- **PithRL's math example** (Qwen3-30B-A3B, routing replay, SGLang nondeterministic) had abs_diff about 0.012, falling to 0.004–0.008. Extreme ratios were never measured, and the per-token data is deleted. The PithTrain paper reports backend parity only.
- **Our rollout already keeps the GDN SSM state in fp32** (27.98 GB fp32 state), so the miles bf16-state warning does not apply.

**Trial (user authorised trying options)**
- `TIRX_ALIGNMENT_TRIAL=mask-extremes-trial-v2`, set through `defer_cpu_validation.py --alignment-trial`, code in `examples/tirx_agent/one_step.py`.
- v1 is still computed and recorded (`v1_failed`).
- **Trial admission:**
  - per episode: mean |r−1| ≤ 2%, outside [0.8, 1.2] ≤ 1%;
  - per group: outside ≤ 0.5%, and tokens outside [0.5, 2] masked out of the loss, up to 1e-3 of actions;
  - otherwise the update is withheld.
- Tests: 3 new CPU tests pass. The one existing failure, `test_diagnostic_cutoff…`, is a missing `kcoral` module in the image and predates this change.
- **Fresh one-step under the trial launched** 05:21 UTC on fs-mbz-gpu-518 (attempt-20261119T052146Z).
- **Root cause** (three-way comparison on all 323,874 actions; `diag-extreme-ratio/prefill-base/threeway.json`):

| Comparison | Mean \|Δ\| | Tokens beyond ln 2 |
|---|---|---|
| SGLang decode vs SGLang prefill | 0.0113 | 2 |
| Trainer vs SGLang prefill | 0.0159 | 18 |
| Trainer vs SGLang decode (the guard) | 0.0158 | 22 |

  - **20 of 22 extremes are trainer vs SGLang forward on the same prefix.** SGLang's decode and prefill agree to ≤ 0.23 nats.
  - **The distributions agree:** median KL 6e-3 (max 0.077) and top-1 Δ 0.037. Only the sampled tail token's logit differs, by about 0.8 nats.
  - **This is the tail of a spread every low-probability token shows** (tail controls: median 0.042).
  - **Ruled out:** decode drift (0.010 → 0.013 over ≥ 2048 steps), chunk boundaries, SSM dtype (already fp32), LM head.
  - **One extreme is an SGLang decode outlier** (0.0018 ratio; the trainer agrees with SGLang's prefill); one is mixed.
  - **Conclusion:** heavy-tailed bf16 cross-engine numerics, not policy change. Fixes are a tail-robust criterion (the trial) and kernel alignment (`rl_on_policy_target` was None).
- **Kernel-alignment experiment** (teacher-forced prefill of 8 contexts with 14 extremes, 74k actions; `diag-extreme-ratio/`):
  - every SGLang/trainer flag pairing leaves the mean gap at 0.0176–0.0180;
  - variants tested: Triton attention with or without fp32 reduce, FlashInfer GDN, `rl_on_policy_target=fsdp`, fp32 head, native-FLA trainer dispatch;
  - **decisive:** the trainer against itself with native-FLA GDN dispatch differs by a mean of 0.0173, with single tokens up to 1.89 nats. The tail is inherent bf16 kernel noise, even inside one stack;
  - counts beyond ln 2 range from 3 to 13: small samples, with selection bias at the original extremes;
  - Triton attention costs 1.7x in prefill;
  - **conclusion:** use a tail-robust criterion (masking or truncation outside [0.5, 2] with a rate ceiling). Real alignment would need bitwise-matched kernels on both sides.
- (Done) the root-cause agent (SGLang decode vs prefill vs trainer at the extreme tokens).

## PithTrain RL environment (option A) built; SGLang 0.5.20 replay gate not yet passed — November 19

- **Environment:** `~/pith-rl/tirx-rl-pithtrain/.venv-pithtrain` (separate cluster checkout; `workspace` points at the shared one).
  - Versions: torch 2.13.0+cu130, SGLang 0.5.20 with slime's patches, flash-attn-4 4.0.0b28, deep-gemm 559d79f, tvm-ffi 0.1.16 (SGLang pins 0.1.11, which breaks tvm_tirx, so 0.1.16 is restored), tirx 0.1.0.
  - Recorded in `environment-versions.json`, with a `uv.lock` next to the venv.
- **Script changes (uncommitted):**
  - `build_pithtrain.sh` paths and lock handling are overridable;
  - `megatron_env.sh` and `sglang_smoke.py` gain overrides;
  - new `cluster_pithtrain_contexts.sh` and `pithtrain_context_replay.py`, with tests.
- **Replay** (PithTrain pp1 x FSDP8 on stock DualPipeV, pinned at `~/pith-train/qwen38-dense-replay-c8a3175`):
  - capture .76: mean 1.31%, outside 0.31%, ratios 0.73–1.44, within budget;
  - capture .81: mean 1.28%, outside 0.26%, minimum ratio **0.417**, `extreme_ratio`.
  - Both captures were rejected on coverage (the compaction summary did not land), so they are diagnostic only.
- **Open:**
  - the summary rejection on 0.5.20 may be systematic: both summaries were 5–6k characters against 11–12k-token contexts;
  - the extreme-ratio policy decision is shared with the Megatron arm;
  - slime's PithTrain loss reducer rejects cp > 1, which the pp1 x cp8 layout needs.

## Megatron one-step 3092411.2: fresh group collected, update withheld by the replay guard — November 19, 04:07 UTC

- **Rollout:** all 20 fresh siblings were collected (about 3 h 15 min, element 91, fs-mbz-gpu-518). The earlier attempt on 3090058.4 was preempted at 22:47 UTC with nothing trained.
- **Guard result:** `guard_frozen_batch` failed closed: "Fresh cohort probabilities do not align; optimizer withheld." No update was made, nothing was saved, and the engines are still on weight version 1.
- **bounded-one-update-v1 per episode:**
  - mean |ratio − 1| is 1.36–1.70%: pass in all 20;
  - outside [0.8, 1.2] is 0.21–0.43%: pass in 19, with episode 8 at 0.54%;
  - all ratios in [0.5, 2]: **fail in 12 of 20.** The minima go down to 0.0018 (one token, episode 1) and 0.26–0.48 elsewhere; the maxima reach 2.69.
- **Reading:** the averages are well aligned, but a few tail tokens per episode fall outside [0.5, 2] across about 330k action tokens. The earlier 3-context broad replay passed; this is the first full-size group.
- **Next:** waiting on the user's decision. The policy says retry, which will likely fail the same way. Alternatives: investigate the tail tokens and their numerics, or have the user revise the extreme-ratio criterion.
- **Diagnosis** (frozen Megatron, 1 GPU, all 60 contexts, nothing trained; `workspace/diag-extreme-ratio/all/`):
  - **Rate:** 22 extreme tokens out of 323,874 actions (6.8e-5), in 14 of 20 episodes.
  - **What they are:** temperature-1 tail samples at high-entropy positions. Median sampled probability is 0.0038 against 0.90 overall, and median entropy is 2.44 against 0.43. 77% have a ratio below 0.5.
  - **What they are not:** not near 8192-token prefill boundaries, and not long-context drift. The fp32 LM head leaves 21 of 22.
  - **One outlier:** at a near-deterministic position, "bf" has SGLang p 1.4e-5 against trainer 2.5e-8, a 6.3-nat gap. It may be on the SGLang sampling side.
  - **A retry under the fixed rule passes with probability about 1e-10**, because the rule scales with token count.
  - **The policy is the user's decision.** Options: a rate bound, a per-group count, or masking the extremes. Episode 8's 0.54% outside fraction also needs a call.
- **Evidence:** `~/pith-rl/tirx-rl-integration/workspace/one-step/3092411.2/fresh-replay-rank-3.json`, rollout `details/rollout_data/0.pt` (323 MB, kept for diagnosis). Launch log: `workspace/one-step-queue/attempt-20261119T005015Z-001-3092411.log`.

## Megatron vs PithTrain recompute benchmark — November 18, ~17:30 EST

**Result: after two fixes, PithTrain full recompute is within 3.5–6% of Megatron-FSDP's at 8k–32k, and 2x Megatron's PP layouts. Partial recompute matches Megatron-FSDP at 8k–16k.**

Setup:
- Qwen3.8-27B, random init, 8 H200s on fs-mbz-gpu-145.
- One packed sequence per GPU-equivalent, full recompute (Megatron: `--recompute-granularity full --recompute-method uniform --recompute-num-layers 1`), BF16, fp32 gradients, Adam step included.
- Reported: tokens/s per GPU, the median of 3 timed steps after a warm-up step (max over ranks).
- MFU: model FLOPs = 3 × forward, forward = 2 × 25.62e9 matmul params + causal attention + GDN ≈ 53 / 55 / 58 GFLOP per token at 8k / 16k / 32k, peak 989 TFLOPS. See `setup/tirx-b200/rl/bench/mfu.py`.

| layout | 8k | 16k | 32k | peak GiB at 32k |
|---|---|---|---|---|
| PithTrain before (eager layers) | 1,880 (30%) | 1,919 (32%) | 1,842 (32%) | 105.6 |
| **PithTrain after (compiled layers + prefetch)** | **2,302 (37%)** | **2,349 (39%)** | **2,245 (39.5%)** | 105.6 |
| PithTrain after + `uncheckpointed_layers` (8k: 16, 16k: 8) | 2,428 (39%) | 2,408 (40%) | n/a (no headroom) | 88 / 104 |
| Megatron-FSDP (`--use-megatron-fsdp`, optim_grads_params) | 2,438 (39%) | 2,433 (40%) | 2,340 (41%) | 121.2 |
| Megatron pp8 (distributed optimizer) | 1,226 (20%) | 1,209 (20%) | 1,139 (20%) | 121.7 |
| Megatron pp2dp4 / pp4dp2, single-step timing | 1,657 / 1,398 | OOM / unreliable | OOM / OOM | |

Tokens/s per GPU, with MFU in brackets.

Not measured:
- torch FSDP2 in Megatron: slime forces the distributed optimizer, which `--use-torch-fsdp2` rejects.
- TP/CP: slime's Qwen3.5 GDN layers are replicated, not sharded, across TP and CP ranks, so TP or CP duplicates 48 of 64 layers.

Findings:
- **The first step after warm-up is a one-off at long lengths.** At 32k it takes 24–36 s for both frameworks, against 14–15 s steady state. It's the first step with the Adam moments resident near the memory limit. Earlier single-step numbers were transitional; they're superseded. A one-update RL run pays this once.
- **Profile of PithTrain before the fix, 16k:**
  - GEMMs 51% of GPU time.
  - Eager elementwise kernels 26% (`reference_forward` was eager, while DualPipeV's stage functions are compiled).
  - Attention 7%, GDN 5%; the NCCL all-gather and reduce-scatter overlapped compute.
- **Fix 1, compiled layers:** `SequentialRecompute` runs `Qwen35DecoderLayer.compiled_forward`, the class-level compiled `forward_stage1/3/5` that DualPipeV runs, inside the layer's FSDP forward. Elementwise time fell from 2.44 s to 0.53 s per 16k step, a gain of +22% at every length. Equivalence with DualPipeV tightened from 2.4e-4 to 1e-5 worst gradient cosine difference, and the test-model peak fell from 2.71 to 1.83 GiB.
- **Fix 2, prefetch:** explicit FSDP prefetch of the next layer within a stage. It's neutral, since communication was already hidden. It's kept because it's harmless. Prefetching across the two stage roots crashes, because the second root's comm context isn't initialized yet, so it stays within a stage; a fresh-model GPU test now covers this.
- **Option, `TrainingCfg.uncheckpointed_layers` (default 0):** the last N layers keep their activations, about 1.9 GiB per layer at 8k. Too many N pushes memory near the limit and is about 3x slower (8k, N=32: 803 tokens/s), so size N to leave about 30 GiB of headroom.
- **Remaining gap to Megatron-FSDP:** 3.5–6% at full recompute. Candidates:
  - GDN pads 48 value heads to two 32-head calls (64), about 0.27 s of 14.6 s at 32k, roughly 2%.
  - flash-attention backward, 1.8 s at 32k.
  - the fp32 log-softmax loss; PithTrain's fused log-prob operator (#105) is unused here.
- **Validation:** CPU `tests/test_qwen35.py` 18/18 pass. GPU `tests/test_full_recompute.py` passes: the fresh first step, equivalence with DualPipeV including `uncheckpointed_layers=2`, and the memory comparison.
- **Evidence:**
  - Megatron: `~/pith-rl/tirx-rl-integration/workspace/megatron-recompute-bench/3090058.{9,10,37}/`.
  - PithTrain: `~/pith-train/qwen38-handoff-validation/workspace/recompute-sweep-3090058.34/`, `recompute-ablation-3090058.{32,33,36,…}/` and `recompute-profile-3090058.{15,22,…}/`.
  - Local logs: `workspace/megatron-recompute-bench/`.

## PithTrain 32k MEASURED: FSDP8 + full recompute fits 32k on one H200 node — November 18, 14:15 EST

Run 3090058.1 on fs-mbz-gpu-145 (`~/pith-train/qwen38-handoff-validation/workspace/recompute-sweep-3090058.1/`).
Setup: 27B, random weights, 8 GPUs, one sequence per GPU, AdamW. The loss scores every position.

| tokens/GPU | loss | step 1 peak | step 2 peak (with Adam moments) | reserved | s/step | tok/s/GPU |
|---|---|---|---|---|---|---|
| 4096 | saved | 33.9 | 58.9 | 119.4 | 2.35 | 1740 |
| 8192 | saved | 36.0 | 61.1 | 119.4 | 4.43 | 1851 |
| 16384 | saved | 50.8 | 75.9 | 119.4 | 8.56 | 1914 |
| 32768 | saved | 91.9 | 117.0 | 135.1 | 19.76 | 1658 |
| 16384 | recompute | 47.0 | 72.1 | 119.4 | 8.56 | 1915 |
| 32768 | recompute | 80.5 | 105.6 | 134.6 | 20.64 | 1588 |

All memory figures are GiB.

- **Static state:** 50.2 GiB = fp32 parameter shards 12.5 + gradient shards 12.5 + AdamW 25.
- **Activations plus loss at 32k:** 67 GiB with the saved softmax, 55 GiB with it recomputed.
- **Saved vs recomputed softmax:** recomputing it in backward saves 11.4 GiB at 32k and costs 4% time. It isn't needed to fit, but it's the margin knob if real RL tensors push past about 120 GiB.
- **Results so far:** CPU tests 15/15 pass. Equivalence against DualPipeV passes at 256 tokens (worst gradient cosine difference 2.4e-4, dt_bias).
- **Memory-comparison test:** it first failed only because the test config's rotary table is 1024 positions. Fixed in `build()`. Rerun 3090058.3 passes: at 8k tokens over 8 layers, peak DualPipeV 6.56 GiB vs SequentialRecompute 2.71 GiB. Then I removed a duplicate `destroy_process_group` (setup_distributed registers it at exit) that printed harmless assertions.

**Megatron one-step 3090058.2 failed at startup, 19:23 UTC, from a full Weka quota.**
- Error: `OSError: [Errno 28] No space left on device` while persisting `.slime-recovery` state. No rollout ran and no siblings were consumed. Log: `workspace/one-step-queue/attempt-20261118T185731Z-001-3090058.log`.
- Scope: `~` and `/mnt/weka/shrd/ci/haok` both refuse even a zero-byte file, while the filesystem has 608 TB free, so this is an account or directory quota.
- With the user's approval I deleted the three superseded init-only gate roots `train-step-2555920.{218,222,228}` (301 GB each). Kept: `.231` (the passing gate) and `pith-rl/.../workspace/optimizer/` (374 GB).

**Next: the PithTrain one-step group (after the Megatron group frees fs-mbz-gpu-618).**
- **Config:** `examples/tirx_agent/pithtrain_config.py` (`--pithtrain-config examples.tirx_agent.pithtrain_config.cfg`). It is local only and not yet imported anywhere with torch.
  - pp1, `full_recompute`, sequence_length 32768.
  - Adam lr 1e-6, constant schedule, wd 0, betas (0.9, 0.98), as in the Megatron arm; clip comes from `--clip-grad` (1.0).
- **Still to do:**
  1. A clean DCP root holding only step 0 converted from HF. `--load` takes the newest step, so the gate's root (which has step 1) must not be reused.
  2. A `run_one_step.sh` variant: `--train-backend pithtrain`, actor 8 GPUs on one node, the 2 SGLang engines on the other.
  3. Run the same guards (frozen batch, bounded one update) and the weight-version-2 probe.

## PithTrain 32k plan: FSDP8 + full recompute (SequentialRecompute) — November 18, 11:10 EST

The user rejected the PP4 x DP2 gate layout as the basis for "32k does not fit"; correct.
Model facts: dense (no experts -> no EP), PithTrain has no TP, and its CP path is unavailable on
SM90 for the 48-value-head GDN fallback. Why PP1/FSDP8 OOMed before: during a DualPipeV step every
layer keeps unsharded bf16 weights (54 GB) and an unsharded fp32 `main_grad` (108 GB) until one
end-of-step reduce. New PithTrain mode `TrainingCfg.full_recompute` (PP1, CP1, BF16 only):
`pithtrain/pipeline/sequential.py` `SequentialRecompute` runs micro-batches one at a time with
ordinary FSDP2 (per-layer gather/reshard, per-layer reduce-scatter) and checkpoints every decoder
layer (`reference_forward`, non-reentrant; FSDP hooks outside the checkpoint as in torchtitan);
nested GDN/attention selective checkpoints are skipped in this mode. Same `step(batch, objective)`
contract and `module.N.` parameter names as DualPipeV (DCP checkpoints interchangeable).
Estimate at 32k on H200: ~44 GiB sharded state + ~20 GiB layer inputs + ~10 GiB one-layer recompute
+ loss (bf16 logits 16 GB, grad 16 GB, slime's helper also saves the fp32 softmax: 32 GB).
Tests (not yet run; all CPUs/GPUs held by others): `tests/test_qwen35.py` (CPU: exact match to
plain autograd, one recompute per layer, forward-only path, pp/cp/fp8 guards);
`tests/test_full_recompute.{py,sh}` (GPU: matches DualPipeV losses/grads on the same FSDP model,
lower peak at 8k x 8 layers). Sweep `validation/recompute_sweep.{py,sh}`: 27B, 8 GPUs, 4k–32k,
loss `saved` (slime's memory) vs `recompute` (softmax recomputed from bf16 logits).
Queued by `setup/tirx-b200/rl/defer_pithtrain_sweep.py` (`workspace/pithtrain-recompute-sweep-queue/`),
nodes 832/713/650 only (833 is for Megatron). Synced to `~/pith-train/qwen38-handoff-validation`.

Allocation 2561081: step 94.1 `bash` is the whole-allocation holder (as 93.0 was); bench-batch
steps (94.0 for 4 h 15 min, now 94.2 from 16:01 UTC) reserve all 32 GPUs. The Megatron launcher was
restarted 16:04 UTC with `--verified-holder-step 2394207_94.1`; both launchers wait only on 94.2.

**18:03 UTC: element 94 was requeued before either job ran.** Element 95 = allocation 2561244 on
fs-mbz-gpu-[153,687,899,965]; same layout (95.0 bench-batch on all 32 GPUs, 95.1 `bash` holder).
Relaunched 18:06 UTC: Megatron `--expected-allocation 2561244 --node fs-mbz-gpu-965
--verified-holder-step 2394207_95.1`; sweep `--allocation 2561244 --verified-holder-step 2394207_95.1
--nodes fs-mbz-gpu-153,fs-mbz-gpu-687,fs-mbz-gpu-899`. Both wait on 95.0.

**18:57 UTC: switched to the PithSim array 3006977 (user instruction, until told otherwise).**
- Why: 2394207 is a teammate's bench-grid lane. Its `train.sh` heartbeat plus a back-to-back driver keep all 4 nodes about 23 h. (Correction: element 94 ran 94.0 for 3 h 58 min, then 16–82 min steps until preemption at 18:02, not two 4 h steps.)
- Element 89 = allocation 3090058 on fs-mbz-gpu-[145,618]; 89.0 is the `bash` heartbeat holder.
- The bench driver lends only `3006977_87` (`LENT` in bench-grid/tools/pp-tune-s02.py), not 89. Watch for that changing.
- Sweep: step 89.1 on 145 (`defer_pithtrain_sweep.py --array 3006977`). Megatron one-step: step 89.2 on 618, 6 GPUs, `--verified-holder-step 3006977_89.0`.

## Megatron group 2555920.272: all 20 siblings graded, then a guard bug; allocation expired — November 18, 06:45 EST

Ran 07:40–11:30 UTC on node 833 with reward v5. **The full rollout phase succeeded:** all 20
episodes graded (15 verified kernels, rewards 1.11–1.89; 5 at −1; none ungraded, no B200 kills).
Every episode ends `truncated` by design (context/token/turn budget; nothing masks truncated samples).
Megatron then recomputed the log-probs and crashed in our own fresh-batch guard before any update:
`one_step.frozen_batch_report` called `data['rollout_ids'].tolist()`, but the Megatron actor
delivers a plain list (the unit test had fed a tensor). No optimizer step, no checkpoint. The
group cannot be reused (fresh siblings only). Evidence: `resume-20261117/failed-2555920.272/`
(train dir, `details/rollout_data/0.pt`, console, launcher status, launch log).

**Fix (synced to the live tree):** ids are read as `[int(i) for i in ...]`; the guard now catches
*any* exception from the report (previously only ValueError/KeyError/TypeError), so a defect still
reaches the cross-stage `all_reduce` and fails closed on every pipeline stage instead of leaving
stages 0–2 waiting. Tests: the replay-guard test runs with both list and tensor ids and int masks;
a new test checks that an unexpected exception yields a failed report after the collective.
`tests/test_tirx_probability_alignment.py` + `tests/test_tirx_training.py`: 52 pass inside the
Megatron container (step 2555920.325; the controller venv lacks PIL for these). The remaining
post-rollout code (audited optimizer step, checkpoint save, update sync, post-update probe) is
framework code or already unit-tested; the startup run exercised the sync and probe at version 1.

Allocation 2555920 (array element 2394207_93) reached its 24 h limit at 11:46 UTC. A relaunch
needs the next array element and revalidation: node-local Enroot task rootfs, `executor.json`,
readiness, and the launcher's `--expected-allocation`/`--verified-holder-step`.
**Relaunched 11:45 UTC** on the next element 2394207_94 (allocation 2561081, same 4 nodes):
launcher `--expected-allocation 2561081 --node fs-mbz-gpu-833`, *no* holder exemption, because this
element's step 0 is a `bench-batch` holding all 512 CPUs and 32 GPUs (not the idle `bash` holder of
element 93). Status `WAITING_FOR_GPU_STEPS` until those steps release node 833; it will not overlap them.
Reuses readiness `recovery-20261118-cpu-budget` (the launch step re-probes B200 CUDA liveness).
Log: `workspace/one-step-queue/launcher-20261118-guard-fix.log`.
Host-memory headroom for the not-yet-run update/save: with both engines and all four trainer ranks
loaded, .272 logged 1,360 of 1,575 GB host memory available; the lazy CPU-offload state (fp32 master
+ Adam moments + fp32 grads, ~430 GB) plus checkpoint staging fits the step's 1400G. The log-prob
forward at full episode lengths (up to 27k tokens) already ran on PP4; the backward is still unexercised.

## Megatron group 2555920.193 stopped on an ungraded sibling — November 18, 02:03 EST

Ran 05:01–07:03 UTC on node 833; no B200 worker kills this time. 14 episodes finished: 8
verified kernels (rewards 1.48–1.89), 5 at −1, and episode 13 aborted: at the context limit
its only candidate (sha 5127f8333a40, a one-CTA kernel with Python-unrolled 32x128 loops)
hit the trusted CPU preflight's 600 s timeout (exit 124, `cpu_check_timeout`). Timeouts are
not demonstrated failures (`failure_credit` -> None), so `no_incumbent_score` returns
`ungraded` and generate.py raises `UngradedEpisode`, stopping the group by design. No update.
Evidence: `resume-20261117/failed-2555920.193/`.
**Diagnosis done (08:11 UTC):** isolated rerun in the production Enroot sandbox (2 dedicated CPUs, nothing else on node 833): reference kernel 287 s, exit 0; episode 13's kernel still running at 1,800 s (3x budget), killed. Deterministic, candidate-caused. Note the gate itself is slow: an ordinary kernel uses ~half the 600 s budget. Original plan: `setup/tirx-b200/rl/probe_cpu_gate.py` reruns the identical CPU gate
alone (production Enroot sandbox, 30-min limit) on this source and on the reference, to tell
a candidate-caused (deterministic) timeout from contention. The Enroot rootfs is prepared only
on node 833, now held by another user's bench-fit; a retry loop waits.
The CPU-time split (`worker_cpu_seconds`, `host_pressure_suspected`) is now synced to the live
tree.

**Fix (reward version `b200-log1p-median3-v5-cpu-budget`):** `CheckedEvaluator` repeats a timed-out
CPU preflight once on the identical bytes in a fresh sandbox (both attempts keep evidence;
`cpu_check_timeouts`). A pass continues normally; a second timeout is
`cpu_check_budget_exceeded`, a demonstrated failure (credit −1, feedback: use a device loop).
A single timeout remains unknown. Episode 13's kernel was the only candidate in the group with
Python-level loops in the kernel body (all others used device loops or none). 85 controller
tests pass. Deployed to the live tree 07:16 UTC; readiness `recovery-20261118-cpu-budget`
started on node 832; launcher re-queued for node 833 (waits for readiness and for bench-fit
to release 833, where the Enroot rootfs lives). This is a reward-semantics change made while
the user was away: revert by removing the INVALID entry if they disagree.

## PithTrain training/checkpoint gate PASSES; 32k memory is the blocker — November 18, ~01:45 EST

`validation/train_step.sh` (PithTrain checkout), full 27B, PP4 x DP2 on 8 H200s, AdamW lr 1e-6,
unit positive advantage on episode 151-3's first 139 action tokens (2,304-token prefix), run
2555920.231 + restore/repeat reruns. Evidence: `resume-20261117/pithtrain-train-gate-20261118/`.
- HF -> DCP step 0 -> fresh process: action log-probs bitwise equal.
- One update: action log-probs +0.015 nats mean (L0 −0.284 -> L1 −0.269), grad norm 38.9 (clip 1),
  finite; second update loss 40.0 -> 37.3.
- DCP step 1 restore in a fresh process: log-probs and the second update's forward loss bitwise
  equal and optimizer state identical on all 8 ranks, **when compile caches are shared**
  (`TRAIN_STEP_CACHE_TAG`). With fresh inductor/Triton caches the forward differs across
  launches at bf16-noise level (mean 0.006 nats, ratios 0.82–1.12), from per-launch autotuning.
- Resumed vs uninterrupted second update: mean 0.0046 / max 0.105 nats; two identical restores
  differ by 0.0054 / 0.097 (backward kernels are not bitwise deterministic). Within 3x floor: pass.

**Memory blocker for RL at 32k tokens.** DualPipeV keeps layer parameters unsharded for the whole
step (`reshard_after_forward=False`), so PP=1/FSDP-only OOMs (whole 27B unsharded per GPU, even at
4k tokens). At PP4 x DP2, 4,096 tokens OOMs and 2,304 tokens peaks at 127 GiB of 140. The first
pipeline rank holds roughly one micro-batch's activations for all layers regardless of PP, and
PithTrain has only norm recompute; the QWEN38 handoff says GDN context parallelism is unsupported
on SM90 for the 48-value-head fallback. So 32k-token Qwen3.8 RL on H200 needs new PithTrain work:
full per-layer activation recompute in DualPipeV (Megatron's run uses full recompute + CPU
optimizer offload), and/or SM90 GDN CP, and/or a fused LM-head loss (32k x 248k logits are 16 GB
bf16 per micro-batch). Decision for the user; Megatron remains the working backend.

## PithTrain forward parity PASSES on real rollouts; B200 kills explained — November 18, ~00:30 EST

**PithTrain is not numerically wrong.** The earlier "parity FAILED" verdicts rested on (a) an HF
reference with uninitialized RoPE `inv_freq` (meta + `to_empty()`), and (b) a 12x repeated
sentence on which the model is chaotic: frozen Megatron itself gives NLL 2.16 there, with
log-probs of −18 on repeated tokens (`pithtrain-parity-20261118/megatron-repeated-129.json`).
Decisive test: three archived real episodes (from 2555920.108 ep 1, .151 ep 3, .48 ep 5;
15,090 / 22,878 / 19,661 tokens; 1,049 / 7,089 / 2,584 action tokens) scored frozen by Megatron
(`cluster_smoke.sh --token-logprobs`, 1 GPU) and PithTrain (`validation/token_logprobs.sh`,
DP2, production DualPipeV and eager paths), then compared with the SGLang behavior log-probs
under bounded-one-update-v1 (`setup/tirx-b200/rl/compare_episode_logprobs.py`). Action-token
mean |ratio−1|: SGLang vs Megatron 1.35–1.43%, vs PithTrain production 1.27–1.47%, vs eager
1.33–1.47%; outside-20% fraction 0.2–0.4% for all. PithTrain production is within budget on
2/3 episodes and misses the third only by one token (ratio 0.482 of 7,089); this frozen
Megatron scorer misses all three on single extreme tokens (0.48–0.70, 2.16). Action-token NLL
equals SGLang's (0.592 vs 0.591). High NLL on observations/prompts (7–18 nats) is a property of
this RL-tuned model, identical across backends, and masked from training.
Evidence: `resume-20261117/pithtrain-parity-20261118/`.

PithTrain fixes (checkout `pith-train-qwen38-validation`, synced to `~/pith-train/qwen38-handoff-validation`):
`validation/hf_reference.py` rebuilds rotary buffers and refuses any other uninitialized
non-persistent buffer; `validation/checkpoint.py` uses it; tests
`tests/test_validation_hf_reference.py` (2) + `tests/test_qwen35.py` pass (15 total).
New diagnostics `validation/token_logprobs.{py,sh}`; training gate `validation/train_step.{py,sh}`
(8 GPUs: HF -> DCP step 0, one AdamW update with positive-advantage objective mirroring the
pith-rl actor, DCP save, fresh-process restore with bitwise log-prob and optimizer-state checks).
Queued (needs a whole free node).

pith-rl fix: `slime/backends/pithtrain_utils/update_weight_tensor.py` names the text tower
`model.language_model.*` for multimodal checkpoints (Qwen3.8) and expects only text tower +
`lm_head` (vision/MTP not trained; engines keep loaded copies). Before this the sync plan
would have asserted on 333 visual + 16 MTP "missing" names. Test `tests/test_pithtrain_weight_names.py`.

**B200 worker kills explained** by the kcoral operator's atop evidence: killed workers used
~6 s user and 85–95 s system CPU (direct page reclaim during another tenant's ~950 GB memory
spike), charged to our `prlimit --cpu`. Not kcoral's fault; nothing to change server-side.
`remote_executor.py` now returns `worker_cpu_seconds` {user, system}; kill reports carry it and
`host_pressure_suspected` (system > user). Calibration does not pin `remote_executor.py`. Staged
only (`~/pith-rl/staging/cpu-split`, 83 tests pass); NOT synced to the live tree while group runs.

Megatron group: launcher moved from node 832 (blocked by others' `bench-fit`) to the idle node
833; running since 05:01 UTC as 2555920.193 (`workspace/one-step-queue/attempt-20261118T050140Z-001-2555920.log`).

## Second group 2555920.151 failed the same way; diagnosis pending — November 17, ~10:30 PM EST

Group 2555920.151 aborted at 03:10 UTC, before any update, on `Isolated worker exit 137`.
Episode 3's public-factory kernel (sha 532440321c08) passed in 8.7 s, then its identical
final recheck was SIGKILLed at 105 s (the 95 s hard CPU limit). Episode 1's reference copy
hit the 90 s soft limit (exit 152). So identical work on the B200 host intermittently
takes over 10× longer, with process CPU time roughly equal to wall time (busy, not starved).
Hypothesis (unverified): another tenant's misdeclared `cpu_only` GPU use (kcoral checks
the declaration best-effort only), making our CUDA waits spin. Evidence:
`resume-20261117/failed-2555920.151/`. Not relaunched until diagnosed.
Diagnostics prepared and waiting for any free capacity (all 4 nodes held by other users at
03:20 UTC); a local retry loop tries every 5 min:
`setup/tirx-b200/rl/probe_worker_phases.sh` samples CPU, threads and stack each second
inside the unchanged calibrated worker, 8 requests. PithTrain `validation/layer_probe.sh`
(2 GPUs) compares production vs eager vs HF per layer.
Evaluator changes from ~10:10 PM are now synced (idle waiting opt-in, 600 s request timeout).

## Retry run live; HF reference suspect; kcoral lease policy — November 17, ~10:10 PM EST

- **Megatron retry 2555920.151** (reward v4 with infrastructure retry) started at 02:41 UTC
  after readiness `recovery-20261118-infra-retry` passed (79 tests). The step limit is 6 h.
  Throughput is 4 concurrent episodes (2 engines × concurrency 2, no CUDA graphs, no radix cache);
  20 episodes may approach that limit. Watch for it.
- **PithTrain parity result 2555920.118 is not trustworthy either way.** `validation/checkpoint.py`
  builds HF on `meta` and calls `to_empty()`, so the non-persistent rotary `inv_freq` buffer
  is uninitialized memory. Operator checks at real shapes (`validation/operator_shapes.py`)
  passed: FlashAttention-4 at head_dim 256 matches fp32 to bf16 rounding, and the gated delta
  rule at 16 key / 48 value heads stays within about 1e-3 for gate strengths 0.05–50, with no
  position growth. `validation/layer_probe.sh` (1 GPU) compares PithTrain production vs eager
  vs HF per layer, with HF run both with uninitialized and with rebuilt inv_freq.
- **kcoral GPU lease:** the user confirmed that kcoral's exclusive GPU lease is the only path
  to the B200 GPU. Locally (NOT yet synced; it waits for the end of the live group), idle waiting
  is now opt-in (`PITH_TIRX_JUDGE_REQUIRE_IDLE=1`), the client request timeout is 600 s, and a
  test covers both modes. Planned next: a CPU-only compile instruction plus a short GPU instruction.
  This changes worker hashes, so it needs a new benchmark identity and recalibration.

## Megatron group 2555920.108 failed; PithTrain parity FAILED — November 17, ~8:40 PM EST

**Megatron 2555920.108** ran 28 minutes of rollout, then aborted on an ungraded
episode before any update. Episode 1 resubmitted the public reference GEMM
(sha f35b8bdb…). It passed two evaluations; the third (final-reward recheck, kcoral
request 27dd2f6a-8d74-44fa-900c-822265ed3ab8, about 01:06:02–01:07:35 UTC) hit our own
`prlimit --cpu=90:95` (remote_executor.py) → SIGXCPU → `gpu_worker_cpu_limit`.
kcoral queue and lease waits were ~0 ms. Identical kernels took 4–8 s per
evaluation in calibration 2555920.67 but 18–92 s tonight, with unchanged GPU
timings, so the slowdown is on the B200 host side. Root cause not established.
Evidence: `resume-20261117/failed-2555920.108/`.
User preferred retry: reward v4 (`b200-log1p-median3-v4-infra-retry`) repeats a
final-recheck slot up to 2 times only for `gpu_worker_cpu_limit` with no numerical
verdict, and records `infrastructure_retries`. Readiness `recovery-20261118-infra-retry`
and the Megatron launcher are queued behind another user's all-node step 2394207_93.148.

**PithTrain full-checkpoint diagnostic 2555920.118 ran (launcher says SUCCEEDED)
but parity FAILED badly.** 128 tokens, DP2 ranks identical: max |Δlogprob| 13.9,
40% of ratios outside [0.8,1.2]. HF mean NLL 1.41 vs PithTrain 2.46, so PithTrain is
wrong. Error is ~0.1 nats for the first ~56 tokens, then grows sharply (last quarter
mean 4.1 nats), which points to a length-dependent sequence-mixing defect.
RoPE config (theta 1e7, partial 0.25) is read correctly. Result:
`~/pith-train/qwen38-handoff-validation/workspace/checkpoint-2555920.118/`.
PithTrain must not be used for training until this is fixed.

## Judge contention and readiness pass — November 17, ~7:30 PM EST

Readiness retry 2394207_93.103 timed out after 900 s. The shared B200 judge
stayed saturated by other clients: serviceable capacity had dropped from 4 to 2,
both slots were busy, and the queue moved between 0 and 2 (read-only sampling
in `workspace/judge-readiness/worker-status-20261117/`, via the new
`probe_kcoral_workers.sh`; `/internal/worker-status` is not reachable through
the tunnel). The Megatron launcher stopped as designed; no GPUs were requested.

With the user's approval, the idle-judge wait is now configurable with
`PITH_TIRX_JUDGE_WAIT_SECONDS` (default 900, unchanged). Readiness uses 7200 s;
`cluster_one_step.sh` uses 3600 s for rollout evaluations and the launch-time
CUDA probe. The variable is forwarded into the container and Ray workers. The
evaluator still submits only to a fully idle judge, so timing isolation and
rewards are unchanged. Readiness `recovery-20261118-wait7200` then passed
(78 tests, CUDA control on the expected B200). The Megatron launcher was
relaunched against that record and waits for GPUs alongside the PithTrain
checkpoint launcher. Both are blocked by another user's `2394207_93.104` (cg-mix,
8 GPUs, node 832). No optimizer update has occurred yet.

## Latest dual-startup repair — November 17

Both queued checks failed before model forward/training. PithTrain successfully
streamed all 851 text tensors of the full 27B checkpoint (38.4 seconds), then
its diagnostic omitted the mandatory `Microbatch.cu_seqlens` argument. Explicit
`None` now represents ordinary unpacked input. The actual shared batch builder
and HF class import passed CPU preflight in the PithTrain runtime; GPU retry is
queued. No full-checkpoint forward/parity result is claimed yet.

The Megatron retry stopped in `probe_remote_cuda.py`, a separate startup guard
that still rejected a busy server immediately. Both startup and rollout now
call the same bounded `wait_for_idle`; all 77 evaluator/controller tests pass.
A CPU-only CUDA readiness step is running, with no H200 GPUs reserved. The
Megatron deferred launcher requires its successful exit record before requesting
six GPUs, and marks failure if readiness fails. It still repeats the CUDA probe
at actual launch to catch changes while waiting for resources. Latest service
health showed four requests in progress and capacity four; no owner or stuck
request diagnosis is established.

Live retries: PithTrain checkpoint and Megatron group launchers are both active.
The former waits for GPU capacity; the latter first waits for CPU-only judge
readiness. Both stop if allocation 2555920 changes. Evidence and logs are in
`resume-20261117/startup-recovery` and LIVE-STATUS.md.

## Current recovery and backend priority — November 17

The user prioritizes PithTrain for subsequent training. The later explicit
request authorizes queueing BOTH the repaired Megatron twenty-episode/one-update
run and the independent PithTrain checkpoint validation. Both deferred launchers
are active against allocation 2555920, node 832. With current memory requests
(1400 GiB + 256 GiB), they cannot run together on this 1574 GiB node; Slurm
serializes their reservations. Other allocated nodes are currently fully reserved.
Do not reduce reservations or overlap devices merely to force concurrency. Run 2555920.74 failed when the B200 service
reported busy and the client immediately raised `EvaluationInfrastructureError`.
This was before submission of that evaluation, not timing disagreement. Ten
episode directories exist; five have grades (three correct, two unsuccessful), and
no optimizer markers exist. The incomplete group remains archived in
`resume-20261117/failed-2555920.74`.

The evaluator now waits up to 900 seconds for availability, checking every 30
seconds, preserving the cross-process judge lock and validating runtime metadata
on each poll. It records waiting/ready/timeout in `.availability.json`. It never
retries based on kernel latency. All 77 controller/evaluator tests pass.

PithTrain full-checkpoint validation is the next priority: real 27B streaming
load, compiled PP1/DP2 forward on two H200s, then a separate Hugging Face forward
on identical 128-token inputs. This is a diagnostic, not rollout admission or
an optimizer update. Full conversation probability validation, optimizer save/
restore and rollout weight synchronization still follow. Check LIVE-STATUS.md
for the dedicated PithTrain checkpoint request.

## Current decision — November 17: upstream timing and nonblocking variation

The user explicitly requested the unchanged released tirx-harness measurement
program and authorized proceeding when valid timings vary. This supersedes the
historical 5% timing-admission gate below, not correctness, safety, provenance,
finite-positive timing, complete-group, or trainer numerical gates.

Worker scheduling repair 2555920.28 passed and was promoted. The next group,
2555920.48, failed on timing spread (10.84/15.03/16.93 us), before any optimizer
update. Both incomplete groups remain archived. Graph diagnostics passed but
were not adopted. Integration now uses the unmodified harness 0.1.3
`benchmark_common.time_fn` (CUPTI preferred, original CUDA-event fallback,
CUDA graphs disabled), with provenance under `setup/tirx-b200/upstream`.
New benchmark task identities and fixed baseline calibration distinguish it
from the earlier custom event timer. Reward v3 takes the median of exactly
three eligible requests; variation is reported, not retried or withheld.
The separate 5% group tie resolution remains unchanged.

Validation and the fresh one-group/one-update continuation are in progress;
consult [live status](LIVE-STATUS.md) and [November 17 evidence](resume-20261117/README.md).
No optimizer update has yet completed. PithTrain operator/PP/DP tests passed;
full 27B PithTrain checkpoint and backend integration remain separate work.

## Active update — November 10, 2026

The user authorized standalone TIRx `0.1.0rc0`, harness PR #41 and a moderate migration validation, followed by resuming this plan. Current working evidence is [rc0 migration](rc0-20261110/README.md). Fresh build and service compiler hashes match. CPU/GPU/API/timing ports are validated (146 automated tests, positive and negative GPU controls). The rc0 queue and one-minute read-only monitor are running in tmux; consult [live status](rc0-20261110/STATUS.md). GEMM seed 405 has begun; then come three prepared/verified compaction pairs and twenty attention episodes. The updated public zoo now directly handles 128³ GEMM, so this is a new reference-reuse baseline, not a controlled compiler-only comparison. The original stopped cohort below remains sealed. Future rc0 GEMM uses a separately versioned 20-sibling group, unused seeds 405–424; it must not be normalized together with legacy 401–404. Full TVM remains separately pinned to its upstream alpha dependency.

## Active recovery — November 11, 2026

The private Docker daemon disappeared during GEMM 405 optimization. Its old launch was attached to an agent tool session; the precise process exit cause is not established. The old controller treated connection errors as model feedback. Seed 405 reached first correctness (0.00914592 ms median), then wasted the remaining optimization turns on an unavailable sandbox. Its original trace/outcome remain untouched, with a separate infrastructure-interruption annotation and no terminal grade. Seed 406 failed during sandbox startup before any model generation; that startup attempt is archived and the same seed can resume. No first-correct workspace archive existed for 405, so an exact optimization continuation cannot be claimed.

Recovery uses a detached, restart-supervised private daemon, fail-fast sandbox health checks, and actual workspace snapshots at first correctness. The original frozen checkout is sealed; `rc0-20261110/checkout-recovery-20261111` changes only these lifecycle/recovery behaviors. The manifest, model, prompt, sampling, image and reward settings are identical. The monitor separates interrupted from completed episodes. Continue at GEMM 406, then the original three compaction pairs and attention group. Seed 405's missing terminal grade continues to withhold group normalization; do not silently substitute another sibling. [Recovery evidence](rc0-20261110/recovery-20261111/README.md). Consult live status for whether the queue is running rather than the older November 10 launch statement above.

## Active continuation — November 12, 2026

The user restarted kcoral with TIRx rc2 / FFI 0.1.16 and authorized quick validation and resumption. Service instance `077f8423-1930-408f-abc9-57de174822e1` now reports rc2 consistently with actual workers. The November 11 queue completed GEMM 406–416, then stopped on seed 417's final scoring because workers had changed to rc2 while cached health still said rc0. Preserve the mixed-runtime 417 trace; it had exhausted its optimization budget. Its unchanged best kernel received a separate rc2 adjudication, not a fabricated rc0 completion.

The current study is [rc2 continuation](rc2-20261112/README.md), with [live status](rc2-20261112/STATUS.md). New versioned task IDs, permanent rc2/FFI/native-harness runtime, and immutable images are validated; reference normalization constants and reward formula remain fixed, and the public GEMM source is unchanged. Seven remaining GEMM seeds 418–424 are running, then three matched compaction pairs and twenty attention episodes. Earlier cohorts remain sealed; do not normalize a mixed-runtime group. The three old parents retain their exact workspace/tokens/masks/logprobs, with fresh rc2 reports and a migration notice. The actual worker's compiler version is now checked immediately, even if health metadata is stale.

The user also requested an integration plan based on latest PithRL main, **before implementation**. [Plan](integration-plan-20261112/PLAN.md), reviewed at main `af9d7892`. No RL integration or policy update has been implemented. Concrete decision: current PithTrain main lacks dense Qwen3.8-27B (`qwen3_5_text`) support. Recommend the existing Megatron backend if retaining this policy, after a real checkpoint smoke check; otherwise choose an already-supported policy for a PithTrain wiring test. Do not add a model architecture without discussion. Existing generation/reward/batch hooks fit the planned integration. Actual trainer probability replay, complete-episode normalization, mask/segment tests and resource sizing precede one optimizer update. Historical pre-RL traces are not an on-policy training batch.

## Integration authorized and transfer requested — November 12, 2026

This supersedes the earlier “before implementation” / “RL integration deferred” notes.
The user approved **Megatron first**, requiring a real Qwen3.8-27B compatibility
test before RL, and explicitly delegated dense PithTrain support in parallel.
The root is now on `codex/tirx-rl-integration`, based on latest-main-at-start
`af9d7892`. The integration adapter, episode-level reward hook and compaction
export are implemented and CPU-tested (37 contract tests + 54 regressions).
PithTrain support is implemented in a separate worktree with 14 CPU tests;
compiled GPU parity remains pending. No policy update has happened.

All local GPUs remained occupied. The user then requested committing/pushing
related work and a complete handoff ZIP to continue on another machine.
**Read [the transfer handoff](handoff-20261112/HANDOFF.md) first.** It includes the
portable PithTrain patch, runtime dependencies, incomplete gates, and the exact
resume order. No new GPU watcher was started. The existing pre-RL queue and
monitor remain on this host; frozen snapshots do not change with root code.

## Stable release migration — November 16, 2026

The user reports kcoral restored and requests a stable dependency bump, actual
verification, then a resume plan before further training. Validation passed in
CPU-only step **3073368.33** inside array 3006977; other users' H200 GPU
experiments are untouched. Real CUDA execution now passes both the service
worker and isolated worker on the expected B200, instance
`5c625c8a-9df2-42dd-bbde-596ce3c519fb`.

Pins: TIRx 0.1.0, FFI 0.1.16, tirx-kernels 0.1.3, tirx-harness 0.1.3
(`bf7b0e0c0336df39845e313c0824761c327daf91`), kcoral 0.1.2. New stable task IDs
retain the existing reference constants and archive the rc2 cohort identities.
73 controller/evaluator tests and 38 training-container contract tests passed.
All nine isolated controls, remote GEMM/attention correctness and three-timing
checks, and incorrect-attention rejection passed. Active runtime is now
`stable010-enroot-9e072008831c`; previous manifests are archived. Root defaults
match the promoted Enroot runtime, and the training client is kcoral 0.1.2.
See [stable migration evidence](stable-20261116/README.md). The earlier
probability-agreement failures remain independent and unresolved. No model
rollout or optimizer update is authorized as part of this migration check.

## Single-update plan resumed — November 16, 2026

**Resource update:** the user subsequently authorized PithTrain array **2394207**,
with up to four nodes. Future requests default to that array. Existing PithSim
checks may finish. Verify allocation heartbeat and other reservations before
using capacity; historical 3006977-only instructions below are superseded.

After the stable migration passed, the user explicitly authorized proceeding
through the proposed plan. Numerical replay is first, then optimizer/recovery
validation, a fresh complete twenty-sibling group, actual-batch replay, exactly
one update and synchronized-generation verification. Other array experiments
retain priority; no probability gate is relaxed. See the
[resume record](resume-20261116/README.md) for current work and outcomes.

## First-group failure and scheduling repair — November 17

Run 2555920.4 failed before training: the public-factory candidate hit two
600-second CPU checker timeouts, leaving one sibling ungraded. No optimizer
update occurred. Six episode directories exist; only two terminal records are
present. The incomplete group is preserved and withheld. See the
[November 17 investigation](resume-20261117/README.md).

Scheduling repair 2555920.28 is validating separate worker CPU reservations,
without changing kernel checks or grades. Controller tests (73) and executor
isolation/timeout recovery pass. Four concurrent cold-cache evaluations passed
in 336–339 seconds each; full controls and remote B200 checks are pending. A
guarded watcher queues a fresh group only after successful validation and waits
for GPU capacity; it stops if allocation 2555920 is replaced. Only successful validation will
activate the new executor hash. Follow [live status](LIVE-STATUS.md).

## First bounded training experiment started — November 17

Broad BF16 replay 2554875.172 passed the fixed aggregate policy; evidence and
current status are in [the resume record](resume-20261116/README.md). Fresh
20-episode / exactly-one-update experiment 2555920.4 is running on node 832 in
PithTrain array 2394207, after all launch preflights passed. No completed cohort
or optimizer update is claimed at this handoff update. Follow [live status](LIVE-STATUS.md).

PithTrain passed 18 GPU recurrent-operator tests, then exposed a missing decoder
layer index in pipeline execution. The index and partition regression are fixed;
15 CPU tests passed. GPU ordinary/packed PP1, PP2 and DP2/FSDP checks now pass
after also fixing empty-stage partition balancing. Full 27B PithTrain weight
loading and optimizer/recovery checks remain pending.
The unused native-FLA alternative failed before execution due to a missing input,
now copied; it is superseded by the successful ordinary BF16 path.

## Aggregate alignment and PithTrain continuation — November 16

The user authorized an aggregate numerical error budget and resumption of
PithTrain backend validation. See the [versioned policy](resume-20261116/ALIGNMENT-POLICY.md)
and [resume record](resume-20261116/README.md). Seven analyzer tests pass; the
original complete BF16 trace fits the budget, but fresh stable-runtime coverage
and production admission remain pending. No policy update occurred.
PithTrain's portable dense-Qwen patch is restored in an isolated checkout and
stable TIRx environment. All 14 CPU tests pass in 2554875.62, including reference
logits/gradients and checkpoint conversions. The GPU validation launcher waits
for capacity in PithTrain array 2394207, alongside the two numerical launchers.
These are waiting requests, not running GPU steps. Consult their live status.

## Evidence already obtained

### Destination cluster setup — November 13, 2026

**November 14 autonomous continuation:** the user authorized monitoring and
advancing through all remaining gates to the single-update stopping point,
without additional prompts, then one consolidated findings summary. An active
goal records that scope. Consolidated work-in-progress evidence and conclusions
are in [the overnight report](overnight-20261114/REPORT.md).

**Goal blocked after revalidation:** CPU-only B200 controls 3057436.13 and
3057436.14 again failed HTTP 500 worker crashed despite health OK. The same
external blocker persisted across three consecutive goal turns; automatic
continuation is stopped, not marked complete. No experiment is left running
or queued. Resume requires restored actual B200 worker/CUDA execution; the
probability-agreement gate still needs resolution before any training.

**04:36 EST — consolidated outcome:** matched deterministic SGLang prefill
3057436.11 also failed (8/6225 action ratios, range 0.688660–1.282573).
Megatron versus that prefill has 12 outliers. Deterministic inference alone does
not resolve numerical agreement. Distributed startup/initial sync passed, but
no twenty-sibling training group, optimizer construction/update, or updated
checkpoint exists. All local experiment launchers have exited; the only array
step remaining at inspection was its verified heartbeat 3006977_43.1. Read
[the consolidated report](overnight-20261114/REPORT.md) instead of treating any
older running/queued statement below as current. The B200 execution blocker
and the numerical replay gate remain unresolved; the goal is not achieved.

**04:32 EST — deterministic replay still fails:** 3057436.8 obtained accepted
compaction with explicit sampling seed 20261114 (SGLang's implicit deterministic
seed 42 had repeated a rejected 2048-token summary). Exact accounting passed:
6225 actions across three contexts, 6478 masked observations. Frozen Megatron
failed 6 ratios outside [0.8,1.2], range 0.682629–1.304561. Matched deterministic
SGLang prefill replay is next (PID 290873). No gate was loosened, no training
batch or update admitted. See the consolidated overnight report for evidence.

**04:10 EST — distributed startup passed:** 3057436.0 loaded the PP=4
trainer and synchronized both SGLang engines; the version-1 probe returned
23 finite/aligned action tokens. Zero training admission and zero optimizer
construction/updates. The preceding startup exposed a raw-text dataset loader
assertion when a checkpoint has a processor; fixed without changing prompt
text, all 38 targeted tests passed. B200 control 3057436.2 still fails worker
execution despite health OK. Deterministic capture retry is deferred behind
the completed startup (PID 281849, holder 3006977_43.1).

**03:57 EST:** allocation 3057103 was preempted at 08:45:57 UTC.
Deterministic capture .14 retained raw requests but its 2048-token summary was
rejected; no deterministic replay result exists. Startup validation is now
submitted in allocation 3057417 (`3006977_42`), launcher PID 277734, after
independently verifying heartbeat 3006977_42.0. It requests zero rollouts and
skips optimizer construction. A CPU test checks the new diagnostic cutoff that
stops after one complete post-compaction assistant response. Consult the
overnight report and live queue status; no actual training is authorized to
bypass probability agreement or B200 execution.

**03:12 EST — current blocker and independent work:** B200 health still says OK,
but diagnostic 3057103.1 failed in the isolated evaluator with CUDA unknown
error / Evaluation GPU unavailable. Two subsequent CUDA liveness controls
(3057103.4 and .5) returned HTTP 500 worker crashed. The user has been asked
asynchronously to have the B200 host owner restore CUDA/service execution.
No fresh twenty-sibling training group or optimizer update may start until
live CUDA execution passes; `cluster_one_step.sh` now enforces that gate.

Independent context replay continues: detached launcher PID 260270 submitted
the next capture in allocation 3057103, with verified holder `3006977_41.0`.
The diagnostic compaction trigger is now 30%: the previous near-zero trigger
produced a complete 1708-token note but retained too little removable history
to shorten the context, so it was correctly rejected. The collector may retain
exact ungraded contexts from an evaluator infrastructure interruption; it still
requires accepted compaction, resumed actions and correct token accounting.
This is probability evidence only, never a substitute training episode.
Check `workspace/contexts-queue/status.json` for the current step/result.

**03:34 EST — broader replay failed, diagnosis continues:** 3057103.6 captured
accepted compaction and resumed actions correctly (6973 action tokens across
three contexts), but frozen Megatron had 22 ratios outside [0.8,1.2]. Replaying
the same tokens with FLA optional dispatch disabled gave 24 outliers; SGLang's
own full-context prefill gave 17 against recorded generation. These are matched
diagnostic comparisons, not training results. All failed evidence is retained.
The next capture enables SGLang deterministic inference (launcher PID 268706,
same verified holder 3006977_41.0). No threshold was relaxed. CPU contracts now
pass 31 tests. The B200 execution blocker remains independent of this mismatch.

**03:43 EST:** deterministic capture 3057103.14 is still running. A separate
zero-update distributed startup check is deferred behind it, PID 272176,
`workspace/startup-queue/status.json`. It uses the planned PP=4 trainer and two
single-GPU SGLang engines, but `num_rollout=0` and `NoTrainingDataSource` admit
no training episodes. It probes synchronized version 1 and performs no optimizer
step or checkpoint claim. This independent validation does not bypass either
the probability gate or the B200 liveness gate for the actual twenty-sibling
update. CPU contracts still pass all 31 tests after adding no-admission coverage.
The context launcher is still waiting for other PithTrain steps. CPU preflight
passed both environments' imports and the diagnostic serialization/batch path.
The training contracts now pass **30 tests** in the training container.

**02:47 EST:** context validation is running as **3057103.1** on node 054
in array element `3006977_41`; its only other GPU-reserving step was independently
verified heartbeat `3006977_41.0`. Local detached launcher PID 248250 tracks it
in `workspace/contexts-queue/status.json`. The first CLI check caught the
required precision-aware CPU optimizer flag, now fixed and validated. Three
subsequent attempts were interrupted as their allocations disappeared or were
explicitly preempted. The last partial capture also exposed a 1024-token
transport cap that truncated the compaction summary; the diagnostic now permits
the production compactor's full 2048-token summary budget. Evidence is preserved
in the overnight report directory. No broader replay result or optimizer update
exists yet. Inspect any future allocation's heartbeat before exempting its ID.

Prepared (not launched) `run_one_step.sh` / `cluster_one_step.sh`: four pipeline
trainer ranks, CPU optimizer states and two single-GPU inference engines. GDN
weights are replicated under tensor parallelism, so PP avoids that replication.
`OneGroupDataSource` admits exactly one group of twenty and preserves its
consumed cursor. Actual fresh-batch probability replay is mandatory before the
optimizer; a single-step marker prevents an accidental second update. Final
evaluation probes synchronized version 2. The full CLI check needs a GPU and
will run ahead of the next capture. Kcoral 0.1.2rc1 was installed without
dependency changes into `workspace/runtime/rl-overlay`; evaluator imports pass.
The main immutable training image is unchanged.

**November 14 — broader replay prepared/deferred:** `workspace/contexts-queue/status.json`
tracks the new `contexts` validation mode in array 3006977. It starts SGLang,
captures a fresh diagnostic GEMM conversation through the real core/Enroot/B200
tools (six turns, 12k generated-token cap), forces early compaction after three
complete exchanges, then shuts SGLang down and loads frozen Megatron on the
same GPU. The diagnostic must contain an accepted summary, resumed actions,
and masked observations. Raw ungraded contexts are retained; they are never
used as a training group or assigned fabricated rewards.

Replay round-trips Sample serialization and BatchBuilder conversion, verifies
episode token denominators, then scores each original attention context
separately with the actual trainer probability helper. Ratios outside [0.8,1.2]
fail closed with per-token evidence. This run does not test cross-context packing
or perform any optimizer update. Run-local executor configuration checks pinned
executor hashes and shared rootfs identity before replacing the obsolete node
pin with the currently allocated node. Persistent promoted files are unchanged.
Results will be in `workspace/contexts-smoke/<job>.<step>/`, including `capture/`
and `trainer/`. Check live status before assuming this gate passed.
At 00:56 EST it is waiting for PithTrain **3006977_37.80**
(`cg-schedule-native-pp2-ep4-cp2-a03-try01`, eight GPUs); this is a local deferred
request, not yet a Slurm step. Launcher PID 191146 rechecks every three minutes.
Python/shell syntax and whitespace checks passed; runtime validation is pending.

**November 14, 00:48 EST update:** frozen Megatron replay **3052314.77 passed**.
All 21 sampled-token ratios are within [0.8, 1.2]: minimum 0.8926656,
maximum 1.0252107, maximum absolute logprob difference 0.1135433. Runtime was
76.96 seconds. Exact evidence is in `cluster-20261112/replay-smoke/3052314.77/`;
`workspace/replay-queue/status.json` now says `SUCCEEDED`.
The preceding 3052314.76 attempt failed because the diagnostic treated
`get_log_probs_and_entropy`'s `(empty_tensor, outputs)` return as a dictionary.
The caller now unpacks it exactly as the existing trainer does. Failed evidence
is retained alongside the successful retry. The launcher also now includes
result/error details in future failed status reports.

This clears only the short math-prefix comparison. The broader gate still
needs fresh kernel conversations with tool-observation masks and pre-/post-
compaction contexts through the actual trainer; the earlier CPU contract tests
do not replace that GPU evidence. No broader replay or RL job has been queued
at this update, and no optimizer update has occurred.

**23:12 EST update:** corrected SGLang smoke **3052314.69 passed**: 59 prompt
tokens, 21 generated tokens, aligned finite logprobs and the expected
`frozen-checkpoint-smoke` weight version. Evidence, including exact request and
response, is under `cluster-20261112/sglang-smoke/3052314.69/`.
Prepared a deferred short-prefix frozen Megatron replay through array 3006977;
`workspace/replay-queue/status.json` tracks it. It is waiting for PithTrain
experiment **3006977_37.71** (`cg-schedule-native-pp1-ep8-cp2-a02-try01`, eight
GPUs), so it has not yet become a Slurm job. It uses the saved generation's
exact IDs and the trainer's `get_log_probs_and_entropy` implementation, with
no optimizer, and retains per-token ratios. Any ratio outside [0.8, 1.2] fails
this preliminary diagnostic. Passing it alone does not clear the broader
kernel/tool/compaction replay gate or authorize the update.

**23:08 EST repair:** SGLang smoke 3052314.68 loaded the exact checkpoint and
passed server warm-up, then failed before sending the generation request:
Transformers returned a `BatchEncoding` that JSON could not serialize. The
smoke now explicitly requests `return_dict=False`, matching the production
rollout's existing tokenization, and checks for a nonempty flat token-ID list.
The failed evidence is archived under `cluster-20261112/sglang-smoke/3052314.68/`.
The corrected smoke is resubmitted through the same deferred launcher and
PithSim array 3006977; consult `workspace/sglang-queue/status.json` for progress.
Only the previously verified heartbeat was running at submission. No optimizer
update has occurred; frozen-trainer replay still follows this generation gate.

**20:08 EST update:** Megatron smoke **3052314.63 passed** the exact-checkpoint
forward/backward gate: 26,895,998,464 parameters, finite loss 10.32155, 755
gradient tensors, peak allocation 106.33 GiB, 179.48 seconds. No optimizer update
ran. Small evidence is copied to `cluster-20261112/megatron-smoke/`.
Remote evaluator validation is also fully passed (GEMM, attention, incorrect
attention control). No kernel evaluation remains running or queued from that suite.

The next SGLang smoke is prepared and its CLI arguments were accepted by the
installed runtime in a CPU-only step. It checks generation, exact token IDs,
finite/aligned logprobs, and explicit frozen policy-version metadata. The local
deferred launcher is waiting for PithTrain profiling step **3006977_37.65**;
see `workspace/sglang-queue/status.json`. This is a deferred request, not a Slurm
job yet. Only the independently verified heartbeat 3006977_37.0 is exempted.
After SGLang passes, actual frozen-trainer probability replay remains required
before the fresh 20-episode group and one optimizer update.

**20:00 EST correction:** the Megatron launcher incorrectly treated permanent
heartbeat step `3006977_37.0` as an active experiment. Inspection of
`~/scripts/train.sh` and the allocation log established that this step only
prints heartbeats and waits. Other experiment steps had finished (latest at
23:07:41 UTC). The launcher now accepts an explicit, independently verified
holder step exemption; it does not exempt arbitrary bash or `.0` steps.
Restarted local launcher PID 35690 with `--verified-holder-step 3006977_37.0`.
Smoke **3052314.63**, within required array **3006977**, has started and passed
the exact-checkpoint verification and allocated-device idle check. Forward/
backward result remains pending. The exemption applies only to this allocation;
future holders need fresh inspection. Consult local
`workspace/megatron-queue/status.json` and remote
`workspace/megatron-smoke/3052314.63/` for results.

**15:10 EST update:** remote evaluator validation 3050647.12 fully passed:
GEMM and attention positives (including three independent reward timings) and
the deliberately wrong attention negative. At this status check every PithSim
array element was pending and no steps were running. The local Megatron
launcher remains alive; its deferred request is not a Slurm queue entry and
reserves nothing. The exact-checkpoint forward/backward gate remains outstanding.

**Latest:** all nine isolated controls passed in 3050647.1, promoting
`rc2-enroot-5423c8384cc7`. The Enroot-to-remote-B200 evaluator integration check
is running as 3050647.12. Megatron smoke is deferred until other GPU-reserving
steps finish, with status in Toothless `workspace/megatron-queue/status.json`.
A first smoke submission was canceled during model construction because
Slurm granted it despite the existing step's GPU reservation; the launcher now
checks those reservations explicitly. No forward/backward gate or RL update
has completed. See the latest section of [Enroot status](../../setup/tirx-b200/rl/ENROOT.md)
for evidence paths; incomplete-runtime notes below describe earlier attempts.

On Toothless, follow `/home/ruihangl/Workspace/user-guide.md` and
[cluster setup](../../setup/tirx-b200/rl/CLUSTER.md). Use only the user's PithSim
array **3006977**. Wait for the other PithTrain experiment to finish before GPU
validation; allocation preemption is not experiment completion. The checkpoint
hashes and training-runtime CPU imports passed, and node-local authenticated
tunnels reached the B200 judge independently of Toothless's revoked tunnel.
No GPU checkpoint smoke or policy update has run here.

Enroot replaced the in-progress bubblewrap backend at the user's request.
Executor isolation and host-controller integration passed; the reconstructed
pinned TIRx task image is saved in shared storage. Its isolated checker controls
are **not yet validated**: an offline dependency-cache issue was fixed in the
image, a nested Slurm CPU-binding issue was fixed in the launcher, and repeated
preemptions interrupted the retry. See [Enroot status and resume command](../../setup/tirx-b200/rl/ENROOT.md).
The training-container-to-worker Slurm bridge subsequently passed its CPU
integration probe using the host's matching Slurm client and explicit job
environment forwarding (`TIRX_TRAINING_SLURM=1`). The first deferred validation
request failed because `uv` was not in PATH; this is fixed. Retry **3046684.6**
passed 59 controller regressions and 25 training contracts and began isolated
controls; the safe shared-memory positive control passed. Consult Toothless
`workspace/validation-queue/status.json` and cluster control results for the
latest completion state. No production Enroot task manifest had been promoted
at this update. Small evidence is under `cluster-20261112/tirx-enroot/`.

The 3046684.6 run subsequently passed seven controls, then stopped at GEMM CUDA
compilation because the reconstructed image lacked `nvcc`. The builder now
includes the CUDA 13.2 toolkit from the original Dockerfile's immutable base,
checks `sm_100a` PTX compilation before export, and records compiler provenance.
Retry **3050647.1** passed 59 controller tests and 25 training contracts; its
toolkit/compiler/harness build checks and image export also passed. The fresh
image was being extracted for a full isolated rerun at this update. Consult
the live status before treating any task runtime as promoted. No GPU work was
submitted during this repair.

- On 128³ BF16 GEMM (`A @ B.T`), Qwen3.8-27B through our controller reached first correctness in 19/24 historical runs. One of those 19 kernels used tcgen05. On causal window attention (S=128, D=64, window=17), it reached 3/5, all scalar. DeepSeek Flash reached first correctness on both tasks through multiple harnesses. On GEMM the minimal direct controller and Codex used about 12.1k and 12.0k generated tokens per success, respectively, both 4/5. The longer neutral coding profile achieved 5/5 at about 19.9k. Keep success rate and token denominators together. [Historical comparisons](../../examples/tirx_agent/README.md)
- KDA agents studied references, ran small probes and iterated. Our open-book 1024 control demonstrated reference reuse. The 128 adaptation and attention tested harder transfer. Keep the workspace empty at start, the public knowledge base discoverable, instruction selection unrestricted, and failed evaluations visible. [Trace comparison](../kda-trace-analysis/README.md)
- Continued optimization improved all six DeepSeek branches and all three latency-only Qwen branches. Five DeepSeek branches ended with mma.sync. The small matched study did not establish a consistent benefit from profiling. Keep measured latency as the control. [Optimization findings](optimization-20261101/LEARNINGS.md)
- The archived Qwen acquisition cohort (seeds 100–119) now has 16 correct, 4 demonstrated invalid, 0 ungraded and seven correct-kernel speed bands. All 20 advantages can be computed. Of ten previously ungraded archived drafts, eight were invalid and two expensive-to-compile scalar kernels passed all nine B200 cases. Those two were intermediate drafts. [Evaluator repair](evaluator-adjudication/README.md)

## Decisions to carry forward

- Keep reward v2, the provider-neutral coding prompt, no mandatory MMA and full history by default. Score the verified incumbent using a fixed task reference and the median of three independent eligible timings. Correct reward is `log1p(reference_ms / median_ms)`. Demonstrated invalid gets −1; infrastructure/unsupported coverage gets no grade. Keep the benchmark identity, numerical oracle and safety gates. Preserve rejected summary costs, trainable-token masks and distinct attention contexts for later trainer work. [Reward definition](REWARDS.md) · [Model instructions](../../setup/tirx-b200/profiles/provider-neutral-coding.json)
- Normalize once across 20 complete sibling episodes of the same task and policy. Canonicalize duplicate source hashes and tie speeds within 5% resolution, then compute group-relative advantages. A missing reward withholds the group. Do not normalize over compaction segments or silently replace failed siblings. Map an episode advantage back to its sampled action tokens. Context and tool observations are masked. Packing versus separate physical rows remains a trainer decision.
- Compaction preserves the workspace, verified incumbent and recorded history. A model-written note consumes the same generated-token budget. Post-compaction execution has a new logical attention context. Small tests verified reconstruction and accounting; whether it improves autonomous 27B optimization is an open question. The offline study found none of 24 reliability traces actually reached the context limit. A scripted boundary test reduced a real 27B prefix from 79,141 to 3,693 tokens. Neither observation demonstrates better generated kernels. [Offline compaction study](compaction-study-20261101/README.md) · [Pilot](compaction-pilot-20261103/README.md) · [Pinned prompt](../../setup/tirx-b200/prompts/compaction-v1.txt)
- RL integration, task synthesis, policy updates and more standalone probability replay are deferred. The GPU-rollout/CPU-replay check had 14/842 ratios outside 0.8–1.2, including one zero. Before the **first real policy update**, repeat on the actual frozen trainer with the rollout sampling convention, input IDs, masks and compaction boundaries. No trainer defect has been established. [Pre-integration evidence](pre-rl-20261103/README.md)

## Where the experiments stopped

Qwen3.8-27B, our direct controller, fixed seeds 401–420 per task. GEMM 401 exhausted its turns with a demonstrated invalid draft. GEMM 402 compiled but native safety checks could not analyze its thread bindings. GEMM 403 was interrupted before GPU submission because the shared judge was busy. GEMM 404 was interrupted when the updated judge could no longer import full TVM. The independent 403 retry also failed in evaluator setup. Neither interruption is a numerical failure. **2 completed, 2 interrupted, 16 unstarted; next unused GEMM seed 405.** No fresh compact/full pair or fresh attention episode had started. The queue and follower stopped. Historical comparator results and original observations remain sealed. [Cohort outcomes](pre-rl-20261103/fresh/gemm/progress.json) · [Queue](pre-rl-20261103/queue-status.json) · [Monitor](pre-rl-20261103/monitor-status.json)

## Resume order

1. Use the newly split TIRx repo for future work. Keep full TVM built separately. Validate a known-good GEMM and attention path, a real safety finding, and the timing/reference identity before promoting a new evaluator. Only limited migration checks were requested. Record the source, package, harness and image revisions. Keep the runtime boundary visible if results span both environments. [Migration record](split-runtime-20261104/README.md)
2. Continue the fresh GEMM acquisition-plus-optimization group. The earlier plan allows up to 65,536 generated tokens for first correctness and 32,768 for optimizing an incumbent. Report gradability and paired first/final latency; preserve interrupted seeds. The frozen runner validates its manifest, so a changed environment needs an explicit versioned continuation. Do not overwrite the old manifest or imply an identical training group across policies/environments.
3. Run matched full-history versus compact continuations from the original Qwen 301-resumed, 302 and 303 first-correct workspaces, with identical remaining budgets including summary cost. Verify the archived incumbent is executable under the new runtime before either arm. Compare verified latency, summary acceptance, tokens and failure behavior separately for each pair.
4. Run the separate 20-episode attention group. Report its own correctness yield, speed spread and grade coverage. Recheck resource-limit outcomes with the final evaluator, clearly marked independent of what the model saw. Then assess readiness for RL integration with the user. [Original plan and specifications](pre-rl-20261103/README.md)

Durable compiler and inference files live under `/raid/user_data/ruihangl/pith-rl-runtime`. Historical raw traces, manifests and per-run evidence live under this repository's `artifacts` tree. Read the live status and dated migration record before acting on the interruption snapshot above.
