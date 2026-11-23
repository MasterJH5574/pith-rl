# CUDA 13.4 migration (sandbox image v5)

Upstream tirx-harness `8fbe755` (#45, in main `7ec7e40`) requires NVRTC 13.4: SM107 targets and
PTX ISA 9.4 are rejected by 13.2. It moved the benchmark stack to CUDA 13.4. The user approved
moving the RL sandbox and the kcoral judge fully to 13.4. Between `bf7b0e0c` (live) and `7ec7e40`
only #45 changes dependencies, and the timing code (`benchmark_common.py`) is unchanged.

Integration (`0908f129`) also has sandbox image v4: it layers on v3 and swaps the harness for
`127798b5`, the NumSim CTA-shapes patch on `bf7b0e0c`, with `install_sandbox_harness.py`. v5
does not layer. It builds its base from Ubuntu with the harness compiled from source at
`release.json` `harness_commit`: `d7478e60`, the same patch rebased onto `7ec7e40`. So v5's
`sandbox-additions.json` has no `base_revision` or `harness`, and `build_sandbox_image.sh` runs the
plain additions install. `install_sandbox_harness.py` and the layered paths in
`compare_image_trees.py`, `promote_enroot_runtime.py` and `smoke_sandbox_additions.py` stay as
they are. Rebuild or promote v4 only from an integration checkout, whose
`sandbox-additions.json` is v4's.

## What runs where

- **Sandbox image** (Enroot, CPU only): CPU gate, the model's tools, and the local judge build.
  `judge_prepare` runs `b200_worker.py prepare`, and tvm-tirx compiles with NVRTC to an sm_100a
  **cubin**, then exports `candidate.so`/`reference.so` (tvm-ffi modules). Its venv has CPU torch.
  Before this migration it had no triton, cupti, flashinfer or deep-gemm, and none are added.
- **kcoral judge** (one B200 host, run by the kcoral-side agent): loads those libraries through
  tvm-ffi, checks them, and times them through flashinfer's CUPTI timer. This host has the
  CUDA benchmark stack.

## Version changes

| Where | Item | Before (v3; v4 differs only in the harness) | After (v5) |
|---|---|---|---|
| Sandbox base | CUDA toolkit copied into the image | `nvidia/cuda:13.2.0-devel-ubuntu24.04` (`/usr/local/cuda-13.2`) | `nvidia/cuda:13.4.1-devel-ubuntu24.04@sha256:a3f01442…` (`/usr/local/cuda-13.4`, NVRTC 13.4.59) |
| Sandbox base | Ubuntu squashfs | `ubuntu24.sqsh` b58f7514… | the same file, checksum-pinned in `release.json` |
| Sandbox base | apt | live archive at build time | snapshot `20261116T193000Z`, the one the additions use |
| Sandbox venv | `nvidia-cuda-nvrtc` | 13.2.78 | **13.4.59** |
| Sandbox venv | torch (CPU), tvm-tirx 0.1.0, tvm-ffi 0.1.16, tirx-kernels 0.1.3, cutlass-dsl 4.7.0, kcoral 0.1.2 | as before | unchanged |
| Sandbox | tirx-harness | `bf7b0e0c` (v4: `127798b5`, NumSim ABI 39) | **`d7478e60`** (`release.json` `harness_commit`): the NumSim CTA-shapes patch rebased onto `7ec7e40`, NumSim ABI 39. It is on the fork `MasterJH5574/tirx-harness` (`ruihang/numsim-cta-shapes-rebase`), not on mlc-ai. `TIRX_HARNESS_COMMIT` still overrides it for rehearsals. |
| Additions | revision; removed path | v3; `/usr/local/cuda-13.2/compat` | v5; `/usr/local/cuda-13.4/compat`. The apt tools and references are unchanged. |
| NumSim prebuild | cache | built with the bf7b0e0c harness | rebuilt by `build_sandbox_image.sh` with the new harness. Its dependency keys change with the harness. |
| Judge | torch | 2.14.0+cu132 | **2.15.0+cu134** |
| Judge | triton / cupti-python / flash-linear-attention | 3.8.0 / 13.2.0 / 0.5.2 | **3.9.0 / 13.4.0 / 0.6.0** |
| Judge | nvrtc / cuda-runtime / cupti / cuda-bindings | 13.2.x | **13.4.59 / 13.4.49 / 13.4.58 / 13.4.1** |
| Judge | tvm-tirx, tvm-ffi, tirx-kernels, cutlass-dsl, flashinfer 0.6.18.dev20260909, deep-gemm 2.6.1+559d79f (cu132 wheel), flash-kda, kcoral 0.1.2 | as before | unchanged |
| Judge | driver | 595.58.03 (CUDA 13.2) | not required to change: the 13.4 environment on the 13.2 driver passed the v5 round trip (below) |

## Files that encode the 13.2 stack

Changed on `ruihang/sandbox-image-v5`:
- `rl/release.json`: CUDA image and version, Ubuntu pin, apt snapshot, `harness_commit` (`d7478e60`) and `harness_fork`, and `nvidia-cuda-nvrtc` in `versions`.
- `rl/tirx-native.lock`: `nvidia-cuda-nvrtc==13.4.59`.
- `rl/build_tirx_enroot.sh`: pins come from `release.json`. The harness commit is a parameter, outputs go to `TIRX_IMAGE_STORE` (node-local), and the build starts fresh from Ubuntu instead of the incremental `tirx-base.sqsh`. It writes `base-image.json` (the `TIRX_BASE_EXECUTOR` stub) and `base-build.json`. When origin (mlc-ai) lacks the pinned commit, it fetches it from `harness_fork` (or `TIRX_HARNESS_FORK`). It then checks out the exact SHA and cleans the clone.
- `rl/install_tirx_runtime.sh`: copies the CUDA directory by version and points apt at the snapshot. It asserts that the wheel's NVRTC equals the toolkit's NVRTC and that the toolkit is 13.4. `runtime-versions.json` lists the `release.json` versions. It refuses a harness source copy that has untracked or ignored files. It then runs `check_numsim_frontend.py` (below). Additions are skipped unless `TIRX_SANDBOX_ADDITIONS=1`.
- `rl/check_numsim_frontend.py` (new): the patch changes the Rust frontend (`tools/frontend-rs`, installed as `_tvm_rust_ext.abi3.so`) but not its identity string (`<crate version>:tvm-tirx-<bindings>`), so the harness's own identity check accepts a stale frontend. The script asserts that the installed extension and identity equal the wheel's members, which `uv build --wheel` compiled from the pinned checkout with `cargo build --release --locked` in a fresh directory. It also asserts that NumSim ABI is 39 and that `launch_topology` accepts a 10×10×1 CTA, with `block` `[10,10,1]` and 100 `threads_per_cta`. A pre-patch frontend rejects that CTA as unsupported. CPU only, under a second. Checked off-cluster on 2026-11-23 with wheels built from both commits: the `d7478e60` install passes. The check fails when the installed frontend is not the given wheel's. It also fails when `7ec7e40`'s extension and identity sit under `d7478e60`'s Python. Both commits have the identity `0.2.4:tvm-tirx-0.1.0`, and that frontend fails with `NumSim CTAs are one-dimensional, but block.y is 10`.
- `rl/promote_enroot_runtime.py`: the harness commit comes from `sandbox-additions.json` `harness` for a layered revision (v4), otherwise from `release.json`. Promotion refuses a missing or different commit.
- `rl/sandbox-additions.json`: revision v5, removed path `cuda-13.4/compat`.
- `examples/tirx_agent/enroot_environment.py` (`CUDA_HOME`, the loader paths) and `test_b200.py`. **This is an executor file**, so `execution_sha256` changes and the image needs a full re-promotion, which v5 needs anyway.
- `examples/tirx_agent/enroot_worker.py` and `test_numsim_prebuilt.py`: cherry-picked `67631aa1` from `ruihang/resume-and-transport-retry`. The NumSim prebuilt seeds on a node whose CPU flags differ from the build node's only in mitigation flags (fs-mbz-gpu-272 lacks `flush_l1d`). The manifest format is unchanged. This is also an executor file, so it is revalidated together with v5 and not promoted separately.

Left as they are. These are historical or Docker-backend files, and the Enroot runtime does not read them: `Dockerfile` and `machine.json` (13.2.0 base), `requirements-harness.lock` (nvrtc 13.2.78), `runtime.json` (9e07, written by promotion), `rl/config.json` (written at activation), and the `harness-calibration.json` `upstream_commit` (rewrite it when recalibrating). The `artifacts/` evidence stays untouched.

## Build order

0. Sync this branch to a separate cluster directory (`~/pith-rl/sandbox-image-v5`). Never use the live checkout.
1. **Base** (CPU step in 3006977, on the rollout node):
   `TIRX_IMAGE_STORE=/tmp/... TIRX_BASE_FRESH=1 bash setup/tirx-b200/rl/build_tirx_enroot.sh`.
   The harness is `release.json`'s `d7478e60`. Do not set `TIRX_HARNESS_COMMIT`. The clone comes from mlc-ai,
   and the commit from the fork if origin lacks it. GitHub may also serve the fork commit through
   origin. Either way the build checks out the exact SHA. Check in the log that
   `check_numsim_frontend.py` printed `accepts a 10x10 CTA`, and that `base-build.json` has `harness_commit` `d7478e60…`.
   A store that already holds the rehearsal's `7ec7e40` container rebuilds the harness, because the commit differs.
   `TIRX_BASE_FRESH=1` starts from Ubuntu anyway.
2. **Sandbox layer + NumSim cache**:
   `TIRX_BASE_EXECUTOR=$STORE/base-image.json TIRX_IMAGE_STORE=... bash setup/tirx-b200/rl/build_sandbox_image.sh`.
   v5 is not layered, so `TIRX_HARNESS_SOURCE` is not needed. It writes `candidates/v5-<sha12>`. Build on the
   rollout node, because the NumSim cache is tied to the CPU. With `67631aa1`, the cache also seeds on
   nodes of the same model whose CPU flags differ only in mitigation flags. Check this on a second node
   (below).
3. **Judge**: send `kcoral-cuda134-prompt.md`. Wait for the post-upgrade check. The driver does not need upgrading:
   on 2026-11-23 v5 passed a round trip against the 13.4 environment on the 13.2 driver (below).
4. **Validate** (with the executor revalidation), then **calibrate** under new task IDs, then
   **promote** (below). Do not activate until the calibration has passed. The executor files
   (`enroot_environment.py`, `enroot_worker.py`) changed, so promotion records a new
   `execution_sha256`. It is a full re-promotion of v5, not a patch to the live executor.

The snapshot is HTTPS-only, and the Ubuntu image has no CA bundle. So the base build gets
`ca-certificates` from the snapshot without TLS peer checks. apt still verifies the archive
signatures.

**Rehearsal on 2026-11-21** (3006977_95 = 3387917, fs-mbz-gpu-266, upstream harness `7ec7e40`
without the NumSim patch). Everything is node-local under `/tmp/pith-rl-sandbox-v5-4688-3387917/`:
- CUDA 13.4.1 devel squashfs: `6bb2ea45…`. nvcc reports V13.4.59.
- Base `tirx-base-0736a5cc3239.sqsh`: `0736a5cc3239b64d…`, 9.16 GB. Its venv has nvrtc 13.4.59 and torch 2.15.0+cpu.
- Candidate `v5-26c9f982b4e2`: `26c9f982b4e22e1c…`, 9.37 GB. The diff passed. The NumSim prebuild passed with 606 MB and an Intel Xeon Platinum 8468.
- All nine CPU controls pass (`validate_tirx_runtime.py`). The local `judge_prepare` exports `candidate.so` for GEMM and attention.
  The other steps were not run: promotion (it refuses this harness), the additions smoke, the scheduling gate, and anything that touches the judge.

This rehearsal candidate cannot be promoted, because its harness is not the release harness.
Rebuild steps 1–2 with the final commit.

**v5 build and judge round trip on 2026-11-23** (3006977_99 = 3488876, fs-mbz-gpu-109, branch
`63364e40`, harness `d7478e60`). Node-local store `/tmp/pith-rl-sandbox-v5-4688-3488876/` on 109.
Evidence is under the cluster copy `~/pith-rl/sandbox-image-v5/workspace/runtime/`.
- Base (step 1.1576, `TIRX_BASE_FRESH=1`): `tirx-base-5acbd4b5f56f.sqsh`, `5acbd4b5f56fa921…`, 9.16 GB.
  `check_numsim_frontend.py` printed `_tvm_rust_ext.abi3.so sha256:97e3252f… identity 0.2.4:tvm-tirx-0.1.0 accepts a 10x10 CTA`.
  `base-build.json`: `harness_commit` `d7478e60d216310efb4567c6c1a5859e8dbc6fdd`, nvcc V13.4.59, nvrtc 13.4.59.
- Candidate (step 1.1588): `candidates/v5-6ccd15014235`, `6ccd15014235631c…`, 9.37 GB. The diff passed (13 apt packages
  added, 15 driver files removed, nothing unexpected). NumSim prebuild: 606 MB, 908 entries, Xeon Platinum 8468.
- All nine CPU controls pass (`validate_tirx_runtime.py`, step 1.1684). The candidate executor was written to
  `candidates/v5-6ccd15014235/executor/` (`stable010-enroot-6ccd15014235`, node 109, `sandbox_cpus` 4). The validated
  executor was neither read nor changed.
- 16×16-thread RL GEMM (the `test_native_cta_shapes.py` kernel as an inline `kernel.py`): synccheck and racecheck are `clean`.
- The judge libraries (`judge_prepare` on the controls) each hold one embedded CUDA ELF image for `sm_100a`, with no fatbin
  wrapper, no PTX text (`.version`/`.target`/`.entry` absent) and no `DT_NEEDED` entries, so no cudart link. GEMM
  `candidate.so` `2315d1a5…`, `reference.so` `d50ba490…`, attention `candidate.so` `5aef5145…`. The judge measured these exact bytes.
- Judge round trip: `run_remote_validation.sh` with `TIRX_ENROOT_CONFIG` set to the candidate executor (step 1.1714,
  `remote-validation-3488876-1714`). The judge had restarted into its 13.4 environment at 17:44:04Z. `/health` before
  (17:46:54Z), after (17:57:53Z) and in every request's `.service.json`: instance `85c33836…`, torch 2.15.0+cu134,
  CUDA 13.4, triton 3.9.0. The kcoral side reports driver 595.58.03 (CUDA 13.2). An earlier attempt (step 1.1709) hit that
  restart (`RemoteDisconnected` at the tunnel health check) and sent no requests. Results:

  | Task | Requests | Candidate µs | Baseline µs | Timers | Reward |
  |---|---|---|---|---|---|
  | GEMM v9 | 3 correct, eligible | 7.520, 7.440, 7.504 | 39.856, 39.840, 39.904 | `cupti` ×6 each | 1.842 |
  | attention v6 | 3 correct, eligible | 28.320, 28.064, 28.640 | 142.7, 141.8, 158.0 | `cupti` ×6 each | 1.542 |
  | wrong attention | rejected, `correctness` | | | | |

  For comparison, v4 on the 13.2 environment (2026-11-21, `remote-validation-3387917-447`/`-475`): GEMM candidate
  7.02–7.12 µs and baseline 39.81–39.89 µs; attention candidate 27.90–28.45 µs and baseline 116.6–236.9 µs. The GEMM
  reference (our NVRTC build) is unchanged. The GEMM candidate is about 5% slower. That run changed both the NVRTC and the
  judge environment, so the two causes are not separated. Recalibration under new task IDs is still required.

So the NVRTC 13.4 `sm_100a` cubins load, pass and are CUPTI-timed on the 13.2 driver through minor-version
compatibility, with the judge's CUDA 13.4 user-space stack included. No driver upgrade is needed for this boundary.
That candidate was built without the task registry and is superseded by the one below.

**v5 with the task registry: build, calibration and activation on 2026-11-23** (same allocation and store,
cluster copy `~/pith-rl/sandbox-image-v5` at `0ad45fc6` plus the v10/v7 task IDs, i.e. the image inputs of `07bed335`).
- Candidate (step 1728, from base `5acbd4b5f56f`): `candidates/v5-f88de8880414`,
  `f88de8880414c05f7b89d60bcb695e6b5ac6f480f84116161f66c75cd769db65`, 9,367,392,256 bytes. NumSim prebuild 606 MB,
  908 entries, Xeon Platinum 8468, manifest `e9b69169…`. The build's tree diff failed only on the 18 registry paths,
  which `compare_image_trees.py` did not know (`diff-first-classifier/`). With the registry-aware classifier, the
  diff of fresh base and candidate extractions passed (step 1739; 13 apt packages added, nothing unexpected).
- Weka copy (no overwrite, checksum before and after the rename): `workspace/runtime/tirx-enroot/tirx-f88de888….sqsh`
  in the shared runtime, next to v3/v4.
- `validate_sandbox_candidate.sh`: the nine controls (step 1734) and the promotion into `<C>/executor`; then the additions
  smoke (a sandbox per carried task: GEMM, attention and the four registry tasks, each with its guide), `validate_local_rootfs.sh`
  and the scheduling check without activation (step 1784). All passed.
- `validate_numsim_prebuilt.sh --concurrency 4`: passed on fs-mbz-gpu-109 (step 1752) and on fs-mbz-gpu-272 (step 1753,
  from the Weka image), where the cache seeded and hit: prebuilt gate median 12.5 s / 11.8 s, cold 184.1 s / 167.7 s.
- `compare_judge_build.py` (step 1756): **builds differ.** `prepare.json` is identical; `candidate.so`/`reference.so`
  are not. A CPU-only probe of the judge (`judge-build-identity/judge-nvrtc-probe.json`) shows the service on the
  nvidia-cuda-nvrtc 13.4.59 wheel, but the host's only toolkit is `/usr/local/cuda-13.2` (`/usr/local/cuda` on
  `LD_LIBRARY_PATH`), so the judge-side build does not reproduce ours. Production sends our build to `measure`, so this
  affects only the judge-side-build rollback path (rule 2 below). Not fixed: it needs the kcoral side's toolkit or loader path.
- Calibration (steps 1754/1755, candidate executor, nine requests each, `cupti` ×6, every triple within 5%):
  GEMM v10 candidate 7.44–7.60 µs, reference 39.81–39.97 µs, `reference_ms` 0.0398395; attention v7 candidate
  27.90–28.70 µs, Torch baseline 109.4–267.5 µs (median 114.05), `reference_ms` 0.1140475; wrong attention rejected.
  `reference_ms` is the median baseline of the nine requests.
- Activation (from the RL deploy `~/pith-rl/tirx-rl-pithtrain` at `07bed335`, step 1873, `validate_worker_scheduling.sh`
  with `TIRX_ACTIVATE_CANDIDATE=1`): unit tests, isolation, concurrency, the nine controls, promotion, and the judge
  round trip (GEMM v10 7.36–7.46 µs, reward 1.855; attention v7 28.26 µs, reward 1.617; wrong attention rejected).
  The live runtime became `stable010-enroot-f88de8880414`, `sandbox_cpus` 4. The previous v4 files are in
  `workspace/worker-scheduling/3488876.1873/previous-*.json`.
- Re-promotion from Weka (`repromote_from_weka.sh`, step 1907, from the shared extraction
  `validated-rootfs/validated-f88de8880414`): the gate passed again (GEMM v10 7.50–7.55 µs, reward 1.840; attention v7
  27.81–28.16 µs, reward 1.629; wrong attention rejected), and the verification found only the placement changed. The live
  executor names the Weka image and shared extraction. The rollback commands are in the handoff.

## Validation

- Unit tests: `python -m unittest examples.tirx_agent.test_b200`.
- `validate_sandbox_candidate.sh <C>`: the nine controls (including `judge_prepare`, which must export `candidate.so`), the additions smoke (the stub libcuda from `cuda-13.4`), and `validate_local_rootfs.sh`/scheduling without activation.
- Unit tests for the CPU identity fix: `python -m unittest examples.tirx_agent.test_numsim_prebuilt`.
- `validate_numsim_prebuilt.sh <C>`: the cold and prebuilt reports are identical, and the cache hits. Run it on the build node, and also on a same-model node whose mitigation flags differ (e.g. fs-mbz-gpu-272). On that node the cache must seed, not build cold.
- NumSim CTA shapes in the sandbox: `harness_check.py` synccheck/racecheck on a 16×16-thread GEMM is `clean`, not `checker_unsupported`. The fixture is the RL kernel in the harness's `tools/tests/analysis_tools/shared/test_native_cta_shapes.py`.
- **Byte-identical local build**: `validate_judge_split.sh` / `compare_judge_build.py` against a judge-side build. This works only after the judge has NVRTC 13.4.59. Before that, an expected mismatch is the NVRTC 13.2 vs 13.4 cubin.
- `run_remote_validation.sh` (in `validate_worker_scheduling.sh`): known-good GEMM/attention pass and the wrong attention control is rejected, on the upgraded judge.
- **Timing calibration**: `calibrate_harness_timing.sh gemm` and `attention`, nine requests each. The torch/triton/CUPTI change on the judge and the NVRTC 13.4 reference cubin can both shift latency. Compare with `harness-calibration.json` (`reference_ms` 0.03984 GEMM v9, 0.1039995 attention v6). In every case, give v5 runs **new task IDs** (GEMM v10, attention v7) with the measured `reference_ms`, worker and reference hashes, and keep the old entries. That way rewards are never normalized across stacks. The timer identity (`tirx-harness-0.1.3-time-fn-v1`, the `timing_sha256` files) is unchanged upstream. Check that `timing_backends` are still `cupti` ×6.

## Compatibility rules (sandbox ↔ judge)

1. **The judge's driver may stay at 13.2** (595.58.03). The libraries cross the boundary as `sm_100a` cubins with no PTX and no cudart link, and they load on any 13.x driver through minor-version compatibility. On 2026-11-23 the judge's 13.4 environment (torch cu134, CUPTI 13.4) on this driver loaded, checked and CUPTI-timed v5's GEMM and attention (above). A library with PTX would need a driver ≥ 13.4 for the JIT, and so might a torch cu134 feature outside this path. If one is ever needed, upgrading the driver is a host-admin decision.
2. **The same NVRTC on both sides** (13.4.59). The local build must be byte-identical to what the judge's own build would produce. The rollback path (a judge-side build) uses the judge's NVRTC.
3. **The same tvm-tirx 0.1.0 / tvm-ffi 0.1.16** on both sides. Libraries are tvm-ffi modules, `measure` checks `compiler_version`, and the client checks the `/health` `tvm_tirx`/`tvm_ffi`.
4. **Nothing torch-ABI-dependent crosses the boundary**. Candidate libraries do not link torch. Anything the judge loads that does (flashinfer JIT, deep-gemm, flash-kda, torch-c-dlpack-ext) must match the **judge's** torch. That is the judge's own lock: deep-gemm and flash-kda are cu132/torch-2.13–2.14 builds that upstream kept. If they fail to import, it matters only for references that use them. The GEMM/attention tasks time through flashinfer's CUPTI helper.
5. **The sandbox toolkit equals the sandbox NVRTC wheel** (13.4.1 ↔ 13.4.59), so headers, the tool loader's `libnvrtc.so.13` and the wheel agree. `install_tirx_runtime.sh` asserts it.
6. **Switch both sides together**: a v5 image is promoted only against the upgraded judge, and a v3 image runs only against the 13.2 judge.

## Rollback

- Sandbox: v5 (f88de8880414) is live since 2026-11-23. v4 (2e683ac2d97e) keeps its Weka squashfs and shared extraction. To roll back, restore v4's `executor.json`/`task-runtime.json`/`config.json` (kept in `validated-backups/`, see the handoff) and the deploy's files from `deploy-backups/pre-v5-07bed335/`: the v4 executor pins the old executor files' hashes.
- Judge: the kcoral-side agent keeps the old venv, untouched, and switches the service back to it. Then the `/health` versions read 2.14.0+cu132 again.
- Do not delete the v3 image, the 13.2 judge venv, or the v9/v6 calibration entries until v5 has passed a full one-step run.
