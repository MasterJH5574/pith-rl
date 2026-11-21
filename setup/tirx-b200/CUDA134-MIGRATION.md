# CUDA 13.4 migration (sandbox image v5)

Upstream tirx-harness `8fbe755` (#45, in main `7ec7e40`) requires NVRTC 13.4: SM107 targets and
PTX ISA 9.4 are rejected by 13.2. It moved the benchmark stack to CUDA 13.4. The user approved
moving the RL sandbox and the kcoral judge fully to 13.4. Between `bf7b0e0c` (live) and `7ec7e40`
only #45 changes dependencies, and the timing code (`benchmark_common.py`) is unchanged.

## What runs where

- **Sandbox image** (Enroot, CPU only): CPU gate, the model's tools, and the local judge build.
  `judge_prepare` runs `b200_worker.py prepare`, and tvm-tirx compiles with NVRTC to an sm_100a
  **cubin**, then exports `candidate.so`/`reference.so` (tvm-ffi modules). Its venv has CPU torch.
  Before this migration it had no triton, cupti, flashinfer or deep-gemm, and none are added.
- **kcoral judge** (one B200 host, run by the kcoral-side agent): loads those libraries through
  tvm-ffi, checks them, and times them through flashinfer's CUPTI timer. This host has the
  CUDA benchmark stack.

## Version changes

| Where | Item | Before (v3) | After (v5) |
|---|---|---|---|
| Sandbox base | CUDA toolkit copied into the image | `nvidia/cuda:13.2.0-devel-ubuntu24.04` (`/usr/local/cuda-13.2`) | `nvidia/cuda:13.4.1-devel-ubuntu24.04@sha256:a3f01442…` (`/usr/local/cuda-13.4`, NVRTC 13.4.59) |
| Sandbox base | Ubuntu squashfs | `ubuntu24.sqsh` b58f7514… | the same file, checksum-pinned in `release.json` |
| Sandbox base | apt | live archive at build time | snapshot `20261116T193000Z`, the one the additions use |
| Sandbox venv | `nvidia-cuda-nvrtc` | 13.2.78 | **13.4.59** |
| Sandbox venv | torch (CPU), tvm-tirx 0.1.0, tvm-ffi 0.1.16, tirx-kernels 0.1.3, cutlass-dsl 4.7.0, kcoral 0.1.2 | as before | unchanged |
| Sandbox | tirx-harness | `bf7b0e0c` | **parameter**: `release.json` `harness_commit` (NumSim patch rebased onto `7ec7e40`, pending), or `TIRX_HARNESS_COMMIT` |
| Additions | revision; removed path | v3; `/usr/local/cuda-13.2/compat` | v5; `/usr/local/cuda-13.4/compat`. The apt tools and references are unchanged. |
| NumSim prebuild | cache | built with the bf7b0e0c harness | rebuilt by `build_sandbox_image.sh` with the new harness. Its dependency keys change with the harness. |
| Judge | torch | 2.14.0+cu132 | **2.15.0+cu134** |
| Judge | triton / cupti-python / flash-linear-attention | 3.8.0 / 13.2.0 / 0.5.2 | **3.9.0 / 13.4.0 / 0.6.0** |
| Judge | nvrtc / cuda-runtime / cupti / cuda-bindings | 13.2.x | **13.4.59 / 13.4.49 / 13.4.58 / 13.4.1** |
| Judge | tvm-tirx, tvm-ffi, tirx-kernels, cutlass-dsl, flashinfer 0.6.18.dev20260909, deep-gemm 2.6.1+559d79f (cu132 wheel), flash-kda, kcoral 0.1.2 | as before | unchanged |
| Judge | driver | supports 13.2 | must report CUDA ≥ 13.4 in `nvidia-smi` |

## Files that encode the 13.2 stack

Changed on `ruihang/sandbox-image-v5`:
- `rl/release.json`: CUDA image and version, Ubuntu pin, apt snapshot, `harness_commit` (null until the patch lands), and `nvidia-cuda-nvrtc` in `versions`.
- `rl/tirx-native.lock`: `nvidia-cuda-nvrtc==13.4.59`.
- `rl/build_tirx_enroot.sh`: pins come from `release.json`. The harness commit is a parameter, outputs go to `TIRX_IMAGE_STORE` (node-local), and the build starts fresh from Ubuntu instead of the incremental `tirx-base.sqsh`. It writes `base-image.json` (the `TIRX_BASE_EXECUTOR` stub) and `base-build.json`.
- `rl/install_tirx_runtime.sh`: copies the CUDA directory by version and points apt at the snapshot. It asserts that the wheel's NVRTC equals the toolkit's NVRTC and that the toolkit is 13.4. `runtime-versions.json` lists the `release.json` versions. Additions are skipped unless `TIRX_SANDBOX_ADDITIONS=1`.
- `rl/promote_enroot_runtime.py`: the harness commit comes from `release.json`, and promotion refuses while it is null.
- `rl/sandbox-additions.json`: revision v5, removed path `cuda-13.4/compat`.
- `examples/tirx_agent/enroot_environment.py` (`CUDA_HOME`, the loader paths) and `test_b200.py`. **This is an executor file**, so `execution_sha256` changes and the image needs a full re-promotion, which v5 needs anyway.

Left as they are. These are historical or Docker-backend files, and the Enroot runtime does not read them: `Dockerfile` and `machine.json` (13.2.0 base), `requirements-harness.lock` (nvrtc 13.2.78), `runtime.json` (9e07, written by promotion), `rl/config.json` (written at activation), and the `harness-calibration.json` `upstream_commit` (rewrite it when recalibrating). The `artifacts/` evidence stays untouched.

## Build order

0. Sync this branch to a separate cluster directory (`~/pith-rl/sandbox-image-v5`). Never use the live checkout.
1. **Base** (CPU step in 3006977, on the rollout node):
   `TIRX_IMAGE_STORE=/tmp/... TIRX_HARNESS_COMMIT=<rebased patch> bash setup/tirx-b200/rl/build_tirx_enroot.sh`.
   Once the final commit is known, set it in `release.json` and drop the variable.
2. **Sandbox layer + NumSim cache**:
   `TIRX_BASE_EXECUTOR=$STORE/base-image.json TIRX_IMAGE_STORE=... bash setup/tirx-b200/rl/build_sandbox_image.sh`.
   It writes `candidates/v5-<sha12>`. Build on the rollout node, because the NumSim cache is tied to the CPU.
3. **Judge**: send `kcoral-cuda134-prompt.md`. Wait for the driver report and the post-upgrade check.
4. **Validate**, then **calibrate**, then **promote** (below). Do not activate until the calibration has passed.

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

## Validation

- Unit tests: `python -m unittest examples.tirx_agent.test_b200`.
- `validate_sandbox_candidate.sh <C>`: the nine controls (including `judge_prepare`, which must export `candidate.so`), the additions smoke (the stub libcuda from `cuda-13.4`), and `validate_local_rootfs.sh`/scheduling without activation.
- `validate_numsim_prebuilt.sh <C>`: the cold and prebuilt reports are identical, and the cache hits.
- **Byte-identical local build**: `validate_judge_split.sh` / `compare_judge_build.py` against a judge-side build. This works only after the judge has NVRTC 13.4.59. Before that, an expected mismatch is the NVRTC 13.2 vs 13.4 cubin.
- `run_remote_validation.sh` (in `validate_worker_scheduling.sh`): known-good GEMM/attention pass and the wrong attention control is rejected, on the upgraded judge.
- **Timing calibration**: `calibrate_harness_timing.sh gemm` and `attention`, nine requests each. The torch/triton/CUPTI change on the judge and the NVRTC 13.4 reference cubin can both shift latency. Compare with `harness-calibration.json` (`reference_ms` 0.03984 GEMM v9, 0.1039995 attention v6). In every case, give v5 runs **new task IDs** (GEMM v10, attention v7) with the measured `reference_ms`, worker and reference hashes, and keep the old entries. That way rewards are never normalized across stacks. The timer identity (`tirx-harness-0.1.3-time-fn-v1`, the `timing_sha256` files) is unchanged upstream. Check that `timing_backends` are still `cupti` ×6.

## Compatibility rules (sandbox ↔ judge)

1. **Driver ≥ 13.4 on the judge** (`nvidia-smi` "CUDA Version" ≥ 13.4). Cubins from NVRTC 13.4 usually load on any 13.x driver through minor-version compatibility. CUPTI 13.4, any PTX JIT, and torch cu134's full feature set need a 13.4 driver. With an older driver, stop: upgrading the driver is a host-admin decision.
2. **The same NVRTC on both sides** (13.4.59). The local build must be byte-identical to what the judge's own build would produce. The rollback path (a judge-side build) uses the judge's NVRTC.
3. **The same tvm-tirx 0.1.0 / tvm-ffi 0.1.16** on both sides. Libraries are tvm-ffi modules, `measure` checks `compiler_version`, and the client checks the `/health` `tvm_tirx`/`tvm_ffi`.
4. **Nothing torch-ABI-dependent crosses the boundary**. Candidate libraries do not link torch. Anything the judge loads that does (flashinfer JIT, deep-gemm, flash-kda, torch-c-dlpack-ext) must match the **judge's** torch. That is the judge's own lock: deep-gemm and flash-kda are cu132/torch-2.13–2.14 builds that upstream kept. If they fail to import, it matters only for references that use them. The GEMM/attention tasks time through flashinfer's CUPTI helper.
5. **The sandbox toolkit equals the sandbox NVRTC wheel** (13.4.1 ↔ 13.4.59), so headers, the tool loader's `libnvrtc.so.13` and the wheel agree. `install_tirx_runtime.sh` asserts it.
6. **Switch both sides together**: a v5 image is promoted only against the upgraded judge, and a v3 image runs only against the 13.2 judge.

## Rollback

- Sandbox: v5 is only a candidate until activation. The live `validated/executor.json` (cec8f62a1684), its rootfs and squashfs are untouched. Activation keeps copies in `workspace/worker-scheduling/<job>.<step>/`. To roll back after activation, restore that `executor.json`/`task-runtime.json`/`config.json` and the integration branch.
- Judge: the kcoral-side agent keeps the old venv, untouched, and switches the service back to it. Then the `/health` versions read 2.14.0+cu132 again.
- Do not delete the v3 image, the 13.2 judge venv, or the v9/v6 calibration entries until v5 has passed a full one-step run.
