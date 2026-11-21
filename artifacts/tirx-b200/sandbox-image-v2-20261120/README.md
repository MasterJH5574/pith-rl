# Sandbox image v2 candidate — November 20, 2026

**Status: built and validated in isolation, NOT activated.** The live runtime is still
`stable010-enroot-9e072008831c`; `validated/executor.json` was not read for writing or replaced.

| | |
|---|---|
| Candidate image | `sha256:338becb1a95642e737d694634c6c9622292cf30a9c354821042dc95421c92f30` (7.77 GB squashfs) |
| Candidate runtime ID | `stable010-enroot-338becb1a956` (derived by `promote_enroot_runtime.py`) |
| Base | `sha256:9e072008831c…` (the validated image), layered, not rebuilt |
| Candidate dir (cluster) | `workspace/runtime/tirx-enroot/candidates/v2-338becb1a956/` |
| Squashfs location | node-local `fs-mbz-gpu-441:/tmp/pith-rl-sandbox-candidates-4688-3185709/` (see *Blocked*) |
| Build | step 3185709.276, commit `65c10631`; diff rerun at `07911eb6` |

## What changed (sandbox-additions.json)

1. **Tools:** `time xxd bsdextrautils file jq tree bc less unzip`, plus dependencies
   `libmagic-mgc libmagic1t64 libjq1 libonig5` (13 packages). Installed from
   `snapshot.ubuntu.com` at `20261116T193000Z`. Its four release `Date:` fields equal the
   image's own apt lists, so the versions match what the original build would have seen. A
   private apt state left the image's `/var/lib/apt/lists` untouched. The build fails if any
   existing package changes.
2. **Real driver removed:** `/usr/local/cuda-13.2/compat` (411 MB, `libcuda.so.595.45.04` and
   friends). Only `targets/x86_64-linux/lib/stubs/libcuda.so` remains. `nvcc -arch=sm_100a -cubin`
   and stub linking still work.
3. **References (89.6 MB):**
   - the CUDA Programming Guide `.rst` (55 pages, wiki fetcher plus Pandoc);
   - the tirx-kernels v0.1.3 root `README.md` and `LICENSE` beside the installed package copy;
   - docs-only copies of CUTLASS (include, examples, media/docs), DeepGEMM, FlashAttention,
     FlashInfer (include, docs, top-level Python, attention, top-level csrc), FLA and FlashKDA.

   Each repo is pinned by commit, keeps only text suffixes up to 1 MiB, and has no .git and no
   submodules. Each gets a `SNAPSHOT.md` stating its commit. Per-file SHA-256 manifests are in
   `/opt/sandbox-additions.json`, which `/opt/task-provenance.json` now covers, together with the
   new manual, README, LICENSE and `os-packages.txt`.
   [Summary](sandbox-additions-summary.json) · [provenance](task-provenance.json)

The ncu guides were skipped as low value without a GPU.

## Proof of "only additions"

[diff-summary.json](diff-summary.json) (`compare_image_trees.py`) compares every path by type,
mode, size, SHA-256 and link target:

- **Entries:** 43,800 base, 48,948 candidate; **43,771 unchanged byte for byte**.
- **Packages:** 13 added, **0 changed, 0 removed**.
- **Differences by class:**

  | Class | Count |
  |---|---|
  | references added | 5,014 |
  | new-package files | 104 |
  | removed driver files | 15 |
  | package-bookkeeping added | 44 |
  | package-bookkeeping modified | 12 |
  | records added | 1 |
  | records modified | 2 |
  | unexpected | 0 |

  The 12 bookkeeping modifications are dpkg status, the apt and dpkg logs, `ld.so.cache`, the
  ldconfig aux-cache, `extended_states`, and the `pager` alternative, which now points to
  `less` instead of `more`. The 2 record modifications are `task-provenance.json` and
  `os-packages.txt`.

## Validation (all CPU-only, node fs-mbz-gpu-441, step 3185709.279)

`validate_sandbox_candidate.sh`:

1. **Nine isolated controls** on the candidate rootfs passed, then
   `promote_enroot_runtime.py` wrote the candidate executor into `candidates/…/executor/`.
2. **In-sandbox smoke** through the real isolated worker passed all 23 checks
   ([smoke.json](smoke.json)):
   - every tool, including `time true` under `sh`;
   - the guide, the README and each repo snapshot, with file counts against the manifest;
   - CuTe tcgen05 headers;
   - full provenance;
   - no `libcuda.so.1` loadable and no compat dir;
   - stub link plus cubin and SASS.
3. **`validate_local_rootfs.sh`** with `TIRX_VALIDATED_EXECUTOR=<candidate>` passed:
   isolation, four cold concurrent checkers (about 184 s each) and all nine controls.
4. **`validate_worker_scheduling.sh`** with the same override:
   - 86 unit tests OK;
   - isolation passed;
   - four cold concurrent checkers passed (about 187 s each);
   - all nine controls passed.

   The script then exited 1 at its evidence-publish step, after 30 ENOSPC retries against the
   full shared quota. That came before its own redundant candidate re-promotion, and it is not
   a check failure.

Phase 3 evidence could not be published to Weka. Both node-local evidence directories are
archived at cluster `~/pith-rl/sandbox-image-v2/evidence/phase3-3185709.279.tgz` (home, not the
full quota). The driver log is `~/pith-rl/sandbox-image-v2/logs/validate-1.log`. Phase 1 and 2
evidence (`controls/`, `executor/`, `smoke/`) is in the candidate directory.

The judge round trip (`run_remote_validation.sh`) was deliberately not run. The judge is shared
with the live RL run, and the judge side does not depend on the sandbox image.

## Activation requirements (for the combined re-validation and promotion)

1. **Stage the image on shared storage** once the quota has headroom (see *Blocked*):
   copy it to `candidates/v2-338becb1a956/tirx-338becb1….sqsh`, `sha256sum -c`, and point
   `image.json` at it. Alternatively, rebuild on any node with `build_sandbox_image.sh`. A rebuild
   produces a new digest, because the CUDA guide fetch time and `built_at` are recorded.
2. **Runtime identity changes.** The runtime ID becomes `stable010-enroot-338becb1a956`.
   - `setup/tirx-b200/runtime.json` (`runtime_id`, `images`, `image_path`) and
     `setup/tirx-b200/rl/config.json` (`runtime_id`) must be updated together.
   - `generate.py` refuses any run whose task runtime and config disagree.
   - Then activate through `validate_worker_scheduling.sh` without the override, or with the
     usual promote-and-rename.
3. **Task IDs and calibration:** none required by the procedure.
   - `TASK_IDS`, `harness-calibration.json` and the judge workers identify the judge-side
     evaluator and reference timing, which this change does not touch.
   - Do not normalize a GRPO group that mixes episodes from the 9e07 and 338b runtimes. Earlier
     cohorts stay labeled by runtime ID.
   - If the user prefers the rc2 convention of new task IDs per runtime, that would need a
     judge-side worker and calibration-key bump as well.
4. The **kcoral local-build** branch (`ruihang/kcoral-local-build`) compiles with the stub driver.
   v2 removes the compat driver, so re-run that branch's checks on this image.
5. The **bash tool shell** (other branch): `time` works both as `/usr/bin/time` under `sh` and as
   the bash keyword. Nothing in this image depends on which shell is chosen.

## Blocked / notes

- **Shared quota:** copying the 7.8 GB squashfs to Weka failed with ENOSPC at 144 MB. Even
  `touch` then failed intermittently (05:29 UTC). To avoid pushing the shared quota, and the
  live RL run, into a persistent ENOSPC, the image stays node-local on 441
  (`TIRX_IMAGE_STORE`). It disappears when allocation 3185709 ends. Only small metadata and
  evidence are on Weka.
- The first build attempt (digest 770230f4…) was lost to the same ENOSPC. Its partial file was
  removed.
