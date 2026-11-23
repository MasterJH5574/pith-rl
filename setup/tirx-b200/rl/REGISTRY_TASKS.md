# Activating a registry task (SiLU-and-mul, add-RMSNorm, MXFP8, NVFP4)

A registry task (`setup/tirx-b200/tasks/<task>.json`, status `cpu_only`) has its prompt, CPU
oracle, judge worker and guide in this checkout. A run refuses it until the steps below are done
(`task_registry.require_runnable`). GEMM and attention need none of this.

Steps 1–3 are CPU only, step 4 uses the judge once, step 5 uses it for nine requests per task.
Status (November 23): steps 1–3 are done for all four tasks. Image v5 is live; the controls pass
`validate_tirx_runtime.py` (3612866.31, CPU gate and judge prepare) and every oracle case through
NumSim; their warm gate times are 16–23 s, so each budget is 600 s. Step 4 (3612866.90): MXFP8
passed; NVFP4 failed 3 cases (FlashInfer gives zero-scale blocks ±6 codes and flushes a subnormal
vmax/6), pending the user's decision on the oracle. Step 5 calibrated silu_and_mul, add_rmsnorm
and mxfp8_quantize (3612866.126/.230/.279, control median); those three are active.

## 1. Image v5 and promotion (CPU)

Build v5 from a checkout that has both this branch and `ruihang/sandbox-image-v5`
(`CUDA134-MIGRATION.md` has the build order). Files copied into the image from `setup/tirx-b200`
(mounted at `/input`), so any change to them needs a rebuild:

- `harness_check.py` → `/opt/harness_check.py` (sandbox-additions `trusted_files`, step 2b);
  `cpu_gate.py` is unchanged but installed the same way;
- `rl/install_task_registry.py` (step 2c) installs `tasks/<task>.json` → `/opt/tirx-tasks/`, and for
  each registry task its trusted files (`task_worker.py`, `oracle_common.py`, `quant_formats.py`,
  `silu_mul_reference.py`, `add_rmsnorm_reference.py`, `mxfp8_reference.py`, `nvfp4_reference.py`)
  → `/opt/`, and its guide `docs/<TASK>.md` → `/opt/tirx-docs/`. All are pinned in
  `/opt/task-provenance.json`.

`enroot_worker.py` and `enroot_environment.py` changed, so `execution_sha256` changes and the
executor must be re-promoted (v5 needs that anyway). Promotion (`promote_enroot_runtime.py`) lists
every task the image carries in `executor.json` (`task_registry.carried_tasks`: the image copy must
match this checkout, except budget fields), and `smoke_sandbox_additions.py` starts a sandbox per
task and checks that its guide is mounted as `EXPLORATION.md`.

The judge needs nothing: `remote_executor.py` and `measure_launcher.py` are uploaded with every
request and already accept the registry entries and files.

## 2. A control kernel per task (CPU)

Write `rl/controls/<task>.py`: a correct kernel that exports the task's entry, passes synccheck
and racecheck, and passes the oracle (check it with the probe tool in a sandbox of the task,
`python /opt/harness_check.py probe`). Public starting points in the image:
`tirx_kernels/ported/flashinfer/activation/act_and_mul.py`, `norm/rmsnorm.py`,
`ported/flashinfer/quantization/{mxfp8,nvfp4}_quantize.py`; their interfaces differ from the
task contract and need adapting. Add its hash and source to `controls/provenance.json`. Once a
control exists, `validate_tirx_runtime.py` and promotion require it to pass the CPU gate and the
judge's prepare step.

## 3. CPU-gate budget (CPU)

```bash
$S --cpus-per-task=6 --mem=20G --time=120 --job-name=pith-rl/cpu-gate-budget \
  bash setup/tirx-b200/rl/measure_cpu_gate_budget.sh "$EXECUTOR" <task>
```

Three gate runs in fresh sandboxes. Each must be clean and hit the prebuilt NumSim cache, on the
node the image was built on. It prints `reference_seconds`, `reference_evidence` and
`seconds` = clamp(⌈4 × median⌉, 600, 1800). Copy them into the task's `cpu_gate`. The registry
refuses a budget that does not follow from `reference_seconds`. GEMM and attention can be measured
the same way; their budget stays 600 s until someone records a measurement.

## 4. FlashInfer cross-check of the quantization oracles (judge, once)

```bash
$S --cpus-per-task=2 --mem=8G --time=60 --job-name=pith-rl/quant-crosscheck \
  bash setup/tirx-b200/rl/crosscheck_quant_oracles.sh
```

A single kcoral request (up to 30 min, holding the GPU lease) runs FlashInfer's `mxfp8_quantize`
and `fp4_quantize` (linear scale layout) on every oracle case with seeds 0–2. The oracle's
`assess` must accept every result. Evidence goes to `workspace/quant-crosscheck/<job>.<step>/crosscheck.json`.

Assumptions to check in the evidence:
- The API names and arguments come from the FlashInfer 0.6.17 source; the judge has 0.6.18.
- NVFP4 puts element 2j in the low nibble. On a failure, `ok_with_swapped_nibbles` tells a
  packing difference from a numerical one.
- The kcoral worker can JIT-compile FlashInfer's kernels, or they are already cached.

Do not activate MXFP8 or NVFP4 until this passes.

## 5. B200 calibration (judge, nine requests per task)

```bash
$S --cpus-per-task=2 --mem=16G --time=240 --job-name=pith-rl/calibrate-<task> \
  bash setup/tirx-b200/rl/calibrate_registry_task.sh <task> [--negative <wrong kernel>]
```

The script sends the control through the production `CheckedEvaluator` nine times and checks the
reports. It then writes `harness-calibration-entry.json`.

`reference_ms` is the control's median latency, as for GEMM and attention. `--reference baseline`
uses the median Torch time instead. **Decide which one before the first task is activated.**

Move the entry from `harness-calibration.json` `pending` into `tasks`. Then set the task's
`status` to `active`. That adds it to `generate.TASK_IDS`, the `prepare_data.py` rows (regenerate
`rl/tasks.jsonl`) and `validate_remote_evaluator.py`.

`test_task_registry`'s golden record pins `TASK_IDS`, the prepare_data rows and the calibration
tasks. Those fields change on purpose when a task is activated, so update them in the same commit.
The GEMM and attention entries must stay identical.
