#!/usr/bin/env bash
# Recalibrate every calibrated registry task shape through the production evaluator after a change to
# the judge's measure path (here: the staged measure, kcoral_evaluator.STAGED_MEASURE). Each shape is
# calibrate_registry_task.sh: nine serial judge requests of its control (rl/controls), CPU gate and
# our build first, evidence under workspace/harness-timing/<job>.<step>-<task>-<shape or default>/; 28 shapes,
# 252 requests. Run it only after validate_staged_measure.py showed parity, inside the authorized
# allocation (a CPU step on the executor's node), and only while the judge has room.
#
# The staged measure changes no pinned hash (task_worker.py, the entries, the oracles, gpu_timing.py
# and harness_benchmark_common.py are unchanged), so every calibration pin and reference_ms stays
# valid without this. Run it if parity shows a shift, or to pin the references to the staged path;
# then move each printed entry into harness-calibration.json "tasks" and update the golden
# record (examples/tirx_agent/testdata/task_registry_golden.json).
#
# usage: recalibrate_registry_tasks.sh [TASK[:SHAPE] ...]   (default: every shape below)
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
SHAPES=(
  add_rmsnorm add_rmsnorm:t768_d7168 fp8_blockwise_gemm gdn_decode gdn_prefill gdn_verify
  gemm_mlp gemm_mlp:m128_n14336_k4096 gemm_swiglu gemv_decode gemv_decode:m16_n4096_k14336
  gqa_causal_prefill gqa_prefill_d256 gqa_window_attention gqa_window_attention:s8192_hq4_hkv1_d256_w512
  grouped_fp8_gemm grouped_gemm grouped_mxfp8_gemm
  kda_decode kda_prefill mxfp8_quantize mxfp8_quantize:t512_d14336 nvfp4_quantize
  nvfp4_quantize:t512_d14336 paged_gqa_decode paged_gqa_decode:b64_hq32_hkv8_d128_p16
  silu_and_mul silu_and_mul:t512_d14336
)
(( $# )) && SHAPES=("$@")
for item in "${SHAPES[@]}"; do
  task=${item%%:*}
  evidence="workspace/harness-timing/$SLURM_JOB_ID.$SLURM_STEP_ID-$task"
  if [[ $item == *:* ]]; then
    bash setup/tirx-b200/rl/calibrate_registry_task.sh "$task" --shape "${item#*:}"
    mv "$evidence" "$evidence-${item#*:}"  # one evidence directory per shape of the task
  else
    bash setup/tirx-b200/rl/calibrate_registry_task.sh "$task"
    mv "$evidence" "$evidence-default"
  fi
done
