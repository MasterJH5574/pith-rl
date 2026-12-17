#!/usr/bin/env bash
# The one-node RL smoke run (run_smoke_pithtrain.sh): one srun step with --nodes=1 --ntasks=1
# --gres=gpu:8, run in the cluster checkout that holds the PithTrain venv (.venv-pithtrain).
# cluster_one_step_pithtrain.sh does everything else on its node 0 path: verification (checkpoint,
# replay gate, step-0 DCP root, eight idle GPUs, executor identity), the node-local task rootfs,
# node-local outputs with copy-back to workspace/smoke-pithtrain/<job>.<step>, the judge liveness
# probe, and a one-node Ray cluster whose eight GPUs the trainer and the engine share (--colocate).
# Sandboxes run beside the GPU step on the same node (TIRX_SANDBOX_SLOTS 24,0: one group of twenty).
#
# Every update commits a checkpoint to TIRX_CHECKPOINT_ROOT (required, on shared Weka; at most two
# saves exist), and TIRX_RESUME=1 continues from its commit, so a relaunch after a preemption loses
# at most the group in flight. W&B stays off unless TIRX_WANDB_OFFLINE=1 (offline files only).
#
# Environment: TIRX_SMOKE_STEPS (required, 1 to 3), TIRX_CHECKPOINT_ROOT (required), TIRX_RESUME,
# TIRX_PROMPT_DATA (default the three-row
# setup/tirx-b200/rl/data/smoke-c131072/smoke.jsonl), TIRX_MAX_CONTEXT_LEN (default 131072),
# TIRX_PITHTRAIN_RECOMPUTE (default cp-attn), TIRX_RL_CONFIG / TIRX_SOURCE_EXECUTOR (the arm's, as
# arm-step.sh passes them), TIRX_SGLANG_MEM_FRACTION, TIRX_WANDB_OFFLINE.
# usage: cluster_smoke_pithtrain.sh <passed PithTrain broad-replay result.json> <step-0 DCP root>
set -euo pipefail
[[ ${TIRX_SMOKE_STEPS:-} =~ ^[1-3]$ ]] || { echo 'Set TIRX_SMOKE_STEPS to 1, 2 or 3' >&2; exit 2; }
[[ -z ${TIRX_ASYNC_STEPS:-} ]] || { echo 'The smoke run takes no async steps' >&2; exit 2; }
# The real path, which the container mounts and slime compares --load with --save by.
root=$(readlink -m -- "${TIRX_CHECKPOINT_ROOT:-/unset}" || true)
[[ ${TIRX_CHECKPOINT_ROOT:-} == /* && $root == /mnt/weka/?* ]] || {
  echo "TIRX_CHECKPOINT_ROOT (${TIRX_CHECKPOINT_ROOT:-unset} -> $root) must be on shared storage under /mnt/weka/" >&2
  exit 2; }
export TIRX_CHECKPOINT_ROOT=$root
[[ ${TIRX_RESUME:-0} =~ ^[01]$ ]] || { echo 'TIRX_RESUME must be 0 or 1' >&2; exit 2; }
[[ ${SLURM_STEP_NUM_NODES:-1} == 1 ]] || { echo 'Run the smoke step on one node (--nodes=1)' >&2; exit 2; }
export TIRX_PROMPT_DATA=${TIRX_PROMPT_DATA:-setup/tirx-b200/rl/data/smoke-c131072/smoke.jsonl}
export TIRX_MAX_CONTEXT_LEN=${TIRX_MAX_CONTEXT_LEN:-131072}
export TIRX_PITHTRAIN_RECOMPUTE=${TIRX_PITHTRAIN_RECOMPUTE:-cp-attn}
export TIRX_SANDBOX_SLOTS=${TIRX_SANDBOX_SLOTS:-24,0} TIRX_RAY_NODES=1
export TIRX_RUN_SCRIPT=run_smoke_pithtrain.sh TIRX_RESULTS_ROOT=workspace/smoke-pithtrain
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/cluster_one_step_pithtrain.sh" "$@"
