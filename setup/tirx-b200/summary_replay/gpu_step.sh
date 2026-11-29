#!/bin/bash
# The GPU half of the summary replay bench, as one plain step of the PithTrain allocation:
# starts a standalone SGLang server (Qwen3.8-27B, TP 8, the rollout's memory fraction and prefill
# limit) inside the same enroot image and launch path as the rollout arms (megatron_env.sh from
# the v11 fixes checkout), runs replay.py against it, and stops it.
# Outputs go to $REPLAY_ROOT (Weka; bound read-write into the container as TIRX_RUN_LOCAL).
# usage (from submit.sh): gpu_step.sh <run name> <replay.py args...>
set -euo pipefail
# megatron_env.sh mounts uv from PATH (as cluster_rollout_bench.sh sets it).
export PATH="$HOME/.local/bin:$PATH"
: "${SLURM_JOB_ID:?run as a step of the allocation}"
REPLAY_ROOT=${REPLAY_ROOT:-$HOME/pith-rl/summary-replay}
CHECKOUT=${REPLAY_CHECKOUT:-$HOME/pith-rl/image-v11-fixes-checkout}
run=$1; shift
out=$REPLAY_ROOT/runs/$run
mkdir -p "$out"
cd "$CHECKOUT"
VENV=$(readlink -f .venv-pithtrain)
PITHTRAIN_DIR=$(python3 -c "import json;print(json.load(open('$VENV/environment-versions.json'))['pithtrain_dir'])")
BASE_PYTHON=$(dirname "$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")")
export TIRX_EXTRA_RO_MOUNTS="$BASE_PYTHON,$PITHTRAIN_DIR,$VENV"
export TIRX_CONTAINER_ENGINE=enroot TIRX_TRAINING_SLURM=1
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
export TIRX_RUN_LOCAL=$REPLAY_ROOT
export OMP_NUM_THREADS=8
echo "summary-replay $run: step $SLURM_JOB_ID.$SLURM_STEP_ID on $(hostname) $(date -u +%FT%TZ)"
if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>&1 || true) ]]; then
  echo "GPUs already in use on $(hostname); refusing"; exit 1
fi
bash setup/tirx-b200/rl/megatron_env.sh bash -c \
  'export PATH="$0/bin:$PATH"; exec bash "$1/code/setup/tirx-b200/summary_replay/serve_and_replay.sh" "${@:2}"' \
  "$VENV" "$REPLAY_ROOT" "$out" "$TIRX_HF_CHECKPOINT" "$@" 2>&1 | tee -a "$out/gpu-step.log"
