#!/usr/bin/env bash
# engine_weight_probe.py in the training container, in a Slurm step with --gres=gpu:8 on one node. Its report goes to
# RESULTS/engine-weight-probe.json. TIRX_PITHTRAIN_VENV and TIRX_PITHTRAIN_SRC as in launch_env.sh.
# usage: engine_weight_probe.sh <RESULTS> [proof] [transfers]
set -euo pipefail
: "${SLURM_JOB_ID:?Run in a Slurm step}" "${CUDA_VISIBLE_DEVICES:?Ask for eight GPUs}"
export PATH="$HOME/.local/bin:$PATH"
results=$(readlink -f "$1")
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
VENV=$(readlink -f "${TIRX_PITHTRAIN_VENV:?}")
export TIRX_PITHTRAIN_SRC=${TIRX_PITHTRAIN_SRC:?} TIRX_CONTAINER_ENGINE=enroot TIRX_EXTRA_RW_MOUNT=$results
export TIRX_EXTRA_RO_MOUNTS="$(dirname "$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")"),$TIRX_PITHTRAIN_SRC,$VENV"
export TIRX_RL_RUNTIME=$(readlink -f "${TIRX_RL_RUNTIME:-workspace/runtime}")
export TIRX_HF_CHECKPOINT=$(readlink -f "${TIRX_HF_CHECKPOINT:-workspace/models/Qwen3.8-27B}")
exec bash setup/tirx-b200/rl/megatron_env.sh "$VENV/bin/python" setup/tirx-b200/rl/engine_weight_probe.py \
  "$results/engine-weight-probe.json" "${@:2}"
