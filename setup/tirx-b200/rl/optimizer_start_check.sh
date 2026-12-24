#!/usr/bin/env bash
# One update on the starting checkpoint, saved and loaded back on eight GPUs: optimizer_start_check.py, then
# check_saved_checkpoint.py. In a Slurm step with --gres=gpu:8. The checkpoint (about 325 GB) goes to SCRATCH, an
# existing folder on the node that the caller deletes; the two reports go to RESULTS. The environment is as for
# container_tests.sh, with TIRX_RL_CONFIG.
# usage: optimizer_start_check.sh <step-0 DCP root> <SCRATCH> <RESULTS>
set -euo pipefail
: "${SLURM_JOB_ID:?Run in a Slurm step}" "${CUDA_VISIBLE_DEVICES:?Ask for eight GPUs}" "${TIRX_RL_CONFIG:?}"
export PATH="$HOME/.local/bin:$PATH"
step0=$(readlink -f "$1") scratch=$(readlink -f "$2") results=$(readlink -f "$3")
free=$(df --output=avail -BG "$scratch" | tail -1 | tr -dc 0-9)
(( free >= 400 )) || { echo "$scratch has ${free} GB free, the checkpoint needs 325" >&2; exit 2; }
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
VENV=$(readlink -f "${TIRX_PITHTRAIN_VENV:?}")
export TIRX_PITHTRAIN_SRC=${TIRX_PITHTRAIN_SRC:?} TIRX_RL_CONFIG=$(readlink -f "$TIRX_RL_CONFIG")
export TIRX_EXTRA_RO_MOUNTS="$(dirname "$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")"),$TIRX_PITHTRAIN_SRC,$VENV,$step0,$(dirname "$TIRX_RL_CONFIG")"
export TIRX_RL_RUNTIME=$(readlink -f "${TIRX_RL_RUNTIME:-workspace/runtime}")
export TIRX_HF_CHECKPOINT=$(readlink -f "${TIRX_HF_CHECKPOINT:-workspace/models/Qwen3.8-27B}")
export TIRX_CONTAINER_ENGINE=enroot TIRX_EXTRA_RW_MOUNT=$results TIRX_RUN_LOCAL=$scratch
run() { bash setup/tirx-b200/rl/megatron_env.sh "$VENV/bin/torchrun" --standalone --nproc-per-node=8 "$@"; }
run setup/tirx-b200/rl/optimizer_start_check.py --step0 "$step0" --checkpoint "$scratch/checkpoint" \
  --driver-result "$results/driver-result.json" --output "$results/optimizer-start.json"
run setup/tirx-b200/rl/check_saved_checkpoint.py --checkpoint "$scratch/checkpoint" --step0 "$step0" \
  --driver-result "$results/driver-result.json" --output "$results/checkpoint-verification.json"
