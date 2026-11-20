#!/usr/bin/env bash
# Trusted CPU-only bridge probe; no inference or training.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export TIRX_CONTAINER_ENGINE=enroot TIRX_TRAINING_SLURM=1
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
export NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES=
output="workspace/runtime/slurm-bridge-$SLURM_JOB_ID-$SLURM_STEP_ID"
mkdir -p "$output"
export TIRX_BRIDGE_OUTPUT="$PWD/$output"
exec > "$output/run.log" 2>&1
bash setup/tirx-b200/rl/megatron_env.sh bash -c '
  set -euo pipefail
  id
  srun --version
  srun --jobid="$SLURM_JOB_ID" --partition=lowprio --overlap --exact \
    --nodes=1 --ntasks=1 --cpus-per-task=1 --cpu-bind=cores --gres=none \
    --mem=1G --time=2:00 --job-name=pith-rl/tirx-slurm-bridge hostname
'
# The controller uses image Python; the adapter launches host Python in its
# dedicated Slurm step, just as the rollout path will.
bash setup/tirx-b200/rl/megatron_env.sh python "$PWD/setup/tirx-b200/rl/probe_training_rollout.py"
touch "$output/SUCCESS"
