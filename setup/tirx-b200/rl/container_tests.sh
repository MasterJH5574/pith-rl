#!/usr/bin/env bash
# Run pytest inside the training container, for tests that need a GPU or the container's libraries
# (tests/test_pithtrain_tis.py: PithTrain's kernels read the device when they are imported). In a Slurm step with
# --gres=gpu:1. The checkout may be a plain copy: without a workspace link, name TIRX_RL_RUNTIME and
# TIRX_HF_CHECKPOINT. TIRX_PITHTRAIN_VENV and TIRX_PITHTRAIN_SRC as in launch_env.sh.
# usage: container_tests.sh <pytest arguments>
set -euo pipefail
: "${SLURM_JOB_ID:?Run in a Slurm step}" "${CUDA_VISIBLE_DEVICES:?Ask for a GPU}"
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
VENV=$(readlink -f "${TIRX_PITHTRAIN_VENV:-.venv-pithtrain}")
export TIRX_PITHTRAIN_SRC=${TIRX_PITHTRAIN_SRC:-$(python3 -c "import json;print(json.load(open('$VENV/environment-versions.json'))['pithtrain_dir'])")}
export TIRX_EXTRA_RO_MOUNTS="$(dirname "$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")"),$TIRX_PITHTRAIN_SRC,$VENV"
export TIRX_RL_RUNTIME=$(readlink -f "${TIRX_RL_RUNTIME:-workspace/runtime}")
export TIRX_HF_CHECKPOINT=$(readlink -f "${TIRX_HF_CHECKPOINT:-workspace/models/Qwen3.8-27B}")
export TIRX_CONTAINER_ENGINE=enroot
exec bash setup/tirx-b200/rl/megatron_env.sh "$VENV/bin/python" -m pytest -q -p no:cacheprovider "$@"
