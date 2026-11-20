#!/usr/bin/env bash
# CPU-only cluster controller; numerical work goes to the existing B200 judge.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
output="$PWD/workspace/runtime/remote-validation-$SLURM_JOB_ID-$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/run.log") 2>&1
export TIRX_SANDBOX_BACKEND=enroot
export TIRX_ENROOT_CONFIG=${TIRX_ENROOT_CONFIG:-"$PWD/workspace/runtime/tirx-enroot/validated/executor.json"}
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)  # holds the kcoral request slots
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
  uv run --no-project --python "$PWD/workspace/runtime/controller-venv/bin/python" \
  python setup/tirx-b200/rl/validate_remote_evaluator.py "$output"
touch "$output/SUCCESS"
