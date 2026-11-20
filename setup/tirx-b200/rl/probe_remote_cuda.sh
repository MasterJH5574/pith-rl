#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)  # holds the kcoral request slots
output="$PWD/workspace/remote-cuda/$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
  uv run --no-project --python "$PWD/workspace/runtime/controller-venv/bin/python" \
  python setup/tirx-b200/rl/probe_remote_cuda.py "$output"
