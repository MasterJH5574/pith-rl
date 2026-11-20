#!/usr/bin/env bash
# CPU-only Slurm step: phase-timing diagnostic of the isolated B200 worker. Not grading.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
output=${1:?Unique output directory required}
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
python="$PWD/workspace/runtime/controller-venv/bin/python"
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)  # holds the kcoral request slots
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh "$python" setup/tirx-b200/rl/probe_worker_phases.py "$output" "${2:-8}"
