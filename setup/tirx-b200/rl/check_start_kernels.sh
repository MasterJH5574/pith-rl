#!/usr/bin/env bash
# Verify start kernels (default: all) through the CPU gate and the judge's correctness cases, when one is added
# and as a step of every release (check_start_kernels.py: one judge request per kernel). Needs a CPU step of the
# allocation on the executor's node, with TIRX_ENROOT_CONFIG naming the release's executor. Evidence and the
# records to commit: workspace/start-checks/<job>.<step>/ (correctness/<sha256>.json).
# usage: check_start_kernels.sh [--parallel N] [VARIANT...]
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
output="$PWD/workspace/start-checks/$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt"' EXIT
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)  # holds the kcoral request slots
export TIRX_SLOT_KIND=calibrate  # names these holds in the slot hold log
export TIRX_SANDBOX_BACKEND=enroot
export TIRX_ENROOT_CONFIG=${TIRX_ENROOT_CONFIG:-"$PWD/workspace/runtime/tirx-enroot/validated/executor.json"}
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh workspace/runtime/controller-venv/bin/python \
  setup/tirx-b200/rl/check_start_kernels.py "$output" "$@"
