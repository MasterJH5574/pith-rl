#!/usr/bin/env bash
# Grade start kernels once through the kcoral judge, for start-kernel episodes to reuse
# (grade_start_kernel.py: four judge requests per variant, CPU gate and our build first). Needs a CPU step
# of the allocation on the executor's node, with TIRX_ENROOT_CONFIG naming the executor the episodes will
# run on. Evidence and the files to commit: workspace/start-graded/<job>.<step>/ (graded/<sha256>.json).
# usage: grade_start_kernel.sh VARIANT...
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
: "${1:?variant}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
output="$PWD/workspace/start-graded/$SLURM_JOB_ID.$SLURM_STEP_ID"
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
  setup/tirx-b200/rl/grade_start_kernel.py "$output" "$@"
