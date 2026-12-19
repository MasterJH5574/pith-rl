#!/usr/bin/env bash
# B200 reference-time calibration of one registry task through the kcoral judge
# (calibrate_registry_task.py: nine evaluations of rl/controls/<task>.py, CPU gate and our build
# first). Needs the promoted Enroot executor that carries the task, a CPU step of the allocation
# on the executor's node, and nine judge requests. Evidence:
# workspace/harness-timing/<job>.<step>-<task>/ (result.json, harness-calibration-entry.json).
# usage: calibrate_registry_task.sh TASK [--shape LABEL] [--kernel PATH] [--negative PATH] [--reference control|baseline]
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
task=${1:?task}; shift
output="$PWD/workspace/harness-timing/$SLURM_JOB_ID.$SLURM_STEP_ID-$task"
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
  setup/tirx-b200/rl/calibrate_registry_task.py "$output" "$task" "$@"
