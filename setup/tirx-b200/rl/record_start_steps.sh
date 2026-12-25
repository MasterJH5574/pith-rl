#!/usr/bin/env bash
# Record the check steps of the start kernels (default: all) for the executor that TIRX_ENROOT_CONFIG names, for runs with
# "check_reuse" (record_start_steps.py). Needs a CPU step of the allocation on the executor's node.
# No judge request. The records go to the shared runtime directory, the logs to workspace/start-steps/<job>.<step>/.
# usage: record_start_steps.sh [--parallel N] [VARIANT...]
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
output="$PWD/workspace/start-steps/$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt"' EXIT
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_SANDBOX_BACKEND=enroot
export TIRX_ENROOT_CONFIG=${TIRX_ENROOT_CONFIG:-"$PWD/workspace/runtime/tirx-enroot/validated/executor.json"}
workspace/runtime/controller-venv/bin/python setup/tirx-b200/rl/record_start_steps.py "$output" "$@"
