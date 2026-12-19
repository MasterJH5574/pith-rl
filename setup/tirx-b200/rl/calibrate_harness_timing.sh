#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
task=${1:-gemm}
original=workspace/terminal-timing/2555920.59
if [[ $task == attention ]]; then original=workspace/runtime/remote-validation-2555920-28; fi
output="$PWD/workspace/harness-timing/$SLURM_JOB_ID.$SLURM_STEP_ID-$task"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt"' EXIT
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)  # holds the kcoral request slots
export TIRX_SLOT_KIND=calibrate  # names these holds in the slot hold log
# The evaluator builds each kernel in a promoted Enroot sandbox before its judge request.
export TIRX_SANDBOX_BACKEND=enroot
export TIRX_ENROOT_CONFIG=${TIRX_ENROOT_CONFIG:-"$PWD/workspace/runtime/tirx-enroot/validated/executor.json"}
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh workspace/runtime/controller-venv/bin/python setup/tirx-b200/rl/calibrate_harness_timing.py "$original" "$output" "$task"
