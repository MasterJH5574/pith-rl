#!/usr/bin/env bash
# A timing-only request against a full evaluation on the shared B200 judge (validate_start_timing.py): a CPU-only
# Slurm step with its own tunnel port; the kernels build on the judge host, so no executor is needed.
# Default: 40 short requests (4 tasks, 5 pairs), 30 s apart, none while rollouts wait. One task at a time: name it.
# The same OUTPUT continues where it stopped; --plan prints the requests and GPU seconds left and sends nothing.
# usage: validate_start_timing.sh OUTPUT [TASK or VARIANT...] [validate_start_timing.py options]
set -euo pipefail
: "${SLURM_JOB_ID:?Run in a Slurm step}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
workspace=${TIRX_WORKSPACE:-$PWD/workspace}
export TIRX_KCORAL_KEY=${TIRX_KCORAL_KEY:-$workspace/ssh/kcoral}
export TIRX_KCORAL_KNOWN_HOSTS=${TIRX_KCORAL_KNOWN_HOSTS:-$workspace/ssh/known_hosts}
# Not the rollouts' tunnel port (18901) nor the other validators' (18933).
export TIRX_KCORAL_PORT=${TIRX_KCORAL_PORT:-18973}
python=${TIRX_PYTHON:-$workspace/runtime/controller-venv/bin/python}
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh "$python" setup/tirx-b200/rl/validate_start_timing.py "$@"
