#!/usr/bin/env bash
# Staged against unstaged measure on the shared B200 judge (validate_staged_measure.py): a CPU-only
# Slurm step with its own tunnel port; the kernels build on the judge host, so no executor is needed.
# The request budget, the gap between requests and the pause while rollouts wait are the script's.
# usage: validate_staged_measure.sh OUTPUT PLAN.json [validate_staged_measure.py options]
set -euo pipefail
: "${SLURM_JOB_ID:?Run in a Slurm step}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
workspace=${TIRX_WORKSPACE:-$PWD/workspace}
export TIRX_KCORAL_KEY=${TIRX_KCORAL_KEY:-$workspace/ssh/kcoral}
export TIRX_KCORAL_KNOWN_HOSTS=${TIRX_KCORAL_KNOWN_HOSTS:-$workspace/ssh/known_hosts}
# Not the rollouts' tunnel port (18901) nor the other validators' (18933).
export TIRX_KCORAL_PORT=${TIRX_KCORAL_PORT:-18971}
python=${TIRX_PYTHON:-$workspace/runtime/controller-venv/bin/python}
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh "$python" setup/tirx-b200/rl/validate_staged_measure.py "$@"
