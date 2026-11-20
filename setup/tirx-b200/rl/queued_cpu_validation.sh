#!/usr/bin/env bash
# Run as a CPU-only step within a user-authorized Slurm array.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
: "${SLURM_JOB_ID:?Requires a Slurm step}"
output="workspace/runtime/tirx-enroot/queued-$SLURM_JOB_ID-$SLURM_STEP_ID"
mkdir -p "$output"
printf 'Validation log: %s/%s/run.log\n' "$PWD" "$output"
exec > >(tee "$output/run.log") 2>&1
trap 'result=$?; printf "exit_code=%s\n" "$result" > "$output/exit-status.txt"; exit "$result"' EXIT
command -v uv
python="$PWD/workspace/runtime/controller-venv/bin/python"
uv run --no-project --python "$python" python -m unittest \
  examples.tirx_agent.test_core examples.tirx_agent.test_environment \
  examples.tirx_agent.test_performance_reward -v
uv run --no-project --python "$python" python tests/test_tirx_training.py
export TIRX_REUSE_BUILT_IMAGE=0
if cmp -s workspace/runtime/tirx-enroot/tirx-base.stable010-ready \
          workspace/runtime/tirx-enroot/tirx-base.sqsh.sha256; then
  export TIRX_REUSE_BUILT_IMAGE=1
fi
bash setup/tirx-b200/rl/prepare_and_validate_tirx.sh
touch "$output/SUCCESS"
