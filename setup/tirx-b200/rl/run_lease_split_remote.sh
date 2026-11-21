#!/usr/bin/env bash
# Validate the split judge measure on the real B200 judge (G1, G3, two G5 cases of
# validate_lease_split.py --remote). CPU-only step; it shares our kcoral slot cap with any running
# RL job (TIRX_RL_RUNTIME), so it waits its turn and sends about 22 small requests in total.
#
#   env -u SLURM_OVERLAP srun --jobid=$ALLOC --partition=lowprio --exact --nodes=1 --ntasks=1 \
#     --nodelist=$NODE --cpus-per-task=4 --cpu-bind=cores --gres=none --mem=16G --time=120 \
#     --job-name=pith-rl/lease-split-remote bash setup/tirx-b200/rl/run_lease_split_remote.sh
#
# NODE holds the validated Enroot executor's rootfs, where our reference GEMM build runs.
# LEASE_SPLIT_ARGS adds arguments (e.g. "--requests 8"; default 9 per path).
# Evidence: node-local /tmp, published to workspace/lease-split/remote-<job>.<step>.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
final="$PWD/workspace/lease-split/remote-$SLURM_JOB_ID.$SLURM_STEP_ID"
output="/tmp/pith-rl-lease-split-remote-$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/run.log") 2>&1
publish() {
  local code=$?
  set +e
  printf 'exit_code=%s\n' "$code" > "$output/exit-status.txt"
  for attempt in $(seq 1 30); do
    mkdir -p "$final" && cp -r "$output/." "$final/" && break
    echo "publish attempt $attempt failed; retrying in 60 s" >&2; sleep 60
  done
  echo "evidence: $final (node-local copy: $(hostname):$output)"
}
trap publish EXIT
export TIRX_SANDBOX_BACKEND=enroot
export TIRX_ENROOT_CONFIG=${TIRX_ENROOT_CONFIG:-"$PWD/workspace/runtime/tirx-enroot/validated/executor.json"}
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)  # holds the kcoral request slots
# shellcheck disable=SC2016,SC2086
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
  uv run --no-project --python "$PWD/workspace/runtime/controller-venv/bin/python" \
  bash -c 'python setup/tirx-b200/rl/validate_lease_split.py "$1/validation" --remote --url "$TIRX_KCORAL_URL" ${LEASE_SPLIT_ARGS:-}' _ "$output"
