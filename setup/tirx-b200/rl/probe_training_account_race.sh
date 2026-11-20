#!/usr/bin/env bash
# CPU-only regression: a second Enroot start must not replace a live bridge's accounts.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH" TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
export TIRX_BRIDGE_OUTPUT="$PWD/workspace/account-race/$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$TIRX_BRIDGE_OUTPUT"
TIRX_TRAINING_SLURM=1 bash setup/tirx-b200/rl/megatron_env.sh bash -c '
  set -euo pipefail
  getent passwd slurm
  touch "$TIRX_BRIDGE_OUTPUT/ready"
  for attempt in $(seq 1 100); do
    getent passwd slurm >/dev/null || { echo "Lost Slurm account at check $attempt"; exit 1; }
    sleep 0.2
  done
  timeout 45 srun --jobid="$SLURM_JOB_ID" --partition=lowprio --overlap --exact --nodes=1 \
    --ntasks=1 --cpus-per-task=1 --cpu-bind=cores --gres=none --mem=1G --time=2:00 \
    --job-name=pith-rl/tirx-account-race-worker hostname
' > "$TIRX_BRIDGE_OUTPUT/bridge.log" 2>&1 &
bridge=$!
trap 'kill "$bridge" 2>/dev/null || true' EXIT
for attempt in $(seq 1 60); do
  [[ ! -e "$TIRX_BRIDGE_OUTPUT/ready" ]] || break
  kill -0 "$bridge" || { cat "$TIRX_BRIDGE_OUTPUT/bridge.log"; exit 1; }
  sleep 0.5
done
[[ -e "$TIRX_BRIDGE_OUTPUT/ready" ]]
# Give the second launch a distinct per-step runtime directory, as concurrent
# real Slurm jobs do; only the extracted image cache is intentionally shared.
SLURM_STEP_ID="${SLURM_STEP_ID}-second" TIRX_TRAINING_SLURM=0 \
  bash setup/tirx-b200/rl/megatron_env.sh true > "$TIRX_BRIDGE_OUTPUT/second.log" 2>&1
code=0
wait "$bridge" || code=$?
cat "$TIRX_BRIDGE_OUTPUT/bridge.log"
trap - EXIT
exit "$code"
