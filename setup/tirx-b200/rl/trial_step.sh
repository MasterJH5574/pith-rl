#!/usr/bin/env bash
# One attempt of a short training trial, on each of the two nodes of its step (launch_trial.py starts it): the
# asynchronous run through the shared launch (cluster_async_pithtrain.sh), with what a trial adds around it.
#   - Node-local copies of the executor, the task runtime and the RL config, where the containers see them.
#   - One full checkpoint after the last update, on the trainer node's /tmp only. It is loaded back on the trainer's
#     GPUs (check_saved_checkpoint.py), hashed and deleted. Nothing is written to shared storage but the results.
#   - A heartbeat of each node every minute in <results>/heartbeat/, for watch_trial.py.
#   - Every name, port and folder carries the job and the step; at exit the step removes only its own.
# Preemption: Slurm allows 30 s after SIGTERM, enough for the logs and records but not for a checkpoint. A trial does
# not resume: start it again as a new step, which is a new W&B run. A batch that fails the alignment check does not end
# it at once: see examples/tirx_agent/alignment_hold.py. The weights of a run that stops there stay on the node.
#
# Environment: TRIAL_ARM_DIR (executor.json and task-runtime.json), TRIAL_CONFIG (the RL config), TRIAL_NAME, and
# those of cluster_async_pithtrain.sh.
# usage: trial_step.sh <replay evidence> <step-0 DCP root>
set -uo pipefail
: "${SLURM_JOB_ID:?Run in a Slurm step}" "${SLURM_STEP_ID:?}" "${TRIAL_ARM_DIR:?}" "${TRIAL_CONFIG:?}" "${TRIAL_NAME:?}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
id=$SLURM_JOB_ID.$SLURM_STEP_ID node=${SLURM_NODEID:?}
run_local=/tmp/tirx-run-$id
results=$PWD/workspace/async-pithtrain/$id
echo "[trial $id] node $node is $(hostname), $(date -u +%FT%TZ)"
[[ ! -e $run_local ]] || { echo "$run_local exists already" >&2; exit 2; }
if [[ $node == 0 && ${TIRX_DRY_RUN:-0} != 1 ]]; then
  free=$(df --output=avail -BG /tmp | tail -n 1 | tr -dc 0-9)
  (( free >= 400 )) || { echo "/tmp has $free GB free; the checkpoint takes 301 GB" >&2; exit 2; }
fi

child= heartbeat=
cleanup() {
  local status=$? path
  trap '' TERM INT
  [[ -z $child ]] || { kill -TERM "$child" 2>/dev/null; wait "$child" 2>/dev/null; }
  [[ -z $heartbeat ]] || { kill "$heartbeat" 2>/dev/null; wait "$heartbeat" 2>/dev/null; }
  # The weights saved for a batch that failed the alignment check stay (examples/tirx_agent/alignment_hold.py).
  local kept=
  if [[ -e $run_local/output/keep-checkpoint ]]; then kept=1; else rm -rf -- "$run_local/output/checkpoint"; fi
  # Unpublished results (shared storage full) stay on the node; launch_trial.py names them.
  local log=console.log
  [[ $node == 0 ]] || log=worker-node$node.log
  if [[ ! -e $run_local/output/$log || -e $results/$log ]]; then
    for path in "$run_local" "/tmp/pith-rl-tirx-enroot-$SLURM_JOB_ID-$SLURM_STEP_ID" \
        "/tmp/pith-rl-numsim-layer-$UID-$SLURM_JOB_ID-$SLURM_STEP_ID" \
        "/tmp/pith-rl-tirx-enroot-$UID-$SLURM_JOB_ID/training-etc-$SLURM_STEP_ID".*; do
      [[ -e $path ]] || continue
      if [[ -n $kept && $path == "$run_local" ]]; then
        find "$path" "$path/output" -mindepth 1 -maxdepth 1 ! -path "$path/output" ! -path "$path/output/checkpoint" \
          ! -path "$path/output/keep-checkpoint" -exec chmod -R u+w {} + -exec rm -rf {} + 2>/dev/null
        echo "[trial $id] KEPT the weights in $(hostname):$path/output/checkpoint: copy them, then delete $path"
        continue
      fi
      chmod -R u+w -- "$path" 2>/dev/null
      rm -rf -- "$path" && echo "[trial $id] removed $(hostname):$path"
    done
  else
    echo "[trial $id] results not published; kept $(hostname):$run_local/output" >&2
  fi
  echo "$status" > "$results/exit-node$node"  # after the results: watch_trial.py reads them then
  echo "[trial $id] node $node exit $status $(date -u +%FT%TZ)"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

mkdir -p "$run_local/source" "$results/heartbeat"
cp "$TRIAL_ARM_DIR/executor.json" "$TRIAL_ARM_DIR/task-runtime.json" "$run_local/source/" || exit 2
cp "$TRIAL_CONFIG" "$run_local/source/config.json" || exit 2
export TIRX_SOURCE_EXECUTOR=$run_local/source/executor.json TIRX_RL_CONFIG=$run_local/source/config.json
export TIRX_VERIFY_CHECKPOINT=1 TIRX_WANDB_NAME=$TRIAL_NAME-$id
export TIRX_KCORAL_PORT=$((21000 + (10#${SLURM_JOB_ID//[!0-9]/} + SLURM_STEP_ID) % 1000))
unset TIRX_CHECKPOINT_ROOT TIRX_RESUME TIRX_KEEP_NODE_CHECKPOINT
if [[ ${TIRX_DRY_RUN:-0} == 1 ]]; then
  export CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void
fi
python3 setup/tirx-b200/rl/run_heartbeat.py "$run_local" "$results/heartbeat/node$node.json" &
heartbeat=$!
bash setup/tirx-b200/rl/cluster_async_pithtrain.sh "$@" &
child=$!
wait "$child"
status=$?
child=
exit "$status"
