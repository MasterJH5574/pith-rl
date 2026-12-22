#!/usr/bin/env bash
# The asynchronous multi-step PithTrain run (run_async_pithtrain.sh) on the two-node layout of the
# PithTrain one-step: one srun step with --nodes=2 --ntasks-per-node=1 --gres=gpu:8, both tasks
# running this script. cluster_one_step_pithtrain.sh does everything else unchanged: verification,
# the node-local task rootfs, node-local outputs with copy-back to
# workspace/async-pithtrain/<job>.<step>, the judge liveness probe and the two-node Ray cluster.
#
# With two groups in flight (TIRX_GROUPS_IN_FLIGHT=2) 40 episodes run at once, more tool sandboxes
# than node 0 holds, so sandboxes spread over both nodes: TIRX_SANDBOX_SLOTS defaults to 24,24
# (24,0 with one group, node 0 only, as before). Either way a node holds twenty tool sandboxes, 640 GB at
# the default 32 GB and 704 GB with the two CPU gates every node must have room for, but a GPU step of
# 1,200 GB leaves 412 GB: the launch is refused unless the config sets "sandbox_memory" to at most
# "17g" or the step has at most 908 GB (cluster_one_step_pithtrain.sh, sandbox_memory.py).
#
# A preemptible run keeps its checkpoint off the node: TIRX_CHECKPOINT_ROOT names a durable
# directory on shared storage (one committed checkpoint, about 300 GB, two while a save commits),
# and TIRX_RESUME=1 continues from its commit, or starts from the step-0 root if it has none yet.
#
# Environment: TIRX_ASYNC_STEPS (required), TIRX_GROUPS_IN_FLIGHT (1 or 2, default 1),
# TIRX_SANDBOX_SLOTS, TIRX_SAVE_EVERY, TIRX_PROMPT_DATA, TIRX_CHECKPOINT_ROOT, TIRX_RESUME
# (run_async_pithtrain.sh).
# usage: cluster_async_pithtrain.sh <passed PithTrain broad-replay result.json> <step-0 DCP root>
set -euo pipefail
[[ ${TIRX_ASYNC_STEPS:-} =~ ^[1-9][0-9]*$ ]] || { echo 'Set TIRX_ASYNC_STEPS to the number of updates' >&2; exit 2; }
groups=${TIRX_GROUPS_IN_FLIGHT:-1}
[[ $groups =~ ^[12]$ ]] || { echo "TIRX_GROUPS_IN_FLIGHT ($groups) must be 1 or 2" >&2; exit 2; }
export TIRX_GROUPS_IN_FLIGHT=$groups
if [[ -n ${TIRX_CHECKPOINT_ROOT:-} ]]; then
  # The real path, which the containers mount and slime compares --load with --save by; it must
  # lie on the shared Weka storage both nodes see.
  # A relative root would resolve against whatever directory the wrapper runs from.
  root=$(readlink -m -- "$TIRX_CHECKPOINT_ROOT")
  [[ $TIRX_CHECKPOINT_ROOT == /* && $root == /mnt/weka/?* ]] || {
    echo "TIRX_CHECKPOINT_ROOT ($TIRX_CHECKPOINT_ROOT -> $root) must be on shared storage under /mnt/weka/" >&2
    exit 2; }
  export TIRX_CHECKPOINT_ROOT=$root
fi
[[ ${TIRX_RESUME:-0} == 0 || ( ${TIRX_RESUME} == 1 && -n ${TIRX_CHECKPOINT_ROOT:-} ) ]] || {
  echo 'TIRX_RESUME=1 needs TIRX_CHECKPOINT_ROOT' >&2; exit 2; }
if [[ -z ${TIRX_SANDBOX_SLOTS:-} ]]; then
  if (( groups > 1 )); then export TIRX_SANDBOX_SLOTS=24,24; else export TIRX_SANDBOX_SLOTS=24,0; fi
fi
export TIRX_RUN_SCRIPT=run_async_pithtrain.sh TIRX_RESULTS_ROOT=workspace/async-pithtrain
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/cluster_one_step_pithtrain.sh" "$@"
