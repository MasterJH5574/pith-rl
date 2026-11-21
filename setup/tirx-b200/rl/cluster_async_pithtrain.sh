#!/usr/bin/env bash
# The asynchronous multi-step PithTrain run (run_async_pithtrain.sh) on the two-node layout of the
# PithTrain one-step: one srun step with --nodes=2 --ntasks-per-node=1 --gres=gpu:8, both tasks
# running this script. cluster_one_step_pithtrain.sh does everything else unchanged: verification,
# the node-local task rootfs, node-local outputs with copy-back to
# workspace/async-pithtrain/<job>.<step>, the judge liveness probe and the two-node Ray cluster.
#
# With two groups in flight (TIRX_GROUPS_IN_FLIGHT=2) 40 episodes run at once, more tool sandboxes
# than node 0 holds, so sandboxes spread over both nodes: TIRX_SANDBOX_SLOTS defaults to 24,24
# (24,0 with one group, node 0 only, as before).
#
# Environment: TIRX_ASYNC_STEPS (required), TIRX_GROUPS_IN_FLIGHT (1 or 2, default 1),
# TIRX_SANDBOX_SLOTS, TIRX_SAVE_EVERY, TIRX_PROMPT_DATA (run_async_pithtrain.sh).
# usage: cluster_async_pithtrain.sh <passed PithTrain broad-replay result.json> <step-0 DCP root>
set -euo pipefail
[[ ${TIRX_ASYNC_STEPS:-} =~ ^[1-9][0-9]*$ ]] || { echo 'Set TIRX_ASYNC_STEPS to the number of updates' >&2; exit 2; }
groups=${TIRX_GROUPS_IN_FLIGHT:-1}
[[ $groups =~ ^[12]$ ]] || { echo "TIRX_GROUPS_IN_FLIGHT ($groups) must be 1 or 2" >&2; exit 2; }
export TIRX_GROUPS_IN_FLIGHT=$groups
if [[ -z ${TIRX_SANDBOX_SLOTS:-} ]]; then
  if (( groups > 1 )); then export TIRX_SANDBOX_SLOTS=24,24; else export TIRX_SANDBOX_SLOTS=24,0; fi
fi
export TIRX_RUN_SCRIPT=run_async_pithtrain.sh TIRX_RESULTS_ROOT=workspace/async-pithtrain
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/cluster_one_step_pithtrain.sh" "$@"
