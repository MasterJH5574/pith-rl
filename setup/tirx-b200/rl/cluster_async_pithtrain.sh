#!/usr/bin/env bash
# The asynchronous multi-step PithTrain run (run_async_pithtrain.sh) on the two-node layout of the
# PithTrain one-step: one srun step with --nodes=2 --ntasks-per-node=1 --gres=gpu:8, both tasks
# running this script. cluster_one_step_pithtrain.sh does everything else unchanged: verification,
# the node-local task rootfs, node-local outputs with copy-back to
# workspace/async-pithtrain/<job>.<step>, the judge liveness probe and the two-node Ray cluster.
#
# Environment: TIRX_ASYNC_STEPS (required), TIRX_SAVE_EVERY, TIRX_PROMPT_DATA (run_async_pithtrain.sh).
# usage: cluster_async_pithtrain.sh <passed PithTrain broad-replay result.json> <step-0 DCP root>
set -euo pipefail
[[ ${TIRX_ASYNC_STEPS:-} =~ ^[1-9][0-9]*$ ]] || { echo 'Set TIRX_ASYNC_STEPS to the number of updates' >&2; exit 2; }
export TIRX_RUN_SCRIPT=run_async_pithtrain.sh TIRX_RESULTS_ROOT=workspace/async-pithtrain
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/cluster_one_step_pithtrain.sh" "$@"
