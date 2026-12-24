#!/usr/bin/env bash
# The PithTrain arm of the single-update run: the same twenty fresh siblings, probability replay
# guard, one optimizer update, checkpoint and weight-version-2 probe.
#
# Layout (two nodes): the trainer on all eight GPUs of the first node (pp1 x cp8, FSDP over the
# eight ranks, the full dense model sharded by PithTrain's 27B recipe; examples/tirx_agent/pithtrain_config.py)
# and one TP8 SGLang engine on all eight GPUs of the second node. Data parallelism is 1, so all twenty
# siblings pass through the one cp group, one sample per micro-batch.
#
# Runs in the PithTrain backend environment (build_pithtrain.sh: torch 2.15 + SGLang 0.5.20 +
# PithTrain + slime) inside the Megatron image, in a Ray cluster spanning both nodes
# (cluster_one_step_pithtrain.sh starts it and sets TIRX_RAY_ADDRESS).
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
: "${TIRX_RL_OUTPUT:?Provide a new persistent experiment directory}"
: "${TIRX_PITHTRAIN_LOAD:?Provide the HF -> DCP step-0 root of the same checkpoint (it holds torch-dcp/)}"
# What the episodes are and how the engine serves them is a rollout-only run's (rollout_args.sh). The gate's TP8
# capture (cluster_pithtrain_contexts.sh) runs the same inference recipe.
source setup/tirx-b200/rl/rollout_args.sh 1
source setup/tirx-b200/rl/training_args.sh
exec python setup/tirx-b200/rl/one_step_driver.py "${rollout_args[@]}" "${training_args[@]}" \
  --load "$TIRX_PITHTRAIN_LOAD" --save "$TIRX_RL_OUTPUT/checkpoint" --save-interval 1 \
  --data-source-path examples.tirx_agent.one_step.OneGroupDataSource \
  --num-rollout 1 --eval-interval 1 \
  "$@"
