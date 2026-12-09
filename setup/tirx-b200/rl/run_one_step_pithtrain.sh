#!/usr/bin/env bash
# The PithTrain arm of the single-update run: the same twenty fresh siblings, probability replay
# guard, one optimizer update, checkpoint and weight-version-2 probe as run_one_step.sh (Megatron).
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
# slime's rollout correction in the loss, exactly as run_one_step.sh: token TIS truncated at 2,
# token rejection outside [0.5, 2] and the 1e-4 sequence veto
# (examples/train_infer_mismatch_helper/mis.yaml), on the frozen trainer's own old log-probs,
# which SGLang's behavior log-probs would correct twice.
correction_args=(--use-tis
  --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp
  --custom-config-path examples/train_infer_mismatch_helper/mis.yaml)
# What the episodes are and how the engine serves them is a rollout-only run's (rollout_args.sh). The gate's TP8
# capture (cluster_pithtrain_contexts.sh) runs the same inference recipe.
source setup/tirx-b200/rl/rollout_args.sh 1
exec python setup/tirx-b200/rl/one_step_driver.py "${rollout_args[@]}" \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 \
  --load "$TIRX_PITHTRAIN_LOAD" --save "$TIRX_RL_OUTPUT/checkpoint" --save-interval 1 \
  --data-source-path examples.tirx_agent.one_step.OneGroupDataSource \
  --num-rollout 1 --micro-batch-size 1 \
  --advantage-estimator grpo --kl-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.2 \
  --loss-type policy_loss "${correction_args[@]}" --clip-grad 1.0 \
  --rollout-data-postprocess-path examples.tirx_agent.one_step.guard_frozen_batch_pithtrain \
  --custom-pithtrain-before-optimizer-step-hook-path examples.tirx_agent.one_step.guard_optimizer_step_pithtrain \
  --log-probs-chunk-size 128 \
  --eval-function-path slime.rollout.sglang_rollout.generate_rollout \
  --eval-config setup/tirx-b200/rl/weight-sync-eval.json --eval-interval 1 --skip-eval-before-train \
  "$@"
