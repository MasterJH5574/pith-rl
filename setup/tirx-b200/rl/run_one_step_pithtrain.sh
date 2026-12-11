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
: "${TIRX_HF_CHECKPOINT:?Provide the verified exact checkpoint}"
: "${TIRX_PITHTRAIN_LOAD:?Provide the HF -> DCP step-0 root of the same checkpoint (it holds torch-dcp/)}"
# slime's rollout correction in the loss, exactly as run_one_step.sh: token TIS truncated at 2,
# token rejection outside [0.5, 2] and the 1e-4 sequence veto
# (examples/train_infer_mismatch_helper/mis.yaml), on the frozen trainer's own old log-probs,
# which SGLang's behavior log-probs would correct twice.
correction_args=(--use-tis
  --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp
  --custom-config-path examples/train_infer_mismatch_helper/mis.yaml)
# The inference recipe (examples/tirx_agent/rollout_recipe.py): CUDA graphs, radix cache, regular
# kernels, one TP8 engine. slime holds a rollout slot for a whole episode, so the server concurrency
# times the engine count must cover all twenty siblings. The gate's TP8 capture
# (cluster_pithtrain_contexts.sh) runs the same recipe.
exec python setup/tirx-b200/rl/one_step_driver.py \
  --train-backend pithtrain --pithtrain-config examples.tirx_agent.pithtrain_config.cfg \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 \
  --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8 --num-gpus-per-node 8 \
  --hf-checkpoint "$TIRX_HF_CHECKPOINT" --load "$TIRX_PITHTRAIN_LOAD" \
  --save "$TIRX_RL_OUTPUT/checkpoint" --save-interval 1 \
  --rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async \
  --custom-generate-function-path examples.tirx_agent.generate.generate \
  --custom-reward-post-process-path examples.tirx_agent.training.post_process_rewards \
  --data-source-path examples.tirx_agent.one_step.OneGroupDataSource \
  --prompt-data setup/tirx-b200/rl/gemm.jsonl --input-key prompt --metadata-key metadata \
  --num-rollout 1 --rollout-batch-size 1 --n-samples-per-prompt 20 --global-batch-size 20 \
  --micro-batch-size 1 --rollout-max-context-len "${TIRX_MAX_CONTEXT_LEN:-32768}" --rollout-max-response-len "${TIRX_MAX_RESPONSE_LEN:-8192}" \
  --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1 \
  --advantage-estimator grpo --kl-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.2 \
  --loss-type policy_loss "${correction_args[@]}" --clip-grad 1.0 \
  --rollout-data-postprocess-path examples.tirx_agent.one_step.guard_frozen_batch_pithtrain \
  --custom-pithtrain-before-optimizer-step-hook-path examples.tirx_agent.one_step.guard_optimizer_step_pithtrain \
  --log-probs-chunk-size 128 \
  --sglang-server-concurrency 20 --sglang-mem-fraction-static 0.8 \
  --eval-function-path slime.rollout.sglang_rollout.generate_rollout \
  --eval-config setup/tirx-b200/rl/weight-sync-eval.json --eval-interval 1 --skip-eval-before-train \
  "$@"
