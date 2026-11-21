#!/usr/bin/env bash
# The asynchronous multi-step TIRx run on the PithTrain backend: TIRX_ASYNC_STEPS optimizer updates,
# each on TIRX_GROUPS_IN_FLIGHT (1 or 2) fresh groups of twenty siblings, on the two-node layout of
# run_one_step_pithtrain.sh (trainer on node 0, pp1 x cp8 dense ZeRO-3; one TP8 SGLang engine on
# node 1, fast recipe).
#
# slime's asynchronous mode, as parity/run-qwen3-30B-A3B-rl-pithtrain.sh sets it with ASYNC=1: the
# fully-async rollout worker generates the next group while the trainer steps, the trainer stays
# resident on GPUs of its own with expandable segments, and every new policy is broadcast into the
# engine over NCCL. Three settings differ from that script for TIRx agent episodes (the reasons are
# in examples/tirx_agent/async_steps.py, which the driver checks the launch against):
#   --flush-cache-interval 0      syncs pause in flight episodes in place (an aborted turn cannot resume)
#   --use-tis + mis.yaml          the alignment policy, not --use-rollout-logprobs (slime refuses both)
#   --sglang-server-concurrency 20 x G  one step's worth of requests: G groups in flight, at most G
#                                   finished groups queued, and --rollout-batch-size G, so each step
#                                   trains on G groups; a group trains at most G policies behind
#
# Every rollout passes the same alignment guard and optimizer audit as the one-step run, under
# steps/rollout-<id>/. A checkpoint is saved after the last update and, with TIRX_SAVE_EVERY=K, after
# every K-th; only the newest is kept (a node's /tmp holds one). The final weight-version probe
# requires version TIRX_ASYNC_STEPS + 1 on the engine.
#
# Environment: TIRX_ASYNC_STEPS (required), TIRX_GROUPS_IN_FLIGHT (1 or 2, default 1),
# TIRX_SAVE_EVERY (default: only the final save), TIRX_PROMPT_DATA (default
# setup/tirx-b200/rl/gemm.jsonl; tasks.jsonl alternates GEMM and attention).
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
: "${TIRX_RL_OUTPUT:?Provide a new persistent experiment directory}"
: "${TIRX_HF_CHECKPOINT:?Provide the verified exact checkpoint}"
: "${TIRX_PITHTRAIN_LOAD:?Provide the HF -> DCP step-0 root of the same checkpoint (it holds torch-dcp/)}"
steps=${TIRX_ASYNC_STEPS:?Set the number of asynchronous updates}
save_every=${TIRX_SAVE_EVERY:-$steps}
[[ $steps =~ ^[1-9][0-9]*$ && $save_every =~ ^[1-9][0-9]*$ && $save_every -le $steps ]] || {
  echo "Need 1 <= TIRX_SAVE_EVERY ($save_every) <= TIRX_ASYNC_STEPS ($steps)" >&2; exit 2; }
groups=${TIRX_GROUPS_IN_FLIGHT:-1}
[[ $groups =~ ^[12]$ ]] || { echo "TIRX_GROUPS_IN_FLIGHT ($groups) must be 1 or 2" >&2; exit 2; }
prompt_data=${TIRX_PROMPT_DATA:-setup/tirx-b200/rl/gemm.jsonl}
correction_args=(--use-tis
  --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp
  --custom-config-path examples/train_infer_mismatch_helper/mis.yaml)
async_args=(--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async
  --eval-function-path slime.rollout.sglang_rollout.generate_rollout
  --no-offload-train --train-env-vars '{"SLIME_ENABLE_EXPANDABLE_SEGMENTS":"1"}'
  --update-weight-transport nccl --flush-cache-interval 0 --sglang-server-concurrency $((20 * groups)))
exec python setup/tirx-b200/rl/one_step_driver.py \
  --train-backend pithtrain --pithtrain-config examples.tirx_agent.pithtrain_config.cfg \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 \
  --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8 --num-gpus-per-node 8 \
  --hf-checkpoint "$TIRX_HF_CHECKPOINT" --load "$TIRX_PITHTRAIN_LOAD" \
  --save "$TIRX_RL_OUTPUT/checkpoint" --save-interval "$save_every" \
  "${async_args[@]}" \
  --custom-generate-function-path examples.tirx_agent.generate.generate \
  --custom-reward-post-process-path examples.tirx_agent.training.post_process_rewards \
  --data-source-path examples.tirx_agent.one_step.BoundedGroupDataSource \
  --prompt-data "$prompt_data" --input-key prompt --metadata-key metadata \
  --num-rollout "$steps" --rollout-batch-size "$groups" --n-samples-per-prompt 20 --global-batch-size $((20 * groups)) \
  --micro-batch-size 1 --rollout-max-context-len 32768 --rollout-max-response-len 8192 \
  --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1 \
  --advantage-estimator grpo --kl-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.2 \
  --loss-type policy_loss "${correction_args[@]}" --clip-grad 1.0 \
  --rollout-data-postprocess-path examples.tirx_agent.one_step.guard_frozen_batch_pithtrain \
  --custom-pithtrain-before-optimizer-step-hook-path examples.tirx_agent.one_step.guard_optimizer_step_pithtrain \
  --log-probs-chunk-size 128 --sglang-mem-fraction-static 0.8 \
  --eval-config setup/tirx-b200/rl/weight-sync-eval.json --eval-interval "$steps" --skip-eval-before-train \
  "$@"
