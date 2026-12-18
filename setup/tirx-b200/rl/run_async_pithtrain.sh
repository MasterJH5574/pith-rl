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
# every K-th; only the newest is kept. The final weight-version probe requires version
# TIRX_ASYNC_STEPS + 1 on the engine.
#
# A save never waits for the groups in flight (--save-without-drain): it records every group not yet
# trained on as unconsumed prompts, and a restore regenerates them.
#
# Checkpoints go to the node's /tmp ($TIRX_RL_OUTPUT/checkpoint), or with TIRX_CHECKPOINT_ROOT to
# that durable directory (--commit-checkpoints): each save publishes checkpoint-commit.json naming
# its model and rollout files, and only then deletes the previous save, so a preempted run always
# has one committed checkpoint (two exist for a moment: about 600 GB at 27B). TIRX_RESUME=1
# continues from that commit when there is one (model, optimizer, scheduler, each rank's CUDA RNG
# state but not the CPU, Python or numpy generators, the data cursor and the unconsumed groups; the
# engines receive the restored policy as version step + 1 at startup), else starts from
# TIRX_PITHTRAIN_LOAD. Either way the run trains TIRX_ASYNC_STEPS updates in total. The batch shape
# (groups in flight, TIRX_SAVE_EVERY) must match the commit's.
#
# Environment: TIRX_ASYNC_STEPS (required), TIRX_GROUPS_IN_FLIGHT (1 or 2, default 1),
# TIRX_SAVE_EVERY (default: every update with TIRX_CHECKPOINT_ROOT, else only the final save),
# TIRX_PROMPT_DATA (default
# setup/tirx-b200/rl/gemm.jsonl; tasks.jsonl alternates GEMM and attention), TIRX_CHECKPOINT_ROOT,
# TIRX_RESUME (0 or 1, requires TIRX_CHECKPOINT_ROOT).
# W&B: TIRX_WANDB_NAME / TIRX_WANDB_OFFLINE (wandb_args.sh; off without a name).
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
: "${TIRX_RL_OUTPUT:?Provide a new persistent experiment directory}"
: "${TIRX_HF_CHECKPOINT:?Provide the verified exact checkpoint}"
: "${TIRX_PITHTRAIN_LOAD:?Provide the HF -> DCP step-0 root of the same checkpoint (it holds torch-dcp/)}"
steps=${TIRX_ASYNC_STEPS:?Set the number of asynchronous updates}
# With a durable root every update saves by default, so a preemption loses at most one step.
default_save_every=$steps
[[ -z ${TIRX_CHECKPOINT_ROOT:-} ]] || default_save_every=1
save_every=${TIRX_SAVE_EVERY:-$default_save_every}
[[ $steps =~ ^[1-9][0-9]*$ && $save_every =~ ^[1-9][0-9]*$ && $save_every -le $steps ]] || {
  echo "Need 1 <= TIRX_SAVE_EVERY ($save_every) <= TIRX_ASYNC_STEPS ($steps)" >&2; exit 2; }
groups=${TIRX_GROUPS_IN_FLIGHT:-1}
[[ $groups =~ ^[12]$ ]] || { echo "TIRX_GROUPS_IN_FLIGHT ($groups) must be 1 or 2" >&2; exit 2; }
prompt_data=${TIRX_PROMPT_DATA:-setup/tirx-b200/rl/gemm.jsonl}
load=$TIRX_PITHTRAIN_LOAD save=$TIRX_RL_OUTPUT/checkpoint checkpoint_args=()
if [[ -n ${TIRX_CHECKPOINT_ROOT:-} ]]; then
  save=$TIRX_CHECKPOINT_ROOT checkpoint_args=(--commit-checkpoints)
  if [[ ${TIRX_RESUME:-0} == 1 && -e $save/checkpoint-commit.json ]]; then
    load=$save
    echo "Resuming from the checkpoint committed under $save"
  elif [[ ${TIRX_RESUME:-0} == 1 ]]; then
    echo "No checkpoint committed under $save yet; starting from $load"
  fi
elif [[ ${TIRX_RESUME:-0} != 0 ]]; then
  echo 'TIRX_RESUME needs the durable TIRX_CHECKPOINT_ROOT' >&2; exit 2
fi
source setup/tirx-b200/rl/wandb_args.sh
correction_args=(--use-tis
  --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp
  --custom-config-path examples/train_infer_mismatch_helper/mis.yaml)
async_args=(--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async
  --eval-function-path slime.rollout.sglang_rollout.generate_rollout
  --no-offload-train --train-env-vars '{"SLIME_ENABLE_EXPANDABLE_SEGMENTS":"1"}'
  --update-weight-transport nccl --flush-cache-interval 0 --sglang-server-concurrency $((20 * groups))
  --save-without-drain)
exec python setup/tirx-b200/rl/one_step_driver.py \
  --train-backend pithtrain --pithtrain-config examples.tirx_agent.pithtrain_config.cfg \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 \
  --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8 --num-gpus-per-node 8 \
  --hf-checkpoint "$TIRX_HF_CHECKPOINT" --load "$load" \
  --save "$save" --save-interval "$save_every" "${checkpoint_args[@]}" \
  "${async_args[@]}" \
  --custom-generate-function-path examples.tirx_agent.generate.generate \
  --custom-reward-post-process-path examples.tirx_agent.training.post_process_rewards \
  --custom-rollout-log-function-path examples.tirx_agent.training.log_credit_metrics \
  --data-source-path examples.tirx_agent.one_step.BoundedGroupDataSource \
  --prompt-data "$prompt_data" --input-key prompt --metadata-key metadata \
  --num-rollout "$steps" --rollout-batch-size "$groups" --n-samples-per-prompt 20 --global-batch-size $((20 * groups)) \
  --micro-batch-size 1 --rollout-max-context-len "${TIRX_MAX_CONTEXT_LEN:-32768}" --rollout-max-response-len "${TIRX_MAX_RESPONSE_LEN:-8192}" \
  --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1 \
  --advantage-estimator grpo --kl-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.2 \
  --loss-type policy_loss "${correction_args[@]}" --clip-grad 1.0 \
  --rollout-data-postprocess-path examples.tirx_agent.one_step.guard_frozen_batch_pithtrain \
  --custom-pithtrain-before-optimizer-step-hook-path examples.tirx_agent.one_step.guard_optimizer_step_pithtrain \
  --log-probs-chunk-size 128 --sglang-mem-fraction-static 0.8 \
  --eval-config setup/tirx-b200/rl/weight-sync-eval.json --eval-interval "$steps" --skip-eval-before-train \
  "${wandb_args[@]}" "$@"
