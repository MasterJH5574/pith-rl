#!/usr/bin/env bash
# Rollout-only benchmark of the one-step group (rollout_bench_driver.py) on this container's GPUs.
# Inference layout and flags come from the arguments, e.g.
#   --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8 --sglang-server-concurrency 20
#   --sglang-mem-fraction-static 0.8 [--sglang-disable-cuda-graph ...]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
: "${TIRX_RL_OUTPUT:?Provide a new persistent experiment directory}"
: "${TIRX_HF_CHECKPOINT:?Provide the verified exact checkpoint}"
: "${TIRX_RL_CONFIG:?Provide the pinned RL configuration}"
# slime's context limit is the RL configuration's context_tokens, which generate() requires it to be.
context=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["context_tokens"])' "$TIRX_RL_CONFIG")
exec python setup/tirx-b200/rl/rollout_bench_driver.py --debug-rollout-only \
  --train-backend pithtrain --pithtrain-config examples.tirx_agent.pithtrain_config.cfg \
  --hf-checkpoint "$TIRX_HF_CHECKPOINT" \
  --rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async \
  --custom-generate-function-path examples.tirx_agent.generate.generate \
  --custom-reward-post-process-path examples.tirx_agent.training.post_process_rewards \
  --data-source-path examples.tirx_agent.one_step.OneGroupDataSource \
  --prompt-data setup/tirx-b200/rl/gemm.jsonl --input-key prompt --metadata-key metadata \
  --num-rollout 1 --rollout-batch-size 1 --n-samples-per-prompt 20 --global-batch-size 20 \
  --micro-batch-size 1 --rollout-max-context-len "$context" --rollout-max-response-len 8192 \
  --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1 \
  --advantage-estimator grpo --kl-coef 0 --entropy-coef 0 --loss-type policy_loss \
  --use-rollout-logprobs --log-probs-chunk-size 128 --num-gpus-per-node 8 \
  "$@"
