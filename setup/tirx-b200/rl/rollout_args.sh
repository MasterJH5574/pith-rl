# Sourced, in the repository root, by run_rollout_bench.sh, run_one_step_pithtrain.sh and run_async_pithtrain.sh:
#   source rollout_args.sh <groups in flight>
# Sets rollout_args, the slime arguments that decide what the episodes are and how the engines serve them, so that a
# rollout-only run and a training run generate the same way. A run script puts its own arguments after them.
#
# The inference recipe (examples/tirx_agent/rollout_recipe.py): CUDA graphs, radix cache, regular
# kernels, one TP8 engine. slime holds a rollout slot for a whole episode, so the server concurrency
# times the engine count must cover all siblings, twenty a group.
: "${TIRX_HF_CHECKPOINT:?Provide the verified exact checkpoint}"
: "${TIRX_RL_CONFIG:?Provide the pinned RL configuration}"
# slime's context limit is the RL configuration's context_tokens, which generate() requires it to be.
rollout_context=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["context_tokens"])' "$TIRX_RL_CONFIG")
# prepare_launch.prompt_data names the same default, for the check of the run's start kernels.
rollout_args=(
  --train-backend pithtrain --pithtrain-config examples.tirx_agent.pithtrain_config.cfg
  --hf-checkpoint "$TIRX_HF_CHECKPOINT"
  --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8 --num-gpus-per-node 8
  --sglang-server-concurrency "$((20 * $1))" --sglang-mem-fraction-static 0.8
  --rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async
  --custom-generate-function-path examples.tirx_agent.generate.generate
  --custom-reward-post-process-path examples.tirx_agent.training.post_process_rewards
  --prompt-data "${TIRX_PROMPT_DATA:-setup/tirx-b200/rl/gemm.jsonl}" --input-key prompt --metadata-key metadata
  --rollout-batch-size "$1" --n-samples-per-prompt 20 --global-batch-size "$((20 * $1))"
  --rollout-max-context-len "$rollout_context" --rollout-max-response-len 8192
  --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1)
