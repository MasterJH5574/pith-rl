#!/usr/bin/env bash
# Rollout-only benchmark of the one-step group (rollout_bench_driver.py) on this container's GPUs.
# The rollout arguments are a training run's (rollout_args.sh); the ones given here come last, so they override
# them, e.g.
#   --prompt-data setup/tirx-b200/rl/<task>.jsonl [--sglang-max-mamba-cache-size 600 ...]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
: "${TIRX_RL_OUTPUT:?Provide a new persistent experiment directory}"
source setup/tirx-b200/rl/rollout_args.sh 1
exec python setup/tirx-b200/rl/rollout_bench_driver.py --debug-rollout-only "${rollout_args[@]}" \
  --data-source-path examples.tirx_agent.one_step.OneGroupDataSource \
  --num-rollout 1 --micro-batch-size 1 \
  --advantage-estimator grpo --kl-coef 0 --entropy-coef 0 --loss-type policy_loss \
  --use-rollout-logprobs --log-probs-chunk-size 128 \
  "$@"
