#!/bin/bash
# The recording half of the RL replay test: the Megatron RL arm for its first 16 steps, saving every
# rollout batch the engines generate. run-qwen3-30B-A3B-replay-pithtrain.sh then trains PithTrain on
# exactly these batches, so the two trainers see the same tokens, rewards and expert routes, and this
# run's own logged metrics are the Megatron reference they are compared against.
#
# RL_CONFIG is the RL arm's but for 16 steps, the rollout dump, and no evals; it starts from the base
# checkpoint and saves none. See parity/README.md.
#
# Launch from the root of this repository:
# srun --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 -o logging/parity-rl-megatron-record.log parity/slurm_launch.sh megatron record

set -euo pipefail

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

WORKSPACE=${WORKSPACE:?point at the workspace root holding checkpoints/ and datasets/}

declare -A RL_CONFIG
RL_CONFIG[prompt-data]=$WORKSPACE/datasets/dapo-math-17k.jsonl
RL_CONFIG[input-key]=prompt
RL_CONFIG[label-key]=label
RL_CONFIG[apply-chat-template]=true
RL_CONFIG[rm-type]=math
RL_CONFIG[rollout-shuffle]=true
RL_CONFIG[rollout-seed]=42
RL_CONFIG[num-rollout]=16
RL_CONFIG[save-debug-rollout-data]=$WORKSPACE/replay-rl/rollouts/{rollout_id}.pt
RL_CONFIG[rollout-batch-size]=64
RL_CONFIG[n-samples-per-prompt]=8
RL_CONFIG[global-batch-size]=512
RL_CONFIG[rollout-max-prompt-len]=512
RL_CONFIG[rollout-max-response-len]=8192
RL_CONFIG[rollout-temperature]=1.0
RL_CONFIG[loss-type]=policy_loss
RL_CONFIG[advantage-estimator]=grpo
RL_CONFIG[kl-coef]=0.0
RL_CONFIG[entropy-coef]=0.0
RL_CONFIG[eps-clip]=0.2
RL_CONFIG[use-dynamic-batch-size]=true
RL_CONFIG[max-tokens-per-gpu]=8192
RL_CONFIG[log-probs-chunk-size]=1024
RL_CONFIG[balance-data]=true
RL_CONFIG[clip-grad]=1.0
RL_CONFIG[use-rollout-routing-replay]=true
RL_CONFIG[colocate]=true
RL_CONFIG[update-weight-transport]=nccl
RL_CONFIG[update-weight-buffer-size]=2147483648
RL_CONFIG[actor-num-nodes]=2
RL_CONFIG[actor-num-gpus-per-node]=8
RL_CONFIG[num-gpus-per-node]=8

declare -A SGLANG_CONFIG
SGLANG_CONFIG[rollout-num-gpus-per-engine]=4
SGLANG_CONFIG[sglang-mem-fraction-static]=0.45
SGLANG_CONFIG[sglang-context-length]=8704
SGLANG_CONFIG[sglang-allow-auto-truncate]=true

declare -A WANDB_CONFIG
WANDB_CONFIG[use-wandb]=true
WANDB_CONFIG[wandb-team]=PithRL
WANDB_CONFIG[wandb-project]=parity-rl
WANDB_CONFIG[wandb-group]=record-megatron
WANDB_CONFIG[disable-wandb-random-suffix]=true

declare -A INFRA_CONFIG
INFRA_CONFIG[train-backend]=megatron
INFRA_CONFIG[hf-checkpoint]=$WORKSPACE/checkpoints/qwen3-30b-a3b-base/hf-import
INFRA_CONFIG[ref-load]=$WORKSPACE/checkpoints/qwen3-30b-a3b-base/torch_dist
INFRA_CONFIG[tensor-model-parallel-size]=1
INFRA_CONFIG[pipeline-model-parallel-size]=2
INFRA_CONFIG[context-parallel-size]=1
INFRA_CONFIG[expert-model-parallel-size]=8
INFRA_CONFIG[expert-tensor-parallel-size]=1
INFRA_CONFIG[no-offload-train]=true
INFRA_CONFIG[attention-dropout]=0.0
INFRA_CONFIG[hidden-dropout]=0.0
INFRA_CONFIG[accumulate-allreduce-grads-in-fp32]=true
INFRA_CONFIG[attention-softmax-in-fp32]=true
INFRA_CONFIG[attention-backend]=flash

declare -A OPTIM_CONFIG
OPTIM_CONFIG[optimizer]=adam
OPTIM_CONFIG[lr]=1e-6
OPTIM_CONFIG[lr-decay-style]=constant
OPTIM_CONFIG[weight-decay]=0.1
OPTIM_CONFIG[adam-beta1]=0.9
OPTIM_CONFIG[adam-beta2]=0.999
OPTIM_CONFIG[adam-eps]=1e-8

source scripts/models/qwen3-30B-A3B.sh

MAIN_ARGS=("${MODEL_ARGS[@]}")
for cfg in RL_CONFIG SGLANG_CONFIG WANDB_CONFIG INFRA_CONFIG OPTIM_CONFIG; do
    declare -n ref=$cfg
    for key in "${!ref[@]}"; do
        [[ ${ref[$key]} == true ]] && MAIN_ARGS+=(--$key) || MAIN_ARGS+=(--$key ${ref[$key]})
    done
done

# EXTRA_PYTHONPATH adds packages the image lacks, such as straw-queue, which slime v0.4.0 imports.
RUNTIME_ENV_JSON="{\"env_vars\": {\"PYTHONPATH\": \"$PWD:${MEGATRON_LM_DIR:-/root/Megatron-LM}${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}\", \"WANDB_RUN_ID\": \"record-megatron\", \"WANDB_RESUME\": \"allow\"}}"

export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address "$MASTER_ADDR" --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="$RUNTIME_ENV_JSON" -- python3 train.py "${MAIN_ARGS[@]}"
