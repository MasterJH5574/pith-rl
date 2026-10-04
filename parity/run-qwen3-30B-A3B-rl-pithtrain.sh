#!/bin/bash
# Qwen3-30B-A3B-Base GRPO on dapo-math-17k, the PithTrain arm of the RL parity pair.
# 2 nodes x 8 H200, colocated, PP=2 under DualPipeV, EP=8, trainer resident on the GPU. 512 steps
# of 64 prompts x 8 samples, one optimizer step each, 8k responses, AIME 2024 evaluated every 8 steps.
#
# The sibling arm is run-qwen3-30B-A3B-rl-megatron.sh. RL_CONFIG, SGLANG_CONFIG and WANDB_CONFIG
# are shared with it; everything else is the backend. See parity/README.md. The mesh, optimizer
# and sequence length are in parity/rl_qwen3_30b_a3b.py.
#
# The run is resumable. --load and --save name the same directory and the newest step under its
# torch-dcp/ is loaded, so a relaunch continues from the last checkpoint and so does the step
# counter; WANDB_RUN_ID and WANDB_RESUME reattach the same wandb run. PithTrain takes its initial
# weights from --load as well, so the directory starts with the base checkpoint linked in as step 0.
#
# Launch from the root of this repository:
# srun --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 -o logging/parity-rl-pithtrain.log parity/slurm_launch.sh pithtrain rl

set -euo pipefail

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

WORKSPACE=${WORKSPACE:?point at the workspace root holding checkpoints/ and datasets/}

mkdir -p $WORKSPACE/checkpoints/qwen3-math-pithtrain/torch-dcp
ln -sfn $WORKSPACE/checkpoints/qwen3-30b-a3b-base/torch-dcp/00000000 $WORKSPACE/checkpoints/qwen3-math-pithtrain/torch-dcp/00000000

declare -A RL_CONFIG
RL_CONFIG[prompt-data]=$WORKSPACE/datasets/dapo-math-17k.jsonl
RL_CONFIG[input-key]=prompt
RL_CONFIG[label-key]=label
RL_CONFIG[apply-chat-template]=true
RL_CONFIG[rm-type]=math
RL_CONFIG[rollout-shuffle]=true
RL_CONFIG[rollout-seed]=42
RL_CONFIG[num-rollout]=512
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
RL_CONFIG[eval-interval]=8
RL_CONFIG[eval-prompt-data]="aime24 $WORKSPACE/datasets/aime-2024.jsonl"
RL_CONFIG[n-samples-per-eval-prompt]=8
RL_CONFIG[eval-max-prompt-len]=512
RL_CONFIG[eval-max-response-len]=8192
RL_CONFIG[eval-temperature]=1.0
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
WANDB_CONFIG[wandb-group]=qwen3-math-pithtrain
WANDB_CONFIG[disable-wandb-random-suffix]=true

declare -A INFRA_CONFIG
INFRA_CONFIG[train-backend]=pithtrain
INFRA_CONFIG[pithtrain-config]=parity.rl_qwen3_30b_a3b.cfg
INFRA_CONFIG[load]=$WORKSPACE/checkpoints/qwen3-math-pithtrain
INFRA_CONFIG[save]=$WORKSPACE/checkpoints/qwen3-math-pithtrain
INFRA_CONFIG[save-interval]=16
INFRA_CONFIG[no-offload-train]=true

MAIN_ARGS=()
for cfg in RL_CONFIG SGLANG_CONFIG WANDB_CONFIG INFRA_CONFIG; do
    declare -n ref=$cfg
    for key in "${!ref[@]}"; do
        [[ ${ref[$key]} == true ]] && MAIN_ARGS+=(--$key) || MAIN_ARGS+=(--$key ${ref[$key]})
    done
done

RUNTIME_ENV_JSON="{\"env_vars\": {\"WANDB_RUN_ID\": \"qwen3-math-pithtrain\", \"WANDB_RESUME\": \"allow\"}}"

export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address "$MASTER_ADDR" --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="$RUNTIME_ENV_JSON" -- python3 train.py "${MAIN_ARGS[@]}"
