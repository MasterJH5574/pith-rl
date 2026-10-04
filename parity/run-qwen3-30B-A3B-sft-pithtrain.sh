#!/bin/bash
# Qwen3-30B-A3B-Base SFT on OpenHermes-2.5, the PithTrain arm of the parity pair.
# 2 nodes x 8 H200, PP=2, EP=8, gbs=512, 64 steps.
#
# The sibling arm is run-qwen3-30B-A3B-sft-megatron.sh. SFT_CONFIG and WANDB_CONFIG are
# identical in both; everything else is the backend. See parity/README.md.
#
# --load names the checkpoint root, not the step directory: the newest step under torch-dcp/ is
# loaded, so the same flag resumes a preempted run. There is no MODEL or OPTIM config because
# the model shape comes from the HuggingFace config and the rest from the cfg object.
#
# Launch from the root of this repository:
# srun --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 -o logging/parity-sft-pithtrain.log parity/slurm_launch.sh pithtrain sft

set -euo pipefail

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

BACKEND=pithtrain
WORKSPACE=${WORKSPACE:?point at the workspace root holding checkpoints/ and datasets/}
CKPT=$WORKSPACE/checkpoints/qwen3-30b-a3b-base

declare -A SFT_CONFIG
SFT_CONFIG[rollout-function-path]=slime.rollout.sft_rollout.generate_rollout
SFT_CONFIG[prompt-data]=$WORKSPACE/datasets/openhermes2_5.parquet
SFT_CONFIG[input-key]=messages
SFT_CONFIG[rollout-shuffle]=true
SFT_CONFIG[rollout-seed]=42
SFT_CONFIG[num-epoch]=1
SFT_CONFIG[num-rollout]=64
SFT_CONFIG[rollout-batch-size]=512
SFT_CONFIG[global-batch-size]=512
SFT_CONFIG[n-samples-per-prompt]=1
SFT_CONFIG[start-rollout-id]=0
SFT_CONFIG[loss-type]=sft_loss
SFT_CONFIG[calculate-per-token-loss]=true
SFT_CONFIG[disable-compute-advantages-and-returns]=true
SFT_CONFIG[debug-train-only]=true
SFT_CONFIG[use-dynamic-batch-size]=true
SFT_CONFIG[max-tokens-per-gpu]=8192
SFT_CONFIG[clip-grad]=1.0
SFT_CONFIG[actor-num-nodes]=2
SFT_CONFIG[actor-num-gpus-per-node]=8
SFT_CONFIG[num-gpus-per-node]=8

declare -A WANDB_CONFIG
WANDB_CONFIG[use-wandb]=true
WANDB_CONFIG[wandb-team]=PithRL
WANDB_CONFIG[wandb-project]=parity-sft
WANDB_CONFIG[wandb-group]=qwen3-30b-a3b-base-sft-$BACKEND
WANDB_CONFIG[disable-wandb-random-suffix]=true

declare -A INFRA_CONFIG
INFRA_CONFIG[train-backend]=pithtrain
INFRA_CONFIG[load]=$CKPT
INFRA_CONFIG[pithtrain-config]=parity.sft_qwen3_30b_a3b.cfg

MAIN_ARGS=()
for cfg in SFT_CONFIG WANDB_CONFIG INFRA_CONFIG; do
    declare -n ref=$cfg
    for key in "${!ref[@]}"; do
        [[ ${ref[$key]} == true ]] && MAIN_ARGS+=(--$key) || MAIN_ARGS+=(--$key ${ref[$key]})
    done
done

RUNTIME_ENV_JSON="{\"env_vars\": {}}"

export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address "$MASTER_ADDR" --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="$RUNTIME_ENV_JSON" -- python3 train.py "${MAIN_ARGS[@]}"
