#!/bin/bash
# Qwen3-30B-A3B-Base SFT on OpenHermes-2.5, the Megatron arm of the parity pair.
# 2 nodes x 8 H200, PP=2, EP=8, VPP=2, gbs=512, 64 steps.
#
# The sibling arm is run-qwen3-30B-A3B-sft-pithtrain.sh. SFT_CONFIG and WANDB_CONFIG are
# identical in both; everything else is the backend. See parity/README.md.
#
# VPP=2 mirrors DualPipeV's two chunks per rank, and the group size of min_chunks(pp=2)=4
# overrides Megatron's default of pipeline_model_parallel_size, so both arms compute
# align_to = 32 and run the same number of micro-batches per rank.
#
# Launch from the root of this repository:
# srun_mcore --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 -o logging/parity-sft-megatron.log parity/slurm_launch.sh megatron sft

set -euo pipefail

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

BACKEND=megatron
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
INFRA_CONFIG[train-backend]=megatron
INFRA_CONFIG[hf-checkpoint]=$CKPT/hf-import
INFRA_CONFIG[ref-load]=$CKPT/torch_dist
INFRA_CONFIG[load]=$CKPT/torch_dist
INFRA_CONFIG[tensor-model-parallel-size]=1
INFRA_CONFIG[pipeline-model-parallel-size]=2
INFRA_CONFIG[context-parallel-size]=1
INFRA_CONFIG[expert-model-parallel-size]=8
INFRA_CONFIG[expert-tensor-parallel-size]=1
INFRA_CONFIG[num-layers-per-virtual-pipeline-stage]=12
INFRA_CONFIG[microbatch-group-size-per-virtual-pipeline-stage]=4
INFRA_CONFIG[attention-dropout]=0.0
INFRA_CONFIG[hidden-dropout]=0.0
INFRA_CONFIG[accumulate-allreduce-grads-in-fp32]=true
INFRA_CONFIG[attention-softmax-in-fp32]=true
INFRA_CONFIG[attention-backend]=flash

declare -A OPTIM_CONFIG
OPTIM_CONFIG[optimizer]=adam
OPTIM_CONFIG[lr]=1e-5
OPTIM_CONFIG[min-lr]=1e-6
OPTIM_CONFIG[lr-decay-style]=cosine
OPTIM_CONFIG[lr-warmup-fraction]=0.1
OPTIM_CONFIG[lr-decay-iters]=${SFT_CONFIG[num-rollout]}
OPTIM_CONFIG[weight-decay]=0.1
OPTIM_CONFIG[adam-beta1]=0.9
OPTIM_CONFIG[adam-beta2]=0.999
OPTIM_CONFIG[adam-eps]=1e-8

source scripts/models/qwen3-30B-A3B.sh

MAIN_ARGS=("${MODEL_ARGS[@]}")
for cfg in SFT_CONFIG WANDB_CONFIG INFRA_CONFIG OPTIM_CONFIG; do
    declare -n ref=$cfg
    for key in "${!ref[@]}"; do
        [[ ${ref[$key]} == true ]] && MAIN_ARGS+=(--$key) || MAIN_ARGS+=(--$key ${ref[$key]})
    done
done

# EXTRA_PYTHONPATH adds packages the image lacks, such as straw-queue, which slime v0.4.0 imports.
RUNTIME_ENV_JSON="{\"env_vars\": {\"PYTHONPATH\": \"$PWD:${MEGATRON_LM_DIR:-/root/Megatron-LM}${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}\"}}"

export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address "$MASTER_ADDR" --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="$RUNTIME_ENV_JSON" -- python3 train.py "${MAIN_ARGS[@]}"
