#!/bin/bash
# Qwen3-30B-A3B-Base GRPO on dapo-math-17k, the Megatron arm of the RL parity pair.
# 2 nodes x 8 H200, colocated, PP=2, EP=8, trainer resident on the GPU. 512 steps of 64 prompts
# x 8 samples, one optimizer step each, 8k responses, AIME 2024 evaluated every 8 steps.
# TRAIN_NODES=1 trains on one node at PP=2, EP=4. ASYNC=1 trains on one node (PP=2, EP=4) and
# generates on a second.
#
# The sibling arm is run-qwen3-30B-A3B-rl-pithtrain.sh. RL_CONFIG, SGLANG_CONFIG and WANDB_CONFIG
# are shared with it; everything else is the backend. See parity/README.md.
#
# The base checkpoint, graded by --rm-type math: deepscaler scores 0 unless a response closes a
# </think> tag, which a base model does not write.
#
# The run is resumable. --load and --save name the same directory, so a relaunch loads the newest
# checkpoint and the step counter continues from it; WANDB_RUN_ID and WANDB_RESUME reattach the
# same wandb run, so a preempted run picks up where it stopped on the same curve.
#
# Launch from the root of this repository:
# srun --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 -o logging/parity-rl-megatron.log parity/slurm_launch.sh megatron rl
# ASYNC=1 srun --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 -o logging/parity-rl-async-megatron.log parity/slurm_launch.sh megatron rl

set -euo pipefail

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

WORKSPACE=${WORKSPACE:?point at the workspace root holding checkpoints/ and datasets/}
ASYNC=${ASYNC:-0}
TRAIN_NODES=${TRAIN_NODES:-2}
RUN=qwen3-math-megatron
if [ "$ASYNC" = 1 ]; then
    TRAIN_NODES=1
    RUN=qwen3-math-async-megatron
fi
RUN=${RUN_NAME:-$RUN}

declare -A RL_CONFIG
RL_CONFIG[prompt-data]=$WORKSPACE/datasets/dapo-math-17k.jsonl
RL_CONFIG[input-key]=prompt
RL_CONFIG[label-key]=label
RL_CONFIG[apply-chat-template]=true
RL_CONFIG[rm-type]=math
RL_CONFIG[rollout-shuffle]=true
RL_CONFIG[rollout-seed]=42
RL_CONFIG[num-rollout]=${NUM_ROLLOUT:-512}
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
RL_CONFIG[max-tokens-per-gpu]=$((4096 * TRAIN_NODES))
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
RL_CONFIG[update-weight-transport]=nccl
RL_CONFIG[update-weight-buffer-size]=2147483648
RL_CONFIG[actor-num-nodes]=$TRAIN_NODES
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
WANDB_CONFIG[wandb-group]=$RUN
WANDB_CONFIG[disable-wandb-random-suffix]=true

# ASYNC=1 runs the asynchronous variant on two nodes: the trainer on the 8 GPUs of the first,
# two engines on the 8 of the second. The slime fully-async rollout generates while the trainer
# steps, and each new policy is broadcast into the engines over NCCL. 256 requests per engine over 2
# engines is 64 groups in flight, as many as one step trains on. The PPO ratio is taken against the
# behavior log-probs SGLang recorded. See parity/ASYNC.md.
if [ "$ASYNC" = 1 ]; then
    RL_CONFIG[rollout-num-gpus]=8
    RL_CONFIG[rollout-function-path]=slime.rollout.fully_async_rollout.generate_rollout_fully_async
    RL_CONFIG[eval-function-path]=slime.rollout.sglang_rollout.generate_rollout
    RL_CONFIG[sglang-server-concurrency]=256
    RL_CONFIG[use-rollout-logprobs]=true
    SGLANG_CONFIG[sglang-mem-fraction-static]=0.8
    WANDB_CONFIG[wandb-project]=parity-rl-async
else
    RL_CONFIG[colocate]=true
fi

declare -A INFRA_CONFIG
INFRA_CONFIG[train-backend]=megatron
INFRA_CONFIG[hf-checkpoint]=$WORKSPACE/checkpoints/qwen3-30b-a3b-base/hf-import
INFRA_CONFIG[ref-load]=$WORKSPACE/checkpoints/qwen3-30b-a3b-base/torch_dist
INFRA_CONFIG[load]=$WORKSPACE/checkpoints/$RUN
INFRA_CONFIG[save]=$WORKSPACE/checkpoints/$RUN
INFRA_CONFIG[save-interval]=${SAVE_INTERVAL:-16}
INFRA_CONFIG[tensor-model-parallel-size]=1
INFRA_CONFIG[pipeline-model-parallel-size]=2
INFRA_CONFIG[context-parallel-size]=1
INFRA_CONFIG[expert-model-parallel-size]=$((4 * TRAIN_NODES))
INFRA_CONFIG[expert-tensor-parallel-size]=1
# Colocated on one node, the trainer offloads its state while the engines generate; with two
# training nodes or engines of their own it stays resident on the GPU.
if [ "$TRAIN_NODES" = 2 ] || [ "$ASYNC" = 1 ]; then INFRA_CONFIG[no-offload-train]=true; fi
INFRA_CONFIG[attention-dropout]=0.0
INFRA_CONFIG[hidden-dropout]=0.0
INFRA_CONFIG[accumulate-allreduce-grads-in-fp32]=true
# Overlap the data-parallel gradient reduce with the backward pass (math-neutral).
INFRA_CONFIG[overlap-grad-reduce]=true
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

# The repository goes first on PYTHONPATH so it shadows the slime copy installed in the image.
# EXTRA_PYTHONPATH adds packages the image lacks, such as straw-queue, which slime v0.4.0 imports.
RUNTIME_ENV_JSON="{\"env_vars\": {\"PYTHONPATH\": \"$PWD:${MEGATRON_LM_DIR:-/root/Megatron-LM}${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}\", \"WANDB_RUN_ID\": \"$RUN\", \"WANDB_RESUME\": \"allow\"}}"

export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address "$MASTER_ADDR" --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="$RUNTIME_ENV_JSON" -- python3 train.py "${MAIN_ARGS[@]}"
