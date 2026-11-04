#!/bin/bash
# Score one HuggingFace checkpoint on AIME 2024 with 64 samples per prompt, on one node of 8 H200
# (two TP=4 engines, no trainer). The in-run eval draws 8 samples per prompt, 240 in all, whose
# standard error is about 0.025 at the scores these runs reach; 1920 samples bring it under 0.01.
# Sampling matches the in-run eval: temperature 1, 8192-token responses. EVAL_SAMPLES overrides the
# samples per prompt. The score is the `eval 0: {'eval/aime24': ...}` line of the log.
#
# Convert a trained PithTrain checkpoint first with parity/dcp_to_hf.py, a Megatron one with
# tools/convert_torch_dist_to_hf.py.
#
# Launch from the root of this repository:
# EVAL_HF_CHECKPOINT=<hf dir> srun --jobid=<id> -N1 --ntasks-per-node=1 --gpus-per-node=8 -W 0 -o logging/parity-eval-aime.log parity/slurm_launch.sh pithtrain eval-aime

set -euo pipefail

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

WORKSPACE=${WORKSPACE:?point at the workspace root holding checkpoints/ and datasets/}
export EVAL_HF_CHECKPOINT=${EVAL_HF_CHECKPOINT:?the HuggingFace checkpoint to evaluate}

declare -A EVAL_CONFIG
EVAL_CONFIG[debug-rollout-only]=true
EVAL_CONFIG[num-rollout]=0
EVAL_CONFIG[eval-interval]=1
EVAL_CONFIG[prompt-data]=$WORKSPACE/datasets/aime-2024.jsonl
EVAL_CONFIG[eval-prompt-data]="aime24 $WORKSPACE/datasets/aime-2024.jsonl"
EVAL_CONFIG[input-key]=prompt
EVAL_CONFIG[label-key]=label
EVAL_CONFIG[apply-chat-template]=true
EVAL_CONFIG[rm-type]=math
EVAL_CONFIG[rollout-seed]=42
EVAL_CONFIG[rollout-batch-size]=8
EVAL_CONFIG[n-samples-per-prompt]=8
EVAL_CONFIG[global-batch-size]=64
EVAL_CONFIG[rollout-max-response-len]=8192
EVAL_CONFIG[n-samples-per-eval-prompt]=${EVAL_SAMPLES:-64}
EVAL_CONFIG[eval-max-prompt-len]=512
EVAL_CONFIG[eval-max-response-len]=8192
EVAL_CONFIG[eval-temperature]=1.0
EVAL_CONFIG[rollout-num-gpus]=8
EVAL_CONFIG[actor-num-nodes]=1
EVAL_CONFIG[actor-num-gpus-per-node]=8
EVAL_CONFIG[num-gpus-per-node]=8
EVAL_CONFIG[rollout-num-gpus-per-engine]=4
EVAL_CONFIG[sglang-mem-fraction-static]=0.8
EVAL_CONFIG[sglang-context-length]=8704
EVAL_CONFIG[sglang-allow-auto-truncate]=true
EVAL_CONFIG[train-backend]=pithtrain
EVAL_CONFIG[pithtrain-config]=parity.eval_qwen3_30b_a3b.cfg

MAIN_ARGS=()
for key in "${!EVAL_CONFIG[@]}"; do
    [[ ${EVAL_CONFIG[$key]} == true ]] && MAIN_ARGS+=(--$key) || MAIN_ARGS+=(--$key ${EVAL_CONFIG[$key]})
done

echo "[eval] checkpoint=$EVAL_HF_CHECKPOINT samples_per_prompt=${EVAL_CONFIG[n-samples-per-eval-prompt]}"
export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address "$MASTER_ADDR" --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="{\"env_vars\": {\"EVAL_HF_CHECKPOINT\": \"$EVAL_HF_CHECKPOINT\"}}" -- python3 train.py "${MAIN_ARGS[@]}"
