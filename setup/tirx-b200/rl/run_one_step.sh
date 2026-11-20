#!/usr/bin/env bash
# Invoked in the trusted training container; the enclosing Slurm job owns GPUs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
: "${TIRX_RL_OUTPUT:?Provide a new persistent experiment directory}"
: "${TIRX_HF_CHECKPOINT:?Provide the verified exact checkpoint}"
source scripts/models/qwen3.5-27B.sh
startup_args=()
# slime's rollout correction, unchanged: token TIS (truncate at 2), token rejection outside
# [0.5, 2] and the 1e-4 sequence veto, configured by the example's own mis.yaml. The one-step
# guard requires it (examples/tirx_agent/one_step.py require_rollout_correction).
correction_args=(--use-tis
  --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp
  --custom-config-path examples/train_infer_mismatch_helper/mis.yaml)
# Layout on one 8-GPU node: the PP4 trainer on four GPUs, one TP4 SGLang engine on the other four.
# Inference recipe fast-v1 (examples/tirx_agent/rollout_recipe.py): CUDA graphs, radix cache, regular
# kernels. slime holds a rollout slot for a whole episode, so the server concurrency times the engine
# count must cover all twenty siblings. The gate's capture must use the same recipe and TP size
# (defer_cpu_validation.py --mode contexts --capture-tp 4 --capture-cuda-graph).
entrypoint=(python setup/tirx-b200/rl/one_step_driver.py)
if [[ ${1:-} == --optimizer-only ]]; then
  entrypoint=(torchrun --standalone --nnodes=1 --nproc-per-node=4 setup/tirx-b200/rl/optimizer_probe.py)
  shift
fi
if [[ ${1:-} == --startup-only ]]; then
  startup_args=(--num-rollout 0 --data-source-path examples.tirx_agent.one_step.NoTrainingDataSource
    --eval-config setup/tirx-b200/rl/initial-sync-eval.json)
fi
exec "${entrypoint[@]}" \
  --train-backend megatron --actor-num-nodes 1 --actor-num-gpus-per-node 4 \
  --rollout-num-gpus 4 --rollout-num-gpus-per-engine 4 --num-gpus-per-node 8 \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$TIRX_HF_CHECKPOINT" --load "$TIRX_HF_CHECKPOINT" \
  --save "$TIRX_RL_OUTPUT/checkpoint" --save-interval 1 \
  --rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async \
  --custom-generate-function-path examples.tirx_agent.generate.generate \
  --custom-reward-post-process-path examples.tirx_agent.training.post_process_rewards \
  --data-source-path examples.tirx_agent.one_step.OneGroupDataSource \
  --prompt-data setup/tirx-b200/rl/gemm.jsonl --input-key prompt --metadata-key metadata \
  --num-rollout 1 --rollout-batch-size 1 --n-samples-per-prompt 20 --global-batch-size 20 \
  --micro-batch-size 1 --rollout-max-context-len 32768 --rollout-max-response-len 8192 \
  --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 4 --context-parallel-size 1 \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --seq-length 32768 --max-position-embeddings 32768 --bf16 \
  --attention-dropout 0 --hidden-dropout 0 --attention-backend flash \
  --no-gradient-accumulation-fusion --accumulate-allreduce-grads-in-fp32 \
  --advantage-estimator grpo --kl-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.2 \
  --loss-type custom_loss --custom-loss-function-path slime.backends.megatron_utils.loss.policy_loss_function \
  --rollout-data-postprocess-path examples.tirx_agent.one_step.guard_frozen_batch \
  --custom-megatron-before-train-step-hook-path examples.tirx_agent.one_step.guard_optimizer_step \
  --log-probs-chunk-size 128 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0 \
  --adam-beta1 0.9 --adam-beta2 0.98 \
  --optimizer-cpu-offload --optimizer-offload-fraction 1 --use-torch-optimizer-for-cpu-offload \
  --distrib-optim-fully-reshardable-mem-efficient \
  --use-precision-aware-optimizer \
  --sglang-server-concurrency 20 --sglang-mem-fraction-static 0.8 \
  --eval-function-path slime.rollout.sglang_rollout.generate_rollout \
  --eval-config setup/tirx-b200/rl/weight-sync-eval.json --eval-interval 1 --skip-eval-before-train \
  --dump-details "$TIRX_RL_OUTPUT/details" "${startup_args[@]}" "${correction_args[@]}" "$@"
