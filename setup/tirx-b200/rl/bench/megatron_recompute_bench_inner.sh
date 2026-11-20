#!/usr/bin/env bash
# Inside the Megatron container: one layout at one length on the 8 local GPUs.
# usage: megatron_recompute_bench_inner.sh LAYOUT LENGTH OUTPUT_DIR
set -euo pipefail
layout=$1 length=$2
export BENCH_OUTPUT=$3
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
source scripts/models/qwen3.5-27B.sh
case $layout in
  pp4dp2) parallel=(--pipeline-model-parallel-size 4 --use-distributed-optimizer) ;;
  pp2dp4) parallel=(--pipeline-model-parallel-size 2 --use-distributed-optimizer) ;;
  pp8) parallel=(--pipeline-model-parallel-size 8 --use-distributed-optimizer) ;;
  pp2dp4-bf16grad) parallel=(--pipeline-model-parallel-size 2 --use-distributed-optimizer) ;;
  # fsdp2 (--use-torch-fsdp2) is unavailable: slime forces the distributed optimizer, which it rejects.
  mfsdp) parallel=(--pipeline-model-parallel-size 1 --use-megatron-fsdp --use-distributed-optimizer
                   --data-parallel-sharding-strategy optim_grads_params --ckpt-format fsdp_dtensor) ;;
  *) echo "unknown layout $layout" >&2; exit 2 ;;
esac
grads=(--accumulate-allreduce-grads-in-fp32)
[[ $layout == *bf16grad ]] && grads=()
export BENCH_TAG="$layout-$length"
export TORCHINDUCTOR_CACHE_DIR="$BENCH_OUTPUT/cache/inductor" TRITON_CACHE_DIR="$BENCH_OUTPUT/cache/triton"
exec torchrun --standalone --nproc-per-node=8 setup/tirx-b200/rl/bench/megatron_recompute_bench.py \
  --train-backend megatron --actor-num-nodes 1 --actor-num-gpus-per-node 8 --debug-train-only \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$TIRX_HF_CHECKPOINT" --load "$TIRX_HF_CHECKPOINT" \
  --prompt-data setup/tirx-b200/rl/gemm.jsonl --input-key prompt \
  --num-rollout 1 --rollout-batch-size 1 --n-samples-per-prompt 8 --global-batch-size 8 \
  --micro-batch-size 1 --tensor-model-parallel-size 1 --context-parallel-size 1 "${parallel[@]}" \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --seq-length "$length" --max-position-embeddings "$length" --bf16 \
  --attention-dropout 0 --hidden-dropout 0 --attention-backend flash \
  --no-gradient-accumulation-fusion "${grads[@]}" \
  --advantage-estimator grpo --kl-coef 0 --entropy-coef 0 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0 \
  --adam-beta1 0.9 --adam-beta2 0.98
