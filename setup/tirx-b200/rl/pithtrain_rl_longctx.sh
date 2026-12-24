#!/usr/bin/env bash
# One PithTrain RL update on synthetic episodes of LENGTH tokens on one 8-GPU node (no SGLang),
# with the TIRx run's training arguments: pp1 x cp8, FSDP over the eight ranks, one sample per
# micro-batch, slime's rollout correction, TIRX_PITHTRAIN_RECOMPUTE checkpointing.
# ROLLOUTS (default 1) updates train on the same batch; the first includes kernel compilation, so
# steady-state time comes from the later ones (perf/train_time; the replay is in perf/train_wait_time).
# usage (in a Slurm step with eight GPUs): pithtrain_rl_longctx.sh <step-0 DCP root> <length> <samples> <policy>
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
load=$(readlink -f "$1") length=$2 samples=$3 policy=$4
VENV=$(readlink -f .venv-pithtrain)
PITHTRAIN_DIR=$(python3 -c "import json;print(json.load(open('$VENV/environment-versions.json'))['pithtrain_dir'])")
BASE_PYTHON=$(dirname "$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")")
export TIRX_PITHTRAIN_SRC=${TIRX_PITHTRAIN_SRC:-$PITHTRAIN_DIR}
export TIRX_EXTRA_RO_MOUNTS="$BASE_PYTHON,$TIRX_PITHTRAIN_SRC,$VENV"
export TIRX_CONTAINER_ENGINE=enroot TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
export TIRX_PITHTRAIN_RECOMPUTE=$policy
out=$PWD/workspace/rl-longctx/$policy-len$length-n$samples-${SLURM_JOB_ID}.${SLURM_STEP_ID}
mkdir -p "$out"
# Ray's temp on this node (megatron_env.sh mounts TIRX_RUN_LOCAL); its socket paths must stay short.
export TIRX_RUN_LOCAL=/tmp/tirx-run-$SLURM_JOB_ID.$SLURM_STEP_ID
export TIRX_RL_OUTPUT=$out TIRX_RAY_TEMP=$TIRX_RUN_LOCAL/ray
mkdir -p "$TIRX_RAY_TEMP"
# The trainer takes its length from the RL config, as in a run (pithtrain_config.py).
export TIRX_RL_CONFIG=$out/config.json
echo "{\"context_tokens\": $length}" > "$TIRX_RL_CONFIG"
trap 'rm -rf "$TIRX_RUN_LOCAL"' EXIT
bash setup/tirx-b200/rl/megatron_env.sh bash -c '
  export PATH="$0/bin:$PATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  python setup/tirx-b200/rl/pithtrain_rl_longctx.py "$1/samples.pt" "$2" "$3" 2048 -- \
    --train-backend pithtrain --pithtrain-config examples.tirx_agent.pithtrain_config.cfg \
    --actor-num-nodes 1 --actor-num-gpus-per-node 8 --num-gpus-per-node 8 \
    --hf-checkpoint "$TIRX_HF_CHECKPOINT" --load "$4" \
    --prompt-data setup/tirx-b200/rl/gemm.jsonl --input-key prompt --metadata-key metadata \
    --num-rollout "$5" --rollout-batch-size 1 --n-samples-per-prompt "$2" --global-batch-size "$2" \
    --micro-batch-size 1 --rollout-max-context-len "$3" --rollout-max-response-len "$3" \
    --advantage-estimator grpo --kl-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.2 \
    --loss-type policy_loss --use-tis \
    --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp \
    --custom-config-path examples/train_infer_mismatch_helper/mis.yaml --clip-grad 1.0 \
    --rollout-data-postprocess-path examples.tirx_agent.synthetic_rollout.keep_batch \
    --log-probs-chunk-size 128
' "$VENV" "$out" "$samples" "$length" "$load" "${ROLLOUTS:-1}" > "$out/console.log" 2>&1
rc=$?
echo "$policy len=$length samples=$samples exit=$rc"
grep -a -o "perf/train_peak_memory_gib[^,}]*\|perf/train_time[^,}]*\|perf/train_wait_time[^,}]*" "$out/console.log"
grep -a -m1 -o "OutOfMemoryError[^\n]\{0,200\}" "$out/console.log"
exit $rc
