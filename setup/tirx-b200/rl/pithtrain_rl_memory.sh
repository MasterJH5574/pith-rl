#!/usr/bin/env bash
# Eight GPUs, one node: PithTrain RL step memory for Qwen3.8-27B at pp1 x cp8 (env SAMPLES, LENGTH).
set -uo pipefail
cd ~/pith-rl/tirx-rl-pithtrain
export PATH=$PWD/.venv-pithtrain/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda PYTHONPATH=$PWD
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cache=/tmp/pithrl-rl-memory; export TORCHINDUCTOR_CACHE_DIR=$cache/inductor TRITON_CACHE_DIR=$cache/triton XDG_CACHE_HOME=$cache/xdg
test "$(nvidia-smi -L | wc -l)" = 8 || { echo "Expected eight GPUs" >&2; exit 3; }
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo 'Assigned GPU is busy' >&2; exit 3; }
out=$PWD/workspace/pithtrain-rl-memory/${SLURM_JOB_ID}.${SLURM_STEP_ID}; mkdir -p $out
trap 'rm -rf $cache' EXIT
for samples in ${SAMPLES:-4}; do
  timeout 3000 torchrun --standalone --nproc-per-node 8 setup/tirx-b200/rl/pithtrain_rl_memory.py \
    --checkpoint $(readlink -f workspace/models/Qwen3.8-27B) --samples $samples --length ${LENGTH:-32760} \
    --response ${RESPONSE:-16000} --out $out/samples-$samples.json > $out/samples-$samples.log 2>&1
  echo "samples=$samples exit=$?"; grep -E "^(replay|train_step|OutOfMemory)" $out/samples-$samples.log | cut -c1-300
done
