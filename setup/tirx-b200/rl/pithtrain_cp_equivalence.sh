#!/usr/bin/env bash
# GPU: PithTrain RL objectives at cp2 against cp1 on the small dense config.
set -uo pipefail
cd ~/pith-rl/tirx-rl-pithtrain
export PATH=$PWD/.venv-pithtrain/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda PYTHONPATH=$PWD
cache=/tmp/pithrl-cp-eq; export TORCHINDUCTOR_CACHE_DIR=$cache/inductor TRITON_CACHE_DIR=$cache/triton XDG_CACHE_HOME=$cache/xdg
out=$PWD/workspace/pithtrain-cp-equivalence/${SLURM_JOB_ID}.${SLURM_STEP_ID}; mkdir -p $out
model=$HOME/pith-train/qwen38-dense-zero3/tests/configs/qwen35_dense
run() {  # devices nproc tag [extra args]
  local devices=$1 n=$2 tag=$3; shift 3
  CUDA_VISIBLE_DEVICES=$devices torchrun --standalone --nproc-per-node $n setup/tirx-b200/rl/pithtrain_cp_equivalence.py \
    --cp $n --model $model --out $out/$tag.json "$@" > $out/$tag.log 2>&1 || { tail -30 $out/$tag.log; exit 1; }
  tail -1 $out/$tag.log
}
run 0 1 cp1 ${EXTRA:-} && run 0 1 cp1-fused --fused-cp1 ${EXTRA:-} && run 0,1 2 cp2 ${EXTRA:-} || exit 1
echo "== kernel swap: chunked log-softmax (cp1) vs fused log_prob (cp1)"
python setup/tirx-b200/rl/pithtrain_cp_equivalence.py --compare $out/cp1.json $out/cp1-fused.json | tee $out/compare-kernel.json
echo "== context parallelism: cp1 vs cp2, both fused"
python setup/tirx-b200/rl/pithtrain_cp_equivalence.py --compare $out/cp1-fused.json $out/cp2.json | tee $out/compare-cp.json
rc=$?; rm -rf $cache; exit $rc
