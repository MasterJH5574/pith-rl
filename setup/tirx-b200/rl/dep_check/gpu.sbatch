#!/bin/bash
#SBATCH -p cpuonly
#SBATCH -A ci
#SBATCH --exclude=fs-mbz-cpu-012
#SBATCH -N1 -n1 -c2 --mem=16G
#SBATCH --time=6:00:00
#SBATCH --job-name=dc-gpu
# [dep-check] Judge runs at concurrency 1. usage: sbatch -o LOG gpu.sbatch PLAN.jsonl OUT.jsonl
set -uo pipefail
T=/mnt/weka/shrd/ci/haok/pith-rl/checker-value/gpu/tree
export TIRX_WORKSPACE=/mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace
export TIRX_RL_RUNTIME=/mnt/weka/shrd/ci/haok/pith-rl/dep-check/gpu-runtime
mkdir -p $TIRX_RL_RUNTIME
export TIRX_KCORAL_PORT=18987
export PATH="$HOME/.local/bin:$PATH"
export TIRX_KCORAL_KEY=$TIRX_WORKSPACE/ssh/kcoral TIRX_KCORAL_KNOWN_HOSTS=$TIRX_WORKSPACE/ssh/known_hosts
PY=$TIRX_WORKSPACE/runtime/controller-venv/bin/python
cd $T
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh $PY /mnt/weka/shrd/ci/haok/pith-rl/dep-check/rig/gpu_confirm.py "$1" "$2" --gap 10
echo "exit=$?"
