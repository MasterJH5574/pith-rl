#!/bin/bash
# One command per bench run, from the cluster login node (it only launches steps):
#   bash submit.sh <run name> --variants baseline next_first [--variant-json '{"name":..}'] [--judge]
# 1. a plain GPU step in the running element of array 3744763 on a node other than the batch
#    step's (gpu_step.sh: SGLang + replay.py), waiting (pending) until a node is free;
# 2. then a cpuonly step that scores every variant in the run (score.py).
# Logs: $REPLAY_ROOT/runs/<run>/submit.log. Points: $REPLAY_ROOT/points/points.jsonl.gz.
set -euo pipefail
REPLAY_ROOT=${REPLAY_ROOT:-$HOME/pith-rl/summary-replay}
run=$1; shift
here=$REPLAY_ROOT/code/setup/tirx-b200/summary_replay
J=$(squeue -j 3744763 -h -t R -o %A | head -n 1)
[[ -n $J ]] || { echo "no running element of 3744763"; exit 1; }
batch=$(squeue -s -j "$J" -h -o "%i %N" | awk '$1 ~ /\.batch$/ {print $2}')
mkdir -p "$REPLAY_ROOT/runs/$run"
python_bin=$(readlink -f "$HOME/pith-rl/image-v11-fixes-checkout/.venv-pithtrain")/bin/python
echo "job $J, batch node $batch (excluded); run $run: $*"
nohup bash -c '
  srun --jobid="$0" --exact -N1 -n1 --gres=gpu:8 --cpus-per-task=32 --mem=1100G --time=180 \
       --exclude="$1" --job-name=pith-rl/summary-replay \
       bash "$2/gpu_step.sh" "$3" --points "$4/points/points.jsonl.gz" "${@:6}"
  echo "gpu step exit $? $(date -u +%FT%TZ)"
  srun -p cpuonly -A ci --cpus-per-task=8 --mem=32G --time=60 --job-name=pith-rl/summary-replay-score \
       "$5" "$2/score.py" --points "$4/points/points.jsonl.gz" --run "$4/runs/$3"
  echo "score exit $? $(date -u +%FT%TZ)"
' "$J" "$batch" "$here" "$run" "$REPLAY_ROOT" "$python_bin" "$@" > "$REPLAY_ROOT/runs/$run/submit.log" 2>&1 &
echo "launched; tail -f $REPLAY_ROOT/runs/$run/submit.log"
