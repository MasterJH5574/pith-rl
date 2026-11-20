#!/usr/bin/env bash
# Trace-driven rollout benchmark (rollout_trace_bench.py) on the GPUs of one Slurm step, in the
# cluster checkout that holds the PithTrain venv (SGLang 0.5.20, the PithTrain arm's engines).
# Runs each configuration of a JSON list in turn:
#   [{"label": "tp8", "tp": 8, "engines": 1, "server_args": ["--disable-radix-cache", ...]}, ...]
# With a fourth argument "image", the engines use the Megatron image's own SGLang (0.5.15, the
# Megatron arm) instead of the PithTrain venv, and the script may run in either checkout.
# usage: cluster_rollout_trace_bench.sh <configs.json> <recorded run dir> [gap scale] [image]
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
: "${SLURM_JOB_ID:?Run inside the authorized Slurm allocation}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must assign GPUs}"
configs=$(readlink -f "${1:?Provide a JSON list of configurations}")
trace_run=$(readlink -f "${2:?Provide the recorded run directory}")
gap_scale=${3:-1.0}
RL_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$RL_REPO"
if [[ ${4:-} == image ]]; then
  bench_python=python
else
  VENV=$(readlink -f "$RL_REPO/.venv-pithtrain")
  PITHTRAIN_DIR=$(python3 -c "import json;print(json.load(open('$VENV/environment-versions.json'))['pithtrain_dir'])")
  BASE_PYTHON=$(dirname "$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")")
  CONTROLLER_WORKSPACE=$(sed -n 's#^home = \(.*/workspace\)/.*#\1#p' workspace/runtime/controller-venv/pyvenv.cfg)
  export TIRX_EXTRA_RO_MOUNTS="$BASE_PYTHON,$PITHTRAIN_DIR,$CONTROLLER_WORKSPACE"
  [[ $VENV == "$RL_REPO"/* ]] || TIRX_EXTRA_RO_MOUNTS="$TIRX_EXTRA_RO_MOUNTS,$VENV"
  bench_python="$VENV/bin/python"
fi
export TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
export OMP_NUM_THREADS=4
# Logs and records live on node-local /tmp while running; only summaries go to Weka afterwards,
# retried, so a full shared quota cannot kill a run.
final="$RL_REPO/workspace/rollout-bench/$SLURM_JOB_ID.$SLURM_STEP_ID"
output="/tmp/pith-rl-rollout-bench-$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
cp "$configs" "$output/configs.json"
echo "Output: $output -> $final"
publish() {
  for attempt in $(seq 1 60); do
    if mkdir -p "$final" && cp "$output/configs.json" "$final/" && for d in "$output"/*/; do
         l=$(basename "$d"); mkdir -p "$final/$l" && cp "$d"summary.json "$d"records.json "$final/$l/" 2>/dev/null || true
         tail -c 20000 "$output/$l.log" > "$final/$l/bench-tail.log"; done; then return 0; fi
    echo "publish failed (attempt $attempt); retrying in 60 s"; sleep 60
  done
}
trap publish EXIT
if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
  echo 'An assigned GPU already has compute processes' >&2
  exit 1
fi
count=$(python3 -c "import json;print(len(json.load(open('$configs'))))")
for ((i = 0; i < count; i++)); do
  mapfile -t spec < <(python3 - "$configs" "$i" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))[int(sys.argv[2])]
print(c['label']); print(c['tp']); print(c['engines'])
for a in c.get('server_args', []): print(a)
PY
)
  label=${spec[0]} tp=${spec[1]} engines=${spec[2]}
  extra=()
  for a in "${spec[@]:3}"; do extra+=("--server-arg=$a"); done
  echo "=== $label: $engines x TP$tp ${spec[*]:3} ($(date -u +%FT%TZ))"
  bash setup/tirx-b200/rl/megatron_env.sh "$bench_python" setup/tirx-b200/rl/rollout_trace_bench.py \
    --trace-run "$trace_run" --checkpoint "$TIRX_HF_CHECKPOINT" --output "$output/$label" \
    --tp "$tp" --engines "$engines" --gap-scale "$gap_scale" --label "$label" \
    --sglang-python "$bench_python" "${extra[@]}" > "$output/$label.log" 2>&1 \
    || { echo "$label failed; see $output/$label.log"; tail -5 "$output/$label.log"; }
  [[ -f "$output/$label/summary.json" ]] && python3 -c "
import json;s=json.load(open('$output/$label/summary.json'))
print({k:(round(v,1) if isinstance(v,float) else v) for k,v in s.items() if k not in ('server_args','engines_busy')}); print(s['engines_busy'])"
done
