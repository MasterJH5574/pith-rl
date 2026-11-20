#!/usr/bin/env bash
# Read-only kcoral occupancy diagnostic. Submits no programs.
# Usage (inside a CPU-only Slurm step): probe_kcoral_workers.sh <output_dir> [samples] [interval]
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
output=${1:?Unique output directory required}
samples=${2:-5}
interval=${3:-30}
mkdir -p "$output"
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh bash -c '
  for i in $(seq 1 '"$samples"'); do
    ts=$(date -u +%FT%TZ)
    printf "{\"utc\":\"%s\",\"health\":" "$ts"
    curl -s --max-time 10 "$TIRX_KCORAL_URL/health" || printf null
    printf ",\"workers\":"
    curl -s --max-time 10 "$TIRX_KCORAL_URL/internal/worker-status" || printf null
    printf "}\n"
    if [ "$i" -lt '"$samples"' ]; then sleep '"$interval"'; fi
  done' | tee "$output/samples.jsonl"
