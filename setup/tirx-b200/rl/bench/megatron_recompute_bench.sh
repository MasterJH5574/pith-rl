#!/usr/bin/env bash
# Host side, inside one 8-GPU Slurm step: Megatron full-recompute throughput/memory for Qwen3.8-27B.
# usage: megatron_recompute_bench.sh [LAYOUTS] [LENGTHS]
#   defaults: "mfsdp pp2dp4 pp4dp2 pp8" and "8192 16384 32768".
# One torchrun per (layout, length); a layout stops at its first out-of-memory length.
# Writes workspace/megatron-recompute-bench/<job>.<step>/; deletes compile caches at the end.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
: "${SLURM_JOB_ID:?Run inside the allocation}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
test "$(nvidia-smi -L | wc -l)" = 8 || { echo 'Expected eight assigned GPUs' >&2; exit 3; }
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo 'Assigned GPU is busy' >&2; exit 3; }
export TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
root="$(readlink -f workspace)/megatron-recompute-bench/$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$root"
trap 'rm -rf "$root/cache"' EXIT
for layout in ${1:-mfsdp pp2dp4 pp4dp2 pp8}; do
  first=1
  for length in ${2:-8192 16384 32768}; do
    log="$root/$layout-$length.log"
    timeout --kill-after=60 1800 bash setup/tirx-b200/rl/megatron_env.sh \
      bash setup/tirx-b200/rl/bench/megatron_recompute_bench_inner.sh "$layout" "$length" "$root" > "$log" 2>&1
    code=$?
    if grep -q '^BENCH_RESULT' "$log"; then
      grep '^BENCH_RESULT' "$log" | cut -c1-300
    else
      oom=$(grep -c -E 'OutOfMemoryError|CUDA out of memory' "$log")
      echo "{\"tag\": \"$layout-$length\", \"exit_code\": $code, \"out_of_memory\": $((oom > 0))}" | tee "$root/$layout-$length.failed.json"
      grep -E 'Error|error:' "$log" | grep -v Warning | tail -3 | cut -c1-300
      [[ $oom -gt 0 ]] && break
      [[ $first == 1 ]] && break  # a failure at the first length: the layout does not run at all
    fi
    first=0
  done
done
