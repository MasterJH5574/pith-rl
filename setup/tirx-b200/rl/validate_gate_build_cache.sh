#!/usr/bin/env bash
# CPU-only: CPU gate reports with and without the seeded NumSim build cache, on known-good kernels and
# checker negative controls, plus gate time cold vs seeded (validate_gate_build_cache.py). Runs on
# this node's local rootfs under a validation-only runtime id; the validated executor is not changed.
# Evidence: workspace/gate-build-cache/<job>.<step> (summary.json, reports.json, per-gate timing).
# usage (a CPU step of the allocation, >= 2 + 4 x sandbox_cpus free CPUs on its node):
#   validate_gate_build_cache.sh [--concurrency N] [--extra name=path[:task]] ...
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
: "${SLURM_JOB_ID:?Run inside a step of the authorized allocation}"
export PATH="$HOME/.local/bin:$PATH"
final="$PWD/workspace/gate-build-cache/$SLURM_JOB_ID.$SLURM_STEP_ID"
output="/tmp/pith-rl-gate-build-cache-validation-$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
publish() { mkdir -p "$final" && cp -r "$output/." "$final/"; }
# Evidence only: the seed and sandbox state stay on the node.
cleanup() { chmod -R u+w "$output/seed" 2>/dev/null || true; rm -rf "$output/seed" "$output/workers"; }
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt"; cleanup; publish || true' EXIT
python="$PWD/workspace/runtime/controller-venv/bin/python"
"$python" setup/tirx-b200/rl/validate_gate_build_cache.py \
  workspace/runtime/tirx-enroot/validated/executor.json "$output" "$@"
