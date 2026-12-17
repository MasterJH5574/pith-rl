#!/usr/bin/env bash
# CPU-only: CPU checks with and without the image's prebuilt NumSim cache, on a staged sandbox image
# candidate (build_sandbox_image.sh) whose executor validate_sandbox_candidate.sh phase 1 promoted
# into <candidate>/executor/. Gate reports on known-good kernels and checker negative controls, an
# episode sandbox's own synccheck/racecheck, and the timings (validate_numsim_prebuilt.py). Nothing
# is activated. Evidence: <candidate>/numsim-prebuilt-<job>.<step>/ (summary.json, reports.json,
# episode.json, per-gate timing). Run on the node holding the candidate's local extraction, with
# >= 2 + 4 x gate_cpus free CPUs (sandbox_cpus without gate_cpus) and 4 x 32 GB.
# usage: validate_numsim_prebuilt.sh <candidate dir> [--concurrency N] [--extra name=path[:task[:clean|blocked]]] ...
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
candidate=$(readlink -f "${1:?candidate directory}"); shift
final="$candidate/numsim-prebuilt-$SLURM_JOB_ID.$SLURM_STEP_ID"
output="/tmp/pith-rl-numsim-prebuilt-validation-$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
publish() { mkdir -p "$final" && cp -r "$output/." "$final/"; }
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt"; rm -rf "$output/workers"; publish || true' EXIT
python="$PWD/workspace/runtime/controller-venv/bin/python"
# The candidate executor names this node's extraction (prepare_local_rootfs.sh is idempotent).
bash setup/tirx-b200/rl/prepare_local_rootfs.sh "$candidate/image.json" > /dev/null
"$python" setup/tirx-b200/rl/validate_numsim_prebuilt.py "$candidate/executor/executor.json" "$output" "$@"
