#!/usr/bin/env bash
# One resumable CPU Slurm step; creates only feature-owned artifacts.
set -euo pipefail
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$REPO"
: "${SLURM_JOB_ID:?Run in the authorized Slurm allocation}"
RUNTIME="$REPO/workspace/runtime/tirx-enroot"
mkdir -p "$RUNTIME"
exec 8> "$RUNTIME/validation.lock"
flock -n 8
if [[ ${TIRX_REUSE_BUILT_IMAGE:-0} == 1 ]]; then
  sha256sum -c "$RUNTIME/tirx-base.sqsh.sha256"
else
  bash setup/tirx-b200/rl/build_tirx_enroot.sh
fi
# Keep the verified extraction across short, preempted allocations. Commands
# still mount it readonly, with a private tmpfs workspace and no shared mounts.
export ENROOT_DATA_PATH="$RUNTIME/validated-rootfs"
export ENROOT_RUNTIME_PATH="/tmp/pith-rl-tirx-verify-$UID-$SLURM_JOB_ID-${SLURM_STEP_ID:?}"
export ENROOT_MAX_PROCESSORS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH"
digest=$(cut -d ' ' -f 1 "$RUNTIME/tirx-base.sqsh.sha256")
image="$RUNTIME/tirx-$digest.sqsh"
if [[ ! -e "$image" ]]; then cp --reflink=auto "$RUNTIME/tirx-base.sqsh" "$image"; fi
name="validated-${digest:0:12}"
if [[ ! -e "$ENROOT_DATA_PATH/$name.image-sha256" ]]; then
  if [[ -d "$ENROOT_DATA_PATH/$name" ]]; then enroot remove --force "$name"; fi
  enroot create --name "$name" "$image"
  printf '%s\n' "$digest" > "$ENROOT_DATA_PATH/$name.image-sha256"
fi
results="$RUNTIME/controls-$SLURM_JOB_ID-$SLURM_STEP_ID"
python="$REPO/workspace/runtime/controller-venv/bin/python"
uv run --no-project --python "$python" python setup/tirx-b200/rl/validate_tirx_runtime.py \
  --rootfs "$ENROOT_DATA_PATH/$name" --output "$results"
uv run --no-project --python "$python" python setup/tirx-b200/rl/promote_enroot_runtime.py \
  --rootfs "$ENROOT_DATA_PATH/$name" --results "$results/results.json" \
  --image "$image" --output "${TIRX_VALIDATION_OUTPUT:-$RUNTIME/validated}"
