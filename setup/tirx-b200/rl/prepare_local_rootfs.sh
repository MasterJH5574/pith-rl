#!/usr/bin/env bash
# Node-local extraction of the validated task image, for sandboxes that should not read their root
# filesystem from Weka. Same image identity: the squashfs is checksum-verified against the validated
# executor's image digest before `enroot create`, and the marker records that digest. Idempotent per
# node and allocation; prints the rootfs path.
# usage (inside a CPU step on the target node): prepare_local_rootfs.sh [<executor.json>]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
executor=${1:-workspace/runtime/tirx-enroot/validated/executor.json}
read -r image digest < <(python3 -c "
import json,sys; d=json.load(open('$executor'))
print(d['image_path'], d['tasks']['gemm']['source_image'].removeprefix('sha256:'))")
export ENROOT_DATA_PATH="/tmp/pith-rl-tirx-rootfs-$UID-${SLURM_JOB_ID:?}"
export ENROOT_RUNTIME_PATH="/tmp/pith-rl-tirx-rootfs-run-$UID-$SLURM_JOB_ID-${SLURM_STEP_ID:?}"
# enroot creates its cache directory at every call, by default in the home directory, which can be full.
export ENROOT_CACHE_PATH="$ENROOT_RUNTIME_PATH/cache"
export ENROOT_MAX_PROCESSORS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH"
name="validated-${digest:0:12}"
(
  flock -x 9
  if [[ ! -e "$ENROOT_DATA_PATH/$name.image-sha256" ]]; then
    [[ $(sha256sum "$image" | cut -d ' ' -f 1) == "$digest" ]] || { echo 'Image checksum mismatch' >&2; exit 1; }
    if [[ -d "$ENROOT_DATA_PATH/$name" ]]; then enroot remove --force "$name"; fi
    enroot create --name "$name" "$image" >&2
    printf '%s\n' "$digest" > "$ENROOT_DATA_PATH/$name.image-sha256"
  fi
) 9> "$ENROOT_DATA_PATH/create.lock"
echo "$ENROOT_DATA_PATH/$name"
