#!/usr/bin/env bash
# Arm-launch step (option c of the cpuonly image build): build the NumSim prebuilt cache for this
# rollout node's CPU beside a staged image, once per image and CPU model, before the arm starts
# (prebuild_numsim_layer.py). Uses the same node-local extraction as the arm (prepare_local_rootfs.sh
# naming, checksum-verified) and the image's own files read-only; writes only <output root>/ and a
# scratch directory under /tmp that it removes. Then start the arm with TIRX_NUMSIM_LAYER=<printed
# layer.json> (or the runtime's numsim_layer); workers report numsim_prebuilt {"seeded": true, "layer": ...}.
# usage (inside a plain CPU step on a rollout node, e.g. srun -N1 -n1 -c 8 --mem=32G):
#   prebuild_numsim_layer.sh <executor.json> <output root>
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
executor=$(readlink -f "${1:?executor.json}")
output=${2:?output root}
digest=$(python3 -c "import json; print(json.load(open('$executor'))['tasks']['gemm']['source_image'])")
rootfs=$(bash setup/tirx-b200/rl/prepare_local_rootfs.sh "$executor" | tail -n 1)
work="/tmp/pith-rl-numsim-layer-$UID-$SLURM_JOB_ID-$SLURM_STEP_ID"
mkdir -m 700 "$work"
trap 'chmod -R u+w -- "$work" 2>/dev/null; rm -rf -- "$work"' EXIT
export ENROOT_DATA_PATH=$(dirname -- "$rootfs") ENROOT_RUNTIME_PATH="$work/run" ENROOT_CONFIG_PATH="$work/config"
export ENROOT_CACHE_PATH="$work/cache" ENROOT_TEMP_PATH="$work/tmp" ENROOT_MOUNT_HOME=no
export NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES=
mkdir -p "$ENROOT_RUNTIME_PATH" "$ENROOT_CONFIG_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH"
"$PWD/workspace/runtime/controller-venv/bin/python" setup/tirx-b200/rl/prebuild_numsim_layer.py \
  "$rootfs" "$digest" "$output" "$work/prebuild"
