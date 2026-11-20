#!/usr/bin/env bash
# Trusted build only, in a CPU Slurm step. Never use these build mounts for agents.
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}"
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
RUNTIME="$REPO/workspace/runtime/tirx-enroot"
export ENROOT_DATA_PATH="/tmp/pith-rl-tirx-task-$UID-$SLURM_JOB_ID"
export ENROOT_RUNTIME_PATH="/tmp/pith-rl-tirx-task-run-$UID-$SLURM_JOB_ID-${SLURM_STEP_ID:?}"
export ENROOT_CACHE_PATH="$REPO/workspace/cache/enroot"
export ENROOT_MAX_PROCESSORS=${SLURM_CPUS_PER_TASK:-4}
export NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES= ENROOT_MOUNT_HOME=no
mkdir -p "$RUNTIME" "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH" "$RUNTIME/cache"
chmod 700 "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH"
exec 9> "$RUNTIME/build.lock"
flock -n 9
cuda_image="$RUNTIME/cuda132-devel.sqsh"
cuda_source="$RUNTIME/cache/cuda132-devel"
if [[ ! -f "$cuda_image" ]]; then
  # Same immutable CUDA base as setup/tirx-b200/Dockerfile.
  enroot import -o "$cuda_image.partial" docker://nvidia/cuda:sha256:f9492f2eea77fbc3d0c14fa8738f35946b42da72917bf5959d284ca39b4f209a
  mv "$cuda_image.partial" "$cuda_image"
  sha256sum "$cuda_image" > "$cuda_image.sha256"
fi
sha256sum -c "$cuda_image.sha256"
if [[ ! -f "$cuda_source/COMPLETE" ]]; then
  # This feature-owned partial extraction is disposable after preemption.
  rm -rf -- "$cuda_source"
  unsquashfs -processors "$ENROOT_MAX_PROCESSORS" -d "$cuda_source" "$cuda_image" usr/local/cuda-13.2
  test -x "$cuda_source/usr/local/cuda-13.2/bin/nvcc"
  touch "$cuda_source/COMPLETE"
fi
if [[ ! -d "$RUNTIME/tirx-harness/.git" ]]; then
  git clone --filter=blob:none https://github.com/mlc-ai/tirx-harness.git "$RUNTIME/tirx-harness"
fi
git -C "$RUNTIME/tirx-harness" fetch --tags origin
git -C "$RUNTIME/tirx-harness" checkout --detach bf7b0e0c0336df39845e313c0824761c327daf91
if [[ ! -f "$RUNTIME/ubuntu24.sqsh" ]]; then
  enroot import -o "$RUNTIME/ubuntu24.sqsh" docker://ubuntu:24.04
  sha256sum "$RUNTIME/ubuntu24.sqsh" > "$RUNTIME/ubuntu24.sqsh.sha256"
fi
sha256sum -c "$RUNTIME/ubuntu24.sqsh.sha256"
if [[ ! -d "$ENROOT_DATA_PATH/tirx" ]]; then
  if [[ -f "$RUNTIME/tirx-base.sqsh.sha256" ]]; then
    sha256sum -c "$RUNTIME/tirx-base.sqsh.sha256"
    enroot create --name tirx "$RUNTIME/tirx-base.sqsh"
  else
    enroot create --name tirx "$RUNTIME/ubuntu24.sqsh"
  fi
fi
enroot start --root --rw \
  --mount "$REPO/setup/tirx-b200:/input:none:bind,ro,x-create=dir" \
  --mount "$RUNTIME/tirx-harness:/harness-source:none:bind,ro,x-create=dir" \
  --mount "$RUNTIME/cache:/build-cache:none:bind,rw,x-create=dir" \
  --mount "$cuda_source/usr/local/cuda-13.2:/cuda-source:none:bind,ro,x-create=dir" \
  --mount "$(command -v uv):/usr/local/bin/uv:none:bind,ro,x-create=file" \
  --env "CARGO_BUILD_JOBS=$ENROOT_MAX_PROCESSORS" \
  tirx /bin/bash /input/rl/install_tirx_runtime.sh
# Export only after all installation steps succeed. This is a NEW image identity.
enroot export --force --output "$RUNTIME/tirx-base.partial.sqsh" tirx
mv "$RUNTIME/tirx-base.partial.sqsh" "$RUNTIME/tirx-base.sqsh"
sha256sum "$RUNTIME/tirx-base.sqsh" > "$RUNTIME/tirx-base.sqsh.sha256"
cp "$RUNTIME/tirx-base.sqsh.sha256" "$RUNTIME/tirx-base.stable010-ready"
printf '%s\n' "$ENROOT_DATA_PATH/tirx" > "$RUNTIME/build-rootfs-path.txt"
hostname > "$RUNTIME/build-node.txt"
