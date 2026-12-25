#!/usr/bin/env bash
# Trusted build of the task base image, in a CPU Slurm step. Never use these build mounts for agents.
# Pins come from release.json: the CUDA devel image (its toolkit is copied in), the Ubuntu base
# squashfs, the apt snapshot and the Python versions. Parameters:
#   TIRX_HARNESS_COMMIT  full tirx-harness commit to build (default: release.json harness_commit)
#   TIRX_HARNESS_FORK    repository to fetch that commit from when mlc-ai/tirx-harness lacks it
#                        (default: release.json harness_fork)
#   TIRX_IMAGE_STORE     directory for the CUDA source image, harness clone, enroot data and the
#                        result (default workspace/runtime/tirx-enroot; use node-local /tmp)
#   TIRX_BASE_FRESH=1    discard a previous build container in the store and start from Ubuntu
# TVM TIRx is built from source at release.json tvm_tirx.commit (the judge's commit, which has no
# published wheel; fetched from tvm_tirx.fork if the repository lacks it): a clone with its tvm-ffi
# submodule is mounted read-only at /tvm-tirx-source.
# The result is tirx-base-<sha12>.sqsh in the store with base-build.json beside it. Sandbox
# additions and the NumSim cache are layered by build_sandbox_image.sh with TIRX_BASE_EXECUTOR
# pointing at base-image.json; promotion is separate.
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
RL="$REPO/setup/tirx-b200/rl"
pin() { python3 -c "import json,sys; d=json.load(open('$RL/release.json')); print(eval(sys.argv[1]) or '')" "$1"; }
cuda_version=$(pin "d['cuda']['version']")
cuda_ref=$(pin "d['cuda']['image']")
ubuntu_image=$(pin "d['ubuntu']['image']")
[[ $ubuntu_image == /* ]] || ubuntu_image="$REPO/$ubuntu_image"
ubuntu_sha256=$(pin "d['ubuntu']['sha256']")
apt_snapshot=$(pin "d['ubuntu']['apt_snapshot']")
harness_commit=${TIRX_HARNESS_COMMIT:-$(pin "d['harness_commit']")}
[[ $harness_commit =~ ^[0-9a-f]{40}$ ]] || { echo 'Set TIRX_HARNESS_COMMIT to a full tirx-harness commit' >&2; exit 1; }
harness_fork=${TIRX_HARNESS_FORK:-$(pin "d.get('harness_fork')")}
# TIRX_TVM_TIRX_COMMIT overrides the pin (e.g. a harness test against tvm-tirx main); its version is
# then whatever setuptools-scm derives, and the image is not release.json's.
tvm_tirx_commit=${TIRX_TVM_TIRX_COMMIT:-$(pin "d['tvm_tirx']['commit']")}
tvm_tirx_repository=$(pin "d['tvm_tirx']['repository']")
tvm_tirx_fork=$(pin "d['tvm_tirx'].get('fork')")
tvm_tirx_version=$(pin "d['versions']['apache-tvm-tirx']")
[[ $tvm_tirx_commit =~ ^[0-9a-f]{40}$ ]] || { echo 'release.json tvm_tirx.commit is not a full commit' >&2; exit 1; }
store=${TIRX_IMAGE_STORE:-$REPO/workspace/runtime/tirx-enroot}
cuda_tag=cuda${cuda_version//./}
export ENROOT_DATA_PATH="$store/enroot-data"
export ENROOT_RUNTIME_PATH="/tmp/pith-rl-tirx-base-run-$UID-$SLURM_JOB_ID-$SLURM_STEP_ID"
export ENROOT_CACHE_PATH="$store/enroot-cache"
export ENROOT_MAX_PROCESSORS=${SLURM_CPUS_PER_TASK:-4}
export NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES= ENROOT_MOUNT_HOME=no
mkdir -p "$store/cache" "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH" "$ENROOT_CACHE_PATH"
chmod 700 "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH"
trap 'rm -rf -- "$ENROOT_RUNTIME_PATH"' EXIT
exec 9> "$store/base-build.lock"
flock -n 9
uv=$(command -v uv || echo "$HOME/.local/bin/uv")
started=$(date -u +%FT%TZ)

cuda_image="$store/$cuda_tag-devel.sqsh"
cuda_source="$store/cache/$cuda_tag-devel"
if [[ ! -f "$cuda_image" ]]; then
  enroot import -o "$cuda_image.partial" "docker://$cuda_ref"
  mv "$cuda_image.partial" "$cuda_image"
  sha256sum "$cuda_image" > "$cuda_image.sha256"
fi
sha256sum -c "$cuda_image.sha256"
if [[ ! -f "$cuda_source/COMPLETE" ]]; then
  # Disposable partial extraction after preemption.
  rm -rf -- "$cuda_source"
  unsquashfs -processors "$ENROOT_MAX_PROCESSORS" -d "$cuda_source" "$cuda_image" "usr/local/cuda-$cuda_version"
  test -x "$cuda_source/usr/local/cuda-$cuda_version/bin/nvcc"
  touch "$cuda_source/COMPLETE"
fi

harness="$store/tirx-harness"
if [[ ! -d "$harness/.git" ]]; then
  git clone --filter=blob:none https://github.com/mlc-ai/tirx-harness.git "$harness"
fi
has_commit() { git -C "$harness" cat-file -e "$harness_commit^{commit}" 2>/dev/null; }
git -C "$harness" fetch --tags origin
has_commit || git -C "$harness" fetch origin "$harness_commit" 2>/dev/null || true
if ! has_commit && [[ -n $harness_fork ]]; then
  # A pinned commit not yet upstream (the rebased NumSim patch) comes from release.json's fork with
  # the blobs it adds; the ones it shares stay lazily fetched from origin. The SHA is checked below.
  git -C "$harness" remote get-url fork >/dev/null 2>&1 || git -C "$harness" remote add fork "$harness_fork"
  git -C "$harness" remote set-url fork "$harness_fork"
  git -C "$harness" config remote.fork.promisor true
  git -C "$harness" fetch fork "$harness_commit"
fi
has_commit || { echo "tirx-harness $harness_commit is on neither origin nor ${harness_fork:-a fork}" >&2; exit 1; }
git -C "$harness" checkout --force --detach "$harness_commit"
git -C "$harness" clean -ffdx
[[ $(git -C "$harness" rev-parse HEAD) == "$harness_commit" ]]

# TVM TIRx at the pinned commit, with its submodules. The version setuptools-scm derives from the
# tags must be release.json's (the judge reports the same string); the build gets it as a pretend
# version because the container's copy has no usable git metadata.
tvm_tirx="$store/tvm-tirx"
if [[ ! -d "$tvm_tirx/.git" ]]; then
  git clone --filter=blob:none "$tvm_tirx_repository" "$tvm_tirx"
fi
git -C "$tvm_tirx" fetch --tags origin
git -C "$tvm_tirx" cat-file -e "$tvm_tirx_commit^{commit}" 2>/dev/null || git -C "$tvm_tirx" fetch origin "$tvm_tirx_commit" \
  || git -C "$tvm_tirx" fetch "${tvm_tirx_fork:?the pinned tvm-tirx commit is not on origin}" "$tvm_tirx_commit"
git -C "$tvm_tirx" checkout --force --detach "$tvm_tirx_commit"
git -C "$tvm_tirx" submodule update --init --recursive --force
git -C "$tvm_tirx" clean -ffdx
git -C "$tvm_tirx" submodule foreach --recursive git clean -ffdx
[[ $(git -C "$tvm_tirx" rev-parse HEAD) == "$tvm_tirx_commit" ]]
described=$(git -C "$tvm_tirx" describe --tags --long --abbrev=9 --match 'v[0-9]*')
[[ $described =~ ^v([0-9.]+)-([0-9]+)-g([0-9a-f]+)$ ]] || { echo "Unexpected tvm-tirx describe $described" >&2; exit 1; }
# setuptools-scm's default scheme: the next patch release, .devN past the tag, +g<hash>.
IFS=. read -r major minor patch <<< "${BASH_REMATCH[1]}"
scm_version="$major.$minor.$((patch + 1)).dev${BASH_REMATCH[2]}+g${BASH_REMATCH[3]}"
(( BASH_REMATCH[2] > 0 )) || scm_version=${BASH_REMATCH[1]}
[[ -n ${TIRX_TVM_TIRX_COMMIT:-} ]] && tvm_tirx_version=$scm_version
[[ $scm_version == "$tvm_tirx_version" ]] || { echo "tvm-tirx $described is version $scm_version, not release.json's $tvm_tirx_version" >&2; exit 1; }

# TIRx-kernels at release.json tirx_kernels.commit (no release has it yet; fetched from
# tirx_kernels.fork if the repository lacks it). As for TVM TIRx, the
# version setuptools-scm derives from the tags must be release.json's; the wheel build gets it as a
# pretend version (the container's copy has no git metadata).
tirx_kernels_commit=$(pin "d['tirx_kernels']['commit']")
tirx_kernels_repository=$(pin "d['tirx_kernels']['repository']")
tirx_kernels_fork=$(pin "d['tirx_kernels'].get('fork')")
tirx_kernels_version=$(pin "d['versions']['tirx-kernels']")
[[ $tirx_kernels_commit =~ ^[0-9a-f]{40}$ ]] || { echo 'release.json tirx_kernels.commit is not a full commit' >&2; exit 1; }
tirx_kernels="$store/tirx-kernels"
if [[ ! -d "$tirx_kernels/.git" ]]; then
  git clone --filter=blob:none "$tirx_kernels_repository" "$tirx_kernels"
fi
git -C "$tirx_kernels" fetch --tags origin
git -C "$tirx_kernels" cat-file -e "$tirx_kernels_commit^{commit}" 2>/dev/null || git -C "$tirx_kernels" fetch origin "$tirx_kernels_commit" \
  || git -C "$tirx_kernels" fetch "${tirx_kernels_fork:?the pinned tirx-kernels commit is not on origin}" "$tirx_kernels_commit"
git -C "$tirx_kernels" checkout --force --detach "$tirx_kernels_commit"
git -C "$tirx_kernels" clean -ffdx
[[ $(git -C "$tirx_kernels" rev-parse HEAD) == "$tirx_kernels_commit" ]]
described=$(git -C "$tirx_kernels" describe --tags --long --abbrev=9 --match 'v[0-9]*')
[[ $described =~ ^v([0-9.]+)-([0-9]+)-g([0-9a-f]+)$ ]] || { echo "Unexpected tirx-kernels describe $described" >&2; exit 1; }
IFS=. read -r major minor patch <<< "${BASH_REMATCH[1]}"
kernels_scm="$major.$minor.$((patch + 1)).dev${BASH_REMATCH[2]}+g${BASH_REMATCH[3]}"
(( BASH_REMATCH[2] > 0 )) || kernels_scm=${BASH_REMATCH[1]}
[[ $kernels_scm == "$tirx_kernels_version" ]] || { echo "tirx-kernels $described is version $kernels_scm, not release.json's $tirx_kernels_version" >&2; exit 1; }

# Read-only copy of the pinned Ubuntu squashfs, verified.
cp "$ubuntu_image" "$store/ubuntu24.sqsh.partial"
[[ $(sha256sum "$store/ubuntu24.sqsh.partial" | cut -d ' ' -f 1) == "$ubuntu_sha256" ]] || { echo 'Ubuntu image checksum mismatch' >&2; exit 1; }
if [[ ${TIRX_BASE_FRESH:-0} == 1 ]]; then enroot remove --force tirx-base 2>/dev/null || true; fi
if [[ ! -d "$ENROOT_DATA_PATH/tirx-base" ]]; then
  enroot create --name tirx-base "$store/ubuntu24.sqsh.partial"
fi
rm "$store/ubuntu24.sqsh.partial"
enroot start --root --rw \
  --mount "$REPO/setup/tirx-b200:/input:none:bind,ro,x-create=dir" \
  --mount "$harness:/harness-source:none:bind,ro,x-create=dir" \
  --mount "$tvm_tirx:/tvm-tirx-source:none:bind,ro,x-create=dir" \
  --mount "$tirx_kernels:/tirx-kernels-source:none:bind,ro,x-create=dir" \
  --mount "$store/cache:/build-cache:none:bind,rw,x-create=dir" \
  --mount "$cuda_source/usr/local/cuda-$cuda_version:/cuda-source:none:bind,ro,x-create=dir" \
  --mount "$uv:/usr/local/bin/uv:none:bind,ro,x-create=file" \
  --env "CARGO_BUILD_JOBS=$ENROOT_MAX_PROCESSORS" --env "TIRX_CUDA_VERSION=$cuda_version" \
  --env "TIRX_APT_SNAPSHOT=$apt_snapshot" --env "TIRX_SANDBOX_ADDITIONS=${TIRX_SANDBOX_ADDITIONS:-0}" \
  --env "TIRX_TVM_TIRX_COMMIT=$tvm_tirx_commit" --env "TIRX_TVM_TIRX_VERSION=$tvm_tirx_version" \
  --env "TIRX_KERNELS_COMMIT=$tirx_kernels_commit" --env "TIRX_KERNELS_VERSION=$tirx_kernels_version" \
  tirx-base /bin/bash /input/rl/install_tirx_runtime.sh
# Export only after all installation steps succeed. This is a NEW image identity.
enroot export --force --output "$store/tirx-base.partial.sqsh" tirx-base
digest=$(sha256sum "$store/tirx-base.partial.sqsh" | cut -d ' ' -f 1)
image="$store/tirx-base-${digest:0:12}.sqsh"
mv "$store/tirx-base.partial.sqsh" "$image"
printf '%s  %s\n' "$digest" "$image" > "$image.sha256"
rootfs="$ENROOT_DATA_PATH/tirx-base"
# The executor stub build_sandbox_image.sh reads as TIRX_BASE_EXECUTOR.
python3 - "$store/base-image.json" "$image" "$digest" <<'PY'
import json, sys
path, image, digest = sys.argv[1:]
task = {'source_image': 'sha256:' + digest, 'rootfs': None, 'node': None}
json.dump({'image_path': image, 'tasks': {'gemm': task}}, open(path, 'w'), indent=2)
PY
python3 - "$store/base-build.json" <<PY
import json, os, socket, sys
root = '$rootfs'
read = lambda p: open(os.path.join(root, p.lstrip('/'))).read()
json.dump({'image': '$image', 'sha256': '$digest', 'image_bytes': os.path.getsize('$image'),
           'harness_commit': read('/opt/harness-commit.txt').strip(), 'cuda_image': '$cuda_ref',
           'tvm_tirx': json.loads(read('/opt/tvm-tirx-build.json')),
           'tirx_kernels': json.loads(read('/opt/tirx-kernels-build.json')),
           'cuda_image_sha256': open('$cuda_image.sha256').read().split()[0],
           'cuda_toolchain': read('/opt/cuda-toolchain.txt'), 'ubuntu_sha256': '$ubuntu_sha256',
           'apt_snapshot': '$apt_snapshot', 'runtime_versions': json.loads(read('/opt/runtime-versions.json')),
           'sandbox_additions': os.path.exists(os.path.join(root, 'opt/sandbox-additions.json')),
           'repo_commit': os.environ.get('TIRX_REPO_COMMIT'), 'node': socket.gethostname(),
           'step': '$SLURM_JOB_ID.$SLURM_STEP_ID', 'started': '$started'}, open(sys.argv[1], 'w'), indent=2)
PY
echo "base $image sha256:$digest harness $harness_commit tvm-tirx $tvm_tirx_commit"
