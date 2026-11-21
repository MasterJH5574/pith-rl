#!/usr/bin/env bash
# Trusted layered build of a sandbox image revision (sandbox-additions.json) on top of the exact
# validated task image, in one CPU Slurm step. Never touches the validated runtime: the result is
# staged as workspace/runtime/tirx-enroot/candidates/<revision>-<sha12>/ with its checksum, build
# record, node-local extraction (prepare_local_rootfs.sh naming) and a package/file-tree diff
# against the base. Promotion is separate (validate_sandbox_candidate.sh, then the usual procedure).
# Build mounts are never used for agents.
# A revision with "base_revision" (e.g. v4: a new tirx-harness) layers on that revision's image instead:
# install_sandbox_harness.py builds and installs the pinned harness from TIRX_HARNESS_SOURCE (a clean
# checkout of the pinned commit) and drops the old NumSim prebuild, which is then rebuilt.
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
REPO=$PWD
RUNTIME="$REPO/workspace/runtime/tirx-enroot"
base_executor=${TIRX_BASE_EXECUTOR:-$RUNTIME/validated/executor.json}
revision=$(python3 -c "import json; print(json.load(open('setup/tirx-b200/rl/sandbox-additions.json'))['revision'])")
layered=$(python3 -c "import json; print(int('base_revision' in json.load(open('setup/tirx-b200/rl/sandbox-additions.json'))))")
mounts=(--mount "$REPO/setup/tirx-b200:/input:none:bind,ro,x-create=dir")
installer=(/bin/bash /input/rl/install_sandbox_additions.sh)
if [[ $layered == 1 ]]; then
  harness_source=$(readlink -f "${TIRX_HARNESS_SOURCE:?Set TIRX_HARNESS_SOURCE to a checkout of the pinned harness commit}")
  mounts+=(--mount "$harness_source:/harness:none:bind,ro,x-create=dir")
  installer=(/usr/bin/env -i PATH=/opt/venv/bin:/opt/cargo/bin:/usr/local/bin:/usr/bin:/bin HOME=/tmp
    PYTHONDONTWRITEBYTECODE=1 /opt/venv/bin/python /input/rl/install_sandbox_harness.py)
fi
read -r base_image base_digest < <(python3 -c "
import json; d=json.load(open('$base_executor'))
print(d['image_path'], d['tasks']['gemm']['source_image'].removeprefix('sha256:'))")
work="/tmp/pith-rl-sandbox-build-$UID-$SLURM_JOB_ID-$SLURM_STEP_ID"
export ENROOT_DATA_PATH="$work/data" ENROOT_RUNTIME_PATH="$work/run" ENROOT_CACHE_PATH="$work/cache"
export ENROOT_MAX_PROCESSORS=${SLURM_CPUS_PER_TASK:-4}
export NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES= ENROOT_MOUNT_HOME=no
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH" "$ENROOT_CACHE_PATH"
chmod 700 "$work"
trap 'chmod -R u+w -- "$work" 2>/dev/null; rm -rf -- "$work"' EXIT
mkdir -p "$RUNTIME/candidates"
exec 9> "$RUNTIME/candidates/build.lock"
flock -n 9

# One read of the base from shared storage, verified against the validated digest.
cp "$base_image" "$work/base.sqsh"
[[ $(sha256sum "$work/base.sqsh" | cut -d ' ' -f 1) == "$base_digest" ]] || { echo 'Base image checksum mismatch' >&2; exit 1; }
enroot create --name base "$work/base.sqsh"
enroot create --name build "$work/base.sqsh"
rm "$work/base.sqsh"
started=$(date -u +%FT%TZ)
enroot start --root --rw "${mounts[@]}" build "${installer[@]}"
# Bake the CPU gate's NumSim dependency builds into the image: the production gate command on the
# reference control, in the read-only build rootfs under the exact sandbox environment. Generated
# code is built for this node's CPU (target-cpu=native); the build record names the CPU model.
"$REPO/workspace/runtime/controller-venv/bin/python" setup/tirx-b200/rl/prebuild_numsim_cache.py \
  build "$ENROOT_DATA_PATH/build" "$work/prebuild" | tee "$work/numsim-prebuild.json"
enroot export --output "$work/candidate.sqsh" build
enroot remove --force build
digest=$(sha256sum "$work/candidate.sqsh" | cut -d ' ' -f 1)
[[ $digest != "$base_digest" ]]
destination="$RUNTIME/candidates/$revision-${digest:0:12}"
# TIRX_IMAGE_STORE keeps the squashfs elsewhere (e.g. node-local /tmp while the shared quota is full);
# the candidate directory then holds only metadata and evidence. Default: next to them.
store=${TIRX_IMAGE_STORE:-$destination}
image="$store/tirx-$digest.sqsh"
mkdir -p "$destination" "$store"
if [[ ! -e $image ]]; then
  cp "$work/candidate.sqsh" "$image.partial"
  mv "$image.partial" "$image"
fi
rm "$work/candidate.sqsh"
printf '%s  %s\n' "$digest" "$image" > "$destination/image.sha256"
sha256sum -c "$destination/image.sha256"
# Pre-promotion executor stub: just enough for prepare_local_rootfs.sh / localize_rootfs.py.
python3 - "$destination/image.json" "$image" "$digest" <<'PY'
import json, sys
path, image, digest = sys.argv[1:]
task = {'source_image': 'sha256:' + digest, 'rootfs': None, 'node': None}
json.dump({'image_path': image, 'tasks': {'gemm': task, 'attention': dict(task)}}, open(path, 'w'), indent=2)
PY
# The same extraction (and checksum check) that localize_rootfs.py performs for runs on this node.
rootfs=$(bash setup/tirx-b200/rl/prepare_local_rootfs.sh "$destination/image.json" | tail -n 1)
python3 -c "
import sys; sys.path.insert(0, 'setup/tirx-b200/rl')
from localize_rootfs import verify_extraction; verify_extraction('$rootfs', 'sha256:$digest')"
status=0
python3 setup/tirx-b200/rl/compare_image_trees.py "$ENROOT_DATA_PATH/base" "$rootfs" "$destination/diff" || status=$?
cp "$rootfs/opt/sandbox-additions.json" "$rootfs/opt/task-provenance.json" "$destination/"
python3 - "$destination/build.json" <<PY
import json, os, socket, sys
json.dump({'revision': '$revision', 'image': '$image', 'sha256': '$digest',
           'base_image': '$base_image', 'base_sha256': '$base_digest', 'base_executor': '$base_executor',
           'repo_commit': os.environ.get('TIRX_REPO_COMMIT'),  # the cluster copy is rsynced without .git
           'harness_source': os.environ.get('TIRX_HARNESS_SOURCE'),
           'node': socket.gethostname(), 'step': '$SLURM_JOB_ID.$SLURM_STEP_ID', 'started': '$started',
           'local_rootfs': '$rootfs', 'diff_passed': $status == 0,
           'image_bytes': os.path.getsize('$image'), 'base_image_bytes': os.path.getsize('$base_image'),
           'numsim_prebuild': json.loads(open('$work/numsim-prebuild.json').read())}, open(sys.argv[1], 'w'), indent=2)
PY
echo "candidate $image sha256:$digest rootfs $rootfs diff_status $status"
exit "$status"
