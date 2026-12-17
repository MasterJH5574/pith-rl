#!/usr/bin/env bash
# Re-promote the live sandbox image from its Weka copy, so runs no longer depend on the node and
# allocation that built it. Same image digest, so the runtime ID, task images, provenance and
# execution_sha256 are unchanged. Only image_path, tasks.*.rootfs, tasks.*.node, cpu_validation
# and state_directory change (repromote_from_weka.py), and promote_enroot_runtime.py writes them all.
#
# In one CPU Slurm step on any node of the allocation:
#   1. checks: the live runtime is the candidate's image; this checkout's executor files and
#      rl/config.json match the live ones (activation would otherwise change them for running
#      rollouts and other checkouts);
#   2. sha256 of the Weka squashfs against the candidate digest;
#   3. backup of validated/{executor,task-runtime,config}.json to validated-backups/repromote-<job>.<step>/;
#   4. the shared extraction validated-rootfs/validated-<sha12> on Weka (prepare_and_validate_tirx.sh
#      naming and marker), idempotent, removed again if the extraction fails;
#   5. localize_rootfs.localize() of the gate input on this node: the per-run path, from Weka;
#   6. validate_worker_scheduling.sh with TIRX_VALIDATED_EXECUTOR=<input> TIRX_ACTIVATE_CANDIDATE=1:
#      unit tests, isolation, concurrency, nine controls on the shared extraction,
#      promote_enroot_runtime.py, the judge round trip (run_remote_validation.sh), then the verified
#      renames of task-runtime.json, config.json and executor.json;
#   7. repromote_from_weka.py verify: only the placement changed. On failure it restores step 3.
# --stage-only stops after step 5 (no judge, nothing activated).
#
# usage: repromote_from_weka.sh [--stage-only] <candidate dir>
#        repromote_from_weka.sh --rollback <backup dir>    (any shell; plain file copies)
# Environment: TIRX_WEKA_IMAGE (default workspace/runtime/tirx-enroot/tirx-<digest>.sqsh),
#   TIRX_SHARED_ROOTFS_DIR (default workspace/runtime/tirx-enroot/validated-rootfs),
#   TIRX_REPROMOTE_ALLOW_CONFIG_CHANGE=1, TIRX_REPROMOTE_SKIP_SPACE_CHECK=1.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
RUNTIME=$PWD/workspace/runtime/tirx-enroot
validated_dir=$RUNTIME/validated
python=${TIRX_REPROMOTE_PYTHON:-$PWD/workspace/runtime/controller-venv/bin/python}
helper=setup/tirx-b200/rl/repromote_from_weka.py
names=(task-runtime.json config.json executor.json)  # activation order

# The verified copy-then-rename of validate_worker_scheduling.sh's activation.
install_file() {
  local source=$1 target=$2
  cp "$source" "$target.repromote-tmp"
  cmp "$source" "$target.repromote-tmp"
  mv "$target.repromote-tmp" "$target"
  cmp "$source" "$target"
}
restore() {
  local backup=$1 name
  (cd "$backup" && sha256sum -c --quiet SHA256SUMS)
  for name in "${names[@]}"; do install_file "$backup/$name" "$validated_dir/$name"; done
  echo "restored validated/{${names[*]}} from $backup"
}

if [[ ${1:-} == --rollback ]]; then
  restore "$(readlink -f "${2:?backup directory}")"
  exit 0
fi
stage_only=0
if [[ ${1:-} == --stage-only ]]; then stage_only=1; shift; fi
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
candidate=$(readlink -f "${1:?candidate directory}")
tag=$SLURM_JOB_ID.$SLURM_STEP_ID
out=$candidate/weka-repromote-$tag
mkdir -p "$out"
exec > >(tee -a "$out/repromote.log") 2>&1
echo "repromote $candidate on $(hostname), step $tag, $(date -u +%FT%TZ)"
digest=$("$python" -c "import sys; sys.path.insert(0, 'setup/tirx-b200/rl')
from repromote_from_weka import candidate_digest; print(candidate_digest('$candidate'))")
[[ $digest =~ ^[0-9a-f]{64}$ ]]
image=$(readlink -f "${TIRX_WEKA_IMAGE:-$RUNTIME/tirx-$digest.sqsh}")
shared_data=${TIRX_SHARED_ROOTFS_DIR:-$RUNTIME/validated-rootfs}
name=validated-${digest:0:12}
[[ $image != /tmp/* && $(readlink -m "$shared_data") != /tmp/* ]] || { echo 'Image and extraction must be on shared storage' >&2; exit 1; }

# 1. Nothing but the placement may change.
allow=()
[[ ${TIRX_REPROMOTE_ALLOW_CONFIG_CHANGE:-0} == 1 ]] && allow=(--allow-config-change)
"$python" "$helper" check --candidate "$candidate" --validated "$validated_dir" --repo "$PWD" "${allow[@]}"

# 2. The Weka copy is the image.
echo "$digest  $image" | sha256sum -c -

# 3. Backup (validate_worker_scheduling.sh also keeps previous-*.json in its evidence directory).
backup=$RUNTIME/validated-backups/repromote-$tag
mkdir -p "$backup"
for file in "${names[@]}"; do cp -p "$validated_dir/$file" "$backup/$file"; done
(cd "$backup" && sha256sum "${names[@]}" > SHA256SUMS)
echo "backup: $backup"

# 4. Shared extraction, as prepare_and_validate_tirx.sh makes it; the marker is written last.
export ENROOT_DATA_PATH=$shared_data
export ENROOT_RUNTIME_PATH=/tmp/pith-rl-tirx-repromote-run-$UID-$SLURM_JOB_ID-$SLURM_STEP_ID
export ENROOT_MAX_PROCESSORS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH"
(
  flock -x 9
  if [[ ! -e $ENROOT_DATA_PATH/$name.image-sha256 ]]; then
    if [[ -d $ENROOT_DATA_PATH/$name ]]; then enroot remove --force "$name"; fi
    if [[ ${TIRX_REPROMOTE_SKIP_SPACE_CHECK:-0} != 1 ]]; then
      # Uncompressed file bytes plus 10% and 2 GiB; Weka reports the quota'd filesystem's free space.
      need=$(unsquashfs -lln "$image" | awk '$1 ~ /^-/ {s += $3} END {printf "%.0f", s * 1.1 + 2 * 1024^3}')
      avail=$(df -B1 --output=avail "$ENROOT_DATA_PATH" | tail -n 1 | tr -d ' ')
      echo "shared extraction needs ~$((need / 1024**3)) GiB, $((avail / 1024**3)) GiB free"
      (( avail >= need )) || { echo 'Not enough shared space for the extraction' >&2; exit 1; }
    fi
    # A partial extraction would hold quota: remove it on any failure.
    trap 'enroot remove --force "$name" >/dev/null 2>&1 || rm -rf -- "$ENROOT_DATA_PATH/$name"' ERR
    enroot create --name "$name" "$image"
    printf '%s\n' "$digest" > "$ENROOT_DATA_PATH/$name.image-sha256"
    trap - ERR
  fi
) 9> "$ENROOT_DATA_PATH/create.lock"
shared=$(readlink -f "$ENROOT_DATA_PATH/$name")
echo "shared rootfs: $shared"

# The gate's input: the live executor pointed at the Weka image and extraction (checks both).
input=$out/input-executor.json
"$python" "$helper" input --candidate "$candidate" --validated "$validated_dir" \
  --image "$image" --shared-rootfs "$shared" --output "$input"

# 5. What every run does at start: a checksum-verified node-local extraction from image_path.
"$python" - "$input" <<'PY'
import json, sys
sys.path.insert(0, 'setup/tirx-b200/rl')
from localize_rootfs import localize
print('node-local rootfs from the Weka image:', localize(json.load(open(sys.argv[1]))), flush=True)
PY
if [[ $stage_only == 1 ]]; then
  echo "staged, not activated: $input"
  exit 0
fi

# 6. The activation gate (CPU checks, judge round trip, verified renames).
cpus=$("$python" -c "import json; print(json.load(open('$validated_dir/executor.json'))['sandbox_cpus'])")
gate_cpus=$("$python" -c "import json; print(json.load(open('$validated_dir/executor.json')).get('gate_cpus') or '')")
if ! TIRX_VALIDATED_EXECUTOR=$input TIRX_ACTIVATE_CANDIDATE=1 TIRX_VALIDATION_SANDBOX_CPUS=$cpus \
    TIRX_VALIDATION_GATE_CPUS=$gate_cpus \
    bash setup/tirx-b200/rl/validate_worker_scheduling.sh; then
  # A failed check leaves validated/ untouched; a failure inside the activation may not.
  for file in "${names[@]}"; do
    cmp -s "$backup/$file" "$validated_dir/$file" || { echo "gate failed after replacing $file" >&2; restore "$backup"; break; }
  done
  echo "activation gate failed; evidence in workspace/worker-scheduling/$tag" >&2
  exit 1
fi

# 7. Only the placement changed; otherwise put the previous files back.
if ! "$python" "$helper" verify --backup "$backup" --validated "$validated_dir" \
    --image "$image" --shared-rootfs "$shared" | tee "$out/verify.json"; then
  echo 'verification failed: restoring the previous validated files' >&2
  restore "$backup"
  exit 1
fi
echo "re-promoted from Weka. Evidence: workspace/worker-scheduling/$tag, $out"
echo "rollback: bash setup/tirx-b200/rl/repromote_from_weka.sh --rollback $backup"
