#!/usr/bin/env bash
# Layer the Nsight Systems and Nsight Compute CLIs onto a validated sandbox image, for reading
# profiler reports in the sandbox (nsys stats/export, ncu --import) without a GPU or network.
# The two NVIDIA .debs, pinned by SHA-256 below, are unpacked with dpkg-deb -x (no maintainer
# scripts, no apt, no dependency changes) into /opt/nvidia, and /usr/local/bin/nsys links to the
# nsys CLI; CUDA's own ncu wrapper finds /opt/nvidia/nsight-compute/<version>. Nothing else
# changes: no Python package, gate file, task file or library outside /opt/nvidia. The result is
# a new squashfs in OUT with its digest, and the file-tree diff against the base, which must list
# only additions under /opt/nvidia and the one link.
# usage (inside a CPU Slurm step, about 16 CPUs and 64 GB): build_nsight_layer.sh <executor.json> <out dir>
set -euo pipefail
: "${SLURM_JOB_ID:?Run in a Slurm allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
executor=$(readlink -f "${1:?executor.json}"); out=$(readlink -f "${2:?output directory}")
REPO=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
DEBS=(
  "nsight-systems-2026.5.2_2026.5.2.448-1_amd64.deb b413f9f49f7bc164e4c9020fec26b396019e64f5d61517e22997309a7a4c74dd"
  "nsight-compute-2026.3.1_2026.3.1.2-1_amd64.deb 0d8beea4a30c4410d59f5ad2b36457506034d99f9ff04cca481acef92bad7069"
)
DEB_CACHE=${NSIGHT_DEB_CACHE:-$out/debs}
read -r base_image base_digest < <(python3 -c "
import json; d=json.load(open('$executor'))
print(d['image_path'], d['tasks']['gemm']['source_image'].removeprefix('sha256:'))")
work=/tmp/pith-rl-nsight-layer-$UID-$SLURM_JOB_ID-$SLURM_STEP_ID
export ENROOT_DATA_PATH=$work/data ENROOT_RUNTIME_PATH=$work/run ENROOT_CACHE_PATH=$work/cache
export ENROOT_TEMP_PATH=$work/tmp ENROOT_MAX_PROCESSORS=${SLURM_CPUS_PER_TASK:-8}
export NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES= ENROOT_MOUNT_HOME=no
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH" "$out" "$DEB_CACHE"
chmod 700 "$work"
trap 'chmod -R u+w -- "$work" 2>/dev/null; rm -rf -- "$work"' EXIT
echo "== $(hostname) $(date -u +%FT%TZ) base $base_digest"

for entry in "${DEBS[@]}"; do
  read -r name sha <<< "$entry"
  if [[ ! -f $DEB_CACHE/$name ]] || [[ $(sha256sum "$DEB_CACHE/$name" | cut -d ' ' -f 1) != "$sha" ]]; then
    curl -fsSL --retry 5 -o "$DEB_CACHE/$name.part" "$REPO/$name"
    mv "$DEB_CACHE/$name.part" "$DEB_CACHE/$name"
  fi
  [[ $(sha256sum "$DEB_CACHE/$name" | cut -d ' ' -f 1) == "$sha" ]] || { echo "checksum mismatch: $name" >&2; exit 1; }
done
echo "== debs verified $(date -u +%FT%TZ)"

cp "$base_image" "$work/base.sqsh"
[[ $(sha256sum "$work/base.sqsh" | cut -d ' ' -f 1) == "$base_digest" ]] || { echo 'Base image checksum mismatch' >&2; exit 1; }
enroot create --name build "$work/base.sqsh"
rm "$work/base.sqsh"
root=$ENROOT_DATA_PATH/build
[[ ! -e $root/opt/nvidia && ! -e $root/usr/local/bin/nsys ]] || { echo 'base already has /opt/nvidia or nsys' >&2; exit 1; }
for entry in "${DEBS[@]}"; do
  read -r name sha <<< "$entry"
  dpkg-deb -x "$DEB_CACHE/$name" "$work/unpack"
done
# Only /opt/nvidia from the packages (their /usr/share docs, desktop files and the like stay out).
mkdir -p "$root/opt"
cp -a "$work/unpack/opt/nvidia" "$root/opt/nvidia"
nsys=$(cd "$root" && ls -d opt/nvidia/nsight-systems/*/bin/nsys | head -n 1)
ln -s "/$nsys" "$root/usr/local/bin/nsys"
echo "== unpacked $(date -u +%FT%TZ): /$nsys; $(du -sh "$root/opt/nvidia" | cut -f1) under /opt/nvidia"
enroot export --output "$work/candidate.sqsh" build
# The intermediates go as soon as the squashfs exists: the unpacked tree and the build rootfs.
rm -rf "$work/unpack"; enroot remove --force build
digest=$(sha256sum "$work/candidate.sqsh" | cut -d ' ' -f 1)
image=$out/tirx-$digest.sqsh
cp "$work/candidate.sqsh" "$image.tmp" && echo "$digest  $image.tmp" | sha256sum -c - && mv "$image.tmp" "$image"
rm -f "$work/candidate.sqsh"
# The file-tree diff against the base: additions only, all under /opt/nvidia, plus the link.
unsquashfs -l "$base_image" | sort > "$work/base.list"
unsquashfs -l "$image" | sort > "$work/candidate.list"
comm -23 "$work/base.list" "$work/candidate.list" > "$out/removed-$digest.txt"
comm -13 "$work/base.list" "$work/candidate.list" > "$out/added-$digest.txt"
unexpected=$(grep -vE '^squashfs-root/(opt/nvidia(/|$)|opt$|usr/local/bin/nsys$)' "$out/added-$digest.txt" | head || true)
echo "removed: $(wc -l < "$out/removed-$digest.txt"); added: $(wc -l < "$out/added-$digest.txt"); unexpected additions: ${unexpected:-none}"
[[ ! -s $out/removed-$digest.txt && -z $unexpected ]] || { echo 'the layer changed more than /opt/nvidia' >&2; exit 1; }
python3 - "$out/nsight-layer.json" <<PY
import json, sys
json.dump({'base_sha256': '$base_digest', 'image_sha256': '$digest', 'image_path': '$image',
           'debs': [line.split() for line in '''$(printf '%s\n' "${DEBS[@]}")'''.splitlines()],
           'nsys': '/$nsys', 'built': '$(date -u +%FT%TZ)'}, open(sys.argv[1], 'w'), indent=2)
PY
echo "== done $(date -u +%FT%TZ) $image"
