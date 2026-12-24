#!/bin/bash
# layer.sh SITE.sh TREE: as a step, this node's extraction of the image and the simulator prebuilt for its CPU, which part.sh uses. Once per node and allocation.
# Also makes the folder where checks leave their results, and first copies what an earlier run left there. "layer.sh SITE.sh TREE collect" copies them and removes it.
# "layer.sh SITE.sh TREE clean" removes the prebuilt simulator; the extraction belongs to the allocation (an arm may use it) and is named, not removed.
set -uo pipefail
layer_folder() {  # IMAGE: the folder of this allocation, image and way of building; run in the tree
  echo "/tmp/pith-rl-relcheck-layer-$SLURM_JOB_ID-${1:0:12}-$(cat setup/tirx-b200/rl/prebuild_numsim* setup/tirx-b200/rl/prepare_local_rootfs.sh setup/tirx-b200/rl/controls/gemm.py setup/tirx-b200/*.py examples/tirx_agent/{enroot_worker,enroot_environment,task_registry}.py | sha256sum | cut -c1-12)"; }
[[ $1 != name ]] || return 0   # part.sh takes only the name
source "$1"; cd "$(readlink -f "$2")" || exit 1
read -r image path < <("$PYTHON" -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s["image_sha256"], s["image_path"])' "$SITE")
O=$(layer_folder "$image")
spool=/tmp/pith-rl-relcheck-spool-$(cut -c1-12 .source-commit)
into() { "$PYTHON" setup/tirx-b200/release/collect.py "$1" "$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["results"])' "$SITE")" && drop_own "$1"; }
quiet() {  # no check of any run is on this node; a step that just ended may be listed for some seconds
  local live n; for n in $(seq ${QUIET_TRIES:-12}); do
    live=$(squeue -h -s -w "${SLURMD_NODENAME:-$(hostname)}" -o '%i %j') || live='squeue failed pith-rl/relcheck-'
    live=$(grep 'pith-rl/relcheck-' <<< "$live" | grep -vE 'relcheck-(layer|collect)$') || return 0
    sleep 5; done
  echo "a check of a run is still on this node, so nothing is collected: ${live:0:300}"; return 1; }
collect() {  # this commit's results; at the start of a run ("all") also what other commits left, unless one of them may be at work here (its layer step included)
  quiet || return 1; [[ ! -d $spool ]] || into "$spool" || return 1
  [[ ${1:-} == all ]] || return 0
  local s live; live=$(squeue -h -s -w "${SLURMD_NODENAME:-$(hostname)}" -o '%i %j') || return 0
  ! grep 'pith-rl/relcheck-' <<< "$live" | grep -qvE "\.${SLURM_STEP_ID:-none} " || return 0
  for s in /tmp/pith-rl-relcheck-spool-*; do [[ $s == "$spool" ]] || ! [[ -O $s && -f $s/OWNER ]] || COLLECT_TRIES=1 into "$s"; done; return 0; }
sweep() {  # what a check left that was killed before it could clean up (part.sh): its sandboxes, then its folder
  local live d s; live=$(squeue -h -s -j "$SLURM_JOB_ID" -o %i) && [[ -n $live ]] || return 0; live=" $(sed 's/.*\.//' <<< "$live" | tr '\n' ' ') "
  for d in /tmp/pith-rl-relcheck-"$SLURM_JOB_ID"-*; do
    s=${d##*-}; [[ -O $d && $d == /tmp/pith-rl-relcheck-$SLURM_JOB_ID-$s && $s =~ ^[0-9]+$ && $live != *" $s "* ]] || continue
    [[ -e $d/out/result.json ]] || for w in /tmp/pith-rl-relcheck-spool-*/.runs/*; do ! grep -qx "$SLURM_JOB_ID-$s began" "$w" || echo "$SLURM_JOB_ID-$s cut" >> "$w"; done
    for w in "$d/state" "$d/out"; do timeout 60 python3 setup/tirx-b200/rl/cancel_sandbox_steps.py --job "$SLURM_JOB_ID" --state-root "$w" > /dev/null; done
    drop_own "$d"; echo "cleaned up after killed step $s"
  done; }
if [[ ${3:-} == clean ]]; then quiet || exit 1; sweep; drop_own "$O"; ls -d /tmp/pith-rl-tirx-rootfs-$UID-$SLURM_JOB_ID 2>/dev/null; exit 0; fi
if [[ ${3:-} == collect ]]; then sweep; [[ -d $spool ]] || { echo "the results' folder $spool is gone"; exit 1; }; collect; exit; fi
exec 8> "$O.lock"; flock 8
sweep
quiet || exit 1; collect all; [[ -d $spool ]] || make_own "$spool" || exit 1
[[ -z ${RELEASE_RUN:-} ]] || { mkdir -p "$spool/.runs" && : >> "$spool/.runs/$RELEASE_RUN"; } || exit 1   # collect.py marks this run as collected
[[ -f $O/path && -f $(cat "$O/path") ]] && { echo "$(hostname) has it"; exit 0; }
drop_own "$O"; make_own "$O" || exit 1; chmod 700 "$O"; unset SLURM_IMMEDIATE SLURM_OVERLAP
"$PYTHON" -c 'import json,sys; json.dump({"image_path": sys.argv[1], "tasks": {"gemm": {"source_image": "sha256:" + sys.argv[2]}}}, open(sys.argv[3], "w"))' "$path" "$image" "$O/image.json"
l=$(bash setup/tirx-b200/rl/prebuild_numsim_layer.sh "$O/image.json" "$O/layer" 2> "$O/err" | tail -n 1)
[[ -f $l ]] || { tail -n 20 "$O/err"; exit 1; }
echo "$l" > "$O/path"; echo "$(hostname) layer $l"
