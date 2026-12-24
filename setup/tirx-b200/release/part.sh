#!/bin/bash
# part.sh SITE.sh TREE CHECK [BASE]: one check of the release check, as a Slurm step (drive.py starts it). It gives the check the environment of env.json and
# nothing else, writes down which files of the tree it opened, and keeps the answer as <check>/<key>/try-N.json in RELEASE_SPOOL, a folder on this node that
# drive.py makes and copies to the results at the end (collect.py): the shared disk may refuse a write. A try is kept whatever it says.
# SITE.sh sets SITE (core.py's JSON), PYTHON, own-folder helpers (make_own, drop_own) and, for the judge phase, JUDGE_* .
set -uo pipefail
tree=$(readlink -f "$2") check=$3 base=${4:-}; R=$tree/setup/tirx-b200/release; cd "$tree" || exit 1; source "$1"
[[ -w ${RELEASE_SPOOL:-} && -f $RELEASE_SPOOL/.runs/${RELEASE_RUN:-} ]] || { echo "no folder for the results: ${RELEASE_SPOOL:-}"; exit 3; }
[[ ${SLURM_STEP_ID:-} =~ ^[0-9]+$ ]] || { echo "Run it with srun, as a numbered step"; exit 2; }
L=/tmp/pith-rl-relcheck-$SLURM_JOB_ID-$SLURM_STEP_ID; make_own "$L" || exit 1; mkdir -p "$L"/{audit,out,state}
unset SLURM_IMMEDIATE SLURM_OVERLAP
ended=0  # a check that was cut before it gave an answer left no result; one that ended and could not be stored did, and then the run is not collected
cleanup() {
  set +e; trap '' TERM INT; cd /
  (( ended )) || [[ -e $L/out/result.json ]] || echo "$SLURM_JOB_ID-$SLURM_STEP_ID cut" >> "$RELEASE_SPOOL/.runs/$RELEASE_RUN"
  for w in "$L/state" "$L/out"; do timeout 60 python3 "$tree/setup/tirx-b200/rl/cancel_sandbox_steps.py" --job "$SLURM_JOB_ID" --state-root "$w" > /dev/null; done
  drop_own "$L"; [[ ! -e $L ]] || echo "LEFT $(hostname):$L"
}
trap cleanup EXIT; trap 'exit 143' TERM INT
began=$(date +%s)
echo "== $check on $(hostname) step $SLURM_JOB_ID.$SLURM_STEP_ID $(date -u +%FT%TZ) tree $(cat .source-commit)"
mapfile -t slurm < <(env | grep -E '^SLURM[A-Z]*_[A-Z0-9_]*=' | grep -v '[^[:print:]]')
mapfile -t fixed < <("$PYTHON" -c 'import json,sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' "$R/env.json")
"$PYTHON" "$R/step.py" before "$tree" "$SITE" "$check" "$L" ${base:+--base "$base"} || { echo "== not started"; exit 3; }
source "$R/layer.sh" name; source "$L/plan.sh"   # image, executor, command (step.py)
rootfs= layer=
rootfs=$(bash setup/tirx-b200/rl/prepare_local_rootfs.sh "$L/executor.json" | tail -n 1); [[ -d $rootfs ]] || { echo "no extraction of the image"; exit 3; }
layer=$(cat "$(layer_folder "$IMAGE")/path" 2>/dev/null)
[[ -f $layer ]] || { echo "no prebuilt simulator on this node: drive.py builds it first"; exit 3; }
judge=() wrap=()
if (( JUDGE )); then   # SITE.sh: JUDGE_ENV, what the tunnel needs. RELEASE_DRY=1 sends nothing.
  if [[ ${RELEASE_DRY:-0} == 1 ]]; then judge=(TIRX_KCORAL_URL=http://127.0.0.1:1 RELEASE_DRY=1 TIRX_RL_RUNTIME="$L/state")
  else port=$((21000 + SLURM_STEP_ID % 1000)); while (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; do port=$((port + 1)); done
    judge=("${JUDGE_ENV[@]}" TIRX_KCORAL_PORT=$port); wrap=(bash setup/tirx-b200/rl/with_kcoral_tunnel.sh); fi
fi
env -i HOME="$HOME" USER="${USER:-}" PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin" "${slurm[@]}" "${fixed[@]}" "${judge[@]}" PYTHONPATH="$R/audit" \
  RELEASE_AUDIT_TREE="$tree" RELEASE_AUDIT_OUT="$L/audit" RELEASE_AUDIT_SITE="$AUDIT_SITE" RELEASE_OUT="$L/out" RELEASE_STATE="$L/state" RELEASE_IMAGE="$IMAGE" RELEASE_IMAGE_PATH="$IMAGE_PATH" RELEASE_ROOTFS="$rootfs" RELEASE_LAYER="$layer" \
  RELEASE_ONLY="$ONLY" RELEASE_LANES="${RELEASE_LANES:-$LANES}" RELEASE_KEEP="$KEEP" RELEASE_SITE="$SITE" ${RELEASE_GATE_GB:+RELEASE_GATE_GB="$RELEASE_GATE_GB"} "${wrap[@]}" "${RUN[@]}" > "$L/log" 2>&1 < /dev/null; code=$?; ended=1
tail -n 40 "$L/log" | cut -c1-1500
(( JUDGE )) && [[ ${RELEASE_DRY:-0} == 1 ]] && { ended=0; rm -f "$L/out/result.json"; echo "== DRY $check exit $code (4: every kernel was built, nothing was sent or kept)"; exit $(( code != 4 )); }
"$PYTHON" "$R/step.py" after "$tree" "$SITE" "$check" "$L" ${base:+--base "$base"} --exit "$code" --seconds $(( $(date +%s) - began )); s=$?
echo "== $check exit $s after $(( $(date +%s) - began )) s"; exit $s
