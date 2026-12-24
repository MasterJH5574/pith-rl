#!/usr/bin/env bash
# Inside the container (megatron_env.sh), for cluster_one_step_pithtrain.sh.
#   head <venv> <ip> <port> <ray temp>: start the Ray head with eight GPUs, wait until the worker
#     adds eight more, run the PithTrain driver (TIRX_RUN_SCRIPT, default run_one_step_pithtrain.sh),
#     then stop Ray; exits with the driver's status.
#   worker <venv> <address> <ray temp>: join the head with eight GPUs until the head's port stops
#     answering (the driver finished and Ray stopped, or node 0 failed).
# <ray temp> is the step's node-local directory, at the same path on both nodes.
set -uo pipefail
role=$1 venv=$2
export PATH="$venv/bin:$PATH"
# Ray 2.60's head enables token authentication; the worker and the driver must present the same
# token. Both nodes' containers share HOME ($RL_RUNTIME/home on Weka), where the head keeps it.
export RAY_AUTH_MODE=token
start=(ray start) stop=(ray stop --force)
if [[ ${TIRX_DRY_RUN:-0} == 1 ]]; then
  # A dry run has no GPU (trial_step.sh) and shares its nodes with running arms. Ray refuses more GPUs than
  # CUDA_VISIBLE_DEVICES lists, so only `ray start` sees eight. `ray stop` kills every Ray of this account on the
  # host: stop only the processes that name this step's session directory; their workers exit with them.
  start=(dry_run_start) stop=(dry_run_stop)
  dry_run_start() {
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ray start "$@" --num-cpus=4 --min-worker-port=0 --max-worker-port=0
  }
  dry_run_stop() {
    local signal process line
    for signal in TERM KILL; do
      for process in /proc/[0-9]*; do
        line=$({ tr '\0' ' ' < "$process/cmdline"; } 2>/dev/null) || continue
        [[ $line != *"${RAY_TMPDIR:?}/session_"* ]] || kill -"$signal" "${process#/proc/}" 2>/dev/null
      done
      sleep 5
    done
  }
fi
case $role in
  head)
    ip=$3 port=$4
    export RAY_TMPDIR=$5
    "${start[@]}" --head --node-ip-address="$ip" --port="$port" --num-gpus=8 --num-cpus=48 \
      --temp-dir="$RAY_TMPDIR" --include-dashboard=false --disable-usage-stats || exit 1
    ready=0
    for _ in $(seq 1 120); do
      if python - "$ip:$port" <<'PY'  # not "auto", which may find another run's Ray on this host
import sys
import ray
ray.init(address=sys.argv[1], logging_level="ERROR")
sys.exit(0 if ray.cluster_resources().get("GPU", 0) >= 16 else 1)
PY
      then ready=1; break; fi
      sleep 10
    done
    if [[ $ready != 1 ]]; then echo "Ray worker did not join with eight GPUs" >&2; "${stop[@]}"; exit 1; fi
    bash "setup/tirx-b200/rl/${TIRX_RUN_SCRIPT:-run_one_step_pithtrain.sh}"
    rc=$?
    "${stop[@]}"
    exit $rc;;
  worker)
    address=$3
    export RAY_TMPDIR=$4
    "${start[@]}" --address="$address" --num-gpus=8 --num-cpus=16 --disable-usage-stats || exit 1
    misses=0
    while (( misses < 3 )); do
      if timeout 5 bash -c 'exec 3<>"/dev/tcp/${0%:*}/${0##*:}"' "$address" 2>/dev/null; then
        misses=0
      else
        misses=$((misses + 1))
      fi
      sleep 10
    done
    "${stop[@]}";;
  *) echo "usage: $0 head|worker ..." >&2; exit 2;;
esac
