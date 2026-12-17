#!/usr/bin/env bash
# Inside the container (megatron_env.sh), for cluster_one_step_pithtrain.sh.
#   head <venv> <ip> <port> <ray temp>: start the Ray head with eight GPUs, wait until the workers
#     of the other TIRX_RAY_NODES - 1 nodes (default 2 nodes in all) add eight more each, run the
#     PithTrain driver (TIRX_RUN_SCRIPT, default run_one_step_pithtrain.sh), then stop Ray; exits
#     with the driver's status.
#   worker <venv> <address> <ray temp>: join the head with eight GPUs until the head's port stops
#     answering (the driver finished and Ray stopped, or node 0 failed).
# <ray temp> is the step's node-local directory, at the same path on both nodes.
set -uo pipefail
role=$1 venv=$2
export PATH="$venv/bin:$PATH"
# Ray 2.60's head enables token authentication; the worker and the driver must present the same
# token. Both nodes' containers share HOME ($RL_RUNTIME/home on Weka), where the head keeps it.
export RAY_AUTH_MODE=token
case $role in
  head)
    ip=$3 port=$4
    export RAY_TMPDIR=$5
    ray start --head --node-ip-address="$ip" --port="$port" --num-gpus=8 --num-cpus=48 \
      --temp-dir="$RAY_TMPDIR" --include-dashboard=false --disable-usage-stats || exit 1
    gpus=$((8 * ${TIRX_RAY_NODES:-2}))
    ready=0
    for _ in $(seq 1 120); do
      if python - "$gpus" <<'PY'
import sys
import ray
ray.init(address="auto", logging_level="ERROR")
sys.exit(0 if ray.cluster_resources().get("GPU", 0) >= int(sys.argv[1]) else 1)
PY
      then ready=1; break; fi
      sleep 10
    done
    if [[ $ready != 1 ]]; then echo "Ray cluster did not reach $gpus GPUs" >&2; ray stop --force; exit 1; fi
    bash "setup/tirx-b200/rl/${TIRX_RUN_SCRIPT:-run_one_step_pithtrain.sh}"
    rc=$?
    ray stop --force
    exit $rc;;
  worker)
    address=$3
    export RAY_TMPDIR=$4
    ray start --address="$address" --num-gpus=8 --num-cpus=16 --disable-usage-stats || exit 1
    misses=0
    while (( misses < 3 )); do
      if timeout 5 bash -c 'exec 3<>"/dev/tcp/${0%:*}/${0##*:}"' "$address" 2>/dev/null; then
        misses=0
      else
        misses=$((misses + 1))
      fi
      sleep 10
    done
    ray stop --force;;
  *) echo "usage: $0 head|worker ..." >&2; exit 2;;
esac
