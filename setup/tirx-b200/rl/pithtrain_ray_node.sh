#!/usr/bin/env bash
# Inside the container (megatron_env.sh), for cluster_one_step_pithtrain.sh.
#   head <venv> <ip> <port> <output dir>: start the Ray head with eight GPUs, wait until the worker
#     adds eight more, run the PithTrain driver, then stop Ray; exits with the driver's status.
#   worker <venv> <address> <output dir>: join the head with eight GPUs until <output dir>/ray-done.
set -uo pipefail
role=$1 venv=$2
export PATH="$venv/bin:$PATH"
# Ray 2.60's head enables token authentication; the worker and the driver must present the same
# token. Both nodes' containers share HOME ($RL_RUNTIME/home on Weka), where the head keeps it.
export RAY_AUTH_MODE=token
case $role in
  head)
    ip=$3 port=$4 out=$5
    ray start --head --node-ip-address="$ip" --port="$port" --num-gpus=8 --num-cpus=48 \
      --include-dashboard=false --disable-usage-stats || exit 1
    touch "$out/ray-head-up"
    ready=0
    for _ in $(seq 1 120); do
      if python - <<'PY'
import sys
import ray
ray.init(address="auto", logging_level="ERROR")
sys.exit(0 if ray.cluster_resources().get("GPU", 0) >= 16 else 1)
PY
      then ready=1; break; fi
      sleep 10
    done
    if [[ $ready != 1 ]]; then echo "Ray worker did not join with eight GPUs" >&2; ray stop --force; exit 1; fi
    bash setup/tirx-b200/rl/run_one_step_pithtrain.sh
    rc=$?
    ray stop --force
    exit $rc;;
  worker)
    address=$3 out=$4
    ray start --address="$address" --num-gpus=8 --num-cpus=16 --disable-usage-stats || exit 1
    until [[ -f "$out/ray-done" ]]; do sleep 10; done
    ray stop --force;;
  *) echo "usage: $0 head|worker ..." >&2; exit 2;;
esac
