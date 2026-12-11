#!/usr/bin/env bash
# The kernel runner's load test (loadtest_gpu_run.py, RUN_KERNEL.md) inside one plain step on a GPU node
# that can reach the judge, for example:
#   env -u SLURM_OVERLAP srun --jobid=<job> --partition=lowprio --nodes=1 --ntasks=1 -w <node> \
#     --cpus-per-task=32 --mem=256G --gres=none -t 90 bash loadtest_gpu_run.sh <executor.json> <output> < /dev/null
# It uses no GPU of the node: the Enroot build sandboxes are CPU steps of the same job, and all GPU work
# happens on the judge. It extracts the image node-locally, reuses a judge tunnel already listening on
# this node (8901 or 18901) or opens its own forwarding-only one on a private port, and closes it on exit.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
executor=$(readlink -f "${1:?executor.json}"); out=${2:?output directory}
mkdir -p "$out/runtime"
C=${TIRX_CHECKOUT_FOR_VENV:-/mnt/weka/home/hao.kang/pith-rl/image-v12i-checkout}
PY=$(readlink -f "$C/.venv-pithtrain")/bin/python
export PATH=$(dirname "$PY"):$PATH TIRX_RL_RUNTIME=$out/runtime PITH_TIRX_JUDGE_WAIT_SECONDS=900 PYTHONDONTWRITEBYTECODE=1
echo "== $(hostname) $(date -u +%FT%TZ) gpus=[${CUDA_VISIBLE_DEVICES:-none}]"
for port in 8901 18901; do
  if "$PY" -c "import urllib.request,json; json.load(urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=5))" 2>/dev/null; then
    export TIRX_KCORAL_URL=http://127.0.0.1:$port; echo "existing tunnel $port"; break
  fi
done
if [ -z "${TIRX_KCORAL_URL:-}" ]; then
  port=$((20000 + ${SLURM_JOB_ID:-0} % 10000)); K=$C/workspace/ssh
  ssh -NT -i $K/kcoral -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes \
    -o UserKnownHostsFile=$K/known_hosts -o ControlMaster=no -o ControlPath=none -o ConnectTimeout=10 \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L 127.0.0.1:$port:127.0.0.1:8901 ruihangl@catalyst-fleet1.cs.cmu.edu &
  tunnel=$!; trap 'kill $tunnel 2>/dev/null' EXIT
  for i in $(seq 30); do
    "$PY" -c "import urllib.request,json; h=json.load(urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=5)); print('own tunnel', h.get('status'), h.get('instance_id'))" 2>/dev/null \
      && { export TIRX_KCORAL_URL=http://127.0.0.1:$port; break; }
    sleep 1
  done
fi
[ -n "${TIRX_KCORAL_URL:-}" ] || { echo "no judge reachable"; exit 3; }
export LOADTEST_ROOTFS=$(bash setup/tirx-b200/rl/prepare_local_rootfs.sh "$executor" | tail -n 1)
echo "rootfs $LOADTEST_ROOTFS"
timeout 5400 "$PY" setup/tirx-b200/rl/loadtest_gpu_run.py "$executor" "$out" ${LOADTEST_TASK:-silu_and_mul} \
  ${LOADTEST_EVALS:-20} ${LOADTEST_RUNS:-40}
echo "== done $(date -u +%FT%TZ) exit $?"
