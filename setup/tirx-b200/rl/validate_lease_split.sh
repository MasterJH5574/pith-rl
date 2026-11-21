#!/usr/bin/env bash
# Validate the split judge measure (G1, G3-G6 of validate_lease_split.py) on one GPU of our own
# node, against a private kcoral server bound to 127.0.0.1 inside this step. No port is exposed.
#
# Run as a Slurm step with one GPU, from the cluster checkout:
#   env -u SLURM_OVERLAP srun --jobid=$ALLOC --partition=lowprio --exact --nodes=1 --ntasks=1 \
#     --nodelist=$NODE --cpus-per-task=16 --cpu-bind=cores --gres=gpu:1 --mem=128G --time=90 \
#     --job-name=pith-rl/lease-split bash setup/tirx-b200/rl/validate_lease_split.sh
# NODE should be the node holding the validated Enroot executor's rootfs (its tasks.gemm.node),
# where our reference GEMM build runs. Otherwise build there first in a CPU step (--gres=none):
#   env TIRX_SANDBOX_BACKEND=enroot TIRX_ENROOT_CONFIG=$PWD/workspace/runtime/tirx-enroot/validated/executor.json \
#     ~/kcoral-fair-test/venv/bin/python setup/tirx-b200/rl/validate_lease_split.py workspace/lease-split/build --build-only
# and pass LEASE_SPLIT_ARTIFACTS=$PWD/workspace/lease-split/build/reference-artifacts to this step.
#
# Environment (all optional):
#   KCORAL_PYTHON    Python of the server: kcoral at 33532ab (fair lease policy) with GPU torch,
#                    tvm_tirx 0.1.0, flashinfer and cupti-python. Default: the kcoral fair-lease
#                    test venv, ~/kcoral-fair-test/venv/bin/python.
#   CLIENT_PYTHON    Python of our build and client. Default: KCORAL_PYTHON.
#   TIRX_ENROOT_CONFIG  executor for our reference GEMM build (default: the validated one).
#   LEASE_SPLIT_ARTIFACTS  a directory with prepare.json, reference.so, candidate.so: skip the build.
#   LEASE_SPLIT_ARGS extra validate_lease_split.py arguments, e.g. "--skip-timeout".
# Evidence goes to node-local /tmp first and is published to workspace/lease-split/<job>.<step>.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
final="$PWD/workspace/lease-split/$SLURM_JOB_ID.$SLURM_STEP_ID"
output="/tmp/pith-rl-lease-split-$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output/tmp"
exec > >(tee "$output/console.log") 2>&1
server=
cleanup() {
  local code=$?
  set +e
  if [[ -n $server ]]; then
    kill "$server" 2>/dev/null; wait "$server" 2>/dev/null
  fi
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$output/gpu-after.txt" 2>&1
  printf 'exit_code=%s\n' "$code" > "$output/exit-status.txt"
  rm -rf "$output/tmp"  # sandbox scratch of the server
  for attempt in $(seq 1 30); do
    mkdir -p "$final" && cp -r "$output/." "$final/" && break
    echo "publish attempt $attempt failed; retrying in 60 s" >&2; sleep 60
  done
  echo "evidence: $final (node-local copy: $(hostname):$output)"
}
trap cleanup EXIT

server_python=${KCORAL_PYTHON:-$HOME/kcoral-fair-test/venv/bin/python}
client_python=${CLIENT_PYTHON:-$server_python}
echo "host $(hostname) job $SLURM_JOB_ID.$SLURM_STEP_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

# Preflight: the tools our sandbox launch uses, unprivileged namespaces, the server runtime,
# and an idle GPU that is NVML index 0 (remote_executor binds that device into the sandbox, as
# on the single-GPU judge, and the server is started with --gpus 0).
command -v bwrap >/dev/null || { echo 'bwrap is not on PATH; the judge sandbox needs bubblewrap' >&2; exit 3; }
[[ -x /usr/bin/prlimit ]] || { echo '/usr/bin/prlimit is missing' >&2; exit 3; }
bwrap --unshare-all --unshare-user --die-with-parent --ro-bind / / --proc /proc --dev /dev -- /bin/true \
  || { echo 'unprivileged bubblewrap namespaces are unavailable on this node' >&2; exit 3; }
apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader)
if [[ -n $apps ]]; then echo "GPU busy, aborting: $apps" >&2; exit 3; fi
"$server_python" - "$output/preflight.json" <<'PY'
import argparse, json, pathlib, subprocess, sys
import torch, tvm_tirx, kcoral
from kcoral.server.cli import build_parser
policy = next(a for a in build_parser()._actions if '--lease-policy' in a.option_strings)
if 'fair' not in policy.choices:
    raise SystemExit('this kcoral has no fair lease policy; use the 33532ab build')
import cupti  # the server needs it to verify cpu_only runs
if not torch.cuda.is_available():
    raise SystemExit('no visible GPU in this step')
visible = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid)
nvml = dict(line.split(', ') for line in subprocess.run(
    ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], capture_output=True, text=True,
    check=True).stdout.splitlines())
source = pathlib.Path(kcoral.__file__).resolve().parents[2]
commit = subprocess.run(['git', '-C', str(source), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
report = {'python': sys.executable, 'kcoral': kcoral.__file__, 'kcoral_commit': commit or None,
          'torch': torch.__version__, 'tvm_tirx': tvm_tirx.__version__, 'gpu': torch.cuda.get_device_name(0),
          'visible_uuid': visible, 'nvml': nvml}
pathlib.Path(sys.argv[1]).write_text(json.dumps(report, indent=2))
print(json.dumps(report))
if nvml.get('0') != visible:
    raise SystemExit(f'the allocated GPU {visible} is not NVML index 0 ({nvml}); the judge sandbox binds index 0')
PY

port=$("$server_python" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
url="http://127.0.0.1:$port"
# kcoral pins its workers by --gpus; CUDA_VISIBLE_DEVICES would select nothing there.
env -u CUDA_VISIBLE_DEVICES TMPDIR="$output/tmp" "$server_python" -m kcoral server \
  --host 127.0.0.1 --port "$port" --gpus 0 --sandbox none --max-requests-per-worker 64 --lease-policy fair \
  --log-dir "$output/server-logs" --disk-cache-dir "" --no-log-console > "$output/server.log" 2>&1 &
server=$!
for _ in $(seq 1 150); do
  if "$server_python" -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1] + "/health", timeout=2)' "$url" 2>/dev/null; then
    break
  fi
  kill -0 "$server" 2>/dev/null || { echo 'kcoral server exited' >&2; tail -50 "$output/server.log" >&2; exit 4; }
  sleep 2
done
echo "kcoral server $url (pid $server)"

export TIRX_SANDBOX_BACKEND=enroot
export TIRX_ENROOT_CONFIG=${TIRX_ENROOT_CONFIG:-"$PWD/workspace/runtime/tirx-enroot/validated/executor.json"}
args=()
if [[ -n ${LEASE_SPLIT_ARTIFACTS:-} ]]; then args+=(--artifacts "$LEASE_SPLIT_ARTIFACTS"); fi
# shellcheck disable=SC2086
"$client_python" setup/tirx-b200/rl/validate_lease_split.py "$output/validation" --url "$url" \
  --server-log-dir "$output/server-logs" "${args[@]}" ${LEASE_SPLIT_ARGS:-}
