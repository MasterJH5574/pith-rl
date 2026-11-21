#!/usr/bin/env bash
# The PithTrain arm of the one-step run on two nodes of one Slurm allocation: one srun step with
# --nodes=2 --ntasks-per-node=1 --gres=gpu:8, run in the cluster checkout that holds the PithTrain
# venv (.venv-pithtrain). Both tasks run this script:
#   node 0: verification, then one container that starts the Ray head with its eight GPUs (the
#           trainer, pp1 x cp8), waits for node 1, and runs the driver (run_one_step_pithtrain.sh);
#   node 1: one container that joins the head as a Ray worker exposing its eight GPUs (the SGLang
#           engines, run_one_step_pithtrain.sh) once the head's Ray port answers, and leaves when
#           it stops answering. No marker file: nothing here needs storage both nodes share.
# The actor placement group (eight bundles, created first, PACK) can only fit on node 0, and the
# rollout group then takes node 1's eight GPUs. Sandbox steps run on node 0 (executor node).
# Each node writes only to its own /tmp (node_local_output.sh) and copies its results to the shared
# workspace at exit; the checkpoint stays on node 0. Launch with srun --kill-on-bad-exit=1, so a
# failed head also ends the worker.
# cluster_async_pithtrain.sh runs the asynchronous multi-step run through this script on the same
# layout: it sets TIRX_RUN_SCRIPT (what node 0 runs) and TIRX_RESULTS_ROOT (where results go).
# usage: cluster_one_step_pithtrain.sh <passed PithTrain broad-replay result.json> <step-0 DCP root>
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
: "${SLURM_JOB_ID:?Run inside the authorized allocation}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must assign eight GPUs per node}"
export TIRX_CONTEXT_REPLAY_RESULT=${1:?Supply a passed PithTrain broad-replay result.json}
export TIRX_PITHTRAIN_LOAD=$(readlink -f "${2:?Supply the step-0 DCP root (holding torch-dcp/)}")
node=${SLURM_NODEID:?}
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
RL_REPO=$PWD
# The venv may be a symlink to another checkout's (a scratch copy of the repo): mount its real path.
VENV=$(readlink -f "$RL_REPO/.venv-pithtrain")
PITHTRAIN_DIR=$(python3 -c "import json;print(json.load(open('$VENV/environment-versions.json'))['pithtrain_dir'])")
BASE_PYTHON=$(dirname "$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")")
export TIRX_PITHTRAIN_SRC=${TIRX_PITHTRAIN_SRC:-$PITHTRAIN_DIR}
CONTROLLER_WORKSPACE=$(sed -n 's#^home = \(.*/workspace\)/.*#\1#p' workspace/runtime/controller-venv/pyvenv.cfg)
export TIRX_EXTRA_RO_MOUNTS="$BASE_PYTHON,$PITHTRAIN_DIR,$TIRX_PITHTRAIN_SRC,$CONTROLLER_WORKSPACE"
[[ $VENV == "$RL_REPO"/* ]] || TIRX_EXTRA_RO_MOUNTS="$TIRX_EXTRA_RO_MOUNTS,$VENV"
export TIRX_CONTAINER_ENGINE=enroot TIRX_TRAINING_SLURM=1 TIRX_SANDBOX_BACKEND=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
export TIRX_RUN_SCRIPT=${TIRX_RUN_SCRIPT:-run_one_step_pithtrain.sh}
source setup/tirx-b200/rl/node_local_output.sh \
  "$PWD/${TIRX_RESULTS_ROOT:-workspace/one-step-pithtrain}/$SLURM_JOB_ID.$SLURM_STEP_ID"
export TIRX_ENROOT_CONFIG="$TIRX_RL_OUTPUT/executor.json"
export TIRX_TASK_RUNTIME="$TIRX_RL_RUNTIME/tirx-enroot/validated/task-runtime.json"
export TIRX_RL_CONFIG="$TIRX_RL_RUNTIME/tirx-enroot/validated/config.json"
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export PITH_TIRX_JUDGE_WAIT_SECONDS=${PITH_TIRX_JUDGE_WAIT_SECONDS:-3600}
export OMP_NUM_THREADS=6
head_host=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | head -1)
head_ip=$(getent ahostsv4 "$head_host" | awk 'NR==1{print $1}')
port=$((6400 + SLURM_STEP_ID % 500))
export TIRX_RAY_ADDRESS="$head_ip:$port"

if [[ $node != 0 ]]; then
  exec > "$TIRX_RL_OUTPUT/worker-node$node.log" 2>&1
  # Node 0 verifies, localizes the task image and probes the judge before it starts Ray. Bounded,
  # in case it dies without srun ending this task.
  deadline=$((SECONDS + ${TIRX_RAY_HEAD_WAIT_SECONDS:-7200}))
  until timeout 5 bash -c 'exec 3<>"/dev/tcp/$0/$1"' "$head_ip" "$port" 2>/dev/null; do
    if (( SECONDS > deadline )); then echo "Ray head $TIRX_RAY_ADDRESS never answered" >&2; exit 1; fi
    sleep 5
  done
  bash setup/tirx-b200/rl/megatron_env.sh bash setup/tirx-b200/rl/pithtrain_ray_node.sh \
    worker "$VENV" "$TIRX_RAY_ADDRESS" "$TIRX_RAY_TEMP"
  exit 0
fi

exec > >(tee "$TIRX_RL_OUTPUT/console.log") 2>&1
uv run --no-project --python /usr/bin/python3 python - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess

sources = [*Path('setup/tirx-b200').glob('*.py'), *Path('examples/tirx_agent').glob('*.py'),
           *Path('setup/tirx-b200/rl').glob('*.py'), *Path('setup/tirx-b200/rl').glob('*.sh'),
           *Path('slime/backends/pithtrain_utils').rglob('*.py'), Path('slime/utils/data.py')]
Path(os.environ['TIRX_RL_OUTPUT'], 'source-manifest.json').write_text(json.dumps(
    {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}, indent=2))
report = json.loads(Path(os.environ['TIRX_CONTEXT_REPLAY_RESULT']).read_text())
# A passed single-capture replay, or group evidence (validated in full by one_step_driver.py).
if (report.get('kind') != 'group_replay'
        and (report.get('status') != 'passed' or len(report.get('contexts', [])) != 3)):
    raise RuntimeError('PithTrain broad replay has not passed')
verification = json.loads(Path('workspace/runtime/checkpoint-verification.json').read_text())
if verification['status'] != 'passed' or verification['checkpoint'] != os.environ['TIRX_HF_CHECKPOINT']:
    raise RuntimeError('Exact checkpoint is not verified')
if not Path(os.environ['TIRX_PITHTRAIN_LOAD'], 'torch-dcp', '00000000').is_dir():
    raise RuntimeError('Missing the step-0 DCP checkpoint')
devices = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).split()
if len(devices) != 8:
    raise RuntimeError(f'Expected eight assigned GPUs, got {devices}')
if subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True).strip():
    raise RuntimeError('Assigned GPUs are already in use')
runtime = json.loads(Path('workspace/runtime/tirx-enroot/validated/executor.json').read_text())
for name, expected in runtime['execution_sha256'].items():
    if hashlib.sha256((Path('examples/tirx_agent') / name).read_bytes()).hexdigest() != expected:
        raise RuntimeError('Validated executor changed: ' + name)
for task in runtime['tasks'].values():
    root = Path(task['rootfs'])
    if root.with_name(root.name + '.image-sha256').read_text().strip() != task['source_image'].removeprefix('sha256:'):
        raise RuntimeError('Task rootfs identity mismatch')
    task['node'] = socket.gethostname()
runtime['state_directory'] = str(Path(os.environ['TIRX_RL_OUTPUT']) / 'workers')
# Sandboxes read a verified node-local extraction of the same image, not the shared one.
import sys
sys.path.insert(0, 'setup/tirx-b200/rl')
from localize_rootfs import localize
print('Node-local task rootfs:', localize(runtime), flush=True)
Path(os.environ['TIRX_ENROOT_CONFIG']).write_text(json.dumps(runtime, indent=2))
print('Verified checkpoint, PithTrain replay gate, step-0 DCP and eight idle GPUs:', devices, flush=True)
PY
echo "Ray head $TIRX_RAY_ADDRESS"
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
bash -c '
  uv run --no-project --python "$PWD/workspace/runtime/controller-venv/bin/python" \
    python setup/tirx-b200/rl/probe_remote_cuda.py "$TIRX_RL_OUTPUT/judge-liveness" &&
  bash setup/tirx-b200/rl/megatron_env.sh bash setup/tirx-b200/rl/pithtrain_ray_node.sh \
    head "$0" "$1" "$2" "$TIRX_RAY_TEMP"
' "$VENV" "$head_ip" "$port"
cat "$TIRX_RL_OUTPUT/driver-result.json"
