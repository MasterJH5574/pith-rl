#!/usr/bin/env bash
# Rollout-only benchmark step on one node: the one-step's twenty-sibling group with real sandboxes
# and judge, engines on all GPUs of this step, no trainer. Runs in the cluster checkout that holds
# the PithTrain venv (SGLang 0.5.20). Remaining arguments go to run_rollout_bench.sh.
# usage: cluster_rollout_bench.sh <label> --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8 ...
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
: "${SLURM_JOB_ID:?Run inside the authorized allocation}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must assign GPUs}"
label=${1:?Provide a label}; shift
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
export TIRX_RL_OUTPUT="$PWD/workspace/rollout-bench-e2e/$SLURM_JOB_ID.$SLURM_STEP_ID-$label"
export TIRX_ENROOT_CONFIG="$TIRX_RL_OUTPUT/executor.json"
export TIRX_TASK_RUNTIME="$TIRX_RL_RUNTIME/tirx-enroot/validated/task-runtime.json"
export TIRX_RL_CONFIG="$TIRX_RL_RUNTIME/tirx-enroot/validated/config.json"
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export PITH_TIRX_JUDGE_WAIT_SECONDS=${PITH_TIRX_JUDGE_WAIT_SECONDS:-3600}
export OMP_NUM_THREADS=6
mkdir -p "$TIRX_RL_OUTPUT"
exec > >(tee "$TIRX_RL_OUTPUT/console.log") 2>&1
echo "label=$label args=$*"
python3 - <<'PY'
import hashlib, json, os, socket, subprocess
from pathlib import Path
verification = json.loads(Path('workspace/runtime/checkpoint-verification.json').read_text())
if verification['status'] != 'passed' or verification['checkpoint'] != os.environ['TIRX_HF_CHECKPOINT']:
    raise RuntimeError('Exact checkpoint is not verified')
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
from localize_rootfs import localize, seed_gate_build_cache
print('Node-local task rootfs:', localize(runtime), flush=True)
print('CPU gate build-cache seed:', seed_gate_build_cache(runtime), flush=True)
Path(os.environ['TIRX_ENROOT_CONFIG']).write_text(json.dumps(runtime, indent=2))
print('Verified checkpoint, validated executor and idle GPUs', flush=True)
PY
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
  bash setup/tirx-b200/rl/megatron_env.sh bash -c 'export PATH="$0/bin:$PATH" RAY_AUTH_MODE=token; exec bash setup/tirx-b200/rl/run_rollout_bench.sh "$@"' \
  "$VENV" "$@"
python3 setup/tirx-b200/rl/rollout_timeline.py "$TIRX_RL_OUTPUT" --json "$TIRX_RL_OUTPUT/timeline.json"
