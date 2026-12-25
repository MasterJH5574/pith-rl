#!/usr/bin/env bash
# Rollout-only step on one node: one group of twenty siblings of one task with real sandboxes and
# judge, SGLang engines on this step's eight GPUs, no trainer, no weight sync, no checkpoint. Runs in
# the cluster checkout that holds the PithTrain venv. Launch as one srun step with --nodes=1
# --gres=gpu:8 --cpus-per-task=24 --mem=300G (it uses 8.3 CPUs on average and at most 9.5 in one second, measured
# 2026-12-24). Of the node's 128 CPUs, 104 are left for the sandbox steps: twenty tool sandboxes of 4 and six CPU checks or judge builds of 4
# at once; no other limit but Slurm's holds a check back. The memory is that of the training layout's engine node
# (cluster_one_step_pithtrain.sh, which has the budget of the sandbox steps that run beside it). A step that
# leaves less than the tool sandboxes and two CPU gates is refused (sandbox_memory.py): --mem above 806G needs
# a smaller "sandbox_memory" in the config.
# The node is prepared as in cluster_one_step_pithtrain.sh: the executor, task runtime and RL config
# come from one validated directory (TIRX_SOURCE_EXECUTOR, default the live validated one; the
# config can be overridden with TIRX_RL_CONFIG), the task image is localized and verified, and
# outputs go to this node's /tmp and are published to workspace/rollout-bench/<job>.<step>-<label>.
# usage: cluster_rollout_bench.sh <label> --prompt-data setup/tirx-b200/rl/<task>.jsonl [slime args]
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
: "${SLURM_JOB_ID:?Run inside the authorized allocation}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must assign eight GPUs}"
label=${1:?Provide a label}; shift
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
python3 setup/tirx-b200/rl/check_prompt_data.py "$@"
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
source setup/tirx-b200/rl/node_local_output.sh "$PWD/workspace/rollout-bench/$SLURM_JOB_ID.$SLURM_STEP_ID-$label"
export TIRX_ENROOT_CONFIG="$TIRX_RL_OUTPUT/executor.json"
export TIRX_SOURCE_EXECUTOR=${TIRX_SOURCE_EXECUTOR:-$TIRX_RL_RUNTIME/tirx-enroot/validated/executor.json}
executor_dir=$(dirname -- "$(readlink -f -- "$TIRX_SOURCE_EXECUTOR")")
[[ -e $executor_dir/task-runtime.json ]] || executor_dir=$TIRX_RL_RUNTIME/tirx-enroot/validated
export TIRX_TASK_RUNTIME="$executor_dir/task-runtime.json"
export TIRX_RL_CONFIG=${TIRX_RL_CONFIG:-$executor_dir/config.json}
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export PITH_TIRX_JUDGE_WAIT_SECONDS=${PITH_TIRX_JUDGE_WAIT_SECONDS:-3600}
export OMP_NUM_THREADS=6
export TIRX_SANDBOX_SLOTS=${TIRX_SANDBOX_SLOTS:-24}
# The tee outlives Slurm's SIGTERM: without a reader, bash died of SIGPIPE before its exit trap published anything.
exec > >(trap '' TERM; exec tee "$TIRX_RL_OUTPUT/console.log") 2>&1
echo "label=$label executor=$TIRX_SOURCE_EXECUTOR config=$TIRX_RL_CONFIG args=$*"
uv run --no-project --python /usr/bin/python3 python - "$@" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

verification = json.loads(Path('workspace/runtime/checkpoint-verification.json').read_text())
if verification['status'] != 'passed' or verification['checkpoint'] != os.environ['TIRX_HF_CHECKPOINT']:
    raise RuntimeError('Exact checkpoint is not verified')
devices = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).split()
if len(devices) != 8:
    raise RuntimeError(f'Expected eight assigned GPUs, got {devices}')
if subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True).strip():
    raise RuntimeError('Assigned GPUs are already in use')
runtime = json.loads(Path(os.environ['TIRX_SOURCE_EXECUTOR']).read_text())
for name, expected in runtime['execution_sha256'].items():
    if hashlib.sha256((Path('examples/tirx_agent') / name).read_bytes()).hexdigest() != expected:
        raise RuntimeError('Validated executor changed: ' + name)
for task in runtime['tasks'].values():
    root = Path(task['rootfs'])
    if root.with_name(root.name + '.image-sha256').read_text().strip() != task['source_image'].removeprefix('sha256:'):
        raise RuntimeError('Task rootfs identity mismatch')
    task['node'] = socket.gethostname()
runtime['state_directory'] = str(Path(os.environ['TIRX_RL_OUTPUT']) / 'workers')
sys.path.insert(0, 'setup/tirx-b200/rl')
from localize_rootfs import check_image, cpu_model, localize, require_prebuilt
import sandbox_memory
import sandbox_widths
check_image(runtime)
print('Node-local task rootfs:', localize(runtime), cpu_model(), flush=True)
print('Prebuilt simulator:', json.dumps(require_prebuilt(runtime)), flush=True)
print('Sandbox CPUs:', sandbox_widths.apply(runtime, os.environ), flush=True)
nodes = [{'node': socket.gethostname(), 'slots': int(os.environ['TIRX_SANDBOX_SLOTS']),
          'state_directory': runtime['state_directory']}]
runtime['placement'] = {'nodes': nodes}
print('Sandbox placement:', json.dumps(nodes), flush=True)
print('Sandbox memory:', json.dumps(sandbox_memory.check(nodes, os.environ, sys.argv[1:])), flush=True)
Path(os.environ['TIRX_ENROOT_CONFIG']).write_text(json.dumps(runtime, indent=2))
print('Verified checkpoint, executor and eight idle GPUs:', devices, flush=True)
PY
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
bash -c '
  uv run --no-project --python "$PWD/workspace/runtime/controller-venv/bin/python" \
    python setup/tirx-b200/rl/probe_remote_cuda.py "$TIRX_RL_OUTPUT/judge-liveness" &&
  bash setup/tirx-b200/rl/megatron_env.sh bash -c "export PATH=\"\$0/bin:\$PATH\" RAY_AUTH_MODE=token; exec bash setup/tirx-b200/rl/run_rollout_bench.sh \"\$@\"" "$0" "$@"
' "$VENV" --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8 --sglang-server-concurrency 20 \
  --sglang-mem-fraction-static 0.8 "$@"
python3 setup/tirx-b200/rl/rollout_timeline.py "$TIRX_RL_OUTPUT" --json "$TIRX_RL_OUTPUT/timeline.json" || true
# Source-contract refusals by rule (candidates and tool results), so contract changes are judged on data.
python3 examples/tirx_agent/contract_refusals.py "$TIRX_RL_OUTPUT" --json "$TIRX_RL_OUTPUT/contract-refusals.json" || true
