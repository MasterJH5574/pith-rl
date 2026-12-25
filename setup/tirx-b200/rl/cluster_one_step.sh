#!/usr/bin/env bash
# One eight-GPU Slurm step owns this isolated experiment and its Ray session: the PP4 trainer on four
# GPUs and the rollout engines on the other four (run_one_step.sh).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
: "${SLURM_JOB_ID:?Run inside the authorized allocation}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must assign eight idle GPUs}"
mode=one-step
if [[ ${1:-} == --startup-only ]]; then
  mode=startup
  export TIRX_STARTUP_ONLY=1
elif [[ ${1:-} == --optimizer-only ]]; then
  mode=optimizer
  export TIRX_OPTIMIZER_ONLY=1
else
  export TIRX_CONTEXT_REPLAY_RESULT=${1:?Supply a passed broad-replay result.json}
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export TIRX_CONTAINER_ENGINE=enroot TIRX_TRAINING_SLURM=1 TIRX_SANDBOX_BACKEND=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
# Outputs, checkpoint and Ray temp stay on this node; results are copied here at exit.
source setup/tirx-b200/rl/node_local_output.sh "$PWD/workspace/$mode/$SLURM_JOB_ID.$SLURM_STEP_ID"
exec > >(tee "$TIRX_RL_OUTPUT/console.log") 2>&1
export TIRX_ENROOT_CONFIG="$TIRX_RL_OUTPUT/executor.json"
export TIRX_TASK_RUNTIME="$TIRX_RL_RUNTIME/tirx-enroot/validated/task-runtime.json"
export TIRX_RL_CONFIG="$TIRX_RL_RUNTIME/tirx-enroot/validated/config.json"
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export PITH_TIRX_JUDGE_WAIT_SECONDS=${PITH_TIRX_JUDGE_WAIT_SECONDS:-3600}
export OMP_NUM_THREADS=6
export TIRX_RAY_NUM_GPUS=8
uv run --no-project --python /usr/bin/python3 python - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess

sources = [*Path('setup/tirx-b200').glob('*.py'),
           *Path('setup/tirx-b200/upstream').glob('*'),
           Path('setup/tirx-b200/harness-calibration.json'), *Path('setup/tirx-b200/tasks').glob('*.json'),
           *Path('setup/tirx-b200/prompts').glob('*.txt'),
           *Path('examples/tirx_agent').glob('*.py'), *Path('setup/tirx-b200/rl').glob('*.py'),
           *Path('setup/tirx-b200/rl').glob('*.sh'), *Path('slime/backends/megatron_utils').rglob('*.py'),
           *Path('slime_plugins/models').glob('*.py'), Path('slime/utils/data.py')]
Path(os.environ['TIRX_RL_OUTPUT'], 'source-manifest.json').write_text(json.dumps(
    {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}, indent=2))
if os.environ.get('TIRX_STARTUP_ONLY') != '1' and os.environ.get('TIRX_OPTIMIZER_ONLY') != '1':
    report = json.loads(Path(os.environ['TIRX_CONTEXT_REPLAY_RESULT']).read_text())
    # A passed single-capture replay, or group evidence (validated in full by one_step_driver.py).
    if (report.get('kind') != 'group_replay'
            and (report.get('status') != 'passed' or len(report.get('contexts', [])) != 3)):
        raise RuntimeError('Broad replay has not passed')
verification = json.loads(Path('workspace/runtime/checkpoint-verification.json').read_text())
if verification['status'] != 'passed' or verification['checkpoint'] != os.environ['TIRX_HF_CHECKPOINT']:
    raise RuntimeError('Exact checkpoint is not verified')
devices = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip().splitlines()
expected_devices = 4 if os.environ.get('TIRX_OPTIMIZER_ONLY') == '1' else 8
if len(devices) != expected_devices:
    raise RuntimeError(f'Expected {expected_devices} assigned GPUs, got {devices}')
processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True).strip()
if processes:
    raise RuntimeError('Assigned GPUs are already in use: ' + processes)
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
from localize_rootfs import localize, require_prebuilt
print('Node-local task rootfs:', localize(runtime), flush=True)
print('Prebuilt simulator:', json.dumps(require_prebuilt(runtime)), flush=True)
Path(os.environ['TIRX_ENROOT_CONFIG']).write_text(json.dumps(runtime, indent=2))
print('Verified checkpoint, applicable gates and assigned idle devices:', devices, flush=True)
PY
if [[ $mode == optimizer ]]; then
  if [[ ${TIRX_INITIAL_RECOVERY:-0} == 1 ]]; then
    bash setup/tirx-b200/rl/megatron_env.sh bash setup/tirx-b200/rl/run_one_step.sh --optimizer-only --recovery-save
    bash setup/tirx-b200/rl/megatron_env.sh bash setup/tirx-b200/rl/run_one_step.sh --optimizer-only --recovery-restore \
      --load "$TIRX_RL_OUTPUT/checkpoint"
  else
    bash setup/tirx-b200/rl/megatron_env.sh bash setup/tirx-b200/rl/run_one_step.sh --optimizer-only
  fi
  cat "$TIRX_RL_OUTPUT"/optimizer-probe*rank-*.json
  exit 0
elif [[ $mode == startup ]]; then
  bash setup/tirx-b200/rl/megatron_env.sh bash setup/tirx-b200/rl/run_one_step.sh --startup-only
else
  bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
  bash -c '
    uv run --no-project --python "$PWD/workspace/runtime/controller-venv/bin/python" \
      python setup/tirx-b200/rl/probe_remote_cuda.py "$TIRX_RL_OUTPUT/judge-liveness" &&
    bash setup/tirx-b200/rl/megatron_env.sh bash setup/tirx-b200/rl/run_one_step.sh
  '
fi
cat "$TIRX_RL_OUTPUT/driver-result.json"
