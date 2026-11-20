#!/usr/bin/env bash
# The PithTrain arm's probability gate on eight allocated GPUs of one node, in the cluster checkout
# that holds the PithTrain venv (.venv-pithtrain: PithTrain + SGLang 0.5.20 + slime).
#   1. Capture: the same fresh diagnostic kernel episode as cluster_smoke.sh --contexts (real tools,
#      early compaction), served by SGLang 0.5.20 from the venv under the training recipe:
#      TIRX_ROLLOUT_RECIPE=deterministic-v0 (default: deterministic inference, no radix cache, no
#      CUDA graphs, TP1 on the first GPU) or fast-v1 (graphs and radix cache, TP TIRX_CAPTURE_TP,
#      default 8, on the first GPUs).
#   2. Replay: frozen PithTrain (pp1 x cp8 by default, TIRX_REPLAY_CP; FSDP over all eight GPUs) scores the same contexts through the
#      PithTrain backend's micro-batch and log-prob path; the batch alignment check admits and the
#      strict per-context and per-episode report is recorded, as megatron_context_replay.py.
# usage: cluster_pithtrain_contexts.sh [--replay-only <contexts.json>]
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
: "${SLURM_JOB_ID:?Run inside the authorized Slurm allocation}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must assign eight GPUs}"
replay_input=
if [[ ${1:-} == --replay-only ]]; then replay_input=${2:?Provide an existing contexts.json}; fi
RL_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$RL_REPO"
# The venv may be a symlink to another checkout's (a scratch copy of the repo): mount its real path.
VENV=$(readlink -f "$RL_REPO/.venv-pithtrain")
PITHTRAIN_DIR=$(python3 -c "import json;print(json.load(open('$VENV/environment-versions.json'))['pithtrain_dir'])")
# The venv interpreter is a symlink chain inside uv's managed-Python directory: mount all of it.
BASE_PYTHON=$(dirname "$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")")
# The trainer source: the venv's editable checkout unless TIRX_PITHTRAIN_SRC pins another copy.
export TIRX_PITHTRAIN_SRC=${TIRX_PITHTRAIN_SRC:-$PITHTRAIN_DIR}
# The controller venv's interpreter link names the workspace through the checkout it was built in.
CONTROLLER_WORKSPACE=$(sed -n 's#^home = \(.*/workspace\)/.*#\1#p' workspace/runtime/controller-venv/pyvenv.cfg)
export TIRX_EXTRA_RO_MOUNTS="$BASE_PYTHON,$PITHTRAIN_DIR,$TIRX_PITHTRAIN_SRC,$CONTROLLER_WORKSPACE"
[[ $VENV == "$RL_REPO"/* ]] || TIRX_EXTRA_RO_MOUNTS="$TIRX_EXTRA_RO_MOUNTS,$VENV"
export TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
export TIRX_MEGATRON_SMOKE_OUTPUT="$RL_REPO/workspace/pithtrain-contexts/$SLURM_JOB_ID.$SLURM_STEP_ID"
export TIRX_PITHTRAIN_REPLAY_OUTPUT="$TIRX_MEGATRON_SMOKE_OUTPUT"
export OMP_NUM_THREADS=4
mkdir -p "$TIRX_MEGATRON_SMOKE_OUTPUT"
echo "Output: $TIRX_MEGATRON_SMOKE_OUTPUT"
cp "$VENV/environment-versions.json" "$TIRX_MEGATRON_SMOKE_OUTPUT/"
echo "{\"pithtrain_src\": \"$TIRX_PITHTRAIN_SRC\"}" > "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer-source.json"
python3 - <<'PY'
import json, os, subprocess
from pathlib import Path
verification = json.loads(Path('workspace/runtime/checkpoint-verification.json').read_text())
if verification['status'] != 'passed' or verification['checkpoint'] != os.environ['TIRX_HF_CHECKPOINT']:
    raise RuntimeError('Exact checkpoint is not verified')
devices = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).split()
if len(devices) != 8:
    raise RuntimeError(f'Expected eight assigned GPUs, got {devices}')
if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
    raise RuntimeError('An assigned GPU already has compute processes')
print('Checkpoint verified; eight idle GPUs', flush=True)
PY
all_devices=$CUDA_VISIBLE_DEVICES
if [[ -z $replay_input ]]; then
  export TIRX_TRAINING_SLURM=1
  # The capture runs the training engines' recipe (examples/tirx_agent/rollout_recipe.py).
  if [[ ${TIRX_ROLLOUT_RECIPE:-deterministic-v0} == fast-v1 ]]; then
    export TIRX_CAPTURE_CUDA_GRAPH=1 TIRX_CAPTURE_TP=${TIRX_CAPTURE_TP:-8}
  else
    export TIRX_DETERMINISTIC_INFERENCE=1 TIRX_DISABLE_RADIX_CACHE=1 TIRX_CAPTURE_TP=1
  fi
  capture_devices=$(echo "$all_devices" | cut -d, -f1-"$TIRX_CAPTURE_TP")
  export TIRX_SGLANG_PYTHON="$VENV/bin/python"
  export TIRX_KCORAL_KEY="$RL_REPO/workspace/ssh/kcoral"
  export TIRX_KCORAL_KNOWN_HOSTS="$RL_REPO/workspace/ssh/known_hosts"
  CUDA_VISIBLE_DEVICES=$capture_devices bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
    bash setup/tirx-b200/rl/megatron_env.sh python "$RL_REPO/setup/tirx-b200/rl/sglang_smoke.py" \
    --checkpoint "$TIRX_HF_CHECKPOINT" --output "$TIRX_MEGATRON_SMOKE_OUTPUT" --capture-kernel \
    > "$TIRX_MEGATRON_SMOKE_OUTPUT/console.log" 2>&1
  unset TIRX_TRAINING_SLURM TIRX_SGLANG_PYTHON
  replay_input="$TIRX_MEGATRON_SMOKE_OUTPUT/capture/contexts.json"
fi
export TIRX_REPLAY_INPUT=$replay_input
CUDA_VISIBLE_DEVICES=$all_devices bash setup/tirx-b200/rl/megatron_env.sh \
  "$VENV/bin/torchrun" --standalone --nproc-per-node=8 setup/tirx-b200/rl/pithtrain_context_replay.py --cp "${TIRX_REPLAY_CP:-8}" \
  --checkpoint "$TIRX_HF_CHECKPOINT" > "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer-console.log" 2>&1
cat "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer/result.json"
