#!/usr/bin/env bash
# The PithTrain arm's probability gate on eight allocated GPUs of one node, in the cluster checkout
# that holds the PithTrain venv (.venv-pithtrain: PithTrain + SGLang 0.5.20 + slime).
#   1. Capture: the same fresh diagnostic kernel episode as cluster_smoke.sh --contexts (real tools,
#      early compaction), served by SGLang 0.5.20 from the venv under the rollout's inference recipe
#      (rollout_recipe.py) as the PithTrain arm's engine: TP8 on all eight GPUs.
#   2. Replay: frozen PithTrain (pp1 x cp8 by default, TIRX_REPLAY_CP; FSDP over all eight GPUs) scores the same contexts through the
#      PithTrain backend's micro-batch and log-prob path; the batch alignment check admits and the
#      strict per-context and per-episode report is recorded, as megatron_context_replay.py.
# The capture's sandbox runs under the live validated executor, or under a staged arm's when
# TIRX_SOURCE_EXECUTOR names it (with TIRX_RL_CONFIG, default config.json beside it): its execution
# pins and the config's runtime_id are checked here before SGLang starts, its task image is localized
# on this node (localize_rootfs.py, as cluster_one_step_pithtrain.sh does), and the capture reads that
# copy (source-executor.json in the output) with the extraction mounted read-only.
# The context length is the RL config's (TIRX_RL_CONFIG, default beside the executor). The capture compacts at
# TIRX_DIAGNOSTIC_COMPACTION_TRIGGER of it, so its first context is about that long.
#   --group: no capture. The replay covers every action of a finished rollout-only run of one group under the same
#      environment (episode_alignment.py), at that run's context length; its gate report is
#      <output>/group-alignment.json. Needs no sandbox and no judge.
# usage: cluster_pithtrain_contexts.sh [--replay-only <contexts.json> | --group <rollout-bench results directory>]
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
: "${SLURM_JOB_ID:?Run inside the authorized Slurm allocation}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must assign eight GPUs}"
replay_input=
group=
case ${1:-} in
  '') ;;
  --replay-only) replay_input=$(readlink -f "${2:?Provide an existing contexts.json}") ;;
  --group) group=$(readlink -f "${2:?Provide the results directory of a rollout-only run}") ;;
  *) echo "Unknown argument $1" >&2; exit 2 ;;
esac
RL_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$RL_REPO"
# The venv may be a symlink to another checkout's (a scratch copy of the repo): mount its real path.
VENV=$(readlink -f "${TIRX_PITHTRAIN_VENV:-$RL_REPO/.venv-pithtrain}")
PITHTRAIN_DIR=$(python3 -c "import json;print(json.load(open('$VENV/environment-versions.json'))['pithtrain_dir'])")
# The venv interpreter is a symlink chain inside uv's managed-Python directory: mount all of it.
BASE_PYTHON=$(dirname "$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")")
# The trainer source: the venv's editable checkout unless TIRX_PITHTRAIN_SRC pins another copy.
export TIRX_PITHTRAIN_SRC=${TIRX_PITHTRAIN_SRC:-$PITHTRAIN_DIR}
# The controller venv's interpreter link names the workspace through the checkout it was built in.
CONTROLLER_WORKSPACE=$(sed -n 's#^home = \(.*/workspace\)/.*#\1#p' workspace/runtime/controller-venv/pyvenv.cfg)
export TIRX_EXTRA_RO_MOUNTS="$BASE_PYTHON,$TIRX_PITHTRAIN_SRC,$CONTROLLER_WORKSPACE"
[[ $VENV == "$RL_REPO"/* ]] || TIRX_EXTRA_RO_MOUNTS="$TIRX_EXTRA_RO_MOUNTS,$VENV"
export TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
export TIRX_MEGATRON_SMOKE_OUTPUT="$RL_REPO/workspace/pithtrain-contexts/$SLURM_JOB_ID.$SLURM_STEP_ID"
export OMP_NUM_THREADS=4
mkdir -p "$TIRX_MEGATRON_SMOKE_OUTPUT"
# A staged checkout's workspace is a directory of links, whose targets the container does not see by itself.
export TIRX_MEGATRON_SMOKE_OUTPUT=$(readlink -f "$TIRX_MEGATRON_SMOKE_OUTPUT")
export TIRX_PITHTRAIN_REPLAY_OUTPUT=$TIRX_MEGATRON_SMOKE_OUTPUT TIRX_EXTRA_RW_MOUNT=$TIRX_MEGATRON_SMOKE_OUTPUT
[[ -z $replay_input ]] || TIRX_EXTRA_RO_MOUNTS="$TIRX_EXTRA_RO_MOUNTS,$(dirname -- "$replay_input")"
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
if [[ -n $group ]]; then
  # In the container's workspace mount; the group's own context length, which parsed-args.json records.
  replay_input="$TIRX_MEGATRON_SMOKE_OUTPUT/contexts.json"
  python3 setup/tirx-b200/rl/episode_alignment.py export "$group" "$replay_input"
  export TIRX_RL_CONFIG="$TIRX_MEGATRON_SMOKE_OUTPUT/config.json"
  python3 -c 'import json, sys
length = json.load(open(sys.argv[1]))["rollout_max_context_len"]
json.dump({"context_tokens": length}, open(sys.argv[2], "w"))' "$group/parsed-args.json" "$TIRX_RL_CONFIG"
fi
if [[ -z $replay_input && -n ${TIRX_SOURCE_EXECUTOR:-} ]]; then
  export TIRX_RL_CONFIG=${TIRX_RL_CONFIG:-$(dirname -- "$(readlink -f -- "$TIRX_SOURCE_EXECUTOR")")/config.json}
  rootfs=$(python3 - "$TIRX_SOURCE_EXECUTOR" "$TIRX_RL_CONFIG" "$TIRX_MEGATRON_SMOKE_OUTPUT/source-executor.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
source, config, target = map(Path, sys.argv[1:])
runtime = json.loads(source.read_text())
for name, expected in runtime['execution_sha256'].items():
    if hashlib.sha256((Path('examples/tirx_agent') / name).read_bytes()).hexdigest() != expected:
        raise RuntimeError(f'Validated executor changed: {name} (executor {source})')
runtime_id = json.loads(config.read_text())['runtime_id']
if runtime_id != runtime['runtime_id']:
    raise RuntimeError(f"Config {config} runtime_id {runtime_id} is not the executor's {runtime['runtime_id']}")
sys.path.insert(0, 'setup/tirx-b200/rl')
from localize_rootfs import localize
local = localize(runtime)
target.write_text(json.dumps(runtime, indent=2))
print(f'Capture executor {source} ({runtime_id}), config {config}, task rootfs {local}', file=sys.stderr)
print(local)
PY
  )
  export TIRX_SOURCE_EXECUTOR="$TIRX_MEGATRON_SMOKE_OUTPUT/source-executor.json"
  export TIRX_EXTRA_RO_MOUNTS="$TIRX_EXTRA_RO_MOUNTS,$(dirname -- "$rootfs")"
fi
if [[ -n ${TIRX_RL_CONFIG:-} && $TIRX_RL_CONFIG != "$TIRX_MEGATRON_SMOKE_OUTPUT/config.json" ]]; then
  cp "$TIRX_RL_CONFIG" "$TIRX_MEGATRON_SMOKE_OUTPUT/config.json"  # where the containers see it
  export TIRX_RL_CONFIG="$TIRX_MEGATRON_SMOKE_OUTPUT/config.json"
fi
if [[ -z $replay_input ]]; then
  context_length=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["context_tokens"])' \
    "${TIRX_RL_CONFIG:-$TIRX_RL_RUNTIME/tirx-enroot/validated/config.json}")
  export TIRX_TRAINING_SLURM=1
  export TIRX_SGLANG_PYTHON="$VENV/bin/python"
  export TIRX_KCORAL_KEY="$RL_REPO/workspace/ssh/kcoral"
  export TIRX_KCORAL_KNOWN_HOSTS="$RL_REPO/workspace/ssh/known_hosts"
  CUDA_VISIBLE_DEVICES=$all_devices bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
    bash setup/tirx-b200/rl/megatron_env.sh python "$RL_REPO/setup/tirx-b200/rl/sglang_smoke.py" \
    --checkpoint "$TIRX_HF_CHECKPOINT" --output "$TIRX_MEGATRON_SMOKE_OUTPUT" --capture-kernel --tp-size 8 \
    --context-length "$context_length" \
    > "$TIRX_MEGATRON_SMOKE_OUTPUT/console.log" 2>&1
  unset TIRX_TRAINING_SLURM TIRX_SGLANG_PYTHON
  replay_input="$TIRX_MEGATRON_SMOKE_OUTPUT/capture/contexts.json"
fi
export TIRX_REPLAY_INPUT=$replay_input
CUDA_VISIBLE_DEVICES=$all_devices bash setup/tirx-b200/rl/megatron_env.sh \
  "$VENV/bin/torchrun" --standalone --nproc-per-node=8 setup/tirx-b200/rl/pithtrain_context_replay.py --cp "${TIRX_REPLAY_CP:-8}" \
  --checkpoint "$TIRX_HF_CHECKPOINT" > "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer-console.log" 2>&1
if [[ -n $group ]]; then
  CUDA_VISIBLE_DEVICES=$all_devices bash setup/tirx-b200/rl/megatron_env.sh "$VENV/bin/python" \
    setup/tirx-b200/rl/episode_alignment.py summarize "$replay_input" "$TIRX_MEGATRON_SMOKE_OUTPUT"
  echo "Gate report: $TIRX_MEGATRON_SMOKE_OUTPUT/group-alignment.json"
  exit 0
fi
cat "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer/result.json"
