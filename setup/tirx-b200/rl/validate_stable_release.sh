#!/usr/bin/env bash
# Stable migration only: CPU controls and remote B200 checks, no model training.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
: "${SLURM_JOB_ID:?Run inside an authorized Slurm allocation}"
output="$PWD/workspace/stable-migration/$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt"' EXIT
python="$PWD/workspace/runtime/controller-venv/bin/python"
uv pip install --python "$python" --no-deps 'kcoral==0.1.2'
bash setup/tirx-b200/rl/probe_remote_cuda.sh
uv run --no-project --python "$python" python -m unittest \
  examples.tirx_agent.test_core examples.tirx_agent.test_environment \
  examples.tirx_agent.test_performance_reward examples.tirx_agent.test_b200 -v
export TIRX_VALIDATION_OUTPUT="$PWD/workspace/runtime/tirx-enroot/stable-candidate"
export TIRX_REUSE_BUILT_IMAGE=0
if cmp -s workspace/runtime/tirx-enroot/tirx-base.stable010-ready \
          workspace/runtime/tirx-enroot/tirx-base.sqsh.sha256; then
  export TIRX_REUSE_BUILT_IMAGE=1
fi
bash setup/tirx-b200/rl/prepare_and_validate_tirx.sh
export TIRX_ENROOT_CONFIG="$TIRX_VALIDATION_OUTPUT/executor.json"
bash setup/tirx-b200/rl/run_remote_validation.sh
bash setup/tirx-b200/rl/prepare_one_step_dependencies.sh
export TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
bash setup/tirx-b200/rl/megatron_env.sh python -m pytest tests/test_tirx_training.py tests/test_filter_long_prompt.py -q
# Activate only after both isolated controls and real remote evaluation pass.
uv run --no-project --python "$python" python - "$TIRX_VALIDATION_OUTPUT" "$output" <<'PY'
import json, os, shutil, sys
from pathlib import Path
candidate, output = map(Path, sys.argv[1:])
active = candidate.parent / 'validated'
old = json.loads((active / 'task-runtime.json').read_text())
archive = candidate.parent / ('archive-' + old['runtime_id'])
if not archive.exists():
    archive.mkdir()
    for name in ('config.json', 'executor.json', 'task-runtime.json'):
        shutil.copy2(active / name, archive / name)
for name in ('config.json', 'executor.json', 'task-runtime.json'):
    shutil.copy2(candidate / name, active / (name + '.stable-tmp'))
    os.replace(active / (name + '.stable-tmp'), active / name)
result = {'status':'passed', 'scope':'stable runtime migration; no training',
          'runtime':json.loads((active / 'task-runtime.json').read_text()),
          'previous_runtime':old['runtime_id']}
(output / 'result.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
PY
