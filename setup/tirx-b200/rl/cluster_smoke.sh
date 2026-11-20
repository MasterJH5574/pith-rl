#!/usr/bin/env bash
# One allocated GPU, after other experiments have released it. No optimizer.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
smoke=megatron
if [[ ${1:-} == --sglang ]]; then smoke=sglang; shift; fi
if [[ ${1:-} == --contexts ]]; then smoke=contexts; shift; fi
if [[ ${1:-} == --contexts-replay ]]; then
  smoke=contexts-replay
  export TIRX_REPLAY_INPUT=${2:?Provide an existing contexts.json}
  shift 2
fi
if [[ ${1:-} == --sglang-prefix ]]; then
  smoke=sglang-prefix
  export TIRX_REPLAY_INPUT=${2:?Provide diagnostic prefix points}
  shift 2
fi
if [[ ${1:-} == --sglang-decode ]]; then
  smoke=sglang-decode
  export TIRX_REPLAY_INPUT=${2:?Provide diagnostic decode points}
  shift 2
fi
if [[ ${1:-} == --sglang-replay ]]; then
  smoke=sglang-replay
  export TIRX_REPLAY_INPUT=${2:?Provide an existing contexts.json}
  shift 2
fi
if [[ ${1:-} == --token-logprobs ]]; then
  # Diagnostic: frozen Megatron log-probs for a token list (reference for backend comparisons).
  smoke=token-logprobs
  export TIRX_REPLAY_INPUT=${2:?Provide a JSON file with "tokens"}
  export TIRX_REPLAY_SCRIPT=megatron_token_logprobs.py TIRX_REPLAY_SEQ_LENGTH=${TIRX_REPLAY_SEQ_LENGTH:-256}
  shift 2
fi
if [[ ${1:-} == --replay ]]; then
  smoke=replay
  export TIRX_REPLAY_INPUT=${2:?Provide the successful generation.json path}
  shift 2
fi
export TIRX_SMOKE_MODE=$smoke
: "${SLURM_JOB_ID:?Run inside the authorized Slurm allocation}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must assign a GPU}"
RL_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$RL_REPO"
export TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
export TIRX_MEGATRON_SMOKE_OUTPUT="$RL_REPO/workspace/$smoke-smoke/$SLURM_JOB_ID.$SLURM_STEP_ID"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "$TIRX_MEGATRON_SMOKE_OUTPUT"
echo "Smoke output: $TIRX_MEGATRON_SMOKE_OUTPUT"
# Include the concrete failure in the deferred launcher's status, rather than
# only Slurm's generic exit code. Keep the full logs in the run directory.
report_failure() {
  local code=$?
  trap - ERR
  if [[ -f "$TIRX_MEGATRON_SMOKE_OUTPUT/result.json" ]]; then
    cat "$TIRX_MEGATRON_SMOKE_OUTPUT/result.json" >&2
  fi
  if [[ -f "$TIRX_MEGATRON_SMOKE_OUTPUT/console.log" ]]; then
    tail -n 35 "$TIRX_MEGATRON_SMOKE_OUTPUT/console.log" >&2
  fi
  if [[ -f "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer/result.json" ]]; then
    cat "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer/result.json" >&2
  fi
  if [[ -f "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer-console.log" ]]; then
    tail -n 35 "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer-console.log" >&2
  fi
  if [[ -f "$TIRX_MEGATRON_SMOKE_OUTPUT/one-step-cli.log" ]]; then
    tail -n 35 "$TIRX_MEGATRON_SMOKE_OUTPUT/one-step-cli.log" >&2
  fi
  exit "$code"
}
trap report_failure ERR
uv run --no-project --python /usr/bin/python3 python - <<'PY'
import json
import hashlib
import os
from pathlib import Path
import subprocess

sources = [*Path('examples/tirx_agent').glob('*.py'), *Path('setup/tirx-b200/rl').glob('*.py'),
           *Path('setup/tirx-b200/rl').glob('*.sh'), *Path('slime/backends/megatron_utils').rglob('*.py'),
           *Path('slime_plugins/models').glob('*.py'), Path('slime/utils/data.py')]
Path(os.environ['TIRX_MEGATRON_SMOKE_OUTPUT'], 'source-manifest.json').write_text(json.dumps(
    {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}, indent=2))
report = json.loads(Path('workspace/runtime/checkpoint-verification.json').read_text())
if report['status'] != 'passed' or report['checkpoint'] != os.environ['TIRX_HF_CHECKPOINT']:
    raise RuntimeError('The exact source checkpoint has not been verified at this path')
devices = subprocess.check_output([
    'nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip().splitlines()
# A contexts capture serves the Megatron arm's engine: TP4 on four GPUs. Other smokes use one.
expected = 4 if os.environ.get('TIRX_SMOKE_MODE') == 'contexts' else 1
if len(devices) != expected:
    raise RuntimeError(f'Smoke expects exactly {expected} visible GPU(s), got {devices}')
processes = subprocess.check_output([
    'nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True).strip()
if processes:
    raise RuntimeError(f'Allocated GPU already has compute processes: {processes}')
print('Checkpoint verified; allocated GPU has no compute processes:', devices[0], flush=True)
PY
if [[ $smoke == contexts ]]; then
  TIRX_RL_OUTPUT="$TIRX_MEGATRON_SMOKE_OUTPUT/one-step-cli" \
    bash setup/tirx-b200/rl/megatron_env.sh bash setup/tirx-b200/rl/run_one_step.sh --check-only \
    > "$TIRX_MEGATRON_SMOKE_OUTPUT/one-step-cli.log" 2>&1
  export TIRX_TRAINING_SLURM=1
  export TIRX_KCORAL_KEY="$RL_REPO/workspace/ssh/kcoral"
  export TIRX_KCORAL_KNOWN_HOSTS="$RL_REPO/workspace/ssh/known_hosts"
  bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
    bash setup/tirx-b200/rl/megatron_env.sh python "$RL_REPO/setup/tirx-b200/rl/sglang_smoke.py" \
    --checkpoint "$TIRX_HF_CHECKPOINT" --output "$TIRX_MEGATRON_SMOKE_OUTPUT" --capture-kernel --tp-size 4 \
    > "$TIRX_MEGATRON_SMOKE_OUTPUT/console.log" 2>&1
  export TIRX_REPLAY_INPUT="$TIRX_MEGATRON_SMOKE_OUTPUT/capture/contexts.json"
  # The frozen Megatron replay is single-GPU; a multi-GPU capture hands it the first device.
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}
  bash setup/tirx-b200/rl/run_context_replay.sh \
    > "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer-console.log" 2>&1
  cat "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer/result.json"
elif [[ $smoke == contexts-replay ]]; then
  bash setup/tirx-b200/rl/run_context_replay.sh "$@" \
    > "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer-console.log" 2>&1
elif [[ $smoke == sglang-replay || $smoke == sglang-prefix || $smoke == sglang-decode ]]; then
  replay_option=--replay-contexts
  [[ $smoke != sglang-prefix ]] || replay_option=--prefix-points
  [[ $smoke != sglang-decode ]] || replay_option=--decode-points
  bash setup/tirx-b200/rl/megatron_env.sh python "$RL_REPO/setup/tirx-b200/rl/sglang_smoke.py" \
    --checkpoint "$TIRX_HF_CHECKPOINT" --output "$TIRX_MEGATRON_SMOKE_OUTPUT" \
    "$replay_option" "$TIRX_REPLAY_INPUT" \
    > "$TIRX_MEGATRON_SMOKE_OUTPUT/console.log" 2>&1
elif [[ $smoke == sglang ]]; then
  bash setup/tirx-b200/rl/megatron_env.sh python "$RL_REPO/setup/tirx-b200/rl/sglang_smoke.py" \
    --checkpoint "$TIRX_HF_CHECKPOINT" --output "$TIRX_MEGATRON_SMOKE_OUTPUT" \
    > "$TIRX_MEGATRON_SMOKE_OUTPUT/console.log" 2>&1
elif [[ $smoke == replay || $smoke == token-logprobs ]]; then
  bash setup/tirx-b200/rl/run_megatron_replay.sh "$@" \
    > "$TIRX_MEGATRON_SMOKE_OUTPUT/console.log" 2>&1
else
  bash setup/tirx-b200/rl/run_megatron_smoke.sh "$@" \
    > "$TIRX_MEGATRON_SMOKE_OUTPUT/console.log" 2>&1
fi
if [[ $smoke == contexts-replay ]]; then
  cat "$TIRX_MEGATRON_SMOKE_OUTPUT/trainer/result.json"
else
  cat "$TIRX_MEGATRON_SMOKE_OUTPUT/result.json"
fi
