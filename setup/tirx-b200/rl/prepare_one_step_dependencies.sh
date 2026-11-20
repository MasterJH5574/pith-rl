#!/usr/bin/env bash
# Add only the pinned client; retain the immutable CUDA image and its dependencies.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
bash setup/tirx-b200/rl/megatron_env.sh uv pip install --python /usr/bin/python \
  --no-deps --target "$TIRX_RL_RUNTIME/rl-overlay" 'kcoral==0.1.2'
bash setup/tirx-b200/rl/megatron_env.sh python - <<'PY'
import importlib.metadata
from kcoral.client import Client, Program
from examples.tirx_agent.checked_evaluator import CheckedEvaluator
assert importlib.metadata.version('kcoral') == '0.1.2'
print('Training evaluator imports passed; kcoral', importlib.metadata.version('kcoral'))
PY
