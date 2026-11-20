#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
bash setup/tirx-b200/rl/megatron_env.sh python - <<'PY'
import importlib.util
for name in ('kcoral', 'httpx', 'numpy', 'ml_dtypes', 'mcp'):
    print(name, 'present' if importlib.util.find_spec(name) else 'MISSING')
PY
