#!/usr/bin/env bash
# Run inside a CPU-only Slurm step in the authorized allocation.
set -euo pipefail
RL_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$RL_REPO"
: "${SLURM_JOB_ID:?Run runtime preparation in Slurm}"
export UV_CACHE_DIR="$RL_REPO/workspace/cache/uv"
export UV_PYTHON_INSTALL_DIR="$RL_REPO/workspace/runtime/python"
export HF_HOME="$RL_REPO/workspace/cache/huggingface"
export ENROOT_CACHE_PATH="$RL_REPO/workspace/cache/enroot"
export ENROOT_DATA_PATH="$RL_REPO/workspace/runtime/enroot"
export ENROOT_TEMP_PATH="/tmp/pith-rl-tirx-import-$SLURM_JOB_ID-${SLURM_STEP_ID:?}"
export ENROOT_MAX_PROCESSORS=${SLURM_CPUS_PER_TASK:-4}
export ENROOT_MAX_CONNECTIONS=$ENROOT_MAX_PROCESSORS
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$ENROOT_CACHE_PATH" "$ENROOT_DATA_PATH" "$ENROOT_TEMP_PATH"
case "${1:?Specify model, image or controller}" in
  controller)
    python="$RL_REPO/workspace/runtime/controller-venv/bin/python"
    if [[ ! -x "$python" ]]; then
      uv venv --python 3.12.13 "$RL_REPO/workspace/runtime/controller-venv"
    fi
    uv pip install --python "$python" torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python "$python" kcoral==0.1.2 pytest==9.2.0 \
      numpy==1.26.4 transformers==5.12.1 ray==2.59.0
    uv pip freeze --python "$python" > workspace/runtime/controller.lock
    uv run --no-project --python "$python" python tests/test_tirx_training.py \
      > workspace/runtime/cpu-tirx-batchbuilder-tests.log 2>&1
    uv run --no-project --python "$python" python -m pytest tests/test_sample.py -q \
      > workspace/runtime/cpu-sample-tests.log 2>&1
    uv run --no-project --python "$python" python -m unittest \
      examples.tirx_agent.test_core examples.tirx_agent.test_environment \
      examples.tirx_agent.test_performance_reward -v \
      > workspace/runtime/controller-regressions.log 2>&1
    ;;
  model)
    if [[ ! -x .venv/bin/python ]]; then
      uv venv --python /usr/bin/python3 .venv
    fi
    uv pip install --python .venv/bin/python huggingface_hub==2.4.0
    uv run --no-project --python .venv/bin/python python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

revision = '37561816e66b5b9153b1b64c10968c18c1e6f4a0'
model = 'Qwen/Qwen3.8-27B'
destination = Path('workspace/models/Qwen3.8-27B')
info = HfApi().model_info(model, revision=revision, files_metadata=True)
Path('workspace/runtime/model-provenance.json').write_text(json.dumps({
    'model': model, 'revision': info.sha,
    'files': [{'name': s.rfilename, 'size': s.size,
               'lfs_sha256': s.lfs.sha256 if s.lfs else None} for s in info.siblings],
}, indent=2))
snapshot_download(model, revision=revision, local_dir=destination, max_workers=4)
print(f'Model snapshot complete: {destination.resolve()}', flush=True)
PY
    # The public tokenizer config changed; preserve the exact recorded policy input format.
    cp setup/tirx-b200/rl/checkpoint-config/* workspace/models/Qwen3.8-27B/
    uv run --no-project --python .venv/bin/python python setup/tirx-b200/rl/verify_checkpoint.py \
      workspace/models/Qwen3.8-27B --output workspace/runtime/checkpoint-verification.json
    ;;
  image)
    exec 9> "$RL_REPO/workspace/runtime/prepare-image.lock"
    flock -n 9 || { echo 'Image preparation is already running' >&2; exit 1; }
    image="$RL_REPO/workspace/runtime/megatron.sqsh"
    if [[ ! -f "$image" ]]; then
      rm -f "$image.partial"
      digest=$(uv run --no-project --python /usr/bin/python3 python - <<'PY'
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

with urlopen('https://auth.docker.io/token?service=registry.docker.io&scope=repository:slimerl/slime:pull', timeout=30) as response:
    token = json.load(response)['token']
request = Request('https://registry-1.docker.io/v2/slimerl/slime/manifests/nightly-dev-20261007a-cu129', headers={
    'Authorization': 'Bearer ' + token,
    'Accept': 'application/vnd.docker.distribution.manifest.v2+json',
})
with urlopen(request, timeout=30) as response:
    raw = response.read()
manifest = json.loads(raw)
expected = json.loads(Path('artifacts/tirx-b200/rl-integration-20261112/manifest-nightly-dev-20261007a-cu129.json').read_text())
if manifest['config'] != expected['config'] or manifest['layers'] != expected['layers']:
    raise RuntimeError('Registry image differs from the handoff manifest')
Path('workspace/runtime/image-manifest.json').write_bytes(raw)
print('sha256:' + hashlib.sha256(raw).hexdigest())
PY
)
      enroot import -o "$image.partial" "docker://slimerl/slime:$digest"
      mv "$image.partial" "$image"
    fi
    if [[ -s "$image.sha256" ]]; then
      sha256sum -c "$image.sha256"
    else
      sha256sum "$image" > "$image.sha256.partial"
      mv "$image.sha256.partial" "$image.sha256"
    fi
    ;;
  *) echo 'Specify model, image or controller' >&2; exit 2 ;;
esac
