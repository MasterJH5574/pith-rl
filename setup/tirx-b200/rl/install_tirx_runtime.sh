#!/usr/bin/env bash
# Invoked only by build_tirx_enroot.sh inside the trusted writable build image.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive UV_CACHE_DIR=/build-cache/uv UV_LINK_MODE=copy
export RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
export PATH=/opt/venv/bin:/opt/cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin
mkdir -p /usr/local/cuda-13.2
cp -a /cuda-source/. /usr/local/cuda-13.2/
ln -sfn cuda-13.2 /usr/local/cuda
apt-get update
apt-get install -y --no-install-recommends python3 python3-venv python3-dev \
  build-essential pkg-config libseccomp2 libcap2 ca-certificates curl git ripgrep \
  patch util-linux xz-utils
if [[ ! -x /opt/venv/bin/python ]]; then uv venv --python /usr/bin/python3 /opt/venv; fi
uv pip install --python /opt/venv/bin/python --index https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match -r /input/rl/tirx-native.lock
if [[ ! -x /opt/cargo/bin/rustup ]]; then
  curl --proto '=https' --tlsv1.2 -fsS https://sh.rustup.rs -o /tmp/rustup-init.sh
  sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain 1.97.1 --no-modify-path
fi
rustup toolchain install 1.97.1 --profile minimal
rustup default 1.97.1
if [[ ! -e /opt/harness-installed ]] || ! cmp -s /opt/harness-commit.txt <(git -C /harness-source rev-parse HEAD); then
  rm -rf /opt/harness-source /opt/wheels
  mkdir -p /opt/wheels
  cp -a /harness-source /opt/harness-source
  git config --global --add safe.directory /opt/harness-source
  SETUPTOOLS_SCM_PRETEND_VERSION=0.1.3 uv build --wheel --out-dir /opt/wheels /opt/harness-source
  uv pip install --python /opt/venv/bin/python --reinstall-package tirx-harness --no-deps /opt/wheels/tirx_harness-*.whl
  git -C /opt/harness-source rev-parse HEAD > /opt/harness-commit.txt
  touch /opt/harness-installed
fi
mkdir -p /opt/tirx-docs /workspace
chmod 1777 /workspace
tirx-harness skills install --dest /opt/tirx-docs --no-fetch --force
mkdir -p /opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels
cp -a /opt/venv/lib/python3.12/site-packages/tirx_kernels/. /opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/
for file in factory_contract.py exploration_contract.py checker_compat.py harness_check.py cpu_gate.py attention_reference.py zoo_reference.py; do
  cp "/input/$file" "/opt/$file"
done
cp /input/docs/EXPLORATION.md /opt/tirx-docs/EXPLORATION.md
cp /input/docs/ATTENTION.md /opt/tirx-docs/ATTENTION.md
install -m 755 /input/apply_patch.py /usr/local/bin/apply_patch
uv pip check --python /opt/venv/bin/python
uv pip freeze --python /opt/venv/bin/python > /opt/native.lock
dpkg-query -W > /opt/os-packages.txt
python - <<'PY'
import importlib.metadata as m
import json
import torch
import tvm_tirx
from pathlib import Path
assert torch.version.cuda is None
assert tvm_tirx.__version__ == '0.1.0'
assert m.version('apache-tvm-ffi') == '0.1.16'
for name, version in json.loads(Path('/input/rl/release.json').read_text())['versions'].items():
    assert m.version(name) == version, (name, m.version(name), version)
Path('/opt/runtime-versions.json').write_text(json.dumps({name:m.version(name) for name in
    ['torch','apache-tvm-tirx','apache-tvm-ffi','tirx-harness','tirx-kernels','kcoral']}, indent=2)+'\n')
PY
chmod -R a+rX /opt/cargo /opt/rustup /opt/tirx-docs /opt/venv
# Fail during the trusted build if the offline compiler cannot target B200.
printf '__global__ void tirx_toolchain_probe() {}\n' > /tmp/tirx-toolchain-probe.cu
nvcc -arch=sm_100a -ptx /tmp/tirx-toolchain-probe.cu -o /tmp/tirx-toolchain-probe.ptx
nvcc --version > /opt/cuda-toolchain.txt
sha256sum /usr/local/cuda/bin/nvcc >> /opt/cuda-toolchain.txt
rm /tmp/tirx-toolchain-probe.cu /tmp/tirx-toolchain-probe.ptx
python /input/rl/finalize_tirx_runtime.py
# Sandbox revision on top (sandbox-additions.json): agent tools, no real driver, pinned references.
bash /input/rl/install_sandbox_additions.sh
