#!/usr/bin/env bash
# Invoked only by build_tirx_enroot.sh inside the trusted writable build image.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive UV_CACHE_DIR=/build-cache/uv UV_LINK_MODE=copy
export RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
export PATH=/opt/venv/bin:/opt/cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin
cuda=cuda-${TIRX_CUDA_VERSION:?}
mkdir -p "/usr/local/$cuda"
cp -a /cuda-source/. "/usr/local/$cuda/"
ln -sfn "$cuda" /usr/local/cuda
if [[ -n ${TIRX_APT_SNAPSHOT:-} ]]; then
  # The image's own apt lists come from the pinned snapshot (sandbox additions use the same one).
  sed -i -E "s#^URIs: http://(archive|security)\.ubuntu\.com/ubuntu/?#URIs: https://snapshot.ubuntu.com/ubuntu/$TIRX_APT_SNAPSHOT/#" \
    /etc/apt/sources.list.d/ubuntu.sources
  grep -q "snapshot.ubuntu.com/ubuntu/$TIRX_APT_SNAPSHOT/" /etc/apt/sources.list.d/ubuntu.sources
  if grep -E '^URIs:' /etc/apt/sources.list.d/ubuntu.sources | grep -vq snapshot.ubuntu.com; then
    echo 'An apt source is not the snapshot' >&2; exit 1
  fi
  if [[ ! -e /etc/ssl/certs/ca-certificates.crt ]]; then
    # The snapshot is HTTPS-only and the Ubuntu image has no CA bundle yet. Bootstrap it without
    # TLS peer checks; apt still verifies every index and package against the archive keyring.
    apt-get -o Acquire::https::Verify-Peer=false update
    apt-get -o Acquire::https::Verify-Peer=false install -y --no-install-recommends ca-certificates
  fi
fi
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
  # Build only from the pinned commit's tracked files: no prebuilt frontend or Cargo target can ride
  # along (setup.py compiles tools/frontend-rs with cargo in a fresh directory).
  if [[ -n $(git -C /opt/harness-source status --porcelain --ignored) ]]; then
    echo 'The harness checkout has local or untracked files' >&2; exit 1
  fi
  SETUPTOOLS_SCM_PRETEND_VERSION=0.1.3 uv build --wheel --out-dir /opt/wheels /opt/harness-source
  uv pip install --python /opt/venv/bin/python --reinstall-package tirx-harness --no-deps /opt/wheels/tirx_harness-*.whl
  git -C /opt/harness-source rev-parse HEAD > /opt/harness-commit.txt
  touch /opt/harness-installed
fi
# The frontend's identity string did not change with the NumSim CTA-shapes or checker-gaps patches, so
# check that the installed one is the wheel's and behaves as the patched source (accepts a 10x10 CTA
# and a bare-tensor CTA reduction scratch).
python /input/rl/check_numsim_frontend.py /opt/wheels/tirx_harness-*.whl
# dir(txl.ptx) and dir(txl.cuda) list the instruction names (patch_tirx_lite.py), patched before the
# knowledge base copies the package below.
python /input/rl/patch_tirx_lite.py /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/__init__.py \
  /opt/tirx-lite-patch.json
# The TIRx-lite README the guides cite as the txl API reference, with the spelling, operand, ptr_to,
# scalar-math and signature sections (install_tirx_lite_readme.py), also before the copy below.
python /input/rl/install_tirx_lite_readme.py /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/README.md \
  /opt/tirx-lite-readme.json
/opt/venv/bin/python -c "
import tirx_kernels.tirx_lite as txl
ptx, cuda = set(dir(txl.ptx)), set(dir(txl.cuda))
assert {'addr', 'and', 'ld', 'st', 'mov', 'cvt', 'shfl_sync'} <= ptx, sorted(ptx)[:40]
assert 'func_call' in cuda and 'ldg' not in cuda, sorted(cuda)[:40]
assert {'b32', 'global_'} <= set(dir(txl.ptx.ld)), sorted(dir(txl.ptx.ld))[:40]
print('dir(txl.ptx) lists', len(ptx), 'names; dir(txl.cuda)', len(cuda))"
mkdir -p /opt/tirx-docs /workspace
chmod 1777 /workspace
tirx-harness skills install --dest /opt/tirx-docs --no-fetch --force
mkdir -p /opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels
cp -a /opt/venv/lib/python3.12/site-packages/tirx_kernels/. /opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/
for file in factory_contract.py exploration_contract.py checker_compat.py harness_check.py cpu_gate.py attention_reference.py zoo_reference.py; do
  cp "/input/$file" "/opt/$file"
done
cp /input/docs/GEMM.md /opt/tirx-docs/GEMM.md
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
release = json.loads(Path('/input/rl/release.json').read_text())
for name, version in release['versions'].items():
    assert m.version(name) == version, (name, m.version(name), version)
# NVRTC from the wheel and the toolkit (its headers and the tool loader's libnvrtc) are one release.
lib = Path('/usr/local/cuda/lib64')
nvrtc = (lib / 'libnvrtc.so.13').resolve().name.removeprefix('libnvrtc.so.')
cudart = (lib / 'libcudart.so.13').resolve().name.removeprefix('libcudart.so.')
assert nvrtc == m.version('nvidia-cuda-nvrtc'), (nvrtc, m.version('nvidia-cuda-nvrtc'))
assert cudart.startswith(release['cuda']['version'] + '.'), cudart
Path('/opt/runtime-versions.json').write_text(json.dumps({name:m.version(name) for name in
    ['torch', *release['versions']]}, indent=2)+'\n')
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
# Off by default: build_sandbox_image.sh layers it, with the NumSim cache and a diff against this base.
if [[ ${TIRX_SANDBOX_ADDITIONS:-0} == 1 ]]; then bash /input/rl/install_sandbox_additions.sh; fi
