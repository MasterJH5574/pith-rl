#!/usr/bin/env bash
# Invoked only by build_tirx_enroot.sh inside the trusted writable build image.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive UV_CACHE_DIR=/build-cache/uv UV_LINK_MODE=copy
# Every apt call retries its downloads: snapshot.ubuntu.com answered 503 intermittently (2026-12-10).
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
    apt-get -o Acquire::Retries=30 -o Acquire::https::Verify-Peer=false update
    apt-get -o Acquire::Retries=30 -o Acquire::https::Verify-Peer=false install -y --no-install-recommends ca-certificates
  fi
fi
apt-get -o Acquire::Retries=30 update
apt-get -o Acquire::Retries=30 install -y --no-install-recommends python3 python3-venv python3-dev \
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
# TVM TIRx at release.json tvm_tirx.commit, built from source the way publish_wheel.yml builds the
# release wheels: the CUDA runtime sidecar (libtvm_runtime_cuda.so, CUDA on, LLVM off), then the
# wheel with the sidecar bundled, the native LLVM target only and no Rust operators (the published
# 0.1.0 wheel has no libtvm_tirx_rust). It replaces the lock's 0.1.0 without touching its
# dependencies. The build tree lives in /build-cache, outside the image.
if [[ ! -e /opt/tvm-tirx-build.json ]] || ! grep -q "\"$TIRX_TVM_TIRX_COMMIT\"" /opt/tvm-tirx-build.json; then
  build=/build-cache/tvm-tirx-build
  rm -rf "$build"
  mkdir -p "$build"
  cp -a /tvm-tirx-source "$build/source"
  uv venv --python /usr/bin/python3 "$build/tools"
  uv pip install --python "$build/tools/bin/python" 'cmake>=3.26' ninja
  jobs=${CARGO_BUILD_JOBS:-4}
  "$build/tools/bin/cmake" -G Ninja -S "$build/source" -B "$build/cuda" \
    -DCMAKE_MAKE_PROGRAM="$build/tools/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
    -DTVM_TIRX_BUILD_TESTS=OFF -DTVM_TIRX_BUILD_PYTHON_MODULE=ON -DTVM_TIRX_USE_CUDA=/usr/local/cuda \
    -DTVM_TIRX_USE_LLVM=OFF -DTVM_TIRX_USE_RUST=OFF -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DPython_EXECUTABLE=/opt/venv/bin/python
  "$build/tools/bin/cmake" --build "$build/cuda" --target tvm_runtime tvm_runtime_cuda --parallel "$jobs"
  sidecar="$build/cuda/lib/libtvm_runtime_cuda.so"
  test -f "$sidecar"
  # The sidecar sits next to libtvm_runtime.so in the wheel (what the release build's patchelf does).
  uv pip install --python "$build/tools/bin/python" patchelf
  "$build/tools/bin/patchelf" --set-rpath '$ORIGIN' "$sidecar"
  SETUPTOOLS_SCM_PRETEND_VERSION="$TIRX_TVM_TIRX_VERSION" CMAKE_BUILD_PARALLEL_LEVEL="$jobs" \
    CMAKE_ARGS="-DTVM_TIRX_LLVM_NATIVE_ONLY=ON -DTVM_TIRX_USE_CUDA=OFF -DTVM_TIRX_USE_RUST=OFF -DTVM_TIRX_PACKAGE_EXTRA_LIBS=$sidecar" \
    uv build --wheel --python /usr/bin/python3 --out-dir "$build/wheel" "$build/source"
  wheel=$(ls "$build"/wheel/apache_tvm_tirx-*.whl)
  uv pip install --python /opt/venv/bin/python --reinstall-package apache-tvm-tirx --no-deps "$wheel"
  python3 - "$wheel" <<'PY'
import hashlib, json, os, sys, zipfile
wheel = sys.argv[1]
names = zipfile.ZipFile(wheel).namelist()
libraries = sorted(n for n in names if n.endswith('.so'))
assert 'tvm_tirx/lib/libtvm_runtime_cuda.so' in libraries and not any('rust' in n for n in libraries), libraries
json.dump({'commit': os.environ['TIRX_TVM_TIRX_COMMIT'], 'version': os.environ['TIRX_TVM_TIRX_VERSION'],
           'wheel': os.path.basename(wheel), 'wheel_sha256': hashlib.sha256(open(wheel, 'rb').read()).hexdigest(),
           'libraries': libraries}, open('/opt/tvm-tirx-build.json', 'w'), indent=2)
PY
  rm -rf "$build"
fi
# TIRx-kernels at release.json tirx_kernels.commit, built from its source as a wheel and installed over
# the lock's release without touching its dependencies.
if [[ ! -e /opt/tirx-kernels-build.json ]] || ! grep -q "\"$TIRX_KERNELS_COMMIT\"" /opt/tirx-kernels-build.json; then
  build=/build-cache/tirx-kernels-build
  rm -rf "$build"
  mkdir -p "$build"
  cp -a /tirx-kernels-source "$build/source"
  rm -rf "$build/source/.git"
  SETUPTOOLS_SCM_PRETEND_VERSION="$TIRX_KERNELS_VERSION" uv build --wheel --python /usr/bin/python3 \
    --out-dir "$build/wheel" "$build/source"
  wheel=$(ls "$build"/wheel/tirx_kernels-*.whl)
  uv pip install --python /opt/venv/bin/python --reinstall-package tirx-kernels --no-deps "$wheel"
  python3 -c "
import hashlib, json, os, sys
wheel = sys.argv[1]
json.dump({'commit': os.environ['TIRX_KERNELS_COMMIT'], 'version': os.environ['TIRX_KERNELS_VERSION'],
           'wheel': os.path.basename(wheel), 'wheel_sha256': hashlib.sha256(open(wheel, 'rb').read()).hexdigest()},
          open('/opt/tirx-kernels-build.json', 'w'), indent=2)" "$wheel"
  rm -rf "$build"
fi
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
# TIRx's ld.local/st.local fix (tvm_tirx_patch.py); the GPU machine's runs get the same one.
python /input/tvm_tirx_patch.py /opt/venv/lib/python3.12/site-packages/tvm_tirx /opt/tvm-tirx-patch.json
# The frontend's identity string did not change with the NumSim CTA-shapes or checker-gaps patches, so
# check that the installed one is the wheel's and behaves as the patched source (accepts a 10x10 CTA
# and a bare-tensor CTA reduction scratch), and that the checkers know what the patched TIRx generates.
python /input/rl/check_numsim_frontend.py /opt/wheels/tirx_harness-*.whl
# TIRx-lite fixes not yet upstream (patch_tirx_lite.py: dir() of txl.ptx/txl.cuda, host scratch
# rejected, constant reinterpret folded), patched before the knowledge base copies the package below.
python /input/rl/patch_tirx_lite.py /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite \
  /opt/tirx-lite-patch.json
# The TIRx-lite README the guides cite as the txl API reference, with the spelling, operand, ptr_to,
# scalar-math and signature sections (install_tirx_lite_readme.py), and the task-neutral examples
# folder beside it (tirx_lite_examples/) and the asynchronous-instruction API pages (tirx_lite_docs/ as
# tirx_lite/docs/), also before the copy below.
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
for file in factory_contract.py exploration_contract.py checker_compat.py harness_check.py check_record.py endless_iteration.py public_case.py cpu_gate.py zoo_reference.py; do
  cp "/input/$file" "/opt/$file"
done
# GEMM.md is not baked in: every task's guide, GEMM's included, is mounted from
# the checkout into that task's sandboxes only (task_registry.task_mounts).
# The API index every guide cites, generated from this image's own libraries (build_api_index.py).
python /input/rl/build_api_index.py > /opt/tirx-docs/TIRX_API_INDEX.md.partial
mv /opt/tirx-docs/TIRX_API_INDEX.md.partial /opt/tirx-docs/TIRX_API_INDEX.md
grep -q '^- `txl.ptx.and_' /opt/tirx-docs/TIRX_API_INDEX.md
install -m 755 /input/apply_patch.py /usr/local/bin/apply_patch
# tirx-kernels (0.1.3, and the pinned main) and tirx-harness pin apache-tvm-tirx==0.1.0 (the judge's own kcoral server
# extra does too); the source build above replaces it on purpose, and tirx-harness also pins tirx-kernels==0.1.3, which
# the pinned main replaces. Any other mismatch fails.
if ! check=$(uv pip check --python /opt/venv/bin/python 2>&1); then
  echo "$check"
  python3 - "$check" <<'PY'
import sys
# A problem line names packages (uv quotes them in backticks) or says "requires"; summary lines do not.
problems = [line for line in sys.argv[1].splitlines() if '`' in line or ' requires ' in line or 'requirement' in line]
allowed = [line for line in problems if 'apache-tvm-tirx' in line and ('tirx-kernels' in line or 'tirx-harness' in line)
           or '`tirx-harness` requires `tirx-kernels==' in line]  # tirx-kernels is the pinned main, not 0.1.3
if not problems or len(problems) != len(allowed):
    sys.exit(f'Unexpected dependency problems: {sorted(set(problems) - set(allowed)) or sys.argv[1]}')
PY
fi
uv pip freeze --python /opt/venv/bin/python > /opt/native.lock
dpkg-query -W > /opt/os-packages.txt
python - <<'PY'
import importlib.metadata as m
import json
import torch
import tvm_tirx
from pathlib import Path
assert torch.version.cuda is None
import os
assert tvm_tirx.__version__ == os.environ['TIRX_TVM_TIRX_VERSION'], tvm_tirx.__version__
assert m.version('apache-tvm-ffi') == '0.1.16'
release = json.loads(Path('/input/rl/release.json').read_text())
for name, version in release['versions'].items():
    expected = os.environ['TIRX_TVM_TIRX_VERSION'] if name == 'apache-tvm-tirx' else version
    assert m.version(name) == expected, (name, m.version(name), expected)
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
