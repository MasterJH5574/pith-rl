#!/bin/bash
# Build the environment for slime with the PithTrain backend in .venv. It installs PithTrain from
# its uv lock, SGLang with slime's patches, and slime with its dependencies, all in one interpreter.
# PithTrain runs on torch 2.15 with the cu132 wheels and builds DeepGEMM from source, which needs a
# CUDA 13.2 toolkit (CUDA_HOME), GCC >= 13 and the elfutils headers: run it on a compute node with
# CC, CXX and CPATH pointing at such a toolchain.
#
# SGLang 0.5.20 runs on this torch with two changes: sglang-kernel rebuilt for it (below), and
# docker/patch/v0.5.20/sglang-fla-tensor-descriptors.patch, a backport of SGLang main's move of the
# FLA (GDN) Triton kernels off tl.make_block_ptr, which Triton 3.9 removed.

set -euo pipefail

# Paths are overridable: SLIME_DIR (pith-rl checkout, default this script's directory), PITHTRAIN_DIR
# (pith-train checkout), VENV, and XDG_CACHE_HOME (build caches; point it at node-local disk to keep
# them off shared storage).
SLIME_DIR=${SLIME_DIR:-$(cd "$(dirname "$0")" && pwd)}; PITHTRAIN_DIR=${PITHTRAIN_DIR:-$HOME/pith-train}; VENV=${VENV:-$SLIME_DIR/.venv}
SP=$VENV/lib/python3.12/site-packages
SGLANG_VERSION=0.5.20
# SGLang 0.5.20 pins torch 2.13 and its kernels (sglang-kernel 0.4.7) to it, and no SGLang release
# supports torch 2.15 yet; the PyPI build for torch 2.15 (0.4.12) has dropped symbols 0.5.20 imports.
# So sglang-kernel 0.4.7 is built from the v0.5.20 tree (python/sglang/kernels/aot) against this
# torch, unchanged but for C++20 (torch 2.15's headers need it): about an hour on a 96-CPU node with
# the CUDA 13.2 toolkit. SGLANG_KERNEL_WHEEL names an earlier such build to reuse instead.
SGLANG_KERNEL_VERSION=0.4.7
FLASH_ATTN_4_VERSION=4.0.0b28
QUACK_VERSION=0.6.5
CUTLASS_DSL_VERSION=4.8.1
SGLANG_ROUTER_WHEEL=https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-9daabcd/sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl
RAY_VERSION=2.60.0
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$SLIME_DIR/.cache}
export VIRTUAL_ENV=$VENV UV_CACHE_DIR=${UV_CACHE_DIR:-$XDG_CACHE_HOME/uv}

# pithtrain and its locked dependencies. --directory reads the lock from the pith-train checkout,
# --active installs into VENV instead of creating pith-train/.venv, and --locked fails on a stale
# lock rather than resolving to something else. This step prunes, so it runs first.
# pith-train does not commit a uv.lock: without one, resolve its pyproject (this writes uv.lock into
# the checkout, which records what was installed).
uv venv $VENV --python 3.12 --clear
if [ -f $PITHTRAIN_DIR/uv.lock ]; then
    uv sync --directory $PITHTRAIN_DIR --locked --active
else
    uv sync --directory $PITHTRAIN_DIR --active
fi

# SGLang and slime's dependencies, with SGLang's pins overridden by PithTrain's: its torch stays,
# with the cu132 builds of torchvision and torchcodec. SGLang's sglang-kernel pin (0.4.7, built for
# torch 2.13) is replaced right after by the same version built for this torch.
# PithTrain's pins of flash-attn-4, apache-tvm-ffi, quack-kernels and nvidia-cutlass-dsl hold too
# (each is restored below as well, and explained there).
TORCH_VERSION=$($VENV/bin/python -c 'import torch; print(torch.__version__.split("+")[0])')
OVERRIDES=$XDG_CACHE_HOME/pithtrain-overrides.txt
mkdir -p $XDG_CACHE_HOME
cat > $OVERRIDES <<EOF
torch==$TORCH_VERSION
torchvision==0.29.1
torchcodec==0.17.0
flash-attn-4==$FLASH_ATTN_4_VERSION
quack-kernels==$QUACK_VERSION
nvidia-cutlass-dsl==$CUTLASS_DSL_VERSION
$(grep -o '"apache-tvm-ffi==[^"]*"' $PITHTRAIN_DIR/pyproject.toml | tr -d '"')
EOF
uv pip install "sglang==$SGLANG_VERSION" -r $SLIME_DIR/requirements-pithtrain.txt "ray[default]==$RAY_VERSION" --override $OVERRIDES --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match
# sglang-kernel 0.4.7 for this torch (see SGLANG_KERNEL_VERSION), built in a throwaway venv.
if [ -z "${SGLANG_KERNEL_WHEEL:-}" ]; then
    KSRC=$XDG_CACHE_HOME/sglang-kernel-src-v$SGLANG_VERSION
    [ -d $KSRC/.git ] || git clone --depth 1 --branch v$SGLANG_VERSION https://github.com/sgl-project/sglang.git $KSRC
    uv venv $XDG_CACHE_HOME/sglang-kernel-build --python 3.12 --clear
    VIRTUAL_ENV=$XDG_CACHE_HOME/sglang-kernel-build uv pip install "torch==$TORCH_VERSION" --index-url https://download.pytorch.org/whl/cu132
    VIRTUAL_ENV=$XDG_CACHE_HOME/sglang-kernel-build uv pip install "scikit-build-core>=0.10" "cmake>=3.26,<4" ninja wheel packaging
    (cd $KSRC/python/sglang/kernels/aot && PATH=$XDG_CACHE_HOME/sglang-kernel-build/bin:$PATH \
        CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS:-24} \
        CMAKE_ARGS="-DSGL_KERNEL_COMPILE_THREADS=4 -DSGL_KERNEL_CXX_STANDARD=20 -DENABLE_BELOW_SM90=OFF -DCMAKE_CUDA_HOST_COMPILER=${CXX:-g++}" \
        VIRTUAL_ENV=$XDG_CACHE_HOME/sglang-kernel-build uv build --wheel -Cbuild-dir=build . --no-build-isolation \
        --python $XDG_CACHE_HOME/sglang-kernel-build/bin/python -o $XDG_CACHE_HOME/sglang-kernel-dist)
    SGLANG_KERNEL_WHEEL=$(ls $XDG_CACHE_HOME/sglang-kernel-dist/sglang_kernel-$SGLANG_KERNEL_VERSION-*.whl)
fi
uv pip install --no-deps --reinstall "$SGLANG_KERNEL_WHEEL"

# SGLang's torchaudio 2.11.0 has no cu132 build, and the CUDA 13.0 one refuses torch's CUDA 13.2 at
# import, which transformers attempts whenever torchaudio is installed. Only audio models need it.
uv pip uninstall torchaudio

# SGLang's sgl-deep-gemm also installs a top-level deep_gemm package and overwrites PithTrain's.
# Remove it and reinstall DeepSeek's at PithTrain's revision (built by the sync above, from uv's
# cache), which SGLang also imports cleanly.
DEEPGEMM_REV=$(grep -o 'DeepGEMM", rev = "[0-9a-f]*"' $PITHTRAIN_DIR/pyproject.toml | grep -o '[0-9a-f]\{40\}')
uv pip uninstall sgl-deep-gemm
rm -rf $SP/deep_gemm $SP/deep_gemm-*.dist-info
DG_FORCE_BUILD=1 DG_USE_LOCAL_VERSION=0 uv pip install --reinstall-package deep-gemm "deep-gemm @ git+https://github.com/deepseek-ai/DeepGEMM@$DEEPGEMM_REV" --no-build-isolation-package deep-gemm

# SGLang resolves flash-attn-4 to its floor; restore the version PithTrain pins.
uv pip install "flash-attn-4[cu13]==$FLASH_ATTN_4_VERSION" --no-deps

# SGLang 0.5.20 pins apache-tvm-ffi==0.1.11, but apache-tvm-tirx 0.1.0 and flash-attn-4 need a newer
# one (import tvm_tirx aborts on 0.1.11). Restore PithTrain's pin; flashinfer accepts any 0.1.x.
TVM_FFI_PIN=$(grep -o '"apache-tvm-ffi==[^"]*"' $PITHTRAIN_DIR/pyproject.toml | tr -d '"')
uv pip install "$TVM_FFI_PIN" --no-deps

# SGLang 0.5.20 pins quack-kernels 0.6.4 and nvidia-cutlass-dsl 4.6.2; pith-train 74e8974 (#133)
# needs quack 0.6.5, which needs cutlass-dsl >= 4.7, and on any other quack version it disables its
# SM90 BF16 expert kernels and falls back to F.grouped_mm. Override the SGLang pins. Every cutlass-dsl
# libs package moves together, cu13 included, or `import cutlass` breaks.
uv pip install --no-deps "quack-kernels==$QUACK_VERSION" \
    nvidia-cutlass-dsl{,-libs-base,-libs-core,-libs-cu12,-libs-cu13}==$CUTLASS_DSL_VERSION

# slime's fork of the router, then slime itself. --no-deps suppresses the full requirements.txt
# union that slime declares, which would pull back everything requirements-pithtrain.txt leaves out.
uv pip install $SGLANG_ROUTER_WHEEL --force-reinstall --no-deps
uv pip install -e $SLIME_DIR --no-deps

# slime's SGLang patches, applied to a source clone at the matching tag as docker/Dockerfile does,
# then copied over the installed package. Last, so no install step overwrites them.
SRC=$XDG_CACHE_HOME/sglang-src-v$SGLANG_VERSION
[ -d $SRC/.git ] || git clone --depth 1 --branch v$SGLANG_VERSION https://github.com/sgl-project/sglang.git $SRC
git -C $SRC reset --hard && git -C $SRC clean -xfd
for patch in $SLIME_DIR/docker/patch/v$SGLANG_VERSION/*.patch; do git -C $SRC apply $patch; done
git -C $SRC add -A python/sglang
git -C $SRC diff --cached --name-only -- python/sglang | while read -r f; do cp -f $SRC/$f $SP/${f#python/}; done
find $SP/sglang -name __pycache__ -type d -prune -exec rm -rf {} +

# The patches are in place and both stacks import from one interpreter.
$VENV/bin/python - <<'EOF'
import inspect

import deep_gemm, pithtrain, sglang, sglang_router, torch
from sglang.srt.arg_groups.fields.memory import Memory
from sglang.srt.model_executor.model_runner_components import weight_updater
from slime.backends.pithtrain_utils.actor import PithTrainRayActor
from slime.rollout.rm_hub.math_utils import grade_answer_verl

assert "release_hicache" in Memory.__struct_fields__
assert "torch.cuda.synchronize()" in inspect.getsource(weight_updater)
assert "slime" in sglang_router.__version__
assert grade_answer_verl(r"\boxed{4}", "4")
import sgl_kernel
print(f"OK torch={torch.__version__} sglang={sglang.__version__} sgl_kernel={sgl_kernel.__version__}")
EOF
