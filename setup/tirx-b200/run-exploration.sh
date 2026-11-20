#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
: "${DOCKER_HOST:?Select the private Docker endpoint}"
: "${INFERENCE_GPU_UUID:?Explicitly select an idle GPU by UUID}"
: "${B200_PYTHON:?Select an inference environment supporting the chosen model}"
"$B200_PYTHON" setup/tirx-b200/check_idle.py "$INFERENCE_GPU_UUID"
export CUDA_VISIBLE_DEVICES="$INFERENCE_GPU_UUID"
export HF_HUB_OFFLINE=1
export PYTHONPATH=
: "${B200_RUNTIME_ROOT:=/raid/user_data/ruihangl/pith-rl-runtime}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$B200_RUNTIME_ROOT/cache/triton-cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$B200_RUNTIME_ROOT/cache/torchinductor-cache}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$B200_RUNTIME_ROOT/cache/cuda-cache}"
exec "$B200_PYTHON" -m examples.tirx_agent.explore_b200 "$@"
