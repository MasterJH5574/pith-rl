# Source from bash/zsh before launching a new study. Does not start services.
export B200_RUNTIME_ROOT=/raid/user_data/ruihangl/pith-rl-runtime
export B200_PYTHON="$B200_RUNTIME_ROOT/inference-20261101/bin/python"
export TIRX_NATIVE_PYTHON="$B200_RUNTIME_ROOT/rc2-20261112/env/bin/python"
export TIRX_DSH_RUNTIME="$B200_RUNTIME_ROOT/deepseek-harness"
export DOCKER_HOST="unix://$B200_RUNTIME_ROOT/docker-run/docker.sock"
export UV_CACHE_DIR="$B200_RUNTIME_ROOT/uv-cache"
export HF_HUB_CACHE="$B200_RUNTIME_ROOT/cache/hf-cache"
export TRITON_CACHE_DIR="$B200_RUNTIME_ROOT/cache/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$B200_RUNTIME_ROOT/cache/torchinductor-cache"
export CUDA_CACHE_PATH="$B200_RUNTIME_ROOT/cache/cuda-cache"
export HF_HUB_OFFLINE=1
# Every judge client of ours shares the kcoral request slots in this directory.
export TIRX_RL_RUNTIME="$B200_RUNTIME_ROOT/rl-integration-20261112"
export PYTHONPATH=
