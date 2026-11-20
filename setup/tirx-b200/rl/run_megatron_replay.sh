#!/usr/bin/env bash
set -euo pipefail
RL_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
: "${CUDA_VISIBLE_DEVICES:?Set one allocated, verified idle GPU}"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=${MASTER_PORT:-29473}
export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0
source "$RL_REPO/scripts/models/qwen3.5-27B.sh"
exec bash "$RL_REPO/setup/tirx-b200/rl/megatron_env.sh" uv run --no-project \
  --no-managed-python --no-python-downloads python \
  "$RL_REPO/setup/tirx-b200/rl/${TIRX_REPLAY_SCRIPT:-megatron_replay.py}" \
  "${MODEL_ARGS[@]}" --hf-checkpoint "${TIRX_HF_CHECKPOINT:-/raid/catalyst/models/Qwen3.8-27B}" \
  --seq-length "${TIRX_REPLAY_SEQ_LENGTH:-128}" --max-position-embeddings 32768 \
  --attention-dropout 0 --hidden-dropout 0 --bf16 \
  --no-gradient-accumulation-fusion --attention-backend flash \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 --save "$RL_REPO/artifacts/tirx-b200/rl-integration-20261112/unused-smoke-checkpoint" \
  "$@"
