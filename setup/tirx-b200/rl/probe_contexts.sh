#!/usr/bin/env bash
# Import and tokenizer/API preflight on an allocated CPU step, before GPU work.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
export TIRX_TRAINING_SLURM=1
bash setup/tirx-b200/rl/megatron_env.sh "$TIRX_RL_RUNTIME/controller-venv/bin/python" - <<'PY'
import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from slime.data.batch_builder import BatchBuilder
from slime.utils.types import Sample
from transformers import AutoTokenizer
runpy.run_path('setup/tirx-b200/rl/capture_kernel_replay.py', run_name='preflight')
tok = AutoTokenizer.from_pretrained('workspace/models/Qwen3.8-27B', local_files_only=True)
ids = tok.apply_chat_template([{'role':'user','content':'probe'}], tokenize=True,
    return_dict=False, add_generation_prompt=True, enable_thinking=True)
assert isinstance(ids, list) and all(type(t) is int for t in ids)
row = Sample(index=0, rollout_id=0, tokens=ids + [123, 456], response_length=2,
    loss_mask=[1, 0], rollout_log_probs=[-.2, 0.], reward=None, status=Sample.Status.TRUNCATED)
row = Sample.from_dict(json.loads(json.dumps(row.to_dict())))
batch = BatchBuilder(SimpleNamespace(custom_reward_post_process_path=None,
    custom_convert_samples_to_train_data_path=None, reward_key=None,
    advantage_estimator='grpo', rewards_normalization=False)).convert([row])
assert batch['rollout_mask_sums'] == [1] and batch['loss_masks'] == [[1, 0]]
json.dumps(batch)
print('Controller imports, exact tokenizer, ungraded Sample/BatchBuilder contract: passed', flush=True)
PY
bash setup/tirx-b200/rl/megatron_env.sh python - <<'PY'
import runpy
runpy.run_path('setup/tirx-b200/rl/megatron_context_replay.py', run_name='preflight')
print('Trainer replay imports: passed', flush=True)
PY
