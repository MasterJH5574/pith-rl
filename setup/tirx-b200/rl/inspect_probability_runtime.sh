#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
export TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)
export TIRX_HF_CHECKPOINT=$(readlink -f workspace/models/Qwen3.8-27B)
output="$PWD/workspace/probability-runtime/$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
bash setup/tirx-b200/rl/megatron_env.sh python - "$output" <<'PY'
import importlib.util, importlib.metadata, json, shutil, sys
from pathlib import Path
out=Path(sys.argv[1])
root=Path(importlib.util.find_spec('sglang').origin).parent
selected=[]
for path in (root/'srt').rglob('*.py'):
    if '/layers/attention/fla/' in str(path) or '/batch_invariant_ops/' in str(path) or any(term in path.name for term in ('qwen3_5','qwen3_next','gdn','layernorm','logits_processor','server_args','sampler','io_struct','model_runner','memory_pool','fused_sigmoid_gating_recurrent','fused_recurrent','mamba_utils' )):
        relative=path.relative_to(root)
        target=out/'sglang'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        selected.append(str(relative))
for relative in ('core/tensor_parallel/layers.py', 'core/models/gpt/gpt_model.py',
                 'core/extensions/transformer_engine.py',
                 'core/transformer/transformer_config.py', 'training/arguments.py',
                 'core/optimizer/distrib_optimizer.py', 'core/optimizer/optimizer.py',
                 'core/optimizer/__init__.py', 'core/optimizer/cpu_offloading/hybrid_optimizer.py',
                 'training/checkpointing.py'):
    source=Path('/root/Megatron-LM/megatron')/relative
    if not source.exists():
        continue
    target=out/'megatron'/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,target)
for package, relative in [('transformers', 'models/qwen3_next/modeling_qwen3_next.py'),
                          ('fla', 'modules/layernorm_gated.py')]:
    source=Path(importlib.util.find_spec(package).origin).parent/relative
    if source.exists():
        target=out/package/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
versions={name:importlib.metadata.version(name) for name in ('sglang','torch','transformers','flash-linear-attention')}
(out/'manifest.json').write_text(json.dumps({'versions':versions,'files':selected},indent=2))
print(json.dumps(versions))
PY
