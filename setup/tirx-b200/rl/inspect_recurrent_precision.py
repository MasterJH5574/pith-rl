"""Inspect small recurrent parameters and saved trainer dtype metadata on CPU."""
import argparse
from collections import Counter
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch.distributed.checkpoint import FileSystemReader


parser = argparse.ArgumentParser()
parser.add_argument('hf', type=Path)
parser.add_argument('trainer', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
index = json.loads((args.hf / 'model.safetensors.index.json').read_text())['weight_map']
rows = []
for name, shard in index.items():
    if not name.endswith(('.A_log', '.dt_bias')):
        continue
    with safe_open(args.hf / shard, framework='pt', device='cpu') as file:
        value = file.get_tensor(name)
    error = value.float() - value.bfloat16().float()
    rows.append({'name': name, 'dtype': str(value.dtype),
                 'bf16_rounding_max_abs': error.abs().max().item(),
                 'changed_elements': (error != 0).sum().item()})
metadata = FileSystemReader(args.trainer).read_metadata()
trainer = {name: str(value.properties.dtype) for name, value in metadata.state_dict_metadata.items()
           if name.endswith(('.A_log', '.dt_bias')) and hasattr(value, 'properties')}
args.output.write_text(json.dumps({'hf': rows, 'trainer_dtypes': trainer}, indent=2) + '\n')
print(json.dumps({'hf_dtypes': dict(Counter(r['dtype'] for r in rows)),
                  'trainer_dtypes': dict(Counter(trainer.values())),
                  'hf_parameters_changed_by_bf16': sum(r['changed_elements'] > 0 for r in rows)}))
