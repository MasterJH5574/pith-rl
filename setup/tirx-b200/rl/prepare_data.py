"""Materialize existing task prompts; no synthesized tasks or historical traces.

Writes one file per task, and tasks.jsonl with both rows (GEMM, then attention) for a run of several
groups: slime's data source takes one row per group in order, a new epoch after the last."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from examples.tirx_agent.generate import BASE, TASK_IDS
from examples.tirx_agent.workflow import LAUNCH_NOTICE, PHASE_NOTICE

config = json.loads(Path(__file__).with_name('config.json').read_text())
rows = []
for task, filename in [('gemm','gemm-bf16-nt.txt'), ('attention','attention-causal-window.txt')]:
    prompt = (BASE / 'prompts' / filename).read_text().format(size=128,
        max_turns=config['acquisition_turns'], max_context=config['context_tokens']) + LAUNCH_NOTICE + PHASE_NOTICE
    row = {'prompt':prompt, 'metadata':{'task':task, 'task_id':TASK_IDS[task]}}
    Path(__file__).with_name(task + '.jsonl').write_text(json.dumps(row) + '\n')
    rows.append(json.dumps(row) + '\n')
Path(__file__).with_name('tasks.jsonl').write_text(''.join(rows))
