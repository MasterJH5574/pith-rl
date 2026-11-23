"""Materialize existing task prompts; no synthesized tasks or historical traces.

Writes one file per active registry task, and tasks.jsonl with all of their rows in registry order
(GEMM, then attention) for a run of several groups: slime's data source takes one row per group in
order, a new epoch after the last. CPU-only registry tasks get no rows until they can run."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from examples.tirx_agent.task_registry import task_ids, task_prompt
from examples.tirx_agent.workflow import PHASE_NOTICE


def rows(config):
    """{task: JSONL row} for the active tasks' default shapes, as generate() expects them."""
    return {task: json.dumps({'prompt': task_prompt(task, None, config['acquisition_turns'],
                                                    config['context_tokens']) + PHASE_NOTICE,
                              'metadata': {'task': task, 'task_id': task_id}}) + '\n'
            for task, task_id in task_ids().items()}


if __name__ == '__main__':
    output = rows(json.loads(Path(__file__).with_name('config.json').read_text()))
    for task, row in output.items():
        Path(__file__).with_name(task + '.jsonl').write_text(row)
    Path(__file__).with_name('tasks.jsonl').write_text(''.join(output.values()))
