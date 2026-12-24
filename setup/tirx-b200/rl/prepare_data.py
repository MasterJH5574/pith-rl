"""Materialize existing task prompts; no synthesized tasks or historical traces.

Writes one file per active registry task, and tasks.jsonl with all of their rows in registry order
(GEMM, then attention) for a run of several groups: slime's data source takes one row per group in
order, a new epoch after the last. It leaves out the tasks that index.json holds back from training
(training_hold), whose own files stay for rollouts. CPU-only tasks and non-default shapes get files of their own
(shape_rows) but no tasks.jsonl rows: a run refuses them until they are active and calibrated.
With --start-kernels, it writes instead one file per start-kernel variant (examples/tirx_agent/start_kernel.py,
<variant>.jsonl) into data/t<turns>-c<context>-start/, and no tasks.jsonl."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from examples.tirx_agent import start_kernel
from examples.tirx_agent.task_registry import task_ids, task_prompt, tasks, training_hold


def rows(config):
    """{task: JSONL row} for the active tasks' default shapes, as generate() expects them."""
    return {task: json.dumps({'prompt': task_prompt(task, None, config['episode_turns'],
                                                    config['context_tokens']),
                              'metadata': {'task': task, 'task_id': task_id}}) + '\n'
            for task, task_id in task_ids().items()}


# Reserved for evaluation: no training run takes a row of these, whatever its shape or start kernel
# (prepare_launch.check_training_rows). Not the registry's heldout split, which also masks their sandboxes.
EVALUATION_TASKS = ('gdn_verify', 'kda_decode', 'kda_prefill', 'grouped_mxfp8_gemm')


def training_rows(config):
    """tasks.jsonl: rows() without the tasks reserved for evaluation or held back from training."""
    hold = {*training_hold(), *EVALUATION_TASKS}
    return ''.join(row for task, row in rows(config).items() if task not in hold)


# The first training trial's groups, one per update (launch_trial.py), the shortest first, so that two updates take the
# two shortest. Active, neither reserved nor held back, with failing and passing siblings in the gate8 arms, so that
# an update has nonzero advantages: 15, 7 and 12 of 20 passed, and the groups took 2.0, 2.4 and 2.7 hours.
TRIAL_TASKS = ('gqa_causal_prefill', 'mxfp8_quantize', 'gdn_decode')


def shape_rows(config):
    """{file stem: JSONL row} for every row rows() leaves out: a CPU-only task's default shape
    (<task>.jsonl) and each non-default shape of any task (<task>_<shape>.jsonl, whose metadata
    names the shape: task_registry.row_shape)."""
    out = {}
    for name, task in tasks().items():
        for label, shape in task.shapes.items():
            default = label == task.default_shape
            if default and task.status == 'active':
                continue
            metadata = {'task': name, 'task_id': shape.task_id, **({} if default else {'shape': label})}
            prompt = task_prompt(name, label, config['episode_turns'], config['context_tokens'])
            out[name if default else f'{name}_{label}'] = json.dumps({'prompt': prompt, 'metadata': metadata}) + '\n'
    return out


def start_rows(config):
    """{variant id: JSONL row} for every start-kernel variant."""
    return {variant: json.dumps(start_kernel.row(variant, config['episode_turns'], config['context_tokens'])) + '\n'
            for variant in start_kernel.variants()}


def write(config, directory):
    output = rows(config)
    for stem, row in {**output, **shape_rows(config)}.items():
        (directory / (stem + '.jsonl')).write_text(row)
    (directory / 'tasks.jsonl').write_text(training_rows(config))
    (directory / 'trial.jsonl').write_text(''.join(output[task] for task in TRIAL_TASKS))


if __name__ == '__main__':
    # With no arguments, the rows of config.json beside this file. With an RL arm config, the rows
    # its prompts state (episode_turns, context_tokens) go to data/t<turns>-c<context>/, as an arm
    # whose budget differs from config.json's needs them (generate() checks each row's prompt).
    here = Path(__file__).parent
    if sys.argv[1:2] == ['--start-kernels']:
        config = json.loads(Path(sys.argv[2]).read_text())
        directory = here / 'data' / f"t{config['episode_turns']}-c{config['context_tokens']}-start"
        directory.mkdir(parents=True, exist_ok=True)
        for stem, row in start_rows(config).items():
            (directory / (stem + '.jsonl')).write_text(row)
        print(directory)
    elif len(sys.argv) > 1:
        config = json.loads(Path(sys.argv[1]).read_text())
        directory = here / 'data' / f"t{config['episode_turns']}-c{config['context_tokens']}"
        directory.mkdir(parents=True, exist_ok=True)
        write(config, directory)
        print(directory)
    else:
        write(json.loads((here / 'config.json').read_text()), here)
