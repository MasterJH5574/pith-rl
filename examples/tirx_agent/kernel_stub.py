"""The optional starter stub (config "seed_kernel_stub"; off by default), an A/B arm.

When on, the episode starts with /workspace/kernel.py holding only the task's entry interface in
the @T.function form the task guide documents: the allowlisted import, the decorated entry with
the prompt's parameter names, shapes and dtypes, and a launch declaration with one block of one
thread, the least that form requires. The body computes nothing. The prompt's "The workspace
starts empty." becomes STUB_SENTENCE. The interfaces live in setup/tirx-b200/rl/kernel-stubs.json
and carry nothing the prompt does not state. The controller writes the stub with one sandbox
command, as edit_file writes (edit_tool.py): the bytes travel as one base64 argument.
"""
import base64
import json
from pathlib import Path
import shlex

SPECS = Path(__file__).resolve().parents[2] / 'setup/tirx-b200/rl/kernel-stubs.json'
KERNEL = '/workspace/kernel.py'
EMPTY_SENTENCE = 'The workspace starts empty.'
STUB_SENTENCE = ('The workspace starts with /workspace/kernel.py holding only the required interface '
                 'and an empty body.')
DTYPES = {'bfloat16', 'float32', 'int32', 'uint8'}

SCRIPT = r'''
import base64, os, sys
path = sys.argv[1]
if os.path.lexists(path):
    sys.exit("%s already exists" % path)
with open(path, "x") as handle:
    handle.write(base64.b64decode(sys.argv[2]).decode("utf-8"))
'''


# The launch line of the stub: "minimal" fills the least values the form needs, "placeholder"
# leaves them as Python's `...`, which parses but fails at trace time until the model sets them.
LAUNCH = {'minimal': 'grid=1, block=1', 'placeholder': 'grid=..., block=...'}


def enabled(config):
    """The stub's launch style ("minimal" for true, or "placeholder"), or None when off."""
    value = config.get('seed_kernel_stub', False)
    if value is False:
        return None
    if value is True:
        return 'minimal'
    if value == 'placeholder':
        return value
    raise ValueError('seed_kernel_stub must be true, false or "placeholder"')


def interface(task):
    """The task's spec: {'task_id', 'parameters': [[name, shape, dtype], ...]}."""
    specs = json.loads(SPECS.read_text())['tasks']
    if task not in specs:
        raise ValueError(f'No kernel stub interface for task {task}')
    return specs[task]


def stub_source(task, task_id=None, launch='minimal'):
    """The stub kernel.py of a task. task_id, when given, must be the spec's (the shape it states);
    launch is a LAUNCH style."""
    spec = interface(task)
    if task_id is not None and task_id != spec['task_id']:
        raise ValueError(f'The kernel stub of {task} describes {spec["task_id"]}, not {task_id}')
    lines = []
    for name, shape, dtype in spec['parameters']:
        if not name.isidentifier() or dtype not in DTYPES or not shape or not all(
                isinstance(n, int) and n > 0 for n in shape):
            raise ValueError(f'Bad kernel stub parameter for {task}: {name}, {shape}, {dtype}')
        dims = ', '.join(map(str, shape)) + (',' if len(shape) == 1 else '')
        lines.append(f'    {name}: T.Tensor(({dims}), "{dtype}"),')
    return ('from tvm_tirx.script import tirx as T\n\n\n'
            '@T.function\n'
            f'def {task}(\n' + '\n'.join(lines) + '\n):\n'
            f'    T.device_entry(launch=T.cuda.LaunchConfig({LAUNCH[launch]}))\n')


def stub_prompt(prompt):
    """The prompt with its one EMPTY_SENTENCE replaced by STUB_SENTENCE."""
    if prompt.count(EMPTY_SENTENCE) != 1:
        raise ValueError(f'The prompt lacks exactly one "{EMPTY_SENTENCE}"')
    return prompt.replace(EMPTY_SENTENCE, STUB_SENTENCE)


def prepare(config, task, task_id, prompt):
    """(stub source or None, prompt) for an RL config: (None, prompt) unchanged unless
    "seed_kernel_stub" is true."""
    launch = enabled(config)
    if launch is None:
        return None, prompt
    return stub_source(task, task_id, launch), stub_prompt(prompt)


def write_command(source, path=KERNEL):
    payload = base64.b64encode(source.encode()).decode()
    return f'/usr/bin/python3 -I -c {shlex.quote(SCRIPT)} {shlex.quote(path)} {payload}'


async def seed(environment, source, path=KERNEL):
    """Write the stub into the episode's empty workspace; raises when the sandbox did not."""
    result = await environment.run(write_command(source, path))
    if result.get('exit_code') or result.get('timed_out'):
        raise RuntimeError('Kernel stub write failed: ' + str(result))
    return result
