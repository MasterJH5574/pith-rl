"""Checks before a run starts, and its executor.json: the same for a rollout-only run (cluster_rollout_bench.sh)
and a training run (cluster_one_step_pithtrain.sh), on the node whose process runs the episodes.

prepare() refuses the run unless the checkpoint is the verified one, the step's eight GPUs are idle, the executor's
code and task image are the validated ones and the image is this checkout's, every start kernel the run would answer from a stored grade has one
(check_start_kernels), and each sandbox node has the memory. A training run also refuses rows it must not train on
(check_training_rows). It then writes $TIRX_ENROOT_CONFIG: the validated executor with a node-local rootfs, a NumSim
layer when it names none (numsim_layer), the run's sandbox widths and the nodes its sandboxes go to. The environment is
launch_env.sh's. No engine, trainer, sandbox or judge request starts here.

usage, for a rollout-only run on this node (TIRX_SANDBOX_SLOTS sandboxes): prepare_launch.py [slime args]
"""
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[3])]
from examples.tirx_agent import start_grade, start_kernel, task_registry  # noqa: E402
from localize_rootfs import check_image, cpu_model, localize  # noqa: E402
from prepare_data import EVALUATION_TASKS  # noqa: E402
import sandbox_memory  # noqa: E402
import sandbox_widths  # noqa: E402

PROMPT_DATA = 'setup/tirx-b200/rl/gemm.jsonl'  # rollout_args.sh's default


def check_checkpoint(environ):
    verification = json.loads(Path('workspace/runtime/checkpoint-verification.json').read_text())
    if verification['status'] != 'passed' or verification['checkpoint'] != environ['TIRX_HF_CHECKPOINT']:
        raise RuntimeError('Exact checkpoint is not verified')


def idle_gpus():
    """The step's eight GPUs, none in use. A dry run (TIRX_DRY_RUN=1, one_step_driver.py) has none."""
    if os.environ.get('TIRX_DRY_RUN') == '1':
        return []
    devices = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).split()
    if len(devices) != 8:
        raise RuntimeError(f'Expected eight assigned GPUs, got {devices}')
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'],
                               text=True).strip():
        raise RuntimeError('Assigned GPUs are already in use')
    return devices


def validated_executor(environ):
    """The source executor, whose code is this checkout's and whose rootfs are extractions of its image."""
    runtime = json.loads(Path(environ['TIRX_SOURCE_EXECUTOR']).read_text())
    for name, expected in runtime['execution_sha256'].items():
        if hashlib.sha256((Path('examples/tirx_agent') / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Validated executor changed: ' + name)
    for task in runtime['tasks'].values():
        root = Path(task['rootfs'])
        image = root.with_name(root.name + '.image-sha256').read_text().strip()
        if image != task['source_image'].removeprefix('sha256:'):
            raise RuntimeError('Task rootfs identity mismatch')
    return runtime


def prompt_data(arguments, environ):
    """The --prompt-data the run ends up with: the last of the arguments the launcher adds, else rollout_args.sh's."""
    values = re.findall(r'(?:^|\0)--prompt-data[=\0]([^\0]+)', '\0'.join(arguments))
    return values[-1] if values else environ.get('TIRX_PROMPT_DATA') or PROMPT_DATA


def prompt_rows(path):
    """The rows of a --prompt-data file (slime's path@[start:end] too)."""
    path, first, last = re.fullmatch(r'(.*?)(?:@\[(-?\d*):(-?\d*)\])?', path).groups()
    if not path.endswith('.jsonl'):
        raise RuntimeError(f'Cannot read the tasks of {path}: the launch checks need .jsonl prompt data')
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return rows[int(first) if first else None:int(last) if last else None]


def start_variants(path):
    """The start-kernel variants the rows of a --prompt-data file name, in order."""
    found = (start_kernel.for_row(row.get('metadata') or {}) for row in prompt_rows(path))
    return list(dict.fromkeys(variant for variant in found if variant is not None))


def check_training_rows(environ, arguments=()):
    """Refuse to train on a task reserved for evaluation (EVALUATION_TASKS), on a held-out task, on one that tasks/index.json holds back from training, on a row whose task
    is not active (or of another version), or on a prompt that states another budget than the RL config's: the run
    would refuse the last two itself, but only once the GPUs are in use. Returns the rows' tasks."""
    config, data = json.loads(Path(environ['TIRX_RL_CONFIG']).read_text()), prompt_data(arguments, environ)
    budget = f'Budget: {config["episode_turns"]} turns, {config["context_tokens"]} context tokens.'
    hold, tasks, problems = task_registry.training_hold(), [], []
    for row in prompt_rows(data):
        metadata = row.get('metadata') or {}
        task = metadata.get('task')
        tasks.append(task)
        if task in EVALUATION_TASKS:
            problems.append(f'{task} is reserved for evaluation')
        elif metadata.get('task_id') is None or task_registry.row_task_id(metadata) != metadata['task_id']:
            problems.append(f'{task} ({metadata.get("task_id")}) is not an active task of this checkout')
        elif task in hold:
            problems.append(f'{task} is held back from training: {hold[task]}')
        elif task_registry.split(task) != 'train':
            problems.append(f'{task} is held out')
        if budget not in row['prompt'].splitlines():
            problems.append(f'the prompt of {task} does not state the config\'s "{budget}"')
    if problems or not tasks:
        raise RuntimeError(f'Cannot train on {data}: ' + ('; '.join(problems) or 'it has no rows'))
    return tasks


def check_start_kernels(environ, arguments, directory=start_grade.CORRECTNESS):
    """With "start_kernel_pregraded", refuse a run with a start kernel that has no valid correctness record, or while
    any start kernel's record is a failure. Without a record, start_grade.configure lets the episodes evaluate the
    kernel themselves, and twenty siblings then run the same CPU check at once. Returns the variants' ids."""
    config = json.loads(Path(environ['TIRX_RL_CONFIG']).read_text())
    enabled = config.get('start_kernel_pregraded', False)
    if not isinstance(enabled, bool):
        raise RuntimeError('start_kernel_pregraded must be true or false')
    if not enabled:
        return []
    data = prompt_data(arguments, environ)
    variants = start_variants(data)
    names = {variant.sha256: variant.id for variant in start_kernel.variants().values()}
    problems = [f'{names.get(sha256, sha256)}: failed its check (fix the checker, or remove the variant and its record)'
                for sha256 in start_grade.failed_kernels(directory)]
    for variant in variants:
        reason = start_grade.load_correctness(variant, directory)[1]
        if reason is not None:
            problems.append(f'{variant.id}: {reason}')
    if problems:
        raise RuntimeError(
            f'"start_kernel_pregraded" is on in {environ["TIRX_RL_CONFIG"]}, but not every start kernel can be answered '
            f'from a stored check ({data}): {"; ".join(problems)}. setup/tirx-b200/rl/check_start_kernels.sh <variant> '
            f'makes the record; commit it to {directory}.')
    return [variant.id for variant in variants]


def numsim_layer(environ):
    """The layer.json of the prebuilt NumSim cache for this node's CPU (prebuild_numsim_layer.sh), or None when its
    build fails: the sandboxes then build cold. It lies on shared storage, one for each image and CPU, because a
    training run's sandboxes are on the other node; a sandbox on another CPU builds cold too."""
    script = Path(__file__).with_name('prebuild_numsim_layer.sh')
    output = Path(environ['TIRX_RL_OUTPUT'], 'numsim-layer.stderr')
    with output.open('w') as errors:
        built = subprocess.run(['bash', str(script), environ['TIRX_SOURCE_EXECUTOR'],
                                str(Path(environ['TIRX_RL_RUNTIME'], 'numsim-layers'))],
                               stdout=subprocess.PIPE, stderr=errors, text=True)
    lines = built.stdout.splitlines()
    if built.returncode or not lines or not Path(lines[-1]).is_file():
        print(f'WARNING: no NumSim layer (exit {built.returncode}, {output.name}); the sandboxes build cold', flush=True)
        return None
    return lines[-1]


def prepare(slots, arguments=(), environ=os.environ):
    """Check the launch and write its executor.json; the GPUs' ids. slots: [(node, how many sandboxes it takes)], those
    with 0 are left out. arguments: the slime arguments the launcher adds to the run script's own."""
    check_checkpoint(environ)
    devices = idle_gpus()
    runtime = validated_executor(environ)
    check_image(runtime)
    print('Start kernels with a stored check:', json.dumps(check_start_kernels(environ, arguments)), flush=True)
    for task in runtime['tasks'].values():
        task['node'] = socket.gethostname()
    runtime['state_directory'] = str(Path(environ['TIRX_RL_OUTPUT']) / 'workers')
    # Sandboxes read a verified node-local extraction of the same image, at one path on every node, not the shared one.
    print('Node-local task rootfs:', localize(runtime), cpu_model(), flush=True)
    if not runtime.get('numsim_layer') and (layer := numsim_layer(environ)):
        runtime['numsim_layer'] = layer
    print('NumSim layer:', runtime.get('numsim_layer'), flush=True)
    print('Sandbox CPUs:', sandbox_widths.apply(runtime, environ), flush=True)
    # Where sandbox steps go (environment.make_environment).
    nodes = [{'node': node, 'slots': count, 'state_directory': runtime['state_directory']}
             for node, count in slots if count]
    runtime['placement'] = {'nodes': nodes}
    print('Sandbox placement:', json.dumps(nodes), flush=True)
    print('Sandbox memory:', json.dumps(sandbox_memory.check(nodes, environ, arguments)), flush=True)
    Path(environ['TIRX_ENROOT_CONFIG']).write_text(json.dumps(runtime, indent=2))
    return devices


if __name__ == '__main__':
    gpus = prepare([(socket.gethostname(), int(os.environ['TIRX_SANDBOX_SLOTS']))], sys.argv[1:])
    print('Verified checkpoint, executor and eight idle GPUs:', gpus, flush=True)
