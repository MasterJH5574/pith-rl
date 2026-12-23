"""Launch-time check that each node's memory holds a run's sandboxes beside the GPU step
(cluster_rollout_bench.sh, cluster_one_step_pithtrain.sh).

Slurm charges every sandbox step its whole memory, and one that does not fit waits and fails after 30 min. A
node needs room for its share of the episodes' tool sandboxes, which stay for the whole episode, and for
GATES CPU gates beside them. Otherwise the run is
refused before it uses a GPU. A run whose memory cannot be read from Slurm starts with a warning."""
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.task_registry import CPU_GATE_MEMORY, SANDBOX_MEMORY  # noqa: E402

GATES = 2
SIBLINGS = 20
SCONTROL_SECONDS = 30
UNITS = {'M': 1, 'G': 1024, 'T': 1024**2}


def megabytes(size):
    """'32g' or Slurm's '1612G' or '1.50T' in MB."""
    match = re.fullmatch(r'(\d+(?:\.\d+)?)([MGT])', size.upper())
    if not match:
        raise ValueError(f'Unknown memory size {size!r}')
    return int(float(match[1]) * UNITS[match[2]])


def per_node(record):
    """The memory (MB) on each node of a job or step, from its `scontrol show ... -o` line."""
    match = re.search(r'\b(?:Alloc)?TRES=(\S*\bmem=\S+)', record)
    tres = dict(item.split('=', 1) for item in match[1].split(',')) if match else {}
    if 'mem' not in tres or 'node' not in tres:
        raise ValueError('no memory per node')
    return megabytes(tres['mem']) // int(tres['node'])


def on_node(records, step, node):
    """The line of step <job>.<number> on the node, in the one-line records of a job's steps: a heterogeneous step
    has one for each side, <number>+<side>, of one node each here."""
    for line in records.splitlines():
        if match := re.match(rf'StepId=\S+\.{step}(\+\d+)? ', line):
            if not match[1] or re.search(rf' NodeList={re.escape(node)} ', line):
                return line
    raise ValueError(f'no step {step} on {node}')


def scontrol(kind, name):
    """The one-line records of a job or of a job's steps."""
    return subprocess.run(['scontrol', 'show', kind, name, '-o'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, check=True, timeout=SCONTROL_SECONDS).stdout


def read(kind, job, show, step=None, node=None):
    """The memory (MB) on each node of a job, or on the node of its step, or None with a warning when it cannot be
    read."""
    record, name = '', job if step is None else f'{job}.{step} on {node}'
    try:
        records = show(kind, job)
        record = records if step is None else on_node(records, step, node)
        return per_node(record)
    except (OSError, subprocess.SubprocessError, ValueError, ZeroDivisionError) as error:
        fields = ' '.join(re.findall(r'\S*TRES\S*=\S*', record)) or 'none'
        print(f'WARNING: the memory of {kind} {name} is unknown ({type(error).__name__}: {error}; its TRES fields: '
              f'{fields}), so whether the sandboxes fit beside the GPU step is not checked', flush=True)


def siblings(arguments):
    """The episodes per group: the last --n-samples-per-prompt of the run's own arguments, else SIBLINGS."""
    values = re.findall(r'(?:^|\0)--n-samples-per-prompt[=\0](\d+)', '\0'.join(arguments))
    return int(values[-1]) if values else SIBLINGS


def shares(slots, sandboxes):
    """How many of the sandboxes each node gets: environment.acquire_node's rule, the most free slots first."""
    counts = [0] * len(slots)
    for _ in range(sandboxes):
        counts[max(range(len(slots)), key=lambda i: slots[i] - counts[i])] += 1
    return counts


def check(nodes, environ, arguments=(), show=scontrol):
    """Raise when a sandbox node (placement.nodes) lacks the memory; return what each one has and needs, or
    None when Slurm did not say (read). arguments: those the launcher adds to the run's."""
    job = read('job', environ['SLURM_JOB_ID'], show)
    steps = [read('step', environ['SLURM_JOB_ID'], show, environ.get('SLURM_STEP_ID'), node['node']) for node in nodes]
    if job is None or None in steps:
        return None
    tool = json.loads(Path(environ['TIRX_RL_CONFIG']).read_text()).get('sandbox_memory', SANDBOX_MEMORY)
    tool, gates = megabytes(tool), GATES * megabytes(CPU_GATE_MEMORY)
    counts = shares([node['slots'] for node in nodes], siblings(arguments) * int(environ.get('TIRX_GROUPS_IN_FLIGHT') or 1))
    found = []
    for node, step, count in zip(nodes, steps, counts):
        need = count * tool + gates
        if need > job - step:
            raise RuntimeError(
                f"{node['node']}: the GPU step's --mem={step / 1024:.0f}G leaves {(job - step) / 1024:.0f} GB of "
                f'{job / 1024:.0f} GB, but {count} tool sandboxes of {tool / 1024:g} GB and {GATES} CPU gates of '
                f'{CPU_GATE_MEMORY} need {need / 1024:g} GB. Start the step with --mem={(job - need) // 1024}G or less, or '
                f'set "sandbox_memory" in {environ["TIRX_RL_CONFIG"]} to at most '
                f'{max(0, job - step - gates) // max(count, 1) // 1024}g.')
        found.append({'node': node['node'], 'beside_gb': (job - step) // 1024, 'needed_gb': need // 1024,
                      'tool_sandboxes': count})
    return found
