"""Launch-time check that each node's memory holds a run's sandboxes beside the GPU step
(cluster_rollout_bench.sh, cluster_one_step_pithtrain.sh).

Slurm charges every sandbox step its whole memory, and one that does not fit waits and fails after 30 min. A
node needs room for its share of the episodes' tool sandboxes, which stay for the whole episode, and for
GATES CPU gates beside them, which also hold one gate's repeat with twice the memory. Otherwise the run is
refused before it uses a GPU."""
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.task_registry import CPU_GATE_MEMORY, SANDBOX_MEMORY  # noqa: E402

GATES = 2
SIBLINGS = 20
UNITS = {'M': 1, 'G': 1024, 'T': 1024**2}


def megabytes(size):
    """'32g' or Slurm's '1612G' or '1.50T' in MB."""
    match = re.fullmatch(r'(\d+(?:\.\d+)?)([MGT])', size.upper())
    if not match:
        raise RuntimeError(f'Unknown memory size {size!r}')
    return int(float(match[1]) * UNITS[match[2]])


def per_node(record):
    """The memory (MB) on each node of a job or step, from its `scontrol show ... -o` line."""
    match = re.search(r'\b(?:Alloc)?TRES=(\S*\bmem=\S+)', record)
    tres = dict(item.split('=', 1) for item in match[1].split(',')) if match else {}
    if 'mem' not in tres or 'node' not in tres:
        raise RuntimeError('No memory per node in: ' + record[:500])
    return megabytes(tres['mem']) // int(tres['node'])


def shares(slots, sandboxes):
    """How many of the sandboxes each node gets: environment.acquire_node's rule, the most free slots first."""
    counts = [0] * len(slots)
    for _ in range(sandboxes):
        counts[max(range(len(slots)), key=lambda i: slots[i] - counts[i])] += 1
    return counts


def check(nodes, environ, show=None):
    """Raise unless every sandbox node (placement.nodes) has the memory; return what each one has and needs."""
    show = show or (lambda *what: subprocess.check_output(['scontrol', 'show', *what, '-o'], text=True))
    job = per_node(show('job', environ['SLURM_JOB_ID']))
    step = per_node(show('step', f"{environ['SLURM_JOB_ID']}.{environ['SLURM_STEP_ID']}"))
    tool = json.loads(Path(environ['TIRX_RL_CONFIG']).read_text()).get('sandbox_memory', SANDBOX_MEMORY)
    tool, gates = megabytes(tool), GATES * megabytes(CPU_GATE_MEMORY)
    counts = shares([node['slots'] for node in nodes], SIBLINGS * int(environ.get('TIRX_GROUPS_IN_FLIGHT') or 1))
    found = []
    for node, count in zip(nodes, counts):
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
