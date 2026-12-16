"""Start-kernel task variants: "make this correct kernel faster" episodes of a registered task.

A variant is a dataset row of a base task (its default shape) whose metadata also names the variant
(``start_kernel``). It keeps the base task's oracle, reference, calibration, timing, sandbox and
reward; only the prompt and the workspace differ. The episode starts with the variant's kernel at
/workspace/kernel.py, written by the controller before the first turn as the stub is (kernel_stub.seed),
and its prompt is prompts/start-kernel.txt: the base prompt's task statement, then a paragraph saying
the workspace already holds a correct kernel and asking for a faster one that stays correct, then the
same budget line. The prompt says nothing of where the kernel came from, its latency or how to speed it up.

The start kernel is not the episode's incumbent: the controller has no verdict of its own on those bytes
(an incumbent carries a judge report), so the episode runs as any other one, and the model's first
passing evaluate (of the start kernel or of its own) becomes the incumbent. Unchanged and never evaluated,
the start kernel is evaluated by the finalizer like any saved kernel.py.

Variants live in setup/tirx-b200/start-kernels/variants.json, keyed by id
``<task>__start_<rung>_<sha256[:8]>``; each kernel's source is start-kernels/kernels/<sha256>.py. The
recorded start latency (``latency_ms``) is the kernel's median rollout latency on the judge it was
measured on (``latency_source``); analysis only, never shown to the model.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

from . import kernel_stub
from .task_registry import BASE, get_task, task_prompt

DIRECTORY = BASE / 'start-kernels'
VARIANTS = DIRECTORY / 'variants.json'
TEMPLATE = 'start-kernel.txt'
# slow, median, best: rungs of verified rollout kernels by latency; control: the task's control kernel
# (rl/controls/<task>.py) with its header docstring removed, at the task's calibrated reference time.
RUNGS = ('slow', 'median', 'best', 'control')
FIELD = 'start_kernel'  # the dataset row's metadata key naming the variant
ID = re.compile(r'(?P<task>[a-z0-9_]+?)__start_(?P<rung>[a-z]+)_(?P<sha8>[0-9a-f]{8})')


@dataclass(frozen=True)
class Variant:
    id: str
    task: str
    rung: str
    sha256: str
    latency_ms: float
    latency_source: str

    @property
    def path(self):
        return DIRECTORY / 'kernels' / f'{self.sha256}.py'

    @property
    def source(self):
        return self.path.read_text()

    def record(self):
        """The episode metadata of this variant (tirx_start_kernel)."""
        return {'variant': self.id, 'task': self.task, 'rung': self.rung, 'sha256': self.sha256,
                'latency_ms': self.latency_ms, 'latency_source': self.latency_source}


def _check(condition, message):
    if not condition:
        raise ValueError('Invalid start-kernel variants: ' + message)


@lru_cache(maxsize=None)
def variants():
    """{variant id: Variant}, validated: a registered active task, a known rung, the id the fields give,
    a kernel file whose sha256 is the recorded one, a positive latency."""
    data = json.loads(VARIANTS.read_text())
    _check(data.get('schema') == 1, 'schema')
    out = {}
    for key, entry in data['variants'].items():
        _check(set(entry) == {'task', 'rung', 'sha256', 'latency_ms', 'latency_source'}, f'{key}: fields {sorted(entry)}')
        _check(get_task(entry['task'], status='active') is not None, f'{key}: task')
        _check(entry['rung'] in RUNGS, f'{key}: rung {entry["rung"]!r}')
        _check(re.fullmatch(r'[0-9a-f]{64}', entry['sha256']) is not None, f'{key}: sha256')
        _check(key == f"{entry['task']}__start_{entry['rung']}_{entry['sha256'][:8]}", f'{key}: id')
        latency = entry['latency_ms']
        _check(isinstance(latency, (int, float)) and not isinstance(latency, bool) and math.isfinite(latency)
               and latency > 0, f'{key}: latency_ms')
        variant = Variant(key, entry['task'], entry['rung'], entry['sha256'], float(latency), entry['latency_source'])
        _check(variant.path.is_file(), f'{key}: missing kernels/{variant.sha256}.py')
        _check(hashlib.sha256(variant.path.read_bytes()).hexdigest() == variant.sha256, f'{key}: kernel bytes')
        out[key] = variant
    return out


def get_variant(variant_id):
    variant = variants().get(variant_id)
    if variant is None:
        raise ValueError(f'Unknown start-kernel variant: {variant_id}')
    return variant


def write_paragraph(task):
    """The base prompt's paragraph that asks for kernel.py and says the workspace starts empty."""
    return (f"Write /workspace/kernel.py exporting {task.entry}({','.join(task.parameters)}) in one of the accepted "
            f"forms described in\n/opt/tirx-docs/{task.sandbox['docs']}. That guide also describes the knowledge "
            "base and the checking\ntools (Synccheck, Racecheck, NumSim, PTX dump). The workspace starts empty.")


def prompt(variant_id, max_turns, max_context):
    """The variant's prompt: start-kernel.txt with the base prompt's task statement (all before its
    write paragraph), the entry, its guide and the budget. Refuses a base prompt not of that layout."""
    variant = get_variant(variant_id)
    task = get_task(variant.task)
    base = task_prompt(variant.task, None, max_turns, max_context)
    tail = f'\n\n{write_paragraph(task)}\n\nBudget: {max_turns} turns, {max_context} context tokens.\n'
    if not base.endswith(tail) or base.count(write_paragraph(task)) != 1:
        raise ValueError(f'The {variant.task} prompt does not end with the standard write paragraph and budget line')
    return (BASE / 'prompts' / TEMPLATE).read_text().format(
        task_statement=base[:-len(tail)], entry=task.entry, parameters=','.join(task.parameters),
        guide=f"/opt/tirx-docs/{task.sandbox['docs']}", max_turns=max_turns, max_context=max_context)


def for_row(metadata):
    """The Variant a dataset row names (metadata start_kernel), or None. The row must be the variant's
    base task at its default shape."""
    variant_id = metadata.get(FIELD)
    if variant_id is None:
        return None
    variant = get_variant(variant_id)
    if metadata.get('task') != variant.task or metadata.get('shape') is not None:
        raise ValueError(f'Start-kernel variant {variant_id} is of {variant.task} at its default shape')
    return variant


def row(variant_id, max_turns, max_context):
    """The dataset row of a variant, as prepare_data writes it."""
    variant = get_variant(variant_id)
    return {'prompt': prompt(variant_id, max_turns, max_context),
            'metadata': {'task': variant.task, 'task_id': get_task(variant.task).shape().task_id,
                         FIELD: variant_id}}


async def seed(environment, variant, path=kernel_stub.KERNEL):
    """Write the variant's kernel into the episode's empty workspace as /workspace/kernel.py, with the
    stub's one-command write (kernel_stub.seed); raises when the sandbox did not write it."""
    return await kernel_stub.seed(environment, variant.source, path)
