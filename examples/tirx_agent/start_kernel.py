"""Start-kernel task variants: "make this correct kernel faster" episodes of a registered task.

A variant is a dataset row of a base task (its default shape, or the one its entry names) whose metadata also names the variant
(``start_kernel``). It keeps the base task's oracle, reference, calibration, timing, sandbox and
reward; only the prompt and the workspace differ. The episode starts with the variant's kernel at
/workspace/kernel.py, written by the controller before the first turn as the stub is (kernel_stub.seed),
and its prompt is prompts/start-kernel.txt: the base prompt's task statement, then a paragraph saying
the workspace already holds a correct kernel and asking for a faster one that stays correct, then the
same budget line. The prompt says nothing of where the kernel came from, its latency or how to speed it up.
A copy mounted read-only stays at /workspace/start_kernel.py (kernel_stub.START_COPY, enroot_worker.start_copy), so an episode that overwrote
kernel.py still has it; the prompt and the low-budget warning (core.forecast_warning) say where it is
and leave its use to the model.

The start kernel is not the episode's incumbent: the controller has no verdict of its own on those bytes
(an incumbent carries a judge report), so the episode runs as any other one, and the model's first
passing evaluate (of the start kernel or of its own) becomes the incumbent. Unchanged and never evaluated,
the start kernel is evaluated by the finalizer like any saved kernel.py. The reward counts it as correct from the
beginning all the same (start_grade.counts_as_correct): an episode that verifies no kernel is graded as
the unchanged start kernel, not -1, unless it leaves no kernel.py. With "start_kernel_pregraded"
(start_grade.py), those evaluations of the unchanged bytes return a grade all episodes share.

Variants live in setup/tirx-b200/start-kernels/variants.json, keyed by id
``<task>__start_<rung>_<sha256[:8]>``; each kernel's source is start-kernels/kernels/<sha256>.py. The
recorded start latency (``latency_ms``) is the kernel's median rollout latency on the judge it was
measured on (``latency_source``), with the timer ``latency_timer``: a run of a variant timed with another
timer than the calibration's is refused (require_timed). The model is shown no latency of it; the result of a passing evaluate
states that kernel's speedup over it (start_grade.shown_reference, core.START_SPEEDUP) and none over PyTorch.

The kernels are stored without comments or docstrings (strip_comments) to keep the start neutral: a
comment written in an earlier episode must not point the model at a reference file or a pattern.
"""
import ast
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shlex
import tokenize

from . import kernel_stub
from .task_registry import BASE, HARNESS_CALIBRATION, UncalibratedTask, get_task, require_runnable, row_shape, task_prompt

DIRECTORY = BASE / 'start-kernels'
VARIANTS = DIRECTORY / 'variants.json'
TEMPLATE = 'start-kernel.txt'
# slow, median, best: rungs of verified rollout kernels by latency; control: the task's control kernel
# (rl/controls/<task>.py) without comments or docstrings, at the task's calibrated reference time.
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
    latency_timer: str
    shape: str | None = None  # a non-default shape's label, as the row names it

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


def docstrings(tree):
    """The module, class and function docstring statements of an ast tree."""
    nodes = [tree] + [n for n in ast.walk(tree) if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
    return [n.body[0] for n in nodes if n.body and isinstance(n.body[0], ast.Expr)
            and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str)]


def strip_comments(source):
    """source without its # comments and docstrings, its code bytes otherwise unchanged. A line left
    empty is dropped; the blank-line runs around dropped lines merge into the longest of them, and
    into none at the start or end of the file. Refuses a docstring that shares a line with code."""
    lines = source.splitlines(keepends=True)
    dropped = set()
    for statement in docstrings(ast.parse(source)):
        first, last = statement.lineno - 1, statement.end_lineno - 1
        after = lines[last][statement.end_col_offset:].strip()
        if lines[first][:statement.col_offset].strip() or (after and not after.startswith('#')):
            raise ValueError(f'The docstring at line {first + 1} shares a line with code')
        dropped.update(range(first, last + 1))
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        row, column = token.start[0] - 1, token.start[1]
        if token.type == tokenize.COMMENT and row not in dropped:
            code = lines[row][:column].rstrip()
            if code:
                lines[row] = code + lines[row][len(lines[row].rstrip('\r\n')):]
            else:
                dropped.add(row)
    out, blanks, runs = [], [], [0]  # the blank lines since the last code line, and their runs between dropped lines
    for index, line in enumerate(lines):
        if index in dropped:
            runs.append(0)
        elif not line.strip():
            blanks.append(line)
            runs[-1] += 1
        else:
            if len(runs) == 1:
                out.extend(blanks)
            elif out:
                out.extend(['\n'] * max(runs))
            out.append(line)
            blanks, runs = [], [0]
    if len(runs) == 1:
        out.extend(blanks)
    stripped = ''.join(out)
    if docstrings(ast.parse(stripped)):
        raise ValueError('A string statement became a docstring')
    return stripped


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
        _check(set(entry) - {'shape'} == {'task', 'rung', 'sha256', 'latency_ms', 'latency_source', 'latency_timer'},
               f'{key}: fields {sorted(entry)}')
        task = get_task(entry['task'], status='active')
        _check(task is not None, f'{key}: task')
        _check('shape' not in entry or entry['shape'] in set(task.shapes) - {task.default_shape}, f'{key}: shape')
        _check(entry['rung'] in RUNGS, f'{key}: rung {entry["rung"]!r}')
        _check(re.fullmatch(r'[0-9a-f]{64}', entry['sha256']) is not None, f'{key}: sha256')
        _check(key == f"{entry['task']}__start_{entry['rung']}_{entry['sha256'][:8]}", f'{key}: id')
        latency = entry['latency_ms']
        _check(isinstance(latency, (int, float)) and not isinstance(latency, bool) and math.isfinite(latency)
               and latency > 0, f'{key}: latency_ms')
        variant = Variant(key, entry['task'], entry['rung'], entry['sha256'], float(latency), entry['latency_source'],
                          entry['latency_timer'], entry.get('shape'))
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
    """The base prompt's paragraph that asks for kernel.py and says the workspace has none."""
    return (f"Write /workspace/kernel.py exporting {task.entry}({','.join(task.parameters)}) in one of the accepted "
            f"forms described in\n/opt/tirx-docs/{task.sandbox['docs']}. That guide also describes the knowledge "
            "base and the checking\ntools (Synccheck, Racecheck, NumSim, PTX dump). The workspace has no kernel.py.")


def prompt(variant_id, max_turns, max_context):
    """The variant's prompt: start-kernel.txt with the base prompt's task statement (all before its
    write paragraph), the entry, its guide and the budget. Refuses a base prompt not of that layout."""
    variant = get_variant(variant_id)
    task = get_task(variant.task)
    base = task_prompt(variant.task, variant.shape, max_turns, max_context)
    tail = f'\n\n{write_paragraph(task)}\n\nBudget: {max_turns} turns, {max_context} context tokens.\n'
    if not base.endswith(tail) or base.count(write_paragraph(task)) != 1:
        raise ValueError(f'The {variant.task} prompt does not end with the standard write paragraph and budget line')
    return (BASE / 'prompts' / TEMPLATE).read_text().format(
        task_statement=base[:-len(tail)], entry=task.entry, parameters=','.join(task.parameters),
        guide=f"/opt/tirx-docs/{task.sandbox['docs']}", max_turns=max_turns, max_context=max_context)


def for_row(metadata):
    """The Variant a dataset row names (metadata start_kernel), or None. The row must be the variant's
    base task at the variant's shape."""
    variant_id = metadata.get(FIELD)
    if variant_id is None:
        return None
    variant = get_variant(variant_id)
    if metadata.get('task') != variant.task or row_shape(metadata) != variant.shape:
        raise ValueError(f'Start-kernel variant {variant_id} is of {variant.task} at {variant.shape or "its default shape"}')
    return variant


def require_timed(variant):
    """Refuses a variant whose latency_ms, its episodes' reference, was measured with another timer than the
    calibration's."""
    timer = json.loads(HARNESS_CALIBRATION.read_text())['timer_id']
    if variant.latency_timer != timer:
        raise UncalibratedTask(f'start kernel {variant.id} was timed with {variant.latency_timer}, not {timer}: time it '
                               f'with rl/time_kernels.py --starts --only {variant.id}, then --record-starts')


def require_row_timed(metadata):
    """Refuses a dataset row that a scored run cannot use: its task has no reference time, or its start kernel
    has none of this timer."""
    if metadata['task_id'] != require_runnable(metadata['task'], metadata.get('shape')).task_id:
        raise ValueError(f"The row of {metadata['task']} names another task_id: {metadata['task_id']}")
    variant = for_row(metadata)
    if variant is not None:
        require_timed(variant)


def row(variant_id, max_turns, max_context):
    """The dataset row of a variant, as prepare_data writes it."""
    variant = get_variant(variant_id)
    return {'prompt': prompt(variant_id, max_turns, max_context),
            'metadata': {'task': variant.task, 'task_id': get_task(variant.task).shape(variant.shape).task_id,
                         **({'shape': variant.shape} if variant.shape else {}), FIELD: variant_id}}


# The system text's account of a pass (profiles/provider-neutral-coding.json), and what replaces it here: a pass
# in a start-kernel episode states only the speedup over the start kernel (core._timing).
TORCH_SPEEDUP = 'speedup over the PyTorch reference.'
START_SPEEDUP = 'speedup over the starting kernel.'


def instructions(text):
    """The system text of a start-kernel episode. Refuses text without exactly one TORCH_SPEEDUP."""
    if text.count(TORCH_SPEEDUP) != 1:
        raise ValueError('The instructions do not state once the speedup that a start-kernel episode restates')
    return text.replace(TORCH_SPEEDUP, START_SPEEDUP)


async def seed(environment, variant, path=kernel_stub.KERNEL, copy=kernel_stub.START_COPY):
    """Write the variant's kernel into the episode's empty workspace as /workspace/kernel.py, with the
    stub's write (kernel_stub.write_command); raises when the sandbox did not, or when the copy it mounts
    read-only (enroot_worker.start_copy) is not this kernel or can be written."""
    copy_, path_ = shlex.quote(copy), shlex.quote(path)
    result = await environment.run(f'{kernel_stub.write_command(variant.source, path)} && cmp {path_} {copy_} '
                                   f'&& test ! -w {copy_}')
    if result.get('exit_code') or result.get('timed_out'):
        raise RuntimeError('Start kernel write failed: ' + str(result))
    return result
