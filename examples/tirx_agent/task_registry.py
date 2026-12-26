"""Kernel task registry: one JSON file per task under setup/tirx-b200/tasks, plus its oracle module.

``tasks/index.json`` lists the tasks in dataset order, the trusted files every judge request
carries, ``cpu_only_pending`` (what a CPU-only task still needs) and ``heldout``: the held-out
evaluation split, whose tasks run with their sandbox masks and are never trained on. Every other
task is in the training split and runs unmasked (:func:`split`, :func:`task_masks`). ``training_hold``
(optional) maps tasks of that split to the reason they are left out of tasks.jsonl for now; they run
otherwise (:func:`training_hold`). Each
``tasks/<name>.json`` has:

- ``name``, ``status``: ``active`` (runs today) or ``cpu_only`` (oracle, cases and prompt are in
  place; the sandbox image, the judge allowlists and the B200 calibration are not).
- ``entry``, ``parameters``: the kernel export and its buffer names (source contract arguments;
  the last parameter is the only buffer the contract lets a kernel write).
- ``prompt``: the template under setup/tirx-b200/prompts, formatted with the shape's
  ``prompt_fields`` plus ``max_turns`` and ``max_context``.
- ``sandbox``: ``image`` (the key into runtime.json ``images``: which pinned image the task's
  sandboxes run), ``tirx_task`` (the TIRX_TASK the image's checks dispatch on; the task's name) and
  ``docs`` (its guide under setup/tirx-b200/docs, mounted at /opt/tirx-docs/<docs> and only there;
  the task's prompt cites that path). The Enroot executor lists every task by
  name and pins its mounted files (:func:`task_mounts`, :func:`task_file_pins`). Optional ``mask``:
  image paths under /opt that implement the task's own operator (a ported kernel and each copy of
  it). A held-out task's tool sandboxes see each as an empty read-only directory (or an empty
  file); a training task's sandboxes see them as they are (:func:`task_masks`, MASK_PROTECTED).
- ``cpu_gate``: ``checks`` and the NumSim case. Its time limit is the same for every task
  (``CPU_GATE_SECONDS``), as is the limit on the model's own commands (``COMMAND_SECONDS``).
- ``oracle``: ``module`` (the trusted file holding the CPU oracle and its cases), ``cases`` (case
  names, in order) and ``tolerance`` (the rule the worker reports).
- ``trusted_files``: the task's files uploaded to the judge besides the common ones.
- ``shapes``: one entry per supported shape, keyed by a label; ``default_shape`` names the timed
  one. A shape has its ``task_id``, ``prompt_fields``, ``worker`` (judge entry), ``reference``
  (the file whose sha256 reports carry as ``reference_sha256``), ``artifacts`` (what the prepare
  step exports) and optional ``generated_files`` (literal trusted files, such as a worker entry
  that calls a shared worker with an argument). A shape may override the task's ``summary``,
  ``prompt``, ``docs`` (its guide, mounted at the task's guide path), ``oracle`` (whose module must be
  one of the task's trusted files) and ``cpu_gate``; :class:`Shape` carries the resolved values. A
  non-default shape's sandboxes mount its files (:func:`shape_file_pins`) and see a task file
  narrowed to it, and its control is rl/controls/<task>_<shape>.py (:func:`shape_controls`).
- ``banned_paths``: optional; recorded only. Nothing enforces it yet.

The B200 reference time of a shape is its ``task_id`` entry in harness-calibration.json ``tasks``.
An entry under ``pending`` is a placeholder: :func:`calibration` refuses it, so a real run
(:func:`require_runnable`) cannot start on it until it is measured and moved into ``tasks``.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
REGISTRY = BASE / 'tasks'
HARNESS_CALIBRATION = BASE / 'harness-calibration.json'
STATUSES = ('active', 'cpu_only')
# The time limit on one trusted CPU analysis of a candidate (the CPU gate), the same for every task. A
# gate that reaches it runs once more with checked_evaluator's ESCALATION_* resources.
CPU_GATE_SECONDS = 600
# The time limit of the second run a check over CPU_GATE_SECONDS gets (checked_evaluator, which says why).
ESCALATION_SECONDS = 1800
# The time limit on one command the model runs in its episode sandbox. Longer than the gate's: the
# model's own checker run does the gate's work on the tool sandbox's fewer CPUs.
COMMAND_SECONDS = 900
# The memory of an episode's tool sandbox, unless the config sets another, and of a CPU gate's sandbox
# (checked_evaluator). The gate has more: about 3% of the 32 GB sandboxes ran out of memory (84 of 2,990 steps,
# 2026-12-20 to 12-22), and a gate that does gives the candidate no CPU-check result.
SANDBOX_MEMORY = '32g'
CPU_GATE_MEMORY = '64g'
TASK_FIELDS = {'name', 'status', 'summary', 'entry', 'parameters', 'prompt', 'sandbox', 'cpu_gate',
               'oracle', 'trusted_files', 'default_shape', 'shapes', 'banned_paths'}
SHAPE_FIELDS = {'task_id', 'prompt_fields', 'worker', 'reference', 'artifacts', 'generated_files'}
# What a shape may override (the task's value otherwise).
SHAPE_OVERRIDES = {'summary', 'prompt', 'docs', 'oracle', 'cpu_gate'}
SANDBOX_FIELDS = {'image', 'tirx_task', 'docs'}
# sandbox.mask entries: absolute, normalized image paths under /opt, sorted, none inside another.
# A mask may neither be nor contain nor lie inside a protected path: what tool commands, the CPU
# gate and the judge build need from the image (txl, the harness, the toolchains, the mounted task
# and gate files). The Enroot worker applies its own check against the files it mounts.
MASK_PATH_CHARACTERS = frozenset('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.+')
SITE_PACKAGES = '/opt/venv/lib/python3.12/site-packages'
MASK_PROTECTED = ('/opt/tirx-exec.py', '/opt/tirx-command-end.sh', '/opt/tirx-tasks', '/opt/venv/bin', '/opt/cargo', '/opt/rustup',
                  '/opt/tirx-numsim-build', f'{SITE_PACKAGES}/tirx_kernels/__init__.py',
                  f'{SITE_PACKAGES}/tirx_kernels/tirx_lite', f'{SITE_PACKAGES}/tirx_harness',
                  f'{SITE_PACKAGES}/tvm_tirx', f'{SITE_PACKAGES}/tvm_ffi')


class UncalibratedTask(ValueError):
    """The task has no measured B200 reference time; it cannot be scored in a real run."""


@dataclass(frozen=True)
class Shape:
    label: str
    task_id: str
    prompt_fields: dict
    worker: str
    reference: str
    artifacts: frozenset
    generated_files: dict
    # The task's values unless the shape overrides them (SHAPE_OVERRIDES).
    summary: str
    prompt: str
    docs: str
    oracle: dict
    cpu_gate: dict


@dataclass(frozen=True)
class Task:
    name: str
    status: str
    summary: str
    entry: str
    parameters: tuple
    prompt: str
    sandbox: dict
    cpu_gate: dict
    oracle: dict
    trusted_files: tuple
    default_shape: str
    shapes: dict
    banned_paths: tuple

    def shape(self, size=None):
        """The shape with this label (an int size is accepted), or the default shape."""
        label = self.default_shape if size is None else str(size)
        if label not in self.shapes:
            raise ValueError(f'Task {self.name} has no shape {size!r}; supported: {sorted(self.shapes)}')
        return self.shapes[label]


def _check(condition, message):
    if not condition:
        raise ValueError('Invalid task registry: ' + message)


def _load_task(name):
    data = json.loads((REGISTRY / f'{name}.json').read_text())
    _check(data.get('name') == name, f'{name}.json names {data.get("name")!r}')
    _check(TASK_FIELDS - {'banned_paths'} <= set(data) <= TASK_FIELDS, f'{name}: fields {sorted(data)}')
    _check(data['status'] in STATUSES, f'{name}: status {data["status"]!r}')
    _check(isinstance(data['parameters'], list) and data['parameters']
           and all(isinstance(p, str) for p in data['parameters']), f'{name}: parameters')
    _check((BASE / 'prompts' / data['prompt']).is_file(), f'{name}: missing prompt {data["prompt"]}')
    _check(SANDBOX_FIELDS <= set(data['sandbox']) <= SANDBOX_FIELDS | {'mask'},
           f'{name}: sandbox needs image, tirx_task and docs, and may have mask')
    _check(data['sandbox']['tirx_task'] == name, f'{name}: sandbox.tirx_task must be the task name')
    _check((BASE / 'docs' / data['sandbox']['docs']).is_file(), f'{name}: missing docs/{data["sandbox"]["docs"]}')
    _check_cpu_gate(name, data['cpu_gate'])
    _check({'module', 'cases', 'tolerance'} <= set(data['oracle']), f'{name}: oracle fields')
    _check_mask(name, data['sandbox'].get('mask', []), data['sandbox']['docs'], data['trusted_files'])
    banned = data.get('banned_paths', [])
    _check(isinstance(banned, list) and all(isinstance(p, str) for p in banned), f'{name}: banned_paths')
    shapes = {}
    for label, shape in data['shapes'].items():
        where = f'{name}/{label}'
        _check({'task_id', 'prompt_fields', 'worker', 'reference', 'artifacts'} <= set(shape)
               <= SHAPE_FIELDS | SHAPE_OVERRIDES, f'{where}: fields {sorted(shape)}')
        _check(re.fullmatch(r'[a-z0-9][a-z0-9_]*', label) is not None, f'{where}: shape label')
        _check(label != data['default_shape'] or not SHAPE_OVERRIDES & set(shape),
               f'{where}: the default shape takes the task\'s own values')
        if 'prompt' in shape:
            _check((BASE / 'prompts' / shape['prompt']).is_file(), f'{where}: missing prompt {shape["prompt"]}')
        if 'docs' in shape:
            _check('/' not in shape['docs'] and (BASE / 'docs' / shape['docs']).is_file(), f'{where}: missing docs')
        if 'oracle' in shape:
            _check({'module', 'cases', 'tolerance'} == set(shape['oracle'])
                   and shape['oracle']['module'] in data['trusted_files'], f'{where}: oracle fields or module')
        if 'cpu_gate' in shape:
            _check_cpu_gate(where, shape['cpu_gate'])
        oracle = shape.get('oracle', data['oracle'])
        generated = dict(shape.get('generated_files', {}))
        for file in (shape['worker'], shape['reference'], oracle['module']):
            _check(file in generated or file in data['trusted_files'] or (BASE / file).is_file(),
                   f'{where}: missing {file}')
        _check({'prepare.json', 'candidate.so'} <= set(shape['artifacts']), f'{where}: artifacts')
        shapes[label] = Shape(label, shape['task_id'], dict(shape['prompt_fields']), shape['worker'],
                              shape['reference'], frozenset(shape['artifacts']), generated,
                              shape.get('summary', data['summary']), shape.get('prompt', data['prompt']),
                              shape.get('docs', data['sandbox']['docs']), dict(oracle),
                              dict(shape.get('cpu_gate', data['cpu_gate'])))
    _check(data['default_shape'] in shapes, f'{name}: default_shape')
    for file in data['trusted_files']:
        _check((BASE / file).is_file(), f'{name}: missing trusted file {file}')
    return Task(name, data['status'], data['summary'], data['entry'], tuple(data['parameters']),
                data['prompt'], dict(data['sandbox']), dict(data['cpu_gate']), dict(data['oracle']),
                tuple(data['trusted_files']), data['default_shape'], shapes, tuple(banned))


def _check_cpu_gate(name, gate):
    _check({'checks', 'numsim'} == set(gate), f'{name}: cpu_gate fields')


def _inside(path, directory):
    return path == directory or path.startswith(directory + '/')


def _check_mask(name, mask, docs, trusted):
    _check(isinstance(mask, list) and all(isinstance(p, str) for p in mask), f'{name}: sandbox.mask is a list of paths')
    _check(mask == sorted(set(mask)), f'{name}: sandbox.mask must be sorted, without duplicates')
    protected = (*MASK_PROTECTED, f'/opt/tirx-docs/{docs}', f'/opt/tirx-docs/{API_INDEX}',
                 *(f'/opt/{file}' for file in trusted),
                 *(f'/opt/{file}' for file in GATE_FILES))
    for path in mask:
        parts = path.split('/')
        _check(path.startswith('/opt/') and len(parts) >= 3
               and all(part and part not in ('.', '..') and not part.startswith('.') and set(part) <= MASK_PATH_CHARACTERS
                       for part in parts[1:]), f'{name}: sandbox.mask path {path!r} is not a plain path under /opt')
        for other in protected:
            _check(not _inside(other, path) and not _inside(path, other),
                   f'{name}: sandbox.mask path {path} covers or lies in {other}, which sandboxes need')
        for other in mask:
            _check(other == path or not _inside(other, path), f'{name}: sandbox.mask path {other} lies in {path}')


@lru_cache(maxsize=None)
def _registry():
    index = json.loads((REGISTRY / 'index.json').read_text())
    _check(index.get('schema') == 1, 'schema')
    _check(isinstance(index.get('cpu_only_pending'), list), 'cpu_only_pending')
    heldout = index.get('heldout')
    _check(isinstance(heldout, list) and len(heldout) == len(set(heldout))
           and set(heldout) <= set(index['tasks']), 'heldout must list registered tasks once each')
    hold = index.get('training_hold', {})
    _check(isinstance(hold, dict) and set(hold) <= set(index['tasks']) and all(hold.values()),
           'training_hold must map registered tasks to a reason')
    tasks = {name: _load_task(name) for name in index['tasks']}
    listed = {path.stem for path in REGISTRY.glob('*.json')} - {'index'}
    _check(listed == set(tasks), f'task files {sorted(listed)} differ from index {index["tasks"]}')
    ids = [shape.task_id for task in tasks.values() for shape in task.shapes.values()]
    _check(len(ids) == len(set(ids)), 'duplicate task_id')
    # {task: its last task_id}: dropped tasks. Nothing can run them; their recorded results stay readable
    # through the task_id's entries in harness-calibration.json and baseline-times.json.
    retired = index.get('retired')
    _check(isinstance(retired, dict) and not set(retired) & set(tasks) and not set(retired.values()) & set(ids),
           'retired must map tasks that are no longer registered to their task_id')
    return index, tasks


SPLITS = ('train', 'heldout')


def split(name):
    """The task's split: 'heldout' (index.json heldout: run masked, never trained on) or 'train'."""
    get_task(name)
    return 'heldout' if name in _registry()[0]['heldout'] else 'train'


def training_hold():
    """{task: why} of the tasks whose rows prepare_data leaves out of tasks.jsonl for now."""
    return dict(_registry()[0].get('training_hold', {}))


def tasks(status=None):
    """Registered tasks in index order, optionally only those with this status."""
    return {name: task for name, task in _registry()[1].items() if status is None or task.status == status}


def get_task(name, *, status=None):
    task = _registry()[1].get(name)
    if name in _registry()[0]['retired']:
        raise ValueError(f'Task {name} is retired')
    if task is None or (status is not None and task.status != status):
        raise ValueError('Unknown task: ' + str(name))
    return task


def sandbox_shape(name, size=None):
    """The shape label a sandbox of this task and size takes (EnrootEnvironment shape): the
    task's non-default shape, else None (the default shape)."""
    task = get_task(name)
    label = task.shape(size).label
    return None if label == task.default_shape else label


def task_ids(status='active'):
    """{task name: default-shape task_id}; the RL dataset identities."""
    return {name: task.shape().task_id for name, task in tasks(status).items()}


def row_shape(metadata):
    """The shape label a dataset row names: its ``shape`` field (a non-default shape such as GEMM
    1024, prepare_data.shape_rows), or None for the task's default shape."""
    shape = metadata.get('shape')
    return None if shape is None else str(shape)


def row_task_id(metadata):
    """The task_id a dataset row must carry (its active task's named or default shape), or None
    for a row outside the active tasks or their shapes."""
    task = tasks('active').get(metadata.get('task'))
    shape = row_shape(metadata)
    if task is None or (shape is not None and shape not in task.shapes):
        return None
    return task.shape(shape).task_id


def task_prompt(name, size=None, max_turns=48, max_context=131072, *, status=None):
    task = get_task(name, status=status)
    shape = task.shape(size)
    if max_turns < 1 or max_context < 1:
        raise ValueError('Use positive budgets')
    return (BASE / 'prompts' / shape.prompt).read_text().format(
        **shape.prompt_fields, max_turns=max_turns, max_context=max_context)


def trusted_files(name, size=None):
    """The judge's trusted sources for one task shape: task id, worker entry, reference name, files.

    Order: the common files, the task's files, the shape's generated files, then the generated
    harness files (upstream sources copied under a trusted name).
    """
    index, _ = _registry()
    task = get_task(name)
    shape = task.shape(size)
    files = {file: (BASE / file).read_text() for file in [*index['common_trusted_files'], *task.trusted_files]}
    files.update(shape.generated_files)
    for file, source in index['generated_trusted_files'].items():
        files[file] = (BASE / source).read_text()
    return shape.task_id, shape.worker, shape.reference, files


def find_task_id(task_id):
    """(task, shape) for a registered task_id, or None."""
    for task in tasks().values():
        for shape in task.shapes.values():
            if shape.task_id == task_id:
                return task, shape
    return None


def reference_time(control_ms, pytorch_ms, **library):
    """The reference of the from-scratch reward: the fastest of our control kernel, PyTorch and, given library_ms, a
    kernel of another library, and which one it is."""
    if library.keys() - {'library_ms'}:
        raise TypeError(f'unknown times: {sorted(library)}')
    times = {'control': control_ms, 'pytorch': pytorch_ms, **({'library': library['library_ms']} if library else {})}
    for name, value in times.items():
        if not _positive(value):
            raise ValueError(f'no {name} time: {value!r}')
    fastest = min(times, key=times.get)  # the first of equal ones
    return {'reference_ms': times[fastest], 'reference_from': fastest}


def library_source(entry):
    """{'library_ms': ...} of a calibration entry that has a library's time, else {}. The time needs its origin beside it:
    library = {'name', 'version', 'sha256' of the file that was run}; ValueError without."""
    if 'library_ms' not in entry and 'library' not in entry:
        return {}
    library = entry.get('library')
    if (not isinstance(library, dict) or set(library) != {'name', 'version', 'sha256'}
            or not all(isinstance(value, str) and value for value in library.values())
            or not re.fullmatch('[0-9a-f]{64}', library['sha256'])):
        raise ValueError(f'a library time needs its name, version and sha256: {library!r}')
    return {'library_ms': entry.get('library_ms')}


def checked_reference(task_id, entry):
    """The reference_ms of a calibration entry. A registry task needs both recorded times (control_ms, pytorch_ms), and
    the reference that reference_time makes of them and of library_ms, if the entry has one; an entry of a retired task ID has its one time only."""
    if find_task_id(task_id) is not None or 'control_ms' in entry or 'pytorch_ms' in entry:
        try:
            expected = reference_time(entry.get('control_ms'), entry.get('pytorch_ms'), **library_source(entry))
        except ValueError as error:
            raise UncalibratedTask(f'{task_id} has no usable B200 reference time: {error}') from error
        if any(entry.get(key) != value for key, value in expected.items()):
            raise UncalibratedTask(f'{task_id} has another reference than its recorded times give, {expected}')
    if not _positive(entry.get('reference_ms')):
        raise UncalibratedTask(f"{task_id} has an invalid B200 reference time {entry.get('reference_ms')!r}")
    return entry['reference_ms']


def _positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def calibration(task_id):
    """The B200 harness calibration entry of a task_id; UncalibratedTask for none or a placeholder."""
    data = json.loads(HARNESS_CALIBRATION.read_text())
    entry = data['tasks'].get(task_id)
    if entry is None:
        pending = data.get('pending', {}).get(task_id)
        detail = f": {pending['todo']}" if pending else ''
        raise UncalibratedTask(f'{task_id} has no measured B200 reference time{detail}')
    checked_reference(task_id, entry)
    return entry


def require_runnable(name, size=None):
    """The shape a real (scored) run uses; refuses CPU-only tasks and uncalibrated shapes."""
    task = get_task(name)
    if task.status != 'active':
        raise ValueError(f'Task {name} is {task.status}; pending: ' + '; '.join(_registry()[0]['cpu_only_pending']))
    shape = task.shape(size)
    calibration(shape.task_id)
    return shape


def controls():
    """{task: its operator-only reference kernel (setup/tirx-b200/rl/controls/<task>.py)} for tasks
    that have one; promotion validates each through the CPU gate and the judge's prepare step."""
    return {name: BASE / 'rl/controls' / f'{name}.py' for name in tasks()
            if (BASE / 'rl/controls' / f'{name}.py').is_file()}


def shape_controls():
    """{(task, shape): its control (rl/controls/<task>_<shape>.py)} for the non-default shapes of
    registry tasks that have one; promotion validates each in a sandbox of that shape."""
    return {(name, label): BASE / 'rl/controls' / f'{name}_{label}.py'
            for name, task in tasks().items()
            for label in task.shapes if label != task.default_shape
            and (BASE / 'rl/controls' / f'{name}_{label}.py').is_file()}


# Knowledge-base options: files that replace or add to the image's /opt/tirx-docs in a registry
# task's sandboxes, mounted and pinned like its guide, so each is an A/B option without a new image.
# An executor is promoted for one set of them (TIRX_KNOWLEDGE_BASE, a comma-separated list; recorded
# as executor.json knowledge_base) and an RL config names the same set ("knowledge_base"), which
# generate.py checks. knowledge_base_mounts gives the options' mounts {sandbox path: file under
# setup/tirx-b200}, which may replace the task's own files (its guide).
# - guide_layout, guide_factory: the task's guide rebuilt by rl/build_task_guides.py (both together:
#   docs/v12j/guide_factory+guide_layout/); guide_layout also mounts the notes file its guides point to.
# - api_index_literal: the API index with each txl.ptx form's literal spellings (rl/build_api_index.py
#   --literal, generated with the image's Python) in place of the image's.
# - instruction_examples: short single-tile examples of instruction families (kb/instruction_examples),
#   beside the image's tirx-lite examples in the knowledge base's copy of the package.
# - ptx_layouts: the PTX ISA manual with a text form after each figure-only fragment or lane layout it
#   covers, and its manuals/INDEX.md listing them (kb/build_ptx_overlay.py writes both into
#   kb/generated/ptx_layouts from the image's copies; they are not committed).
# - sandbox_skill_notes: the debug and profile skills' SKILL.md with a sandbox note (the environment is
#   /workspace; the remote B200 commands /workspace/.tirx/kcoral_*.py take the place of ncu and
#   compute-sanitizer) and without their request to file bug reports (kb/build_skill_notes.py writes
#   them into kb/generated/sandbox_skill_notes; not committed). Only for an arm whose episodes have
#   those commands (the v12k run tool); every v12j config leaves it off.
# - kernel_catalog: the task's view of the public kernel catalogue (rl/build_kernel_catalog.py), which
#   leaves out the files its masks hide, as KERNEL_CATALOG.md.
KNOWLEDGE_BASE_OPTIONS = ('api_index_literal', 'guide_factory', 'guide_layout', 'instruction_examples', 'kernel_catalog',
                          'ptx_layouts', 'sandbox_skill_notes')
KNOWLEDGE_BASE_ENV = 'TIRX_KNOWLEDGE_BASE'
DOCS = '/opt/tirx-docs'
KNOWLEDGE_BASE_DIR = BASE / 'docs/v12j'
GUIDE_OPTIONS = ('guide_factory', 'guide_layout')
EXAMPLES = 'tirx-wiki/references/repos/tirx-kernels/tirx_kernels/tirx_lite/examples'
MANUALS = 'tirx-wiki/references/manuals'


def knowledge_base(options=None):
    """The canonical (sorted, validated) tuple of knowledge-base options: `options` (an iterable of
    names, or a comma-separated string), or TIRX_KNOWLEDGE_BASE when None."""
    import os
    if options is None:
        options = os.environ.get(KNOWLEDGE_BASE_ENV, '')
    if isinstance(options, str):
        options = [part.strip() for part in options.split(',') if part.strip()]
    options = list(options)
    unknown = sorted(set(options) - set(KNOWLEDGE_BASE_OPTIONS))
    _check(not unknown, f'Unknown knowledge-base options {unknown}; known: {list(KNOWLEDGE_BASE_OPTIONS)}')
    _check(len(options) == len(set(options)), f'Repeated knowledge-base option in {options}')
    return tuple(sorted(options))


def knowledge_base_mounts(name, options, size=None):
    """{sandbox path: checkout file} of a registry task's knowledge-base options (canonical) for one
    shape (`size`, as task_mounts): a guide option mounts the overlay built from that shape's own
    guide at the task's guide path."""
    task = get_task(name)
    docs = task.sandbox['docs']
    mounts = {}
    guide = [option for option in options if option in GUIDE_OPTIONS]
    if guide:
        mounts[f'{DOCS}/{docs}'] = KNOWLEDGE_BASE_DIR / '+'.join(guide) / task.shape(size).docs
    if 'guide_layout' in options:
        mounts[f'{DOCS}/CHECKER_NOTES.md'] = KNOWLEDGE_BASE_DIR / 'CHECKER_NOTES.md'
    if 'api_index_literal' in options:
        mounts[f'{DOCS}/{API_INDEX}'] = KNOWLEDGE_BASE_DIR / API_INDEX
    if 'instruction_examples' in options:
        for source in sorted((BASE / 'kb/instruction_examples').glob('*.py')):
            mounts[f'{DOCS}/{EXAMPLES}/{source.name}'] = source
    if 'ptx_layouts' in options:
        for manual in ('ptx_isa.rst', 'INDEX.md'):
            mounts[f'{DOCS}/{MANUALS}/{manual}'] = BASE / 'kb/generated/ptx_layouts' / MANUALS / manual
    if 'sandbox_skill_notes' in options:
        for skill in ('tirx-debug-kernel', 'tirx-profile-kernel'):
            mounts[f'{DOCS}/{skill}/SKILL.md'] = BASE / 'kb/generated/sandbox_skill_notes' / skill / 'SKILL.md'
    if 'kernel_catalog' in options:
        mounts[f'{DOCS}/KERNEL_CATALOG.md'] = KNOWLEDGE_BASE_DIR / 'kernel_catalog' / f'{name}.md'
    return mounts


# Task specifications reach a sandbox when it starts, not through the image. The Enroot worker
# bind-mounts each registry task's files read-only, from a private copy of this checkout's files,
# at the paths harness_check.py and the tools read (shadowing any copy an older image carries).
# It first checks every file against the executor's pin (executor.json task_files, which
# promote_enroot_runtime.py writes from the validated checkout) and refuses to start on a mismatch.
# Changing a task therefore means re-validating and re-promoting the executor, not a new image.
API_INDEX = 'TIRX_API_INDEX.md'


def task_mounts(name, size=None, options=None):
    """{sandbox path: checkout file} of a task shape's specification: its task file, its trusted files
    (the oracle modules and their helpers) and its guide (the shape's, at the task's guide path), with
    the knowledge-base `options` (default: TIRX_KNOWLEDGE_BASE) applied."""
    options = knowledge_base(options)
    task = get_task(name)
    shape = task.shape(size)
    mounts = {f'/opt/tirx-tasks/{name}.json': REGISTRY / f'{name}.json'}
    for file in task.trusted_files:
        _check('/' not in file, f'{name}: trusted file {file} is not a top-level file')
        mounts[f'/opt/{file}'] = BASE / file
    docs = task.sandbox['docs']
    _check('/' not in docs, f'{name}: guide {docs} is not a top-level file')
    mounts[f'/opt/tirx-docs/{docs}'] = BASE / 'docs' / shape.docs
    # The generated API index of the image's DSL libraries (rl/build_api_index.py), once generated and
    # committed: in every registry task's sandbox, pinned like the guide.
    if (BASE / 'docs' / API_INDEX).is_file():
        mounts[f'/opt/tirx-docs/{API_INDEX}'] = BASE / 'docs' / API_INDEX
    for destination, source in knowledge_base_mounts(name, options, size).items():
        _check(destination.startswith(DOCS + '/') and not _inside(destination, DOCS + '/EXPLORATION.md'),
               f'{name}: knowledge-base path {destination} is not under {DOCS}')
        _check(source.is_file(), f'{name}: knowledge-base file {source} is missing; build it first')
        _check(not any(_inside(destination, mask) for mask in task.sandbox.get('mask', [])),
               f'{name}: knowledge-base path {destination} lies in one of its sandbox masks')
        mounts[destination] = source
    return mounts


# The trusted CPU gate's own files reach every sandbox the same way: mounted read-only at their
# image paths from this checkout, pinned by the executor (executor.json gate_files), so a gate fix
# needs re-validation and re-promotion, not a new image. enroot_worker.GATE_FILES holds a copy.
# The source contract (factory_contract.py and the exploration_contract.py it imports) is pinned
# with them, so a contract message changes with a re-promotion too. The checkout's copies differ
# from image v10's only in the DSL-call rule (exploration_contract.dsl_name): a method of a txl/T
# call's result is no longer accepted as a DSL call. public_case.py is harness_check.py's numsim case and
# report, and the control inputs of its synccheck and racecheck, the gate's included. load_check.py runs the gate's
# load in the episode's sandbox. endless_iteration.py ends an iteration over a TIRx value in that load.
GATE_FILES = ('cpu_gate.py', 'checker_compat.py', 'harness_check.py', 'check_record.py', 'factory_contract.py',
              'exploration_contract.py', 'public_case.py', 'endless_iteration.py', 'load_check.py')


def gate_file_pins():
    """{sandbox path: {'source': path under setup/tirx-b200, 'sha256': digest}} of the gate files."""
    return {f'/opt/{name}': {'source': name, 'sha256': hashlib.sha256((BASE / name).read_bytes()).hexdigest()}
            for name in GATE_FILES}


def task_masks(names=None):
    """{task: [sandbox paths]} that these tasks' tool sandboxes cover (default: every task): what an
    executor pins (executor.json task_masks) and its worker covers before a tool sandbox starts. A
    held-out task covers its sandbox.mask; a training task covers nothing ([]), so public kernels of
    its own operator are references it may read and adapt. The copy of the task file that a sandbox
    reads leaves sandbox.mask out either way."""
    return {name: list(get_task(name).sandbox.get('mask', [])) if split(name) == 'heldout' else []
            for name in (tasks() if names is None else names)}


def _pins(mounts):
    return {destination: {'source': source.relative_to(BASE).as_posix(),
                          'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
            for destination, source in mounts.items()}


def task_file_pins(names=None, options=None):
    """{task: {sandbox path: {'source': path under setup/tirx-b200, 'sha256': digest}}} for these
    tasks' default shapes (default: every task) and knowledge-base options (default: TIRX_KNOWLEDGE_BASE):
    what an executor pins and its worker verifies before mounting."""
    return {name: _pins(task_mounts(name, options=options)) for name in (tasks() if names is None else names)}


def shape_file_pins(names=None, options=None):
    """{task: {shape: pins}}, as task_file_pins, for each non-default shape of these registry tasks
    (default: every task): what an executor pins as shape_files for sandboxes of that shape."""
    return {name: {label: _pins(task_mounts(name, label, options)) for label in get_task(name).shapes
                   if label != get_task(name).default_shape}
            for name in (tasks() if names is None else names)}
