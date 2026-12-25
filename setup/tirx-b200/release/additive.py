"""additive.py OLD NEW [OUT.json] [--json]: whether checkout NEW only ADDS tasks and shapes to checkout OLD (the one whose executor passed the whole
staging). Then everything that staging proved of the image, the gate and the old tasks still holds, and only the new names need checks.
Refused, by name: a file that is gone; a changed file outside the lists below; a changed value of an old task or shape in the registry
(pins, masks, judge files, prompts, calibration); a change in the three files with name lists beyond added names. Both checkouts need the
generated knowledge-base files (kb/generated), and may not differ in them. OUT gets the new names. Reads files only.
--json: the last line is {additive, why, tasks, names, proven}. "proven" is what core.py may count as unchanged for the old tasks: {file: its digest in
OLD, or null for a file that only a new task uses}. A new file that belongs to no new task, and a changed file of the FREE list, are not in it: for
them nothing was proved."""
import ast, hashlib, json, os, re, subprocess, sys
from pathlib import Path

SETUP, AGENT = 'setup/tirx-b200', 'examples/tirx_agent'
NAME_LISTS = (f'{AGENT}/enroot_worker.py', f'{SETUP}/remote_executor.py', f'{SETUP}/measure_launcher.py')
TEXT = (f'{SETUP}/rl/REGISTRY_TASKS.md',)
# Starting kernels, their recorded times and rows, and tests: what gate11/make-version.py lets a new checkout change with the same executor.
FREE = re.compile(rf'{SETUP}/(start-kernels/(variants\.json|correctness/[^/]+|kernels/[^/]+\.py)|rl/(data/[\w-]+/)?[\w-]+\.jsonl|'
                  rf'rl/(baseline_times|record_calibration|time_kernels|test_\w+)\.py|release/.*)|{AGENT}/(test_\w+\.py|testdata/.*)')
# JSON files in which old entries keep their values: {file: keys whose own entries may grow}
GROWS = {f'{SETUP}/harness-calibration.json': ('tasks', 'pending'), f'{SETUP}/baseline-times.json': ('tasks',),
         f'{SETUP}/rl/kernel-stubs.json': None, f'{SETUP}/rl/controls/provenance.json': None, f'{SETUP}/tasks/index.json': None}

REGISTRY = r'''
import hashlib, json, sys
sys.path.insert(0, '.')
from examples.tirx_agent import task_registry as r
d = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
out = {'gate_files': r.gate_file_pins(), 'tasks': {}, 'shapes': {}}
for name, task in r.tasks().items():
    out['tasks'][name] = {'pins': r.task_file_pins([name])[name], 'mask': r.task_masks([name])[name], 'split': r.split(name), 'status': task.status}
    for label in task.shapes:
        size = None if label == task.default_shape else label
        try: calibrated = d(r.calibration(task.shape(size).task_id))
        except r.UncalibratedTask as e: calibrated = None
        out['shapes'][f'{name}:{label}'] = {'default': size is None, 'pins': r.shape_file_pins([name])[name].get(label), 'judge': d(r.trusted_files(name, size)),
            'prompts': d([r.task_prompt(name, size, 180, c) for c in (131072, 262144)]), 'calibrated': calibrated,
            'control': (r.BASE / 'rl/controls' / (name + (f'_{size}' if size else '') + '.py')).is_file()}
print(json.dumps(out))
'''


def files(root):
    out = {}
    for directory, dirs, names in os.walk(root):
        rel = Path(directory).relative_to(root)
        dirs[:] = [d for d in dirs if d not in ('__pycache__', '.git') and not (rel == Path('.') and d == 'workspace')
                   and not os.path.islink(os.path.join(directory, d))]
        for name in names:
            path = Path(directory) / name
            if rel == Path('.') and name in ('.source-commit', 'OWNER', '.git') or path.is_symlink():
                continue
            out[(rel / name).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def lists_emptied(text):
    """(the syntax tree of the text with every set of plain strings emptied, those sets in order)"""
    tree, sets = ast.parse(text), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Set) and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts):
            sets.append({e.value for e in node.elts})
            node.elts = []
    return ast.dump(tree), sets


def grown(old, new, path, keys, bad, where=''):
    """Every old value is still there. A list of names may be longer at its end; a dict may have more entries."""
    if isinstance(old, dict) and isinstance(new, dict):
        for k in old:
            at = f'{where}.{k}'
            if keys and not where and k not in keys:
                if old[k] != new.get(k): bad.append(f'{path}{at} changed')
            elif k not in new:
                if not (keys and where == '.pending'): bad.append(f'{path}{at} is gone')
            else:
                grown(old[k], new[k], path, keys, bad, at)
    elif isinstance(old, list) and isinstance(new, list) and where == '.tasks':
        if new[:len(old)] != old: bad.append(f'{path}{where}: the old names changed')
    elif old != new:
        bad.append(f'{path}{where} changed')


def registry(root):
    fixed = json.loads((Path(__file__).resolve().parent / 'env.json').read_text())
    env = {**fixed, 'PATH': os.environ['PATH'], 'HOME': os.environ.get('HOME', '/')}
    run = subprocess.run([sys.executable, '-c', REGISTRY], cwd=root, env=env, capture_output=True, text=True)
    if run.returncode: sys.exit(f'{root}: the registry does not load: {run.stderr[-1500:]}')
    return json.loads(run.stdout)


def owned(new, tasks, shapes, added):
    """The added files that belong to a new task: named after it, or named by its own description."""
    forms = {f for t in tasks for f in (t, t.replace('_', '-'), t.upper())}
    named = set()
    for s in shapes:
        name, label = s.split(':')
        task = json.loads((new / SETUP / f'tasks/{name}.json').read_text()); shape = task['shapes'][label]
        named |= {shape['worker'], *shape.get('generated_files', {})} | {v for v in (shape.get('reference'), task.get('reference')) if isinstance(v, str)}
    return {k for k in added if Path(k).name in named or any(re.match(re.escape(f) + r'(?![a-z0-9])', Path(k).name) or re.match(rf'test_{re.escape(f)}\b', Path(k).name) for f in forms)}


def main(old, new, out=None, as_json=False):
    old, new, bad = Path(old).resolve(), Path(new).resolve(), []
    a, b = files(old), files(new)
    added, changed, gone = sorted(b.keys() - a.keys()), sorted(k for k in a.keys() & b.keys() if a[k] != b[k]), sorted(a.keys() - b.keys())
    bad += [f'gone: {k}' for k in gone] + [f'new file outside {SETUP} and {AGENT}: {k}' for k in added if not k.startswith((SETUP + '/', AGENT + '/'))]
    before, after = registry(old), registry(new)
    tasks = [t for t in after['tasks'] if t not in before['tasks']]
    shapes = [s for s in after['shapes'] if s not in before['shapes']]
    if before['gate_files'] != after['gate_files']: bad.append('gate files changed')
    for kind in ('tasks', 'shapes'):
        for name, value in before[kind].items():
            now = after[kind].get(name)
            if now != value:
                bad.append(f'{kind[:-1]} {name}: ' + ('gone' if now is None else ', '.join(k for k in value if value[k] != now[k]) + ' changed'))
    bad += [f'new shape {s} of an old task: that task needs its checks again' for s in shapes if s.split(':')[0] not in tasks]
    new_names = {Path(k).name for k in added}
    for s in shapes:
        name, label = s.split(':')
        shape = json.loads((new / SETUP / f'tasks/{name}.json').read_text())['shapes'][label]
        new_names |= {shape['worker'], *shape.get('generated_files', {})}
    for k in changed:
        if FREE.fullmatch(k) or k in TEXT:
            if k.endswith('.jsonl') and set((old / k).read_text().splitlines()) - set((new / k).read_text().splitlines()):
                bad.append(f'{k}: an old row changed')
            continue
        if k in NAME_LISTS:
            (t1, s1), (t2, s2) = (lists_emptied((root / k).read_text()) for root in (old, new))
            if t1 != t2 or len(s1) != len(s2): bad.append(f'{k}: more than names in its lists changed')
            for x, y in zip(s1, s2):
                if x - y: bad.append(f'{k}: names gone from a list: {sorted(x - y)}')
                if (y - x) - new_names: bad.append(f'{k}: added names that are no new file of a new task: {sorted((y - x) - new_names)}')
        elif k in GROWS:
            grown(json.loads((old / k).read_text()), json.loads((new / k).read_text()), k, GROWS[k], bad)
        else:
            bad.append(f'changed: {k}')
    for s in shapes:
        if not after['shapes'][s]['control']: bad.append(f'{s} has no control')
        if not after['shapes'][s]['calibrated']: bad.append(f'{s} is not calibrated')
    bad += [f'{t} is {after["tasks"][t]["status"]}, not active' for t in tasks if after['tasks'][t]['status'] != 'active']
    if not tasks: bad.append('no new task')
    names = [s if not after['shapes'][s]['default'] else s.split(':')[0] for s in shapes]
    print(f'files: {len(added)} new, {len(changed)} changed, {len(gone)} gone; old tasks {len(before["tasks"])}, old shapes {len(before["shapes"])}')
    print('changed:', ' '.join(changed)); print('new names:', ' '.join(names))
    mine = owned(new, tasks, shapes, added)
    if out: Path(out).write_text(json.dumps({'tasks': tasks, 'names': names}) + '\n')
    for line in bad: print('NOT ADDITIVE', line)
    print('ADDITIVE' if not bad else f'NOT ADDITIVE: {len(bad)}')
    if as_json:
        proven = {} if bad else {**{k: None for k in mine}, **{k: a[k] for k in changed if not FREE.fullmatch(k)}}
        print(json.dumps({'additive': not bad, 'why': bad, 'tasks': tasks, 'names': names, 'proven': proven}))
    return int(bool(bad))


if __name__ == '__main__':
    sys.exit(main(*[x for x in sys.argv[1:] if x != '--json'], as_json='--json' in sys.argv))
