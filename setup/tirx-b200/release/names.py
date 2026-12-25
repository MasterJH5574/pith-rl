"""names.py (cwd: a checkout): its tasks, sizes and starting kernels, as JSON; what core.py expands "per" with. Reads files only."""
import hashlib, json, sys
sys.path.insert(0, '.')
from examples.tirx_agent import start_grade, start_kernel, task_registry as r  # noqa: E402

digest = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
names, starts = [], {}
for name in r.tasks():
    task = r.get_task(name)
    names += [name if label == task.default_shape else f'{name}:{label}' for label in task.shapes]
for name, entry in json.loads((start_kernel.DIRECTORY / 'variants.json').read_text())['variants'].items():
    variant = start_kernel.get_variant(name)
    record, _ = start_grade.load_correctness(variant)
    state = 'none' if record is None else 'passed' if record['report'].get('correct') is True else 'failed'
    where = lambda p: p.resolve().relative_to(r.BASE.parents[1].resolve()).as_posix()
    kernel = [where(p) for p in (start_kernel.DIRECTORY / 'kernels').glob('*.py') if hashlib.sha256(p.read_bytes()).hexdigest() == variant.sha256]
    starts[name] = {'entry': digest(entry), 'record': state, 'files': kernel}
print(json.dumps({'names': names, 'starts': starts}))
