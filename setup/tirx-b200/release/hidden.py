"""hidden.py: nothing of the release check lies where the model can read it: the image, the files that a sandbox gets mounted, the guides, prompts, rows and
the knowledge base. Looked for: the kernels of cases/, wrong/ and truth/ (whole, or most of their longer lines in one file), and the words of the cases'
"origin" and "says". A case that is a port of a library kernel shares lines with it; it is told by the share of its lines."""
import hashlib, json, os
from pathlib import Path
from runtime import HERE, REPO, ROOTFS, SETUP, finish, runtime
import sys
sys.path.insert(0, str(SETUP / 'truth'))
from corpus import CORPUS

lines = lambda text: {l.strip() for l in text.splitlines() if len(l.strip()) >= 45}
kernels = {f'case {p.parent.name}': p.read_text() for p in (HERE / 'cases').glob('*/kernel.py')} | {f'wrong {p.stem}': p.read_text() for p in (HERE / 'wrong').glob('*.py')} | {f'truth {n}': c['source'] for n, c in CORPUS.items()}
expects = {p.parent.name: json.loads(p.read_text()) for p in (HERE / 'cases').glob('*/expect.json')}
words = {e['origin'][:60]: f'case {n}: its origin' for n, e in expects.items()} | {'setup/tirx-b200/release': 'the name of the release check'}
whole = {hashlib.sha256(t.encode()).hexdigest(): n for n, t in kernels.items()}
parts = {n: l for n, t in kernels.items() if len(l := lines(t)) >= 5}; index = {}
for n, ls in parts.items():
    for l in ls: index.setdefault(l, []).append(n)
bad, near, count = [], {}, 0
controls = {hashlib.sha256(p.read_bytes()).hexdigest() for p in (SETUP / 'rl/controls').glob('*.py')}


def look(path, shown):
    global count
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 20_000_000: return
        data = path.read_bytes()
    except OSError: return  # a device or a file of another user in the extraction: no sandbox can read it either
    if b'\0' in data[:4096]: return
    count += 1; text = data.decode(errors='replace')
    if n := whole.get(hashlib.sha256(data).hexdigest()): bad.append(f'{shown} is {n}')
    bad.extend(f'{shown} holds {what}' for w, what in words.items() if w in text)
    hits = {}
    for l in {l.strip() for l in text.splitlines()} & index.keys():
        for n in index[l]: hits[n] = hits.get(n, 0) + 1
    for n, k in hits.items():
        share = k / len(parts[n])
        if share >= .8: bad.append(f'{shown} holds {share:.0%} of the lines of {n}')
        elif share > near.get(n, (0,))[0]: near[n] = (round(share, 2), shown)


for folder, dirs, names in os.walk(ROOTFS):
    if Path(folder) == Path(ROOTFS): dirs[:] = [d for d in dirs if d not in ('proc', 'sys', 'dev')]
    for n in names: look(Path(folder) / n, '/' + str((Path(folder) / n).relative_to(ROOTFS)))
for folder in ('docs', 'prompts', 'kb', 'tasks', 'kcoral_tools'):
    for p in (SETUP / folder).rglob('*'): look(p, str(p.relative_to(REPO)))
run = runtime(); pins = json.dumps([run['task_files'], run['shape_files'], run['gate_files']])
for source in {p['source'] for t in [run['gate_files'], *run['task_files'].values(), *(s for x in run['shape_files'].values() for s in x.values())] for p in t.values()}: look(SETUP / source, source)
if 'release/' in pins: bad.append('a sandbox gets a file of the release check mounted')
for p in (SETUP / 'rl').rglob('*.jsonl'): look(p, str(p.relative_to(REPO)))
print(count, 'files read; closest:', json.dumps(near)[:1500])
finish(not bad and count > 10_000, f'{len(bad)} places: ' + ' | '.join(bad[:8]) if bad else f'only {count} files read', files=count, closest=near)
