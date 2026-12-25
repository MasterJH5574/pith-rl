"""The release check's one record of what passed: which checks a version needs, which results still hold for it, and the answer.

  core.py plan    TREE SITE [--base TREE]     every check, and whether its result is there, reused (from which commit) or to run
  core.py verdict TREE SITE [--base TREE] [--out FILE]
                                              PASS, FAILED: ..., or INCOMPLETE: ...; exit 0 only for PASS. The installer runs this itself.
TREE is a checkout with its generated knowledge base. SITE is a JSON file of the cluster (never in git): results (folder), image_sha256, config (the
arms' config file), arm_step (the script that starts a run), what single checks name under "site", python (site-packages of the controller), current (optional: the file naming the live checkout).
--base TREE is the checkout in use: when NEW only adds tasks to it (additive.py), what holds for BASE's old tasks holds in NEW.

WHEN AN OLD RESULT HOLDS. A result belongs to a key: the digest of everything the check could depend on. That is every file of the tree, the image, the
environment that part.sh gives a check, the settings that arm-step.sh gives a run, the controller's packages and the check itself,
MINUS the file groups the check declares it does not read (items.json "ignores"; groups.json says what a group is and why). So a new file, a new kind
of file or a changed one that nobody thought of changes every key, and everything runs again. A declaration is not trusted either: while a check runs,
every file its Python processes open in the tree is written down (audit/sitecustomize.py), and a check that opened a file it declares it ignores fails.
The arms' config is read by no check: one that opens it without naming it under "site" fails too, and the installer compares it with the executor's.
Not seen by that: files that only a shell script reads, and the names in a folder that is listed."""
import argparse, functools, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETUP, AGENT = 'setup/tirx-b200', 'examples/tirx_agent'
GATE_GB = 64  # memory of a CPU gate in evaluate (task_registry.CPU_GATE_MEMORY)
OWN = f'{SETUP}/release'
# The files that decide what is run and what counts: part of every key.
CORE = tuple(f'{OWN}/{n}' for n in ('core.py', 'step.py', 'names.py', 'layer.sh', 'part.sh', 'env.json', 'groups.json', 'additive.py', 'audit/sitecustomize.py', 'runtime.py'))
MARKERS = ('.source-commit', 'OWNER', '.git')  # of a checkout, not of the version
digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files(root):
    """{path in the tree: digest}; a link counts as the place it names. workspace/ (results of runs), bytecode and our markers are not the version."""
    out, root = {}, Path(root)
    for directory, dirs, names in os.walk(root):
        rel = Path(directory).relative_to(root)
        links = [d for d in dirs if os.path.islink(os.path.join(directory, d))]
        dirs[:] = [d for d in dirs if d not in ('__pycache__', '.git') and d not in links and not (rel == Path('.') and d == 'workspace')]
        for name in [*names, *links]:
            path = Path(directory) / name
            if rel == Path('.') and (name in MARKERS or name == 'workspace'): continue
            out[(rel / name).as_posix()] = 'link' if path.is_symlink() else sha(path)
    return out


def arm_environment(text, read):
    """The settings that arm-step.sh gives the processes of a run and that the environment's code reads (`read`): the different NAME=value of its exports and of what
    stands in front of a command. A new arm with the values of the others changes nothing here. A value that names another variable counts as it is written."""
    out = set()
    for line in text.replace('\\\n', ' ').splitlines():
        line = line.split(' #')[0].strip()
        if line.startswith('#'): continue
        for name, value in re.findall(r'(?<![\w$-])([A-Za-z_]\w*)=("[^"]*"|\'[^\']*\'|\$\([^)]*\)|[^\s;&)]*)', line):
            if name in read: out.add(f'{name}={value}')
    return sorted(out)


def settings_read(tree):
    """The environment variables that the environment's code may ask for: every quoted upper-case name in it, since some are asked for through a constant."""
    return {n for top in (SETUP, AGENT) for p in (tree / top).rglob('*.py') if not p.name.startswith('test_') for n in re.findall(r"""['"]([A-Z][A-Z0-9_]{2,})['"]""", p.read_text(errors='replace'))}


def outside(path):
    """The digest of a file, or of the names and contents of a folder, that the site file names."""
    path = Path(path)
    return sha(path) if path.is_file() else digest({p.relative_to(path).as_posix(): sha(p) for p in sorted(path.rglob('*')) if p.is_file()})


def memory(item, record):
    """GB that each CPU gate of this result had, for a check that starts gates like evaluate's."""
    return int(record.get('gate_gb') or GATE_GB) if item['gate'][1] == GATE_GB and not item.get('own_gate') else GATE_GB


class Version:
    """A tree on this cluster, with what else its checks depend on."""

    def __init__(self, tree, site, base=None, gate_gb=GATE_GB):
        self.gate_gb = gate_gb  # a pass with less memory per CPU gate than this does not count
        self.tree, self.site = Path(tree).resolve(), json.loads(Path(site).read_text())
        self.release = self.tree / OWN
        self.commit = (self.tree / '.source-commit').read_text().strip() if (self.tree / '.source-commit').is_file() else 'no commit'
        self.files = files(self.tree)
        self.groups = json.loads((self.release / 'groups.json').read_text())
        self.items_file = json.loads((self.release / 'items.json').read_text())
        self.inputs = {'image': self.site['image_sha256'],
                       'arm_environment': arm_environment(Path(self.site['arm_step']).read_text(), settings_read(self.tree)),
                       'packages': sorted(p.name for p in Path(self.site['python']).glob('*.dist-info'))}
        assert re.fullmatch('[0-9a-f]{64}', self.inputs['image']) and self.inputs['packages']
        self.as_base, self.additive = {}, None
        if base and Path(base).resolve() != self.tree: self.compare(Path(base).resolve())

    def compare(self, base):
        """When this version only adds tasks to BASE, {file: digest in BASE, or None for a file of a new task}: read by the checks of old tasks as before."""
        run = subprocess.run([sys.executable, str(self.release / 'additive.py'), str(base), str(self.tree), '--json'], capture_output=True, text=True, cwd=self.tree)
        try: self.additive = json.loads(run.stdout.splitlines()[-1])
        except (ValueError, IndexError): self.additive = {'additive': False, 'why': [f'additive.py ended with {run.returncode}: {run.stderr[-500:]}']}
        if self.additive['additive']: self.as_base = self.additive['proven']

    def group(self, path):
        """The groups a file is in. A file in none is ignored by no check."""
        return [name for name, g in self.groups.items() if any(re.fullmatch(p, path) for p in g['paths'])]

    @functools.cached_property
    def grouped(self):
        return {path: frozenset(self.group(path)) for path in self.files}

    @functools.cached_property
    def registry(self):
        """What the tree's own registry says of its tasks, sizes and starting kernels (names.py)."""
        env = {**json.loads((self.release / 'env.json').read_text()), 'PATH': os.environ['PATH'], 'HOME': os.environ.get('HOME', '/'), 'PYTHONDONTWRITEBYTECODE': '1'}
        run = subprocess.run([sys.executable, str(self.release / 'names.py')], cwd=self.tree, env=env, capture_output=True, text=True)
        if run.returncode: sys.exit(f'the registry does not load: {run.stderr[-1500:]}')
        return json.loads(run.stdout)

    def items(self):
        """Every check of this version: items.json, with one entry for each case, name or kernel where it says "per"."""
        out = []
        for item in self.items_file:
            per = item.get('per')
            if not per: out.append(dict(item, only=None)); continue
            for name, more in self.each(per, item): out.append(dict(item, name=f"{item['name']}:{name}", only=name, more=more))
        assert len({i['name'] for i in out}) == len(out)
        return out

    def each(self, per, item):
        if per == 'case':
            return [(p.parent.name, {'uses': [f'cases/{p.parent.name}/']}) for p in sorted((self.release / 'cases').glob('*/expect.json'))
                    if json.loads(p.read_text()).get('phase', 'cpu') == 'cpu']
        if per == 'judge-case':
            return [(p.parent.name, {'uses': [f'cases/{p.parent.name}/']}) for p in sorted((self.release / 'cases').glob('*/expect.json'))
                    if json.loads(p.read_text()).get('phase', 'cpu') == 'judge']
        if per == 'name':
            # "uses_if_there": the name's own file, where there is one; that of another name repeats nothing here
            own = lambda n: [w.format(n.replace(':', '_')) for w in item.get('uses_if_there', [])]
            return [(n, {'uses': [f for f in own(n) if f'{OWN}/{f}' in self.files]}) for n in self.registry['names']]
        if per == 'parts': return [(f"{n + 1:02d}-of-{item['parts']}", {}) for n in range(item['parts'])]
        if per == 'start': return [(n, {'entry': s['entry'], 'reads': s['files']}) for n, s in self.registry['starts'].items()]
        raise ValueError(per)

    def depends(self, item, plain=False):
        """{file: digest} the item's result may depend on, in this tree (or, for what additive.py proved the same to old tasks, in the base)."""
        more = item.get('more') or {}
        # A name in "uses" is one below release/, or from the tree's top when it begins with /. One that names nothing is a mistake, not an empty set.
        uses = [u[1:] if u.startswith('/') else f'{OWN}/{u}' for u in [*item.get('uses', []), *more.get('uses', [])]]
        for u in uses: assert any(p == u or u.endswith('/') and p.startswith(u) for p in self.files), f"{item['name']} uses {u}, which is not in the tree"
        reads, ignores = set(more.get('reads', [])), set(item['ignores'])
        unknown = ignores - self.groups.keys()
        assert not unknown, (item['name'], unknown)
        old = not plain and self.old_name(item)
        out = {}
        for path, value in self.files.items():
            mine = path in CORE or path in reads or any(path == u or u.endswith('/') and path.startswith(u) for u in uses)
            if not mine and self.grouped[path] & ignores: continue
            if old and not mine and path in self.as_base: value = self.as_base[path]
            if value is not None: out[path] = value
        return out

    def old_name(self, item):
        """Whether the item is about nothing new, so that a proof of "only new tasks" speaks for it."""
        if not self.as_base or item.get('new_tasks') == 'again': return False
        only = item['only']
        return not (item.get('per') in ('name', 'start') and only.split('__start_')[0].split(':')[0] in self.additive['tasks'])

    def key(self, item, plain=False):
        """plain: without the proof of additive.py, as a later version that has this one as its base will ask."""
        own = {k: v for k, v in item.items() if k not in ('ignores', 'more', 'tier', 'cpus', 'mem', 'lanes', 'gate', 'minutes', 'resumes', 'why')}
        return digest({'item': own, 'entry': (item.get('more') or {}).get('entry'), 'files': self.depends(item, plain), 'outside': {n: outside(self.site[n]) for n in item.get('site', [])}, **self.inputs})

    # ---- results ----
    def folder(self, item, key=None):
        return Path(self.site['results']) / re.sub(r'[^\w.-]+', '_', item['name']) / (key or self.key(item))[:32]

    def state(self, item):
        """(state, record): passed | failed | none. All attempts stay; a failure followed by a pass is a pass that says so. A failure of this very tree, seen
        without the proof of additive.py, is not hidden by it."""
        if self.as_base and (plain := self.key(item, plain=True)) != self.key(item) and (found := self.told(item, plain))[0] == 'failed': return self.told(item, plain, self.key(item))
        return self.told(item, self.key(item))

    def told(self, item, whole, later=None):
        def of(key): return [t for t in sorted((json.loads(p.read_text()) for p in sorted(self.folder(item, key).glob('try-*.json'))), key=lambda t: t['ended']) if t['key'] == key and t['item'] == item['name']]
        tries = of(whole)
        if later: tries += [t for t in of(later) if t['ended'] > tries[-1]['ended']]  # the plain key's failure, then what --retry said under the other
        tries = [t for t in tries if not (t['ok'] and memory(item, t) < self.gate_gb)]  # a failure counts, whatever memory it had
        if not tries: return 'none', None
        last = tries[-1]
        last['earlier_failures'] = [t['why'] for t in tries[:-1] if not t['ok']]
        if item.get('days') and time.time() - last['ended'] > item['days'] * 86400: return 'none', None
        said_no, broke = [[t for t in tries[:-1] if not t['ok'] and bool(t.get('broke')) == b] for b in (False, True)]  # broke: ended without an answer, as on a full node
        if last['ok'] and len(said_no) > 1: return 'failed', dict(last, why=f"passed only after {len(said_no)} failures, one is allowed: {said_no[-1]['why']}")
        if last['ok'] and len(broke) > 3: return 'failed', dict(last, why=f"passed only after {len(broke)} tries without an answer, three are allowed: {broke[-1]['why']}")
        return ('passed' if last['ok'] else 'failed'), last

    def carry(self):
        """After PASS: what holds here only through the proof of additive.py is kept under the plain key too, with its age and origin. Else everything would repeat
        as soon as this version is the base of the next."""
        for item in self.items() if self.as_base else []:
            key, plain = self.key(item), self.key(item, plain=True)
            if key == plain or self.state(item)[0] != 'passed': continue
            to = self.folder(item, plain); to.mkdir(parents=True, exist_ok=True)
            if self.told(item, plain)[0] == 'passed': continue
            after = max((json.loads(p.read_text())['ended'] for p in to.glob('try-*.json')), default=0)  # a failure of this very tree that --retry has cleared here
            for p in sorted(self.folder(item).glob('try-*.json')):
                record = json.loads(p.read_text())
                if record['key'] != key or record['ended'] <= after: continue
                tmp = to / f'.{p.name}.{os.getpid()}.new'; tmp.write_text(json.dumps({**record, 'key': plain, 'by_proof': {'key': key, 'in': self.commit}}, indent=1) + '\n'); os.replace(tmp, to / f'{p.stem}-by-proof.json')

    def ignored_reads(self, item, seen):
        """Files that the check opened although it declares that it does not depend on them."""
        allowed, reads = self.depends(item), set((item.get('more') or {}).get('reads', [])) | set(item.get('may_read', []))
        ignores = set(item['ignores'])
        old = self.old_name(item)
        seen = {re.sub(r'__pycache__/([^/]+?)\.cpython-[^/]*\.pyc$', r'\1.py', p) for p in seen}  # bytecode stands for its source
        return sorted(p for p in seen if p in self.files and p not in allowed and p not in reads and self.grouped[p] & ignores
                      and not (old and self.as_base.get(p, 0) is None) and not any(p.startswith(r) for r in reads if r.endswith('/')))


def waivers(version):
    """({check: waiver} in force, problems). A waiver needs a reason and the version it expires with."""
    path, problems, out = version.release / 'waivers.json', [], {}
    text = json.loads(path.read_text())
    for name, w in text['waivers'].items():
        if len(str(w.get('reason', '')).split()) < 5: problems.append(f'waiver {name}: no reason')
        elif not isinstance(w.get('expires'), int): problems.append(f'waiver {name}: no version number it expires with')
        elif text['version'] >= w['expires']: problems.append(f"waiver {name} expired with version {w['expires']}, this is {text['version']}")
        else: out[name] = w
    return out, problems, text['version']


def excused(allowed, name, why):
    """The waiver that covers this failure, for this reason."""
    return name in allowed and bool(re.search(allowed[name].get('only', '.'), why))


def not_collected(version, items):
    """Runs that may have left a result of these very checks on their node: started (drive.py, before the first check) and never marked by collect.py. A result nobody
    has seen may be a failure."""
    record, keys, out = None, {i['name']: {version.key(i), version.key(i, plain=True)} for i in items}, []
    for p in sorted((Path(version.site['results']) / '_runs').glob('*.started.json')):
        run = p.name[:-len('.started.json')]
        try: done = json.loads(p.with_name(f'{run}.collected.json').read_text())['collected'] == run
        except (OSError, ValueError, KeyError, TypeError): done = False
        try: record = json.loads(p.read_text()); node, mine = record['node'], sorted(n for n, k in record['checks'].items() if k in keys.get(n, ()))
        except (OSError, ValueError, KeyError, TypeError, AttributeError): record, node, mine = None, 'unknown', ['unreadable record']
        if not done and mine: out.append((run, node, mine, record.get('at') if isinstance(record, dict) else None, f"results of run {run} on node {node} were not collected ({len(mine)} checks of this version: {' '.join(mine[:4])})"))
    return out


def verdict(version, base=None):
    """The answer, as a dict with "result" and every reason."""
    allowed, failed, waived, open_, reused, judge, retried, warn, less_memory = *waivers(version)[:2], [], [], [], [], [], [], {}
    failed_now, items = list(failed), version.items()
    for item in items:
        state, record = version.state(item)
        name = item['name']
        if record and memory(item, record) < GATE_GB: less_memory.setdefault(memory(item, record), []).append(name)
        if state == 'passed':
            if record['commit'] != version.commit: reused.append({'check': name, 'from': record['commit'][:12], 'at': record['at']})
            if record['earlier_failures']: retried.append(f"{name}: passed after {len(record['earlier_failures'])} failure(s): {record['earlier_failures'][-1]}")
            warn += [f'{name}: {w}' for w in record.get('warnings', [])]
        elif state == 'failed':
            warn += [f'{name}: {w}' for w in record.get('warnings', [])]
            if excused(allowed, name, record['why']): waived.append(f"{name}: {record['why']} | WAIVED until version {allowed[name]['expires']}: {allowed[name]['reason']}")
            elif item.get('blocks') == 'start' and version.registry['starts'][item['only']]['record'] == 'none': warn.append(f"{name}: {record['why']} (blocked anyway: no correctness record)")
            else: failed_now.append(f"{name}: {record['why']}")
        elif item.get('blocks') == 'start' and version.registry['starts'][item['only']]['record'] == 'none': pass  # blocked below, whatever this check says
        else: (judge if item['phase'] == 'judge' else open_).append(name)
    # A starting kernel without a passed check stops only itself, and one that failed stops the version: the gate or the kernel is wrong.
    blocked = []
    for name, s in version.registry['starts'].items():
        if s['record'] == 'failed': failed_now.append(f'start {name}: its stored correctness check failed')
        elif s['record'] != 'passed': blocked.append(name)
    def dropped(waiver, what):
        """Something the version in use had and this one lacks: a failure, or told with its waiver."""
        if excused(allowed, waiver, what): waived.append(f"{waiver}: {what} | WAIVED until version {allowed[waiver]['expires']}: {allowed[waiver]['reason']}")
        else: failed_now.append(f'{what} (waive "{waiver}" to drop it)')

    def evidence(tree):
        own = Path(tree) / OWN; rows = own / 'recorded.json'
        return {f'wrong/{p.name}' for p in (own / 'wrong').glob('*.py')} | {f"recorded kernel {r['name']}" for r in (json.loads(rows.read_text())['kernels'] if rows.is_file() else [])}

    if base and (Path(base) / OWN / 'items.json').is_file():
        for g in sorted({i['name'] for i in json.loads((Path(base) / OWN / 'items.json').read_text())} - {i['name'] for i in version.items_file}):
            dropped(g, f'check {g} of the version in use is gone from items.json')
        # Cases that are gone are findings that can come back.
        for c in sorted({p.parent.name for p in (Path(base) / OWN / 'cases').glob('*/expect.json')} - {p.parent.name for p in (version.release / 'cases').glob('*/expect.json')}):
            dropped(f'cases:{c}', f'case {c} of the version in use is gone')
        less = sorted(evidence(base) - evidence(version.tree))
        if less: dropped('evidence', f'{len(less)} wrong or recorded kernels of the version in use are gone: {less[:5]}')
    open_runs = []
    for run, node, mine, at, what in not_collected(version, items):
        w = allowed.get(f'run:{run}')
        if not w: open_runs.append(what); continue
        # A node that is gone: the waiver names it and says why its results are gone, and every check of that run has a later result of another run.
        said = {i['name']: version.state(i)[1] for i in items if i['name'] in mine}
        alone = [n for n in mine if not at or not said.get(n) or said[n].get('run') in (None, run) or said[n]['ended'] - (said[n].get('seconds') or 0) < at]
        if w.get('node') != node: open_runs.append(f"{what}; its waiver names node {w.get('node')}")
        elif alone: open_runs.append(f"{what}; no waiver covers what was not repeated in another run: {' '.join(alone[:8])}")
        else: waived.append(f"run:{run}: {what}, all repeated since | WAIVED until version {w['expires']}: node {node}: {w['reason']}")
    for w in allowed:
        if not any(x.startswith(w + ': ') for x in waived): warn.append(f'waiver {w} is not needed: nothing fails for its reason')
    if len(waived) > 3: warn.append(f'{len(waived)} waivers in force: more than a few')
    result = 'FAILED' if failed_now else 'INCOMPLETE' if open_ or judge or open_runs else 'PASS'
    return {'result': result, 'commit': version.commit, 'image': version.inputs['image'], 'files': digest(version.files), 'inputs': digest(version.inputs), 'checks': len(items),
            'failed': failed_now, 'waived': waived, 'not_run': open_, 'not_collected': open_runs, 'judge_not_run': judge, 'reused': reused, 'passed_on_retry': retried, 'warnings': warn, 'gate_gb': version.gate_gb, 'less_memory': less_memory,
            'blocked_starts': blocked, 'additive': version.additive and {k: v for k, v in version.additive.items() if k != 'proven'}}


def show(v):
    first = {'PASS': 'PASS', 'FAILED': f"FAILED: {len(v['failed'])}", 'INCOMPLETE': f"INCOMPLETE: {len(v['not_run'])} checks not run" + (f", {len(v['not_collected'])} runs not collected" if v['not_collected'] else '') + (f", judge part not run ({len(v['judge_not_run'])} checks)" if v['judge_not_run'] else '')}[v['result']]
    lines = [f"{first} | commit {v['commit'][:12]} image {v['image'][:12]} | {v['checks']} checks" + ('' if v['gate_gb'] >= GATE_GB else f" | ACCEPTED WITH {v['gate_gb']} GB PER CPU GATE, NOT THE {GATE_GB} GB THAT SHIP: not a release")]
    lines += [f'RAN WITH {gb} GB PER CPU GATE, NOT {GATE_GB} ({len(names)}): {" ".join(names)}' for gb, names in v['less_memory'].items()]
    for title, key in (('FAILED', 'failed'), ('WAIVED', 'waived'), ('NOT COLLECTED', 'not_collected'), ('NOT RUN', 'not_run'), ('JUDGE NOT RUN', 'judge_not_run'), ('PASSED ONLY ON A RETRY', 'passed_on_retry'), ('WARNING', 'warnings')):
        lines += [f'{title}  {x}' for x in v[key]]
    by = {}
    for r in v['reused']: by.setdefault(r['from'], []).append(r['check'])
    lines += [f'REUSED from {commit} ({len(names)}): {" ".join(names)}' for commit, names in by.items()]
    if v['blocked_starts']: lines.append(f"BLOCKED STARTING KERNELS ({len(v['blocked_starts'])}, no correctness record; everything else may run): {' '.join(v['blocked_starts'])}")
    if v['additive'] and not v['additive']['additive']: lines.append('more than new tasks changed: ' + '; '.join(v['additive']['why'][:3]))
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('plan', 'verdict')); p.add_argument('tree'); p.add_argument('site'); p.add_argument('--base'); p.add_argument('--out'); p.add_argument('--json', action='store_true')
    p.add_argument('--gate-gb', type=int, default=GATE_GB, help='accept results of CPU gates with this much memory; the answer says so and the installer does not take it')
    a = p.parse_args()
    version = Version(a.tree, a.site, a.base, a.gate_gb)
    if a.command == 'plan':
        rows, allowed = [], waivers(version)[0]
        for item in version.items():
            state, record = version.state(item)
            if state == 'failed' and excused(allowed, item['name'], record['why']): state = 'waived'
            rows.append({'name': item['name'], 'state': state, 'from': record and record['commit'][:12], 'key': version.key(item), 'phase': item['phase'], 'tier': item.get('tier', 5), 'folder': str(version.folder(item)),
                         **{k: item.get(k) for k in ('cpus', 'mem', 'lanes', 'gate', 'minutes', 'resumes', 'own_gate')}})
        if a.json: print(json.dumps(rows))
        else:
            for r in rows: print(f"{r['state']:7s} {r['name']}{'' if r['from'] in (None, version.commit[:12]) else ' (from ' + r['from'] + ')'}{' JUDGE' if r['phase'] == 'judge' else ''}")
        return 0
    v = verdict(version, a.base)
    if v['result'] == 'PASS' and a.gate_gb >= GATE_GB: version.carry()
    if a.out:
        tmp = Path(a.out + '.new'); tmp.write_text(json.dumps(v, indent=1) + '\n'); os.replace(tmp, a.out)
    print(show(v))
    return 0 if v['result'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
