"""drive.py SITE.sh TREE --on JOB:NODE:CPUS:GB [--on ...] --logs FOLDER [--base TREE] [--phase cpu|judge] [--only REGEX] [--tier N] [--first REGEX ...] [--until HH:MM] [--retry NAME] [--keep-going]
Runs what core.py's plan says is missing, as Slurm steps (part.sh) of allocations that are given, on the login node: it only starts steps and waits.
Independent checks run side by side as far as the CPUs and memory given for each node allow, the sandboxes a check starts included. The checks of a lower
tier come first, and a failure there ends the run before the longer ones start, unless --keep-going. --first puts the checks that match before all others, in the order given.
--until (UTC): no check starts that is not expected to end in time, but for those that go on where they stopped; what still runs then is ended, and the results are copied. Removing FOLDER/go does the same at once: a full disk refuses a new file, but not that.
A stopped run is started again with the same command: what has passed stays. A check that failed is not repeated by itself: --retry NAME runs it once more, and the verdict says so.
Judge checks run only with --phase judge. The shared disk may refuse writes: the log is kept here too, and results stay on their node until collect.py has copied them."""
import argparse, itertools, json, os, re, shlex, signal, subprocess, sys, tempfile, time, traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser(); p.add_argument('site_sh'); p.add_argument('tree'); p.add_argument('--on', action='append', required=True); p.add_argument('--base'); p.add_argument('--phase', default='cpu', choices=('cpu', 'judge'))
p.add_argument('--only', default='.'); p.add_argument('--tier', type=int, default=9); p.add_argument('--retry', action='append', default=[]); p.add_argument('--keep-going', action='store_true')
p.add_argument('--first', action='append', default=[]); p.add_argument('--until')
p.add_argument('--gate-gb', type=int, help="memory of each CPU gate, below the 64 GB of evaluate; the results say so, and a release needs them again with 64"); p.add_argument('--lanes', type=int); p.add_argument('--logs', required=True); a = p.parse_args()
logs, here, lines = Path(a.logs), Path(tempfile.mkdtemp(prefix='pith-rl-relcheck-drive-')), []  # here: on this machine; kept, small
COPY, END = 5 * 60, 3 * 60  # before --until: to copy the results, and to end what runs


def put(path, data):
    """A file in the shared folder, whole or not at all; False when the disk refuses it."""
    tmp = path.with_name(f'.{path.name}.new')
    try: tmp.write_bytes(data); same = tmp.read_bytes() == data; os.replace(tmp, path) if same else None; return same
    except OSError: return False


def say(*x):
    lines.append(' '.join(map(str, [time.strftime('%H:%MZ', time.gmtime()), *x]))); text = '\n'.join(lines).encode() + b'\n'
    (here / 'drive').write_bytes(text); put(logs / 'drive', text)


def share():
    """The steps' logs, copied as far as the disk takes them; [names that are not there]."""
    return [f.name for f in here.glob('*.log') if not put(logs / f.name, f.read_bytes())]


class Node:
    def __init__(self, text):
        self.job, self.name, cpus, gb = text.split(':'); self.run = f'{logs.resolve().name}--{text.split(":")[1]}'; assert self.job.isdigit(); self.cpus, self.gb = int(cpus), int(gb); self.ready = False

    def start(self, label, cpus, gb, command, log):
        return subprocess.Popen(['srun', f'--jobid={self.job}', '--exact', '--immediate=600', '-N1', '-n1', '-w', self.name, '-c', str(cpus), f'--mem={gb}G', '--gres=none', f'--job-name=pith-rl/relcheck-{label}'[:120], *command],
                                stdin=subprocess.DEVNULL, stdout=open(here / log, 'a'), stderr=subprocess.STDOUT)

    def layer(self, *what):
        """layer.sh as a step: the image and its simulator, or with "collect" the results to the shared folder."""
        label = what[0] if what else 'layer'; log = f'{label}-{self.name}.log'; cpus, gb = (1, 2) if what else (min(8, self.cpus), min(32, self.gb))
        env = ['env', f'RELEASE_RUN={self.run}'] if not what else []
        s = self.start(label, cpus, gb, [*env, 'bash', str(HERE / 'layer.sh'), a.site_sh, a.tree, *what], log).wait(); return s, (here / log).read_text(errors='replace')[-400:]


def plan():
    run = subprocess.run([sys.executable, str(Path(a.tree) / 'setup/tirx-b200/release/core.py'), 'plan', a.tree, SITE, '--json', *(['--gate-gb', str(a.gate_gb)] if a.gate_gb else []), *(['--base', a.base] if a.base else [])], capture_output=True, text=True)
    if run.returncode: raise RuntimeError('no plan: ' + run.stderr[-1500:])
    return json.loads(run.stdout.splitlines()[-1])


def need(r):
    """(CPUs, GB) of the step and of the sandboxes it starts beside it."""
    lanes = min(a.lanes or r['lanes'], r['lanes']); gate = r['gate'][1]
    if a.gate_gb and gate == 64 and not r.get('own_gate'): gate = a.gate_gb
    return r['cpus'] + lanes * r['gate'][0], r['mem'] + lanes * gate, lanes


def order(r):
    return next((n for n, x in enumerate(a.first) if re.search(x, r['name'])), len(a.first)), r['tier'], -r['minutes'], r['name']


def log_of(r): return re.sub('[^A-Za-z0-9_.-]', '_', r['name']) + '.log'


def cause(text):
    """Why a check failed, from its log: what runtime.finish said last, else the last line that names an error, else the last lines but part.sh's and srun's own."""
    lines = [l for l in text.splitlines() if l.strip()]; own = re.compile(r'== |deleted |LEFT |srun: |FAILED: ')
    said = max((n for n, l in enumerate(lines) if l.startswith('FAILED ')), default=None)
    if said is not None: return ' / '.join([lines[said], *itertools.takewhile(lambda l: not own.match(l), lines[said + 1:])][:12])
    lines = [l for l in lines if not re.match(r'== |deleted |srun: ', l)]
    return next((l for l in reversed(lines) if re.search(r'\b\w*(Error|Exception|error|Killed|killed)\b', l)), ' / '.join(lines[-3:]))


def finish_steps(steps):
    """[(node, srun, log)]. part.sh ends its sandboxes at SIGTERM. srun does not pass that on, it kills: so scancel sends it to exactly this step, whose number part.sh
    writes first. A step without a number yet, or still there after END seconds, is ended by force; layer.sh ends what those leave."""
    limit, asked = time.time() + END, set()
    while (open_ := [x for x in steps if x[1].poll() is None]) and time.time() < limit:
        for node, s, log in open_:
            m = re.search(rf'^== .* step ({node.job}\.\d+) ', (here / log).read_text(errors='replace'), re.M)
            if m and s.pid not in asked: asked.add(s.pid); subprocess.run(['scancel', '--signal=TERM', m[1]], stdin=subprocess.DEVNULL)
            elif not m and time.time() > limit - END + 20: s.terminate()
        time.sleep(2)
    for node, s, log in open_: say('ended by force:', log); s.terminate()


def run(nodes, running):
    until = None
    if a.until:
        now = datetime.now(timezone.utc); h, m = map(int, a.until.split(':')); until = now.replace(hour=h, minute=m, second=0); until += timedelta(days=until <= now); until = until.timestamp()
    failed, late, stop, halt = [], [], '', False
    for n in nodes:  # the image and its simulator once per node; also copies what an earlier run left there
        s, text = n.layer(); n.ready = s == 0; say('image on', n.name, 'ready' if n.ready else f'FAILED {s}: ' + text)
    nodes = [n for n in nodes if n.ready]
    for n in nodes: n.cpus -= 4 * (n.cpus >= 32)  # the longer second try of a gate takes 8 CPUs, not the 4 that are counted for it
    if not nodes: return ['image']
    rows = [r for r in plan() if r['phase'] == a.phase and re.search(a.only, r['name']) and r['tier'] <= a.tier]
    bad = [r['name'] for r in rows if r['state'] == 'failed' and r['name'] not in a.retry]
    todo = sorted((r for r in rows if r['state'] == 'none' or r['name'] in a.retry and r['state'] in ('failed', 'waived')), key=order)
    say(len(rows), 'checks,', len(todo), 'to run,', len(bad), 'failed before:', *bad)
    if bad and not a.keep_going: say('a check has failed: --retry NAME, or --keep-going to run the others'); return bad
    for r in list(todo):
        if not any(need(r)[0] <= n.cpus and need(r)[1] <= n.gb for n in nodes): todo.remove(r); failed.append(r['name']); say('NO ROOM', r['name'], need(r)[:2])
    runs = Path(json.loads(Path(SITE).read_text())['results']) / '_runs'  # core.py: no PASS while a run that may have a result of these checks was not collected
    try: runs.mkdir(parents=True, exist_ok=True)
    except OSError: pass
    for n in nodes if todo else []:
        if not put(runs / f'{n.run}.started.json', json.dumps({'run': n.run, 'node': n.name, 'job': n.job, 'at': time.time(), 'commit': Path(SPOOL).name, 'checks': {r['name']: r['key'] for r in todo}}).encode()): say('NOT STARTED: the shared disk refuses the record of this run'); return ['the record of this run']
    while todo and not stop and not halt or running:
        if not stop and not (logs / 'go').exists(): stop = f'stopped: {logs}/go is gone'  # removed by whoever stops the run, on any login node
        if not stop and until and time.time() > until - COPY - END: stop = f'the time given ends at {a.until}Z'
        if stop and running:
            say(stop); finish_steps([(node, step, log_of(r)) for r, node, step, _ in running])
            for r, _, step, _ in running: say('cut    ', r['name'], step.returncode); late.append(r['name'])
            running.clear(); break
        for item in list(running):
            r, node, step, began = item
            if step.poll() is None: continue
            running.remove(item); node.cpus += need(r)[0]; node.gb += need(r)[1]; ok = step.returncode in (0, 5)
            say('ok    ' if step.returncode == 0 else 'waived' if ok else f'FAILED {step.returncode}', r['name'], f'{time.time() - began:.0f} s', '' if ok else f"{cause((here / log_of(r)).read_text(errors='replace'))[:1200]} (all of it: {os.uname().nodename}:{here / log_of(r)})")
            if not ok:
                failed.append(r['name'])
                halt = halt or not a.keep_going  # what runs may end, nothing new starts
        for r in list(todo):
            if halt or stop: break
            if until and time.time() + (10 if r.get('resumes') else r['minutes']) * 60 > until - COPY - END: todo.remove(r); late.append(r['name']); continue
            if running and min(x[0]['tier'] for x in running) < r['tier'] and not a.keep_going: break  # the short, telling ones first
            node = next((n for n in nodes if need(r)[0] <= n.cpus and need(r)[1] <= n.gb), None)
            if not node: continue
            todo.remove(r); node.cpus -= need(r)[0]; node.gb -= need(r)[1]; name = log_of(r)[:-4]
            env = ['env', f'RELEASE_LANES={need(r)[2]}', f'RELEASE_SPOOL={SPOOL}', f'RELEASE_RUN={node.run}', *([f'RELEASE_GATE_GB={a.gate_gb}'] if a.gate_gb and r['gate'][1] == 64 and not r.get('own_gate') else []), *([f"RELEASE_DRY={os.environ['RELEASE_DRY']}"] if os.environ.get('RELEASE_DRY') else [])]
            running.append((r, node, node.start(name, r['cpus'], r['mem'], [*env, 'bash', str(HERE / 'part.sh'), a.site_sh, a.tree, r['name'], *([a.base] if a.base else [])], log_of(r)), time.time()))
            say('start ', r['name'], 'on', node.name)
        time.sleep(5)
    if todo or late: say(len(todo) + len(late), 'not run to the end:', *[r['name'] for r in todo], *late)
    return failed + [r['name'] for r in todo] + late


def main():
    nodes, running, open_ = [Node(t) for t in a.on], [], ['the driver']

    def ended(number, _): raise SystemExit(f'the driver got signal {number}')
    signal.signal(signal.SIGTERM, ended)
    say('begins on', *a.on, '| this machine keeps its log in', here)
    try: open_ = run(nodes, running)
    except (Exception, SystemExit): say('DRIVER ERROR', traceback.format_exc()[-1200:])
    if running: finish_steps([(node, step, log_of(r)) for r, node, step, _ in running])
    for n in nodes:
        if n.ready: s, text = n.layer('collect'); say('results of', n.name, 'copied' if s == 0 else f'NOT COPIED, run again to go on: {text}'); open_ += [f'results on {n.name}'] * bool(s)
    missing = share(); say('end:', len(open_), 'open or failed', *open_, *([f'| {len(missing)} logs only in {here}'] if missing else []))
    for _ in range(20):  # the last lines reach the shared folder when the disk takes them again
        if put(logs / 'drive', (here / 'drive').read_bytes()): break
        time.sleep(30)
    return bool(open_)


SITE = subprocess.run(['bash', '-c', 'source "$1"; echo "$SITE"', '-', a.site_sh], capture_output=True, text=True, check=True).stdout.strip()
SPOOL = '/tmp/pith-rl-relcheck-spool-' + (Path(a.tree) / '.source-commit').read_text().strip()[:12]
sys.exit(main())
