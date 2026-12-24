"""drive.py SITE.sh TREE --on JOB:NODE:CPUS:GB [--on ...] [--base TREE] [--phase cpu|judge] [--only REGEX] [--tier N] [--retry NAME] [--keep-going]
Runs what core.py's plan says is missing, as Slurm steps (part.sh) of allocations that are given, on the login node: it only starts steps and waits.
Independent checks run side by side as far as the CPUs and memory given for each node allow, the sandboxes a check starts included. The checks of a lower
tier come first, and a failure there ends the run before the longer ones start, unless --keep-going. A stopped run is started again with the same command: what has
passed stays. A check that failed is not repeated by itself: --retry NAME runs it once more, and the verdict says so. Judge checks run only with --phase judge."""
import argparse, json, os, re, signal, shlex, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser(); p.add_argument('site_sh'); p.add_argument('tree'); p.add_argument('--on', action='append', required=True); p.add_argument('--base'); p.add_argument('--phase', default='cpu', choices=('cpu', 'judge'))
p.add_argument('--only', default='.'); p.add_argument('--tier', type=int, default=9); p.add_argument('--retry', action='append', default=[]); p.add_argument('--keep-going', action='store_true')
p.add_argument('--gate-gb', type=int, help="memory of each CPU gate, below evaluate's 64 GB"); p.add_argument('--lanes', type=int); p.add_argument('--logs', required=True); a = p.parse_args()
SITE = subprocess.run(['bash', '-c', 'source "$1"; echo "$SITE"', '-', a.site_sh], capture_output=True, text=True, check=True).stdout.strip()
logs = Path(a.logs); logs.mkdir(parents=True, exist_ok=True); say = lambda *x: print(time.strftime('%H:%MZ', time.gmtime()), *x, flush=True)


class Node:
    def __init__(self, text):
        self.job, self.name, cpus, gb = text.split(':'); assert self.job.isdigit(); self.cpus, self.gb = int(cpus), int(gb); self.ready = False

    def start(self, label, cpus, gb, command, log):
        return subprocess.Popen(['srun', f'--jobid={self.job}', '--exact', '--immediate=600', '-N1', '-n1', '-w', self.name, '-c', str(cpus), f'--mem={gb}G', '--gres=none', f'--job-name=pith-rl/relcheck-{label}'[:120], *command],
                                stdin=subprocess.DEVNULL, stdout=open(log, 'a'), stderr=subprocess.STDOUT)


def plan():
    run = subprocess.run([sys.executable, str(Path(a.tree) / 'setup/tirx-b200/release/core.py'), 'plan', a.tree, SITE, '--json', *(['--base', a.base] if a.base else [])], capture_output=True, text=True)
    if run.returncode: sys.exit('no plan: ' + run.stderr[-1500:])
    return json.loads(run.stdout.splitlines()[-1])


def need(r):
    """(CPUs, GB) of the step and of the sandboxes it starts beside it."""
    lanes = min(a.lanes or r['lanes'], r['lanes']); gate = r['gate'][1]
    if a.gate_gb and gate == 64: gate = a.gate_gb
    return r['cpus'] + lanes * r['gate'][0], r['mem'] + lanes * gate, lanes


def ended(number, _):
    say('driver ended by signal', number, '- its steps may still run'); os._exit(1)


signal.signal(signal.SIGTERM, ended)
nodes, running, tried, failed = [Node(t) for t in a.on], [], set(), []
rows = [r for r in plan() if r['phase'] == a.phase and re.search(a.only, r['name']) and r['tier'] <= a.tier]
bad = [r['name'] for r in rows if r['state'] == 'failed' and r['name'] not in a.retry]
todo = sorted((r for r in rows if r['state'] == 'none' or r['name'] in a.retry and r['state'] == 'failed'), key=lambda r: (r['tier'], -r['minutes']))
say(len(rows), 'checks,', len(todo), 'to run,', len(bad), 'failed before:', *bad)
if bad and not a.keep_going: sys.exit('a check has failed: --retry NAME, or --keep-going to run the others')
for r in list(todo):
    if not any(need(r)[0] <= n.cpus and need(r)[1] <= n.gb for n in nodes): todo.remove(r); failed.append(r['name']); say('NO ROOM', r['name'], need(r)[:2])
if todo:
    for n in nodes:  # the image and its simulator once per node
        s = n.start('layer', min(8, n.cpus), min(32, n.gb), ['bash', str(HERE / 'layer.sh'), a.site_sh, a.tree], logs / f'layer-{n.name}.log').wait()
        n.ready = s == 0; say('image on', n.name, 'ready' if n.ready else f'FAILED {s}: ' + (logs / f'layer-{n.name}.log').read_text()[-400:])
    nodes = [n for n in nodes if n.ready] or sys.exit(1)
stop = False
while todo and not stop or running:
    if not stop and (logs / 'stop').exists():  # written by whoever stops the run, on any login node
        stop = True; say('stopped by', logs / 'stop')
        for *_, step, _ in running:
            for _ in range(2): step.send_signal(signal.SIGINT); time.sleep(1)
    for item in list(running):
        r, node, step, began = item
        if step.poll() is None: continue
        running.remove(item); node.cpus += need(r)[0]; node.gb += need(r)[1]; ok = step.returncode == 0
        last = (logs / f"{re.sub('[^A-Za-z0-9_.-]', '_', r['name'])}.log").read_text(errors='replace').splitlines()[-3:]
        say('ok    ' if ok else f'FAILED {step.returncode}', r['name'], f'{time.time() - began:.0f} s', '' if ok else ' / '.join(last)[:700])
        if not ok:
            failed.append(r['name'])
            if not a.keep_going: stop = True
    for r in list(todo):
        if stop: break
        if running and min(x[0]['tier'] for x in running) < r['tier'] and not a.keep_going: break  # the short, telling ones first
        node = next((n for n in nodes if need(r)[0] <= n.cpus and need(r)[1] <= n.gb), None)
        if not node: continue
        todo.remove(r); node.cpus -= need(r)[0]; node.gb -= need(r)[1]; name = re.sub('[^A-Za-z0-9_.-]', '_', r['name'])
        env = ['env', f'RELEASE_LANES={need(r)[2]}', *([f'RELEASE_GATE_GB={a.gate_gb}'] if a.gate_gb else []), *([f"RELEASE_DRY={os.environ['RELEASE_DRY']}"] if os.environ.get('RELEASE_DRY') else [])]
        running.append((r, node, node.start(name, r['cpus'], r['mem'], [*env, 'bash', str(HERE / 'part.sh'), a.site_sh, a.tree, r['name'], *([a.base] if a.base else [])], logs / f'{name}.log'), time.time()))
        say('start ', r['name'], 'on', node.name)
    time.sleep(5)
if todo: say(len(todo), 'not started: the run was stopped or a check failed')
say('end:', len(failed), 'failed', *failed); sys.exit(bool(failed or todo))
