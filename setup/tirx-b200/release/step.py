"""step.py before|after TREE SITE CHECK FOLDER [--base TREE] [--exit N] [--seconds N]: what part.sh asks of core.py before and after a check."""
import argparse, json, os, re, shlex, shutil, socket, sys, time
from pathlib import Path
import core

p = argparse.ArgumentParser(); p.add_argument('when'); p.add_argument('tree'); p.add_argument('site'); p.add_argument('check'); p.add_argument('folder', type=Path)
p.add_argument('--base'); p.add_argument('--exit', type=int); p.add_argument('--seconds', type=int); a = p.parse_args()
version = core.Version(a.tree, a.site, a.base)
item = next((i for i in version.items() if i['name'] == a.check), None) or sys.exit(f'no check {a.check}')
key, folder, L = version.key(item), version.folder(item), a.folder
shared = folder; folder = Path(os.environ['RELEASE_SPOOL']) / shared.relative_to(version.site['results'])  # on this node; collect.py copies it when the run ends


def note(*words):
    """A line in the list of this run, beside the results on this node: what began, and what became of it."""
    with open(Path(os.environ['RELEASE_SPOOL']) / '.runs' / os.environ['RELEASE_RUN'], 'a') as f: f.write(' '.join([f"{os.environ['SLURM_JOB_ID']}-{os.environ['SLURM_STEP_ID']}", *words]) + '\n')


if a.when == 'before':
    image = version.inputs['image']; keep = folder / 'kept'; keep.mkdir(parents=True, exist_ok=True)
    for p in (shared / 'kept').glob('*.json'):  # an earlier run's rows: a check that goes on where it was stopped
        if not (keep / p.name).exists(): shutil.copy(p, keep / p.name)
    (L / 'key').write_text(key)
    (L / 'executor.json').write_text(json.dumps({'image_path': version.site['image_path'], 'tasks': {'gemm': {'source_image': 'sha256:' + image}}}))
    run = [version.site['controller'], str(version.release / item['run'][0]), *item['run'][1:]]
    q = lambda v: shlex.quote(str(v))
    (L / 'plan.sh').write_text(f"IMAGE={q(image)} IMAGE_PATH={q(version.site['image_path'])} ONLY={q(item['only'] or '')} LANES={int(item['lanes'])} KEEP={q(keep)} AUDIT_SITE={q('config=' + version.site['config'] + ':arm_step=' + version.site['arm_step'])} JUDGE={int(item['phase'] == 'judge')}\nRUN=({' '.join(map(q, run))})\n")
    note('began')  # and without a later line for this step, collect.py does not mark the run as collected
    print('key', key[:32], 'files it may depend on:', len(version.depends(item)))
    sys.exit()

answer = json.loads((L / 'out/result.json').read_text()) if (L / 'out/result.json').is_file() else {'ok': False, 'why': f'ended with exit {a.exit} and no answer: ' + (L / 'log').read_text(errors='replace')[-600:], 'warnings': [], 'data': {}, 'broke': True}
if answer['ok'] and a.exit != 0: answer.update(ok=False, why=f'said ok and ended with exit {a.exit}')
logs = list((L / 'audit').iterdir()); seen = {line for f in logs for line in f.read_text(errors='replace').splitlines()}
wrong = version.ignored_reads(item, seen) + sorted(s for s in seen if s.startswith('SITE ') and s[5:] not in item.get('site', []))
if not logs or f'{core.OWN}/{item["run"][0]}' not in seen: answer.update(ok=False, why='the list of opened files is missing, so nothing shows what this check depends on')
elif wrong: answer.update(ok=False, why=f'opened {len(wrong)} file(s) that items.json says it does not depend on: ' + ' '.join(wrong[:6]))
if (L / 'key').read_text() != key:
    note('void'); print('FAILED: the tree or its settings changed while the check ran; no result kept'); sys.exit(1)
tries = {p.name for d in (shared, folder) for p in d.glob('try-*.json')}; name = f"try-{len(tries) + 1:02d}-{os.environ.get('SLURM_JOB_ID')}-{os.environ.get('SLURM_STEP_ID')}"  # another node may have the same number
shutil.copytree(L / 'out', folder / name, dirs_exist_ok=True); shutil.copy(L / 'log', folder / name / 'log')
record = {'item': a.check, 'key': key, **{k: answer.get(k) for k in ('ok', 'why', 'warnings', 'data', 'broke')}, 'commit': version.commit, 'run': os.environ['RELEASE_RUN'], 'node': socket.gethostname(), 'step': f"{os.environ.get('SLURM_JOB_ID')}.{os.environ.get('SLURM_STEP_ID')}",
          'seconds': a.seconds, 'ended': time.time(), 'at': time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime()), 'gate_gb': os.environ.get('RELEASE_GATE_GB'), 'cpu': next((m[1] for m in [re.search(r'model name\s*:\s*(.*)', Path('/proc/cpuinfo').read_text())] if m), ''), 'opened': sorted(seen)}
tmp = folder / (name + '.new'); tmp.write_text(json.dumps(record, indent=1) + '\n'); os.link(tmp, folder / (name + '.json')); tmp.unlink()  # a second writer of the same number fails here
note('stored', str((folder / (name + '.json')).relative_to(os.environ['RELEASE_SPOOL'])))
for row in (record['data'] or {}).get('forget') or {}: (folder / 'kept' / f'{row}.json').write_text('[]')  # only now that the failure is on record: --retry measures it anew
waived = not record['ok'] and core.excused(core.waivers(version)[0], a.check, record['why'])
print('ok' if record['ok'] else ('WAIVED: ' if waived else 'FAILED: ') + record['why'])
sys.exit(0 if record['ok'] else 5 if waived else 1)  # drive.py: 5 is no reason to stop
