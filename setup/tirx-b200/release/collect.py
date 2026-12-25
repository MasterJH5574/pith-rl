"""collect.py SPOOL RESULTS: the results that checks left on this node (part.sh), copied to the shared folder; a step of drive.py at the start and the end of a run.
The shared disk may be full. A file counts as copied when it was read back and is equal; try-N.json, which alone makes a result, comes after all of its evidence, and the rows
of a check that goes on (kept/) after its results: they may be empty because a result has them.
Once all is there, each run that left something here (.runs/) is marked as collected, after its list was found there: every check that began has a stored result
or was cut before it had one. Without that mark core.py gives no PASS.
What could not be copied stays here and is told (exit 1): the same command later goes on. The spool is deleted by drive.py's step only after exit 0."""
import json, os, sys, time
from pathlib import Path


def copy(source, target):
    data = source.read_bytes()
    if target.is_file() and target.read_bytes() == data: return
    target.parent.mkdir(parents=True, exist_ok=True); tmp = target.with_name(f'.{target.name}.{os.getpid()}.new')
    try:
        with open(tmp, 'wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
        if tmp.read_bytes() != data: raise OSError('read back differently')
        if target.suffix == '.json' and target.name.startswith('try-'): os.link(tmp, target); tmp.unlink()  # never over another run's try
        else: os.replace(tmp, target)
    except OSError:
        try: tmp.unlink(missing_ok=True)
        except OSError: pass
        raise


def collect(spool, results, tries=1, wait=30):
    """[what is not there yet]"""
    spool, results = Path(spool), Path(results); files = [p for p in sorted(spool.rglob('*')) if p.is_file() and p.name != 'OWNER' and not any(x.startswith('.') for x in p.relative_to(spool).parts)]
    last = lambda p: p.suffix == '.json' and p.name.startswith('try-') and len(p.relative_to(spool).parts) == 3
    kept = lambda p: p.relative_to(spool).parts[2] == 'kept' if len(p.relative_to(spool).parts) > 3 else False
    for n in range(tries):
        left = []
        for p in sorted(files, key=lambda p: (kept(p), last(p))):
            folder = p.relative_to(spool).parts[:2]
            if last(p) and any(x.startswith('/'.join([*folder, p.stem]) + '/') for x in left): left.append(p.relative_to(spool).as_posix() + ': its files are not there yet'); continue
            if kept(p) and any(x.startswith('/'.join([*folder, 'try-'])) for x in left): left.append(p.relative_to(spool).as_posix() + ': a result of its check is not there yet'); continue
            try: copy(p, results / p.relative_to(spool))
            except OSError as error: left.append(f'{p.relative_to(spool).as_posix()}: {error}')
        for run in sorted((spool / '.runs').glob('*')) if not left else []:
            lines = [x.split() for x in run.read_text().splitlines()]; stored = [x[2] for x in lines if x[1:2] == ['stored']]; closed = {x[0] for x in lines if x[1:2] != ['began']}
            left += [f'{s}: a result of {run.name} is in neither place' for s in stored if not (results / s).is_file()] + [f'step {x[0]} of {run.name} ended and its result was not stored' for x in lines if x[0] not in closed]
            if not left:
                mark = spool / '.collected'; mark.write_text(json.dumps({'collected': run.name, 'results': stored, 'at': time.time()}))
                try: copy(mark, results / '_runs' / f'{run.name}.collected.json')
                except OSError as error: left.append(f'the mark of {run.name}: {error}')
        if not left: return []
        if n + 1 < tries: time.sleep(wait)
    return left


if __name__ == '__main__':
    left = collect(sys.argv[1], sys.argv[2], tries=int(os.environ.get('COLLECT_TRIES', 8)))
    print(f'NOT COPIED {len(left)}: {left[:3]}; they stay in {sys.argv[1]}' if left else 'all results copied'); sys.exit(bool(left))
