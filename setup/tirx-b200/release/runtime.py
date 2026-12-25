"""What the checks share: the sandboxes' runtime for this tree, one CPU gate as evaluate makes it, and the result part.sh reads. Environment: part.sh."""
import asyncio, json, os, socket, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETUP, REPO = HERE.parent, HERE.parents[2]
OUT, STATE = (Path(os.environ[n]) if os.environ.get(n) else None for n in ('RELEASE_OUT', 'RELEASE_STATE'))
IMAGE, ROOTFS, LAYER = 'sha256:' + os.environ.get('RELEASE_IMAGE', ''), os.environ.get('RELEASE_ROOTFS'), os.environ.get('RELEASE_LAYER')
sys.path[:0] = [str(REPO), str(SETUP), str(SETUP / 'rl')]


def runtime(cpus=4, **more):
    """An executor for this tree as staging makes it, with this node's extraction and the prebuilt simulator of this CPU."""
    from examples.tirx_agent.task_registry import gate_file_pins, shape_file_pins, task_file_pins, task_masks, tasks
    return {'runtime_id': 'release-check-only', 'image_path': os.environ.get('RELEASE_IMAGE_PATH'), 'validated': True, 'backend': 'enroot', 'sandbox_cpus': cpus, 'gate_cpus': cpus, 'python': sys.executable,
            'state_directory': str(STATE / 'workers'), 'task_files': task_file_pins(), 'shape_files': shape_file_pins(), 'gate_files': gate_file_pins(), 'task_masks': task_masks(),
            'tasks': {t: {'rootfs': ROOTFS, 'source_image': IMAGE, 'node': socket.gethostname()} for t in tasks()}, **({'numsim_layer': LAYER} if LAYER else {}), **more}


async def gate(source, task, size=None, name='gate', run=None, limit=None):
    """{checks, seconds, exit, late, error}: the CPU gate on the source, and the longer second attempt when the first reaches its limit, as in evaluate.
    limit: seconds; one attempt with the second one's CPUs and this limit instead, for a kernel that is compared by its verdict although evaluate ends it at the time limit.
    RELEASE_GATE_GB is less than evaluate's 64 GB on a shared node: a check that passes with less passes there too."""
    from examples.tirx_agent import checked_evaluator as ce
    if os.environ.get('RELEASE_GATE_GB'): ce.CPU_GATE_MEMORY = os.environ['RELEASE_GATE_GB'] + 'g'
    logs = STATE / 'gates' / name; logs.mkdir(parents=True, exist_ok=True)
    row = {'late': False, 'seconds': 0}
    evaluator = ce.CheckedEvaluator(logs, IMAGE, 'http://127.0.0.1:1', task=task, execution_runtime=run or runtime(), **({'size': size} if size else {}))
    if limit: cpus = evaluator._gate_cpus(True); evaluator._gate_cpus = lambda escalated=False: cpus; evaluator.cpu_gate_seconds = limit
    for escalated in (False,) if limit else (False, True):
        try: r = await evaluator._run_cpu_gate(source, logs / f'gate{"-again" if escalated else ""}', escalated=escalated)
        except Exception as error: return {**row, 'exit': None, 'checks': {}, 'error': f'{type(error).__name__}: {error}'[:900]}
        row['seconds'] = round(row['seconds'] + (r.gate_seconds or 0), 1)
        if r.returncode != 124: break
        row['late'] = True
    try: checks = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError): checks = {}
    error = '' if checks else f'exit {r.returncode}: {r.stdout[-300:]} {r.stderr[-500:]}'
    return {**row, 'exit': r.returncode, 'checks': {k: v for k, v in checks.items() if isinstance(v, dict) and 'status' in v}, 'error': error}


def brief(checks):
    """Per check what is compared: status, failure kind, verdict, kinds of findings."""
    out = {}
    for name, c in checks.items():
        r = c.get('report') or {}
        out[name] = [c['status'], c.get('failure_kind'), r.get('verdict'), sorted({str(f.get('kind')) for f in r.get('findings') or []})]
    return out


def finish(ok, why='', warnings=(), broke=False, **data):
    """The check's answer (broke: there is none, the node failed); its exit status is the process's."""
    (OUT / 'result.json').write_text(json.dumps({'ok': bool(ok), 'why': '' if ok else (why or 'failed')[:1500], 'warnings': list(warnings), 'broke': bool(broke and not ok), 'data': data}, indent=1, default=str) + '\n')
    print('OK' if ok else 'FAILED ' + why, json.dumps(data, default=str)[:3000], flush=True)
    sys.exit(not ok)


async def side_by_side(work, count):
    slots = asyncio.Semaphore(count)

    async def one(w):
        async with slots: return await w
    return await asyncio.gather(*(one(w) for w in work))
