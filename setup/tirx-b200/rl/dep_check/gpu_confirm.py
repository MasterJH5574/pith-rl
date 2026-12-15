"""[dep-check] Confirm flagged kernels on the B200 judge, one request at a time (as flaky-b9a2/gpu/direct.py).

For each line of PLAN.jsonl {"name", "kernel", "inputs" (npz of uint16 Q,K,V), "ref" (npz of O, bound float64)}:
run_kernel the kernel on those inputs and report, with the oracle's tolerance rule, the failing
elements, the first failing (row, head) pairs, max error / allowed, and all-zero rows.
usage (through with_kcoral_tunnel.sh): gpu_confirm.py PLAN.jsonl OUT.jsonl [--gap 10]
"""
import hashlib, json, os, sys, time
from dataclasses import asdict
from pathlib import Path
from kcoral.client import Client, Program

BASE = Path('/mnt/weka/shrd/ci/haok/pith-rl/checker-value/gpu/tree/setup/tirx-b200')
TRUSTED = {'run_kernel.py': BASE / 'run_kernel.py', 'gpu_timing.py': BASE / 'gpu_timing.py',
           'harness_benchmark_common.py': BASE / 'upstream/benchmark_common.py',
           'tool_launcher.py': BASE / 'tool_launcher.py'}
trusted = {k: v.read_text() for k, v in TRUSTED.items()}
module = (BASE / 'remote_runner.py').read_text()
HEADERS = {'X-KCoral-Client': 'tirx-dep-check'}
URL = os.environ['TIRX_KCORAL_URL']
SHOW = ("str((lambda R, np=np, O=O: (lambda o, ref, bd: (lambda e, al: [int((~np.isfinite(o) | (e > al)).sum()), "
        "np.unique(np.argwhere(~np.isfinite(o) | (e > al))[:, :2], axis=0)[:12].tolist(), "
        "float(np.nanmax(e / al)), int((np.abs(o).max(axis=2) == 0).sum()), int(np.isnan(o).sum())])"
        "(np.abs(o - ref), 0.5 * np.exp2(np.floor(np.log2(np.maximum(np.abs(ref) + bd, 2.0 ** -126))) - 7) + bd))"
        "(O.astype(np.float64)[R['rows']][:, int(R['h0']):int(R['h1'])], R['O'], R['bound']))(np.load('/work/ref.npz')))")
SHOW_ALL = "str([int(np.isnan(O).sum()), int((np.abs(O.astype(np.float64)).max(axis=2) == 0).sum())])"
RUNARGS = ['--inputs', '/work/in.npz', '--raw', 'Q', '--raw', 'K', '--raw', 'V', '--fill', 'nan', '--show', SHOW, '--show', SHOW_ALL]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def program(item):
    files = {'kernel.py': Path(item['kernel']).read_bytes(), 'in.npz': Path(item['inputs']).read_bytes(),
             'ref.npz': Path(item['ref']).read_bytes()}
    manifest = {'files': {k: sha(v) for k, v in files.items()}}
    args = ['/work/kernel.py', *RUNARGS, '--save', '/work/.out/run-output.npz']
    p = Program()
    for name, data in sorted(files.items()):
        p.upload_file(blob=data, path='user/' + name)
    m = p.upload(kind='module', source=module)
    c = p.get_function(module=m, name='compile_user', cpu_only=True)
    r = p.get_function(module=m, name='run_user')
    p.return_(key='run', value=p.run(fn=r, args=[p.run(fn=c, args=[trusted, manifest, args]), trusted, manifest, args]))
    return p


def main():
    plan = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    out = Path(sys.argv[2])
    gap = float(sys.argv[sys.argv.index('--gap') + 1]) if '--gap' in sys.argv else 10
    done = {json.loads(l)['name'] for l in open(out)} if out.exists() else set()
    for item in plan:
        if item['name'] in done:
            continue
        started = time.time()
        with Client(URL, headers=HEADERS) as client:
            result = client.execute(program(item), timeout_seconds=600, output_limit_bytes=2000000)
        service = asdict(result)
        res = (service.pop('results', None) or {}).get('run') or {}
        if isinstance(res, dict):
            res.pop('arrays', None)
            res.pop('files', None)
        rec = {'name': item['name'], 'seconds': round(time.time() - started, 1), 'status': service.get('status'),
               'lease_held_ms': service.get('lease_held_ms'), 'error': service.get('error'),
               'exit_code': res.get('exit_code') if isinstance(res, dict) else None,
               'stdout': (res.get('stdout') or '')[-3000:] if isinstance(res, dict) else None,
               'stderr': (res.get('stderr') or '')[-1500:] if isinstance(res, dict) else None}
        with open(out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(json.dumps({k: rec[k] for k in ('name', 'status', 'exit_code')}), (rec['stdout'] or '')[-600:], flush=True)
        if service.get('status') != 'COMPLETED':
            print('stopping: judge error', flush=True)
            break
        time.sleep(gap)


if __name__ == '__main__':
    main()
