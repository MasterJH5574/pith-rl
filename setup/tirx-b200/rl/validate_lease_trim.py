"""Validate on the real judge what left the GPU lease (operator diagnostic, not grading): 12 requests, sent together.

- text: requests with --expect, --show and --save-only, each sent with its expressions evaluated under the lease, as
  before, and after it (run_kernel.show_later). The text, exit code and arrays must be the same. In one pair the
  expression runs into the time limit, set to 20 s for that pair: there the old text blames the kernel and the new one does not;
- faults, two requests: the quick GPU check (gpu_check.py) and the full one (run_kernel.py --stage canary), one after the
  other, on a healthy GPU and under faults that end by themselves. The claim is that the quick check catches what the full
  one catches: it must never pass where the full one fails, and both must fail without a device and without free memory.
  Each fault proves itself before and after the checks, or its state has no result.
  A check is a new process with a context of its own, so of the faults that can be made on a sound GPU it can see only a
  missing device and too little free memory. The GPU shares its time between processes, and a crash ends only its own
  context: 'busy' and 'crashed' are here to show that they stop neither check. A launch that hangs, fails or computes
  wrongly in the check's own process cannot be made here; test_gpu_check.py covers those ends with a stub of the driver.

usage: TIRX_KCORAL_URL=... TIRX_RL_RUNTIME=... validate_lease_trim.py [--dry] OUTPUT_DIR
Each request leaves OUTPUT_DIR/done/NAME.json, and one that has it is not sent again: after an outage the same command goes
on. OUTPUT_DIR/summary.json has the result; exit status 0 when all is as required, 3 when requests are left, else 1.
--dry: exit status 0 when the program of every request was built, whatever became of it (for a closed port).
"""
import asyncio
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

SET = ['--set', 'X=np.random.default_rng(1).normal(size=(8, 8))']
CASES = {
    'match': [*SET, '--expect', 'Y=X * 2 + 1', '--rtol', '1e-5', '--save-only', 'Y', '--save-only', 'half=Y / 2'],
    'mismatch': [*SET, '--expect', 'Y=X * 3', '--show', 'Y[:2]', '--show', 'np.abs(Y).max()'],
    'expression-error': [*SET, '--show', 'Y[0]', '--show', 'Y[99]'],
    'slow': [*SET, '--show', 'sum(i for i in range(10**8))'],
    'time-limit': [*SET, '--show', 'sum(i for i in range(10**11))'],
}
SHORT = 'RUN_SECONDS = 20 '
# {request: [(state, fault, its amount)]}: each request stays far under a run's 90 seconds. The amounts of memory go up
# through the quick check's own need (1 GiB) and what a context takes.
FAULTS = {'faults-memory': [('no device', None, 0), *((f'{mib} MiB free', 'memory', mib) for mib in (4, 600, 1000, 1500))],
          'faults-launch': [('healthy', None, 0), ('2500 MiB free', 'memory', 2500), ('busy', 'busy', 14),
                            ('after a crash, process alive', 'crashed', 0), ('healthy again', None, 0)]}
MARGIN = 64  # MiB: how far the measured free memory may be over the amount asked for
BOTH_FAIL, BOTH_PASS = ('no device', '4 MiB free'), ('healthy', 'healthy again')
SPIN = b'''
.version 7.0
.target sm_70
.address_size 64
.visible .entry now(.param .u64 p) {
  .reg .u64 %d<3>;
  ld.param.u64 %d0, [p]; mov.u64 %d1, %globaltimer; st.global.u64 [%d0], %d1;
  ret;
}
.visible .entry spin(.param .u64 end) {
  .reg .u64 %d<3>; .reg .pred %p;
  ld.param.u64 %d0, [end];
again:
  mov.u64 %d1, %globaltimer;
  setp.lt.u64 %p, %d1, %d0;
  @%p bra again;
  ret;
}
.visible .entry bad() {
  .reg .u64 %d<3>;
  mov.u64 %d0, 64; mov.u64 %d1, 1; st.global.u64 [%d0], %d1;
  ret;
}
\x00'''


class Allocation(ctypes.Structure):
    """CUmemAllocationProp."""
    _fields_ = [('type', ctypes.c_int), ('handles', ctypes.c_int), ('location', ctypes.c_int), ('device', ctypes.c_int),
                ('win32', ctypes.c_void_p), ('compression', ctypes.c_ubyte), ('rdma', ctypes.c_ubyte), ('usage', ctypes.c_ushort),
                ('reserved', ctypes.c_ubyte * 4)]


def driver():
    """(the CUDA driver, a call that ends this process with the error of one that fails, the error's name)."""
    cuda = ctypes.CDLL('libcuda.so.1')

    def error(code):
        text = ctypes.c_char_p()
        cuda.cuGetErrorName(code, ctypes.byref(text))
        return f'{(text.value or b"").decode()} ({code})'

    def call(name, *args):
        code = getattr(cuda, name)(*args)
        if code:
            print(json.dumps({'error': f'{name}: {error(code)}'}), flush=True)
            os._exit(1)
    return cuda, call, error


def context(call):
    device, made = ctypes.c_int(), ctypes.c_void_p()
    call('cuInit', 0)
    call('cuDeviceGet', ctypes.byref(device), 0)
    call('cuDevicePrimaryCtxRetain', ctypes.byref(made), device)
    call('cuCtxSetCurrent', made)


def free_mib(call):
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    call('cuMemGetInfo_v2', ctypes.byref(free), ctypes.byref(total))
    return free.value >> 20


def probe():
    """The free memory that a process with a context of its own sees, or the call that failed."""
    call = driver()[1]
    context(call)
    print(json.dumps({'free_mib': free_mib(call)}))


def fault(kind, amount):
    """In a process of its own: bring the GPU into a state, and for each line on stdin print what proves it now."""
    cuda, call, error = driver()
    context(call)
    module = ctypes.c_void_p()
    call('cuModuleLoadData', ctypes.byref(module), SPIN)

    def launch(name, blocks, threads, *values):
        function = ctypes.c_void_p()
        call('cuModuleGetFunction', ctypes.byref(function), module, name)
        params = (ctypes.c_void_p * max(1, len(values)))(*(ctypes.addressof(v) for v in values))
        call('cuLaunchKernel', function, blocks, 1, 1, threads, 1, 1, 0, None, params, None)
    if kind == 'memory':  # all but `amount` MiB
        # Not cuMemAlloc: it maps the memory, and a sandbox's process may map only 32 GiB (prlimit --as).
        wanted, step, failed, held = Allocation(type=1, location=1), 1 << 30, None, 0
        while step >= 2 << 20:
            if (free_mib(call) - amount) << 20 < step:
                step >>= 1
                continue
            code = cuda.cuMemCreate(ctypes.byref(ctypes.c_uint64()), ctypes.c_size_t(step), ctypes.byref(wanted),
                                    ctypes.c_ulonglong(0))
            if code:
                failed = failed or f'{error(code)} for {step >> 20} MiB with {free_mib(call)} MiB free'
                step >>= 1
            else:
                held += step >> 20

        def proof():
            free = free_mib(call)
            return {'proved': free <= amount + MARGIN, 'free_mib': free, 'held_mib': held, 'first_failed_allocation': failed}
    elif kind == 'busy':  # every SM, for `amount` seconds
        pointer, at = ctypes.c_uint64(), ctypes.c_uint64()
        call('cuMemAlloc_v2', ctypes.byref(pointer), ctypes.c_size_t(8))
        launch(b'now', 1, 1, pointer)
        call('cuMemcpyDtoH_v2', ctypes.byref(at), pointer, ctypes.c_size_t(8))
        launch(b'spin', 8192, 256, ctypes.c_uint64(at.value + int(amount * 1e9)))

        def proof():
            code = cuda.cuStreamQuery(None)
            return {'proved': code == 600, 'launch': error(code)}  # CUDA_ERROR_NOT_READY: still running
    else:
        launch(b'bad', 1, 1)
        code = cuda.cuCtxSynchronize()

        def proof():
            return {'proved': code != 0, 'launch': error(code)}
    for _ in sys.stdin:
        print(json.dumps(proof()), flush=True)
    os._exit(0)


def checks(env=None):
    """How the two checks end now."""
    found = {}
    for name, command, limit, passed in (
            ('quick', ['-I', '/opt/trusted/gpu_check.py'], 10, 'gpu check ok;'),
            ('full', ['/opt/trusted/run_kernel.py', '--stage', 'canary', '-'], 20, 'canary ok')):
        started = time.monotonic()
        try:
            done = subprocess.run([sys.executable, *command], capture_output=True, text=True, timeout=limit,
                                  env={**os.environ, **(env or {})})
            ok, said = done.returncode == 0 and passed in done.stdout, (done.stdout + done.stderr)[-300:]
        except subprocess.TimeoutExpired:
            ok, said = False, 'timeout'
        found[name] = {'ok': ok, 'seconds': round(time.monotonic() - started, 2), 'said': said}
    return found


def second_process():
    done = subprocess.run([sys.executable, __file__, '--probe'], capture_output=True, text=True, timeout=10)
    lines = done.stdout.splitlines()
    return json.loads(lines[-1]) if lines else {'error': done.stderr[-300:]}


def under(kind, amount):
    """The checks' ends under a fault that is there before and after them, else only {'not made': why}."""
    with subprocess.Popen([sys.executable, __file__, '--fault', kind, str(amount)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        def proof():
            try:
                proc.stdin.write('?\n')
                proc.stdin.flush()
            except OSError:
                pass  # it has ended: its last line says why
            line = proc.stdout.readline()
            found = json.loads(line) if line.startswith('{') else {'error': line.strip() or 'no answer'}
            if kind == 'memory' and found.get('proved'):
                found['second_process'] = other = second_process()
                found['proved'] = 'OUT_OF_MEMORY' in other.get('error', '') or other.get('free_mib', 1 << 40) <= amount + MARGIN
            return found
        try:
            before = proof()
            if not before.get('proved'):
                return {'not made': before}
            ends, after = checks(), proof()
            return {**ends, 'before': before, 'after': after} if after.get('proved') else {'not made': {'before': before, 'after': after}}
        finally:
            proc.kill()


def faults(request):
    """One line per state as it is known, so that a limit loses only the rest."""
    for name, kind, amount in FAULTS[request]:
        ends = under(kind, amount) if kind else checks({'CUDA_VISIBLE_DEVICES': ''} if name == 'no device' else None)
        print(json.dumps({'state': name, **ends}), flush=True)


def arrays(writes):
    import io
    import numpy as np
    found = {}
    for write in writes:
        with np.load(io.BytesIO(write['data'])) as archive:
            found.update({key: [archive[key].dtype.str, archive[key].tolist()] for key in archive.files})
    return found


def text_problem(name, old, new, stopped):
    """Why the two sides of a pair are not as required, or None."""
    if old['shown'] or not new['shown']:
        return 'the expressions were not evaluated under the lease on one side and after it on the other'
    if name == 'time-limit':
        if 'the kernel may not terminate' not in old['output'] or old['output'].replace(
                'run_kernel: the GPU launch was stopped at its time limit; the kernel may not terminate.', stopped) != new['output']:
            return 'the texts differ by more than the cause of the stop'
    elif old['output'] != new['output'] or 'ran affine once' not in new['output']:
        return 'the texts differ'
    return None if (old['exit_code'], old['arrays']) == (new['exit_code'], new['arrays']) else 'the exit codes or arrays differ'


def fault_problem(states):
    """Why the checks' ends {state: ends} are not as required, or None."""
    for name, _, _ in (state for request in FAULTS.values() for state in request):
        ends = states.get(name) or {}
        if 'quick' not in ends:
            return f'{name}: ' + (f'not made: {json.dumps(ends["not made"])}' if 'not made' in ends else 'no result')
        ok = ends['quick']['ok'], ends['full']['ok']
        if ok == (True, False):
            return f'{name}: only the full check failed'
        if name in BOTH_FAIL and any(ok) or name in BOTH_PASS and not all(ok):
            return f'{name}: {ok}'
    return None


async def send(output, dry=False):
    sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]
    from examples.tirx_agent import gpu_run
    from probe_gpu_run import fake_workspace
    url = os.environ['TIRX_KCORAL_URL']
    kernel = (Path(gpu_run.__file__).parent / 'testdata/run_kernel/affine.py').read_bytes()
    done = output / 'done'
    done.mkdir(parents=True, exist_ok=True)
    under, decide = threading.local(), gpu_run.shown_later
    gpu_run.shown_later = lambda args: not getattr(under, 'lease', False) and decide(args)

    built = set()

    class Runner(gpu_run.GpuRunner):
        lease = False

        def execute(self, *args, **kwargs):
            built.add(self.directory.name)
            return super().execute(*args, **kwargs)

        def request(self, *args):  # in a thread of its own
            under.lease = self.lease
            try:
                return super().request(*args)
            finally:
                under.lease = False

    def record(directory):
        """The envelope and service of the request that ran, or None."""
        found = [json.loads(path.read_text()) for path in directory.glob('gpu-run-*.json')]
        ran = [r for r in found if (r.get('service') or {}).get('status') == 'COMPLETED' and isinstance(r.get('envelope'), dict)
               and r['envelope'].get('step') not in ('unavailable', 'device_unavailable')]
        return ran[-1] if ran else None

    async def text(name, side):
        directory = output / 'requests' / f'{name}-{side}'
        runner = Runner(url, directory)
        runner.lease = side == 'under'
        if name == 'time-limit':
            assert runner.module.count('\nRUN_SECONDS = 90 ') == 1
            runner.module = runner.module.replace('\nRUN_SECONDS = 90 ', '\n' + SHORT)
        path = '/workspace/k.py'
        result, writes = await runner._run([path, *CASES[name]], {path: kernel}, path, None, gpu_run.RUN_KERNEL.DEFAULT_SAVE)
        ran = record(directory)
        return result['output'], ran and {'output': result['output'], 'exit_code': result['exit_code'], 'arrays': arrays(writes),
                        'lease_ms': ran['service'].get('lease_held_ms'), 'shown': ran['envelope'].get('shown', False)}

    async def fault_request(name):
        directory = output / 'requests' / name
        with tempfile.TemporaryDirectory() as scratch:
            workspace = fake_workspace(Path(scratch) / 'workspace')
            shutil.copyfile(__file__, workspace.root / 'faults.py')
            env = gpu_run.RunnerEnvironment(workspace, Runner(url, directory))
            result = await env.run('python /workspace/.tirx/kcoral_python.py --send /workspace/faults.py -- faults.py '
                                   f'--inside {name}')
        states = [json.loads(line) for line in result['output'].splitlines() if line.startswith('{"state"')]
        return result['output'], {'states': {s.pop('state'): s for s in states}, 'output': result['output']} if states else None

    async def once(name, call):
        path = done / f'{name}.json'
        if path.exists():
            return
        try:
            said, found = await call
        except Exception as error:
            said, found = f'{type(error).__name__}: {error}', None
        if found:
            part = path.with_suffix('.part')
            part.write_text(json.dumps(found, indent=1))
            part.rename(path)
        print(f'done {name}' if found else f'NOT DONE {name}: {said.strip()[-1500:]}', flush=True)
    wanted = {f'{name}-{side}': (text, name, side) for name in CASES for side in ('under', 'after')}
    wanted.update({name: (fault_request, name) for name in FAULTS})
    left = {name: call for name, call in wanted.items() if not (done / f'{name}.json').exists()}
    await asyncio.gather(*(once(name, function(*args)) for name, (function, *args) in left.items()))
    if dry:
        print(json.dumps({'built': len(built), 'not_built': sorted(set(left) - built)}))
        return 0 if set(left) == built and len(built) == 2 * len(CASES) + len(FAULTS) else 1
    found = {name: json.loads((done / f'{name}.json').read_text()) for name in wanted if (done / f'{name}.json').exists()}
    missing = sorted(set(wanted) - set(found))
    summary = {'missing': missing, 'text': {}, 'lease_ms': {}}
    for name in CASES:
        sides = [found.get(f'{name}-{side}') for side in ('under', 'after')]
        if all(sides):
            summary['text'][name] = text_problem(name, *sides, gpu_run.EXPRESSIONS_STOPPED) or 'ok'
            summary['lease_ms'][name] = [side['lease_ms'] for side in sides]
    states = {name: ends for request in FAULTS for name, ends in found.get(request, {}).get('states', {}).items()}
    checked = {name: ends for name, ends in states.items() if 'quick' in ends}
    summary['checks'] = {name: {check: [ends[check]['ok'], ends[check]['seconds']] for check in ('quick', 'full')}
                         for name, ends in checked.items()}
    summary['fault_proofs'] = {name: {key: ends[key] for key in ('before', 'after', 'not made') if key in ends}
                               for name, ends in states.items() if set(ends) - {'quick', 'full'}}
    summary['full_check_failed_in'] = [name for name, ends in checked.items() if not ends['full']['ok']]
    summary['same_text'] = len(summary['text']) == len(CASES) and set(summary['text'].values()) == {'ok'}
    problem = fault_problem(states)
    summary['faults_caught'] = problem is None
    if problem:
        summary['faults_problem'] = problem
    (output / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 3 if missing else 0 if summary['same_text'] and summary['faults_caught'] else 1


def main(argv):
    if argv[:1] == ['--fault']:
        return fault(argv[1], int(argv[2]))
    if argv == ['--probe']:
        return probe()
    if argv[:1] == ['--inside']:
        return faults(argv[1])
    dry = argv[:1] == ['--dry']
    if len(argv) != 1 + dry:
        raise SystemExit(__doc__)
    return asyncio.run(send(Path(argv[-1]).resolve(), dry))


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
