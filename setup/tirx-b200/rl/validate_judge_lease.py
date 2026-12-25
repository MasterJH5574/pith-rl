"""Compare the judge's lease changes before and after, on the real judge (operator diagnostic, not grading).

- ends (quick_exit): REQUESTS kcoral_python requests, each about 70 s under the lease. In each, pairs of processes run one
  after the other: one that ends normally or quickly after a sound launch, a launch that wrote past its buffer, a crashed
  launch or a launch that never ended, and at once the next one, which must find the memory free, compute correctly and time
  the kernel as after a normal end. A crashed or hung launch does not use the quick end; it is here for what follows it.
- quick_exit, helpers_later: the same run_kernel request with the switch off and on: the same text, and the lease of each.
- launch limit: scripts with many short launches, a launch that never ends, and timings with and without the limit.
- evaluations, only with --evaluate (it needs the build sandbox): correct and wrong kernels of three tasks, the two with
  the most to check among them, with quick_exit and parallel_check off and on: the same verdict, and the lease of each.
  90 evaluations.

usage: TIRX_KCORAL_URL=... TIRX_RL_RUNTIME=... validate_judge_lease.py [--evaluate] OUTPUT_DIR [REQUESTS]
REQUESTS: default 10. OUTPUT_DIR/ends-N.json is written per request, and one that is there is not sent again.
OUTPUT_DIR/summary.json has the result; exit status 0 when all is as required, 3 when only tries are missing, else 1.
"""
import asyncio
from collections import deque
import json
import os
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time

TRUSTED = os.environ.get('TIRX_TRUSTED', '/opt/trusted')
MARKS = Path(os.environ.get('TIRX_MARKS', '/work/.kcoral/tirx-marks'))
KERNEL = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def ends(X: txl.Tensor((256, 256), "float32"), Y: txl.Tensor((256, 256), "float32"), shift: "int64", wait: "int64"):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=256, block=256))
    v = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(v, X.ptr_to([txl.cta_id(), txl.thread_id()]))
    step = txl.local_scalar("int32", init=0)
    with txl.while_(step < 4096):
        txl.ptx.fma.rn.f32(v, v, txl.float32(0.5), txl.float32(1.0))
        txl.assign(step, step + 1)
    start = txl.local_scalar("int64", init=txl.cuda.mov_sreg(64, "globaltimer"))
    now = txl.local_scalar("int64", init=start)
    with txl.while_(now - start < wait):
        txl.assign(now, txl.cuda.mov_sreg(64, "globaltimer"))
    txl.ptx.st.global_.f32(Y.ptr_to([txl.cta_id() + shift, txl.thread_id()]), v)
'''
# {how the first process's launch goes: (rows its writes are shifted by, nanoseconds it waits, its exit code)}. 256 rows are
# the 256 KiB after Y, in the same mapped block; 2**34 rows are 16 TiB, which nothing maps.
STATES = {'sound': (0, 0, 0), 'out of bounds': (256, 0, 0), 'crash': (1 << 34, 0, 1), 'hang': (0, 1 << 62, 86)}
HOWS = ('normal', 'quick')
SECONDS = 60           # a request starts no pair after this; a run has 90 s
TRIES = 10             # of each state and end
FREE_MIB, TIMING, START = 64, .01, .1  # how far the next process may be from one after a normal end


def start(first, compiled, state='sound', how='normal'):
    """A process that has imported everything and waits for go."""
    shift, wait, _ = STATES[state]
    command = [f'{TRUSTED}/run_kernel.py'] if first else [__file__, '--next']
    return subprocess.Popen(
        [sys.executable, *command, '/work/ends.py', '--stage', 'run', '--wait-go', '--compiled', compiled, '--set', 'X=1', '--set',
         f'shift={shift}', '--set', f'wait={wait}', '--save', f'/tmp/{"first" if first else "next"}.npz', *([] if first else ['--bench'])],
        env={**os.environ, 'TIRX_LAUNCH_DEADLINE_SECONDS': '3', **({'TIRX_QUICK_EXIT': '1'} if how == 'quick' else {})},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)


def finish(process):
    """(exit code, output, {mark: seconds after go}, seconds after go of its end) once it has ended."""
    while 'ready' not in (line := process.stdout.readline()):
        if not line:
            raise RuntimeError(f'a process ended before go: {process.wait()}')
    known, go = len(marks()), time.monotonic()
    said = process.communicate('go\n', timeout=40)[0]
    ended = time.monotonic()
    return process.returncode, said, {name: round(at - go, 3) for name, at in marks()[known:]}, round(ended - go, 3)


def marks():
    lines = MARKS.read_text().splitlines() if MARKS.exists() else []
    return [(line.split()[0], float(line.split()[-1])) for line in lines]


def next_run(argv):
    """run_kernel's own GPU run, which also says what it finds: the free memory, its result and its samples."""
    sys.path.insert(0, TRUSTED)
    import run_kernel
    launch = run_kernel.gpu_stage

    def gpu_stage(*args):
        import torch
        free = torch.cuda.mem_get_info()[0] >> 20
        done = launch(*args)
        print(json.dumps({'free_mib': free, 'correct': bool((done[2]['Y'] == 2).all())}), flush=True)
        return done

    def bench(printer, executable, args, *_):
        from gpu_timing import samples_ms
        print(json.dumps({'samples_ms': [float(x) for x in samples_ms(executable, args, number=50)]}), flush=True)
    run_kernel.gpu_stage, run_kernel.bench = gpu_stage, bench
    return run_kernel.main(argv)


def inside(seed):
    """Pairs until the time is over, one line for each. The next two pairs import meanwhile."""
    begun = time.monotonic()
    Path('/work/ends.py').write_text(KERNEL)
    compiled = tempfile.mkdtemp()
    done = subprocess.run([sys.executable, f'{TRUSTED}/run_kernel.py', '/work/ends.py', '--stage', 'compile', '--out', compiled],
                          capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(done.stdout + done.stderr)
    shuffled, order, waiting = random.Random(seed), [], deque()
    try:
        while True:
            while len(waiting) < 3 and time.monotonic() - begun < SECONDS:
                if not order:
                    order = [(state, how) for state in STATES for how in HOWS]
                    shuffled.shuffle(order)
                state, how = order.pop()
                waiting.append((state, how, start(True, compiled, state, how), start(False, compiled)))
            if not waiting or time.monotonic() - begun > SECONDS:
                return 0
            state, how, first, following = waiting[0]
            code, _, at, seconds = finish(first)
            found = {'state': state, 'how': how, 'code': code, 'seconds': seconds,
                     'exit_seconds': round(seconds - at['printed'], 3) if 'printed' in at else None}
            code, said, at, seconds = finish(following)
            waiting.popleft()
            found['next'] = {'code': code, 'launched_seconds': at.get('launched'), 'seconds': seconds}
            for line in said.splitlines():
                if line.startswith('{'):
                    found['next'].update(json.loads(line))
            print(json.dumps(found), flush=True)
    finally:
        for *_, first, following in waiting:
            first.kill()
            following.kill()


def judged(tries):
    """({state: its figures}, the problems) of all tries."""
    figures, problems = {}, []
    for state, (_, _, code) in STATES.items():
        sides = {how: [one for one in tries if (one['state'], one['how']) == (state, how)] for how in HOWS}
        figures[state] = {'tries': [len(sides[how]) for how in HOWS]}
        if min(figures[state]['tries']) < TRIES:
            problems.append(f'{state}: too few tries')
        if other := sorted({one['code'] for one in tries if one['state'] == state} - {code}):
            problems.append(f'{state}: not made, exit codes {other}')
        whole = lambda one: (one['next']['code'] == 0 and one['next'].get('correct') is True and one['next'].get('samples_ms')
                             and one['next'].get('launched_seconds') is not None)
        if broken := [one for one in tries if one['state'] == state and not whole(one)]:
            problems.append(f'{state}: {len(broken)} next runs failed, the first: {json.dumps(broken[0])}')
        good = {how: [one for one in sides[how] if whole(one)] for how in HOWS}
        if not all(good.values()):
            continue
        for name, value in (('exit_seconds', lambda one: one['exit_seconds']), ('next_free_mib', lambda one: one['next']['free_mib']),
                            ('next_launched_seconds', lambda one: one['next']['launched_seconds']),
                            ('next_latency_ms', lambda one: median(one['next']['samples_ms']))):
            values = {how: [value(one) for one in good[how] if value(one) is not None] for how in HOWS}
            if all(values.values()):
                figures[state][name] = {how: [min(values[how]), median(values[how]), max(values[how])] for how in HOWS}
        normal, quick = (figures[state]['next_free_mib'][how] for how in HOWS)
        if quick[0] < normal[1] - FREE_MIB:
            problems.append(f'{state}: less memory free after a quick end')
        normal, quick = (figures[state]['next_launched_seconds'][how][1] for how in HOWS)
        if quick > normal + START:
            problems.append(f'{state}: the next run starts later after a quick end')
        normal, quick = (figures[state]['next_latency_ms'][how][1] for how in HOWS)
        if abs(quick / normal - 1) > TIMING:
            problems.append(f'{state}: the next run is timed {quick / normal - 1:+.2%} after a quick end')
    return figures, problems


async def runs(gpu_run, url, output, switch, tail, extra):
    """Five run_kernel requests with a switch off and five with it on, in turn: the text must be the same."""
    path, found = '/workspace/ends.py', {how: [] for how in ('off', 'on')}
    args = ['--set', 'X=1', '--set', 'shift=0', '--set', 'wait=0', *tail]
    for number in range(5):
        for how in found:
            runner = gpu_run.GpuRunner(url, output / 'requests' / f'run-{switch}-{how}-{number}', **{switch: how == 'on'})
            result, _ = await runner._run([path, *args], {path: KERNEL.encode(), **extra}, path, None,
                                          gpu_run.RUN_KERNEL.DEFAULT_SAVE)
            text = '\n'.join(line for line in result['output'].splitlines() if not line.startswith('bench:'))
            found[how].append({'text': text, 'code': result['exit_code'], 'lease_ms': lease(runner)})
    same = len({(one['text'], one['code']) for how in found for one in found[how]}) == 1 and found['on'][0]['code'] == 0
    return {how: [one['lease_ms'] for one in found[how]] for how in found}, [] if same else [f'{switch}: {found}']


def lease(runner):
    records = [json.loads(one.read_text()) for one in runner.directory.glob('gpu-run-*.json')]
    return (records[-1].get('service') or {}).get('lease_held_ms') if records else None


async def script(gpu_run, url, directory, arguments, **options):
    """(the runner, the result) of this file in a kcoral_python request."""
    from probe_gpu_run import fake_workspace
    with tempfile.TemporaryDirectory() as temporary:
        workspace = fake_workspace(Path(temporary) / 'workspace')
        shutil.copyfile(__file__, workspace.root / 'lease_test.py')
        runner = gpu_run.GpuRunner(url, directory, **options)
        env = gpu_run.RunnerEnvironment(workspace, runner)
        return runner, await env.run('python /workspace/.tirx/kcoral_python.py --send /workspace/lease_test.py -- lease_test.py '
                                     + arguments)


def launches(kind):
    """On the judge, in a script of the model: launches of the kernel."""
    sys.path.insert(0, TRUSTED)
    import torch
    import tvm_tirx as tvm
    import tvm_tirx.tirx  # noqa: F401
    from gpu_timing import samples_ms
    from run_kernel import load
    Path('/work/ends.py').write_text(KERNEL)
    function = load('/work/ends.py', None)[1]
    kernel = tvm.compile(tvm.IRModule({'main': function}), target=tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'}))
    x, y = torch.ones(256, 256, device='cuda'), torch.zeros(256, 256, device='cuda')
    if kind == 'many':  # 13 s of launches of 5 ms, queued without a wait
        for _ in range(2600):
            kernel(x, y, 0, 5_000_000)
        torch.cuda.synchronize()
        print('all ended', bool((y == 2).all()), flush=True)
    elif kind == 'hung':
        print('before', flush=True)
        kernel(x, y, 0, 1 << 62)
        torch.cuda.synchronize()
    else:
        begun = time.monotonic()
        for _ in range(1000):
            kernel(x, y, 0, 0)
        torch.cuda.synchronize()
        whole = (time.monotonic() - begun) * 1e3
        print(json.dumps({'us_per_launch': whole, 'samples_ms': float(median(samples_ms(kernel, [x, y, 0, 0], number=200)))}),
              flush=True)
    return 0


async def limits(gpu_run, url, output):
    """The launch limit in a script: 13 s of short launches are not stopped, one that never ends is, and the kernel is timed
    as without the limit."""
    told = 'one kernel launch in it had run on the GPU for 10 s, the full time limit of one launch.'
    found, problems, times = {}, [], {how: [] for how in ('off', 'on')}
    for kind, expected in (('many', lambda r: r['exit_code'] == 0 and 'all ended True' in r['output']),
                           ('hung', lambda r: r['exit_code'] == 124 and 'before\n' in r['output'] and told in r['output'])):
        runner, result = await script(gpu_run, url, output / 'requests' / f'script-{kind}', f'--launches {kind}')
        found[kind] = {'exit_code': result['exit_code'], 'lease_ms': lease(runner)}
        if not expected(result):
            problems.append(f'launch limit, {kind}: {result}')
    for number in range(5):
        for how in times:
            _, result = await script(gpu_run, url, output / 'requests' / f'script-timed-{how}-{number}', '--launches timed',
                                     launch_deadline=how == 'on')
            times[how] += [json.loads(line) for line in result['output'].splitlines() if line.startswith('{"us_per')]
    if min(map(len, times.values())) < 5:
        problems.append(f'launch limit: a timed script failed: {times}')
    else:
        off, on = (median(one['samples_ms'] for one in times[how]) for how in ('off', 'on'))
        if abs(on / off - 1) > TIMING:
            problems.append(f'launch limit: a script times the kernel {on / off - 1:+.2%}')
    return {**found, 'timed': times}, problems


def evaluated():
    """{name: (task, kernel source, the case it fails or None)} of the evaluations. The last kernel of the two tasks with
    large buffers (162 and 144 MiB for a case, all kept at once by parallel_check) is wrong in one case and never ends in
    a later one, which it tells by its inputs: the verdict must be that of the wrong case."""
    controls = Path(__file__).parent / 'controls'

    def changed(task, *changes):
        source = (controls / f'{task}.py').read_text()
        for old, new in changes:
            if source.count(old) != 1:
                raise ValueError(f'{task}: the control kernel has changed: {old}')
            source = source.replace(old, new)
        return source
    end = '    txl.ptx.ld.global_.s32(end, OFFSETS.ptr_to([B]))\n'
    length = '    txl.ptx.ld.global_.s32(n, KV_LEN.ptr_to([b]))\n'
    return {
        'silu_and_mul, correct': ('silu_and_mul', changed('silu_and_mul'), None),
        'silu_and_mul, wrong': ('silu_and_mul', changed('silu_and_mul', ('txl.float32(1.0)', 'txl.float32(1.5)')), 'random_0.125'),
        'rope_kv_append, correct': ('rope_kv_append', changed('rope_kv_append'), None),
        # B new tokens in all: one row too far. One: loops as long as the input says so.
        'rope_kv_append, wrong then hung': ('rope_kv_append', changed(
            'rope_kv_append', (end, end + '    with txl.while_(end == 1):\n    ' + end),
            ('row = position % PAGE', 'row = (position + txl.Select(end == B, 1, 0)) % PAGE')), 'decode_step'),
        'paged_gqa_decode, correct': ('paged_gqa_decode', changed('paged_gqa_decode'), None),
        # A first sequence of 256 positions: twice the value, and with a zero query it loops.
        'paged_gqa_decode, wrong then hung': ('paged_gqa_decode', changed(
            'paged_gqa_decode', (length, length + '''    first = txl.local_scalar("int32")
    query = txl.local_scalar("uint32")
    txl.ptx.ld.global_.s32(first, KV_LEN.ptr_to([0]))
    txl.ptx.ld.global_.b32(query, Q.ptr_to([0, 0, 0]))
    with txl.if_(query == 0), txl.then_():
        with txl.while_(first == 256):
            txl.ptx.ld.global_.s32(first, KV_LEN.ptr_to([0]))
'''), ('out[0] / denom)', 'txl.Select(first == 256, 2.0, 1.0) * out[0] / denom)')), 'length_extremes')}


async def evaluations(url, output):
    """Each kernel, evaluated with each switch off and on: the same report but for its times."""
    from examples.tirx_agent.kcoral_evaluator import KcoralEvaluator
    sides = {'off': {}, 'quick_exit': {'quick_exit': True}, 'parallel_check': {'parallel_check': True}}
    found, problems = {}, []
    for name, (task, source, fails) in evaluated().items():
        found[name] = {side: [] for side in sides}
        for number in range(5):
            for side, options in sides.items():
                directory = output / 'requests' / f'evaluation-{name.replace(", ", "-").replace(" ", "-")}-{side}-{number}'
                evaluator = KcoralEvaluator(directory, url=url, task=task, **options)
                report = await evaluator(source, {'task_id': evaluator.task_id})
                service = [json.loads(one.read_text()) for one in sorted(directory.rglob('*.service.json'))]
                same = {key: report.get(key) for key in ('correct', 'failure_kind', 'case')}
                same['cases'] = [(one.get('case'), one.get('ok')) for one in report.get('correctness_cases') or []]
                found[name][side].append({
                    'report': same, 'latency_ms': report.get('latency_ms'),
                    'lease_ms': service and (service[-1].get('result') or {}).get('lease_held_ms'),
                    'memory_pressure': ((report.get('worker_steps') or {}).get('measure') or {}).get('memory_pressure')})
        reports = [one['report'] for side in sides for one in found[name][side]]
        expected = (True, None, None) if fails is None else (False, 'correctness', fails)
        if any(one != reports[0] for one in reports) or tuple(reports[0][key] for key in ('correct', 'failure_kind', 'case')) != expected:
            problems.append(f'evaluations, {name}: the reports differ or are not as expected: {found[name]}')
        elif fails is None:
            times = {side: median(one['latency_ms'] for one in found[name][side]) for side in sides}
            problems += [f'evaluations, {name}: {side} times the kernel {times[side] / times["off"] - 1:+.2%}' for side in sides
                         if abs(times[side] / times['off'] - 1) > TIMING]
    return {name: {side: {key: [one[key] for one in tries] for key in ('lease_ms', 'latency_ms', 'memory_pressure')}
                   for side, tries in by.items()} for name, by in found.items()}, problems


async def send(output, requests, evaluate):
    sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]
    from examples.tirx_agent import gpu_run
    url, tries = os.environ['TIRX_KCORAL_URL'], []
    output.mkdir(parents=True, exist_ok=True)
    for number in range(requests):
        path = output / f'ends-{number}.json'
        if not path.exists():
            _, result = await script(gpu_run, url, output / 'requests' / f'ends-{number}', f'--inside {number}')
            lines = [json.loads(line) for line in result['output'].splitlines() if line.startswith('{"state"')]
            print(f'ends-{number}: {len(lines)} tries' + ('' if lines else ': ' + result['output'][-1500:]), flush=True)
            if not lines:
                continue
            path.write_text(json.dumps(lines, indent=1))
        tries += json.loads(path.read_text())
    figures, problems = judged(tries)
    summary = {'ends': figures}
    helper = {'/workspace/ref.py': b'import numpy as np\n\n\ndef twice(x):\n    return np.full_like(x, 2)\n'}
    for switch, tail, extra in (('quick_exit', ['--bench'], {}), ('helpers_later', ['--expect', 'Y=ref.twice(X)'], helper)):
        summary[switch], more = await runs(gpu_run, url, output, switch, tail, extra)
        problems += more
    summary['launch_limit'], more = await limits(gpu_run, url, output)
    problems += more
    if evaluate:
        summary['evaluations'], more = await evaluations(url, output)
        problems += more
    summary['problems'] = problems
    (output / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if not problems else 3 if all(one.endswith('too few tries') for one in problems) else 1


def main(argv):
    if argv[:1] == ['--next']:
        return next_run(argv[1:])
    if argv[:1] == ['--inside']:
        return inside(int(argv[1]))
    if argv[:1] == ['--launches']:
        return launches(argv[1])
    evaluate = argv[:1] == ['--evaluate']
    argv = argv[evaluate:]
    if len(argv) not in (1, 2):
        raise SystemExit(__doc__)
    return asyncio.run(send(Path(argv[0]).resolve(), int(argv[1]) if len(argv) == 2 else 10, evaluate))


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
