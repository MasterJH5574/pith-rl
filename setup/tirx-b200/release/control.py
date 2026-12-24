"""control.py: a task's (or one of its sizes') own kernel through rl/validate_tirx_runtime.py: its checks, the mounted files, guide and masks, the CPU gate and
the judge's build, in its own sandbox; the gate must end inside its time. Then NumSim: the control matches the case that a model can run, and wrong/<name>.py, when
there is one, does not.
control.py faults: the kernels with planted faults of the same script, each refused for its own fault; the correct ones beside them pass."""
import asyncio, json, os, sys, time
from runtime import HERE, OUT, ROOTFS, finish, runtime
import validate_tirx_runtime as v
from examples.tirx_agent.environment import SandboxInfrastructureError
from examples.tirx_agent.enroot_environment import EnrootEnvironment
from examples.tirx_agent.task_registry import BASE, CPU_GATE_SECONDS

os.environ.update(TIRX_VALIDATION_SANDBOX_CPUS='4', TIRX_VALIDATION_GATE_CPUS='4')
FAULTS = {'safe-shared', 'equal-writes', 'wrong-numerics', *v.FAULTS}
seconds = {}


class Timed(EnrootEnvironment):
    async def request(self, kind, **data):
        began = time.monotonic()
        try: return await super().request(kind, **data)
        finally: seconds[kind] = round(time.monotonic() - began, 1)


async def validate(wanted):
    """v.main() with only the wanted checks; every other one is closed without running. Returns results.json's controls."""
    whole = v.side_by_side

    async def some(checks, count):
        named = {c.cr_frame.f_locals['name']: c for c in checks}
        assert wanted <= named.keys(), wanted - named.keys()
        for name, c in named.items():
            if name not in wanted: c.close()
        await whole([c for name, c in named.items() if name in wanted], int(os.environ['RELEASE_LANES']))
    v.side_by_side, v.EnrootEnvironment = some, Timed
    sys.argv[1:] = ['--rootfs', ROOTFS, '--output', str(OUT / 'validation')]
    await v.main()
    done = json.loads((OUT / 'validation/results.json').read_text())
    assert done['passed'] and set(done['controls']) == wanted, set(done['controls'])
    return done['controls']


async def numsim(task, size, source):
    async with EnrootEnvironment(runtime()['tasks'][task]['source_image'], task=task, runtime=runtime(), shape=size, log_dir=OUT / 'numsim', memory='16g', workspace_size='2g', command_timeout=CPU_GATE_SECONDS) as env:
        await env.request('run', command='mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/ && cat > /workspace/kernel.py', source=source)
        r = await env.run('python /opt/harness_check.py numsim /workspace/kernel.py 2> /workspace/check.stderr; s=$?; [ $s -le 1 ] || cat /workspace/check.stderr; exit $s')
    if r['timed_out'] or r['truncated'] or r['exit_code'] not in (0, 1): return f'no answer: {str(r)[-400:]}'
    report = json.loads(r['output'])
    return 'passed' if report['status'] == 'passed' else report['failure_kind']


async def main():
    if sys.argv[1:] == ['faults']:
        done = await validate(FAULTS); return finish(True, kernels=sorted(done))
    task, _, size = os.environ['RELEASE_ONLY'].partition(':'); size = size or None; name = f'{task}_{size}' if size else task
    source = (BASE / 'rl/controls' / f'{name}.py').read_text()
    done = await validate({name}); took = seconds['cpu_gate']; bad = []
    if took >= CPU_GATE_SECONDS: bad.append(f'the gate of the control took {took} s of {CPU_GATE_SECONDS}')
    got = {'control': await numsim(task, size, source)}; wrong = HERE / 'wrong' / f'{name}.py'
    if got['control'] != 'passed': bad.append(f"NumSim of the control on the case a model runs: {got['control']}")
    if wrong.is_file():
        got['wrong'] = await numsim(task, size, wrong.read_text())
        if got['wrong'] != 'numerical_mismatch': bad.append(f"NumSim of the wrong kernel: {got['wrong']}")
    finish(not bad, '; '.join(bad), [f'the gate of the control took {took} s, more than half of the {CPU_GATE_SECONDS} it has'] if took > CPU_GATE_SECONDS / 2 else [],
           gate_seconds=took, build_seconds=done[name]['reports']['judge_prepare']['wall_seconds'], numsim=got)


try: asyncio.run(main())
except SandboxInfrastructureError as error: finish(False, f'no answer: {error}', broke=True)
except Exception as error: finish(False, f'{type(error).__name__}: {error}')  # validate_tirx_runtime.py raises what it refuses
