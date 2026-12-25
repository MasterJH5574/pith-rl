"""judge.py: the checks that need the B200. They SEND JUDGE REQUESTS; RELEASE_DRY=1 builds every kernel and sends nothing (it stores no result).
  control     of one task or size: the control is correct and within 5% of its recorded time, and wrong/<name>.py is refused as incorrect, saying where
  case        a kernel of cases/ with a known answer on the GPU: correct, and not faster than it can be ("slower_than_ms")
  rehearsal   evaluate and run_kernel over the path of an episode: a good and a wrong kernel by each, a compile error, and a run on the task's data
A request without an answer (a busy judge, a lost connection) is sent again: no verdict was seen then."""
import asyncio, json, os, re, sys
from runtime import HERE, OUT, SETUP, STATE, finish, runtime
from resend import resend
from examples.tirx_agent.kcoral_evaluator import KcoralEvaluator, trusted_files
from examples.tirx_agent.task_registry import get_task

URL, DRY = os.environ['TIRX_KCORAL_URL'], os.environ.get('RELEASE_DRY') == '1'
GATE = re.compile(json.loads((HERE / 'groups.json').read_text())['gate-only']['paths'][0])
RUN, bad, shown = runtime(2), [], {}
control = lambda name: (SETUP / 'rl/controls' / f"{name.replace(':', '_')}.py").read_text()


async def grade(label, name, source, correct, near=None, slower_than=None):
    task, _, size = name.partition(':'); size = size or None
    files = trusted_files(task, size)[3]
    sent = [f for f in files if GATE.fullmatch(f'setup/tirx-b200/{f}')]
    assert not sent, f'the judge gets {sent}, which items.json says no judge result depends on'
    e = KcoralEvaluator(STATE / f'eval-{label}', url=URL, task=task, size=size, execution_runtime=RUN, image=RUN['tasks'][task]['source_image'])
    if DRY: e._measure = lambda source, stem, files, build, *_, **__: {'dry': sorted(build['artifacts'])}
    r = await resend(lambda: e(source, {'task_id': e.task_id}))
    failed = next((c for c in r.get('correctness_cases') or [] if not c.get('ok', True)), {})
    row = shown[label] = {k: r.get(k) for k in ('correct', 'failure_kind', 'latency_ms', 'service_lease_ms', 'case', 'dry')} | {'where': failed.get('where'), 'error': str(r.get('error') or '')[:400]}
    print(label, json.dumps(row), flush=True)
    if DRY: ok = bool(r.get('dry'))
    elif correct: ok = r.get('correct') is True and (near is None or abs(r['latency_ms'] / near - 1) <= .05) and (slower_than is None or r['latency_ms'] >= slower_than)
    else: ok = r.get('correct') is False and r.get('failure_kind') == 'correctness' and bool(row['where'])
    if not ok: bad.append(f"{label}: wanted {'correct' if correct else 'refused as incorrect'}{f', {near} ms +-5%' if near else ''}{f', at least {slower_than} ms' if slower_than else ''}, got {json.dumps(row)[:500]}")


async def run_kernel(task):
    from examples.tirx_agent import gpu_run, run_tool
    from examples.tirx_agent.enroot_environment import EnrootEnvironment
    async with EnrootEnvironment(RUN['tasks'][task]['source_image'], task=task, runtime=RUN, log_dir=OUT / 'run-kernel', memory='16g', workspace_size='4g', command_timeout=900) as env:
        await run_tool.seed(env)
        gpu = env if DRY else gpu_run.RunnerEnvironment(env, gpu_run.GpuRunner(URL, STATE / 'gpu-runs', task=task))
        files = {'good': control(task), 'wrong': (HERE / 'wrong' / f'{task}.py').read_text(), 'broken': control(task).replace('txl.ptx.add.f32(total, total, value)', 'txl.ptx.add.no_such_type(total, total, value)')}
        assert files['broken'] != files['good']
        for name, text in files.items():
            error = await gpu_run.write_back(env, f'/workspace/{name}.py', text.encode(), True); assert error is None, error
        for label, file, options, want in (('compile error', 'broken', '--task-case', lambda c, t: c not in (0, None) and 'no_such_type' in t), ('good', 'good', '--task-case', lambda c, t: c == 0 and ': MATCH' in t),
                                           ('good, timed', 'good', '--bench', lambda c, t: c == 0 and 'us per launch' in t and ': MATCH' in t), ('wrong', 'wrong', '--task-case', lambda c, t: 'MISMATCH' in t)):
            if DRY:
                r = await gpu.run(f'python {run_tool.PATH} /workspace/{file}.py --stage compile --out /tmp/c-{file}'); ok = (r['exit_code'] == 0) == (file != 'broken')
            else:
                for _ in range(6):
                    r = await gpu.run(f'python {run_tool.PATH} /workspace/{file}.py {options}'); ok = want(r['exit_code'], r['output'])
                    if ok or 'connection' not in r['output'].lower(): break
                    await asyncio.sleep(30)
            shown[f'run_kernel, {label}'] = r['output'][-300:]
            if not ok: bad.append(f"run_kernel, {label}: exit {r['exit_code']}, {r['output'][-400:]}")


async def main():
    part, only, warn = sys.argv[1], os.environ.get('RELEASE_ONLY'), []
    if part == 'control':
        task, _, size = only.partition(':'); wrong = HERE / 'wrong' / f"{only.replace(':', '_')}.py"
        entry = json.loads((SETUP / 'harness-calibration.json').read_text())['tasks'][get_task(task).shape(size or None).task_id]
        await grade('control', only, control(only), True, near=entry['control_ms'])
        if wrong.is_file(): await grade('wrong', only, wrong.read_text(), False)
        else: warn.append('no wrong kernel in wrong/: that the judge refuses one of this size is not shown')
    elif part == 'case':
        folder = HERE / 'cases' / only; e = json.loads((folder / 'expect.json').read_text())
        await grade('case', e['task'], (folder / 'kernel.py').read_text(), e['right'] == 'passes', slower_than=e.get('slower_than_ms'))
    else:
        assert part == 'rehearsal'; task = 'gemv_decode'
        await grade('evaluate, good', task, control(task), True); await grade('evaluate, wrong', task, (HERE / 'wrong' / f'{task}.py').read_text(), False)
        await run_kernel(task)
    if DRY: print('DRY', 'ok' if not bad else bad); (OUT / 'dry.json').write_text(json.dumps({'ok': not bad, 'why': bad, 'shown': shown}, default=str)); sys.exit(4 if not bad else 5)
    finish(not bad, ' | '.join(bad), warn, requests=shown)


asyncio.run(main())
