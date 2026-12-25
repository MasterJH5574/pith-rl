"""image_tests.py PART: what needs the image. A test that is skipped fails the part: it is here because it is skipped everywhere else.
  gate | data   tests of the gate's own modules, in a sandbox with this checkout's gate files mounted
  repo          tests of examples/tirx_agent that need the image's TIRx, NVRTC or C compiler
  contract      the source contract's lists against the installed libraries
  isolation | concurrency   rl/validate_enroot_worker.py, and rl/validate_factory_concurrency.py: four cold checkers side by side
  tools         rl/smoke_run_kernel.py: the kernel runner and the profilers' tools as an episode has them, nothing sent to the judge
  knowledge-base   rl/check_knowledge_base.py: every task's sandbox sees the pinned files"""
import asyncio, base64, io, json, os, re, subprocess, sys, tarfile
from pathlib import Path
from runtime import OUT, REPO, ROOTFS, SETUP, STATE, finish, runtime

GATE = ['test_cta_classes', 'test_cta_eval', 'test_cta_zero_loads', 'test_cta_carry', 'test_cta_shift', 'test_checker_diagnostics', 'test_rc0']
DATA = ['test_control_inputs', 'test_data_dependence', 'test_same_value_writes']
AGENT = ['test_precompile', 'test_cpu_gate.FreshGateProcessTests', 'test_run_tool.LaunchShimTest', 'test_b200.MeasureLauncherTests.test_real_runtime_imports_leave_the_gpu_untouched']
CONTRACT = ['test_contract_denylist']
CHUNK, UPLOAD = 11_000, 1_800_000  # characters of one answer, and of one request


def gate_files():
    """The tests, and what they read that is no gate file; the gate's modules are the mounted ones in /opt."""
    yield from ((p, p.name) for p in SETUP.glob('test_*.py'))
    yield from ((SETUP / n, n) for n in ('run_kernel.py', 'tool_launcher.py', 'gpu_timing.py', 'oracle_common.py'))
    yield from ((p, str(p.relative_to(SETUP))) for pattern in ('*_reference.py', '*_oracle.py', 'tasks/*.json') for p in SETUP.glob(pattern))


def agent_files(names):
    """A copy of the checkout without other tests, rows, the release check and generated files."""
    modules, agent = {n.split('.')[0] for n in names}, REPO / 'examples/tirx_agent'
    yield from ((p, str(p.relative_to(REPO))) for p in [REPO / 'examples/__init__.py', *agent.glob('*.py')] if p.is_file() and (not p.name.startswith('test_') or p.stem in modules))
    for folder, pattern in ((agent / 'testdata', '**/*'), (SETUP, '*.py'), (SETUP, '*.json'), (SETUP / 'tasks', '*.json'), (SETUP / 'start-kernels', '**/*'), (SETUP / 'upstream', '**/*'), (SETUP / 'kcoral_tools', '**/*'),
                            (SETUP / 'rl/controls', '*'), (SETUP / 'rl', 'host_leaves.py'), (SETUP / 'rl', '*.json'), (SETUP / 'prompts', '*'), (SETUP / 'docs', '*'), (SETUP / 'baselines', '*'), (SETUP / 'truth', '*')):
        yield from ((p, str(p.relative_to(REPO))) for p in folder.glob(pattern) if p.is_file() and '__pycache__' not in p.parts)


def contract_files():
    """What the deny list's tests read."""
    setup = [SETUP / n for n in ('exploration_contract.py', 'factory_contract.py', 'harness_check.py', 'checker_compat.py', 'check_record.py', 'task_worker.py', 'rl/host_leaves.py')]
    yield from ((p, str(p.relative_to(REPO))) for p in [REPO / 'examples/__init__.py', *(REPO / 'examples/tirx_agent' / f'{n}.py' for n in CONTRACT), *setup] if p.is_file())


async def tests(files, names, path):
    from examples.tirx_agent.enroot_environment import EnrootEnvironment
    run = runtime(); buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz') as tar:
        for source, name in sorted(set(files)): tar.add(source, arcname=name)
    payload = base64.b64encode(buf.getvalue()).decode()
    async with EnrootEnvironment(run['tasks']['gemm']['source_image'], task='gemm', runtime=run, log_dir=OUT / 'sandbox', memory='16g', workspace_size='8g', command_timeout=3600) as env:
        for i in range(0, len(payload), UPLOAD): await env.request('run', command='cat >> /workspace/t.b64', source=payload[i:i + UPLOAD])
        r = await env.request('run', source='', command='mkdir -p /workspace/cargo /workspace/t && cp -r /opt/cargo/registry /workspace/cargo/ && base64 -d /workspace/t.b64 | tar -xJf - -C /workspace/t && cd /workspace/t && '
                              f'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={path} TIRX_TASK=gemm python -m unittest -v {" ".join(names)} > /workspace/unittest.txt 2>&1')
        log = b''
        for i in range(600):
            piece = await env.run(f'dd if=/workspace/unittest.txt bs={CHUNK} skip={i} count=1 2>/dev/null | base64 -w0')
            data = base64.b64decode(piece['output'].strip() or ''); log += data
            if len(data) < CHUNK: break
    text = log.decode(errors='replace'); (OUT / 'unittest.txt').write_text(text)
    skipped, failed = re.findall(r'\.\.\. skipped (.*)', text), [l[:200] for l in text.splitlines() if l.startswith(('ERROR: ', 'FAIL: '))]
    ran = int((re.search(r'^Ran (\d+)', text, re.M) or [0, 0])[1]); ok = r.get('exit_code') == 0 and not r.get('timed_out') and ran and not skipped
    finish(ok, f"exit {r.get('exit_code')}, timed out {r.get('timed_out')}, {ran} tests, skipped {skipped[:3]}, failed {failed[:6]} {'' if failed else text[-400:]}", tests=ran)


def script(name, *args, **env):
    """One of the checkout's own validation scripts, with an executor file of this check."""
    executor = STATE / 'executor.json'; executor.write_text(json.dumps(runtime()))
    r = subprocess.run([sys.executable, str(SETUP / 'rl' / name), *[{'EXECUTOR': str(executor), 'OUT': str(OUT / 'script'), 'ROOTFS': ROOTFS}.get(a, a) for a in args]],
                       env={**os.environ, 'TIRX_VALIDATED_EXECUTOR': str(executor), 'TIRX_VALIDATION_ROOTFS': ROOTFS, 'SMOKE_ROOTFS': ROOTFS, **env}, cwd=REPO, capture_output=True, text=True)
    print(r.stdout, r.stderr); lines = r.stdout.splitlines()
    finish(r.returncode == 0, f'{name} exit {r.returncode}: ' + ' | '.join([l for l in lines if l.startswith(('FAIL', 'failed'))][:8] or (r.stdout + r.stderr).splitlines()[-4:]), lines=len(lines))


if __name__ == '__main__':
    part = sys.argv[1]
    if part in ('gate', 'data'): asyncio.run(tests(gate_files(), {'gate': GATE, 'data': DATA}[part], '/workspace/t:/opt'))
    names = {'repo': AGENT, 'contract': CONTRACT}.get(part)
    if names: asyncio.run(tests(contract_files() if part == 'contract' else agent_files(names), ['examples.tirx_agent.' + n for n in names], '/workspace/t'))
    if part == 'isolation': script('validate_enroot_worker.py', '--rootfs', 'ROOTFS', '--output', 'OUT', '--adapter', '--cpus', '4')
    if part == 'concurrency': script('validate_factory_concurrency.py', 'OUT')
    if part == 'knowledge-base': script('check_knowledge_base.py', 'EXECUTOR', 'OUT')
    if part == 'tools':
        (STATE / 'rl').mkdir(); fixtures = json.loads(Path(os.environ['RELEASE_SITE']).read_text())['profiler_reports']
        script('smoke_run_kernel.py', 'EXECUTOR', 'OUT', SMOKE_GPU='0', SMOKE_NSIGHT='1', SMOKE_FIXTURES=fixtures, TIRX_KCORAL_URL='http://127.0.0.1:1', TIRX_RL_RUNTIME=str(STATE / 'rl'))
    sys.exit(f'no part {part}')
