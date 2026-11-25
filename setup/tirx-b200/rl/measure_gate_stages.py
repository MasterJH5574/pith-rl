"""Operator-only: the cost of each CPU check stage on given candidate sources.

For every kernel, one fresh sandbox of the executor's image (the production Enroot worker and
environment, the image's prebuilt NumSim cache) runs the checks in separate processes, in order:
dump, synccheck, racecheck, numsim (harness_check.check, the model's probe stages) and, with
--gate, the production gate (cpu_gate.preflight: synccheck then racecheck in one process). Per
stage it records the wall time, the user/system CPU time and the peak RSS of the stage process
and its reaped children (os.wait4), the verdict, and the time of each NumSim phase inside the
check (frontend emission, Cargo build of the generated program, engine execution). The dump
stage also records the size of the emitted CUDA. Nothing is graded; verdicts are only read.

The worker runs directly in this Slurm step (no nested sandbox step), so the step's memory
cgroup is the sandbox's memory limit and its first --cpus CPUs are the sandbox's CPUs. Run one
instance per step:
  srun ... --cpus-per-task=5 --mem=96G ... <controller python> measure_gate_stages.py \
      <executor.json> <output_dir> <task> <kernel.py>... [--stage-timeout 2400] [--gate]
Each kernel's result is one line of <output_dir>/results.jsonl.
"""
import argparse
import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from examples.tirx_agent import enroot_environment  # noqa: E402
from examples.tirx_agent.enroot_worker import step_memory_limit  # noqa: E402
from examples.tirx_agent.kcoral_evaluator import default_image  # noqa: E402

# Runs inside the sandbox: one child process per stage, timed and measured with wait4.
PARENT = r'''
import json, os, signal, subprocess, sys, threading, time
stages, limit = sys.argv[1].split(','), float(sys.argv[2])
out = {}
for stage in stages:
    started = time.time()
    with open(f'/workspace/{stage}.out', 'wb') as so, open(f'/workspace/{stage}.err', 'wb') as se:
        proc = subprocess.Popen([sys.executable, '/workspace/stage_child.py', stage], stdout=so, stderr=se)
    expired = []
    timer = threading.Timer(limit, lambda: (expired.append(1), proc.kill()))
    timer.start()
    _, status, usage = os.wait4(proc.pid, 0)
    timer.cancel()
    proc.returncode = 0
    row = {'wall_s': round(time.time() - started, 2), 'user_s': round(usage.ru_utime, 2),
           'sys_s': round(usage.ru_stime, 2), 'maxrss_mb': round(usage.ru_maxrss / 1024, 1),
           'exit': os.waitstatus_to_exitcode(status), 'killed_by_timeout': bool(expired)}
    try:
        row.update(json.loads(open(f'/workspace/{stage}.out').read()))
    except Exception:
        tail = open(f'/workspace/{stage}.err', 'rb').read()[-600:].decode(errors='replace')
        row['stderr_tail'] = tail
    if stage == 'dump':
        for ext in ('cuda', 'ptx'):
            p = f'/workspace/kernel.{ext}'
            if os.path.exists(p):
                data = open(p, 'rb').read()
                row[ext + '_bytes'], row[ext + '_lines'] = len(data), data.count(b'\n')
    out[stage] = row
print(json.dumps(out, separators=(',', ':')))
'''

CHILD = r'''
import json, resource, sys, time
sys.path.insert(0, '/opt')
stage = sys.argv[1]
phases = []
def hook(owner, name, label, measure=None):
    original = getattr(owner, name)
    def wrapped(*args, **kwargs):
        started, cpu = time.time(), time.process_time()
        value = None
        try:
            value = original(*args, **kwargs)
            return value
        finally:
            row = {'phase': label, 'wall_s': round(time.time() - started, 2),
                   'cpu_s': round(time.process_time() - cpu, 2),
                   'self_maxrss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                   'children_maxrss_mb': round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1)}
            if measure and value is not None:
                try:
                    row.update(measure(value))
                except Exception as error:
                    row['measure_error'] = repr(error)[:200]
            phases.append(row)
    setattr(owner, name, wrapped)
def rust_size(value):
    template = value[1]
    text = template if isinstance(template, (str, bytes)) else str(template)
    return {'rust_bytes': len(text), 'rust_lines': text.count('\n' if isinstance(text, str) else b'\n')}
import tirx_harness.numsim as numsim
from tirx_harness.numsim import api
from tirx_harness.numsim.transpiler import build, compile_cache
hook(compile_cache, 'compile_module_cached', 'emit', rust_size)
hook(build, 'build_artifact', 'cargo_build')
for name in ('run_racecheck_phase', 'run_synccheck_phase', 'run'):
    if hasattr(api.Engine, name):
        hook(api.Engine, name, 'execute')
path = '/workspace/kernel.py'
if stage == 'gate':
    import cpu_gate
    checks = cpu_gate.preflight(__import__('pathlib').Path(path))
else:
    import harness_check
    checks = {stage: harness_check.check(path, stage)}
summary = {}
for name, item in checks.items():
    report = item.get('report', {}) if isinstance(item.get('report'), dict) else {}
    findings = report.get('findings')
    summary[name] = {'status': item.get('status'), 'failure_kind': item.get('failure_kind'),
                     'verdict': report.get('verdict'), 'ok': report.get('ok'),
                     'findings': len(findings) if isinstance(findings, list) else None,
                     'error': (item.get('error') or '')[-300:] or None}
print(json.dumps({'checks': summary, 'phases': phases}, separators=(',', ':')))
'''


def sandbox_command(source, stages, stage_timeout):
    files = {'kernel.py': source, 'stage_parent.py': PARENT, 'stage_child.py': CHILD}
    writes = ''.join(f"echo {base64.b64encode(text.encode()).decode()} | base64 -d > /workspace/{name}\n"
                     for name, text in files.items())
    return writes + f'python3 /workspace/stage_parent.py {",".join(stages)} {stage_timeout}\n'


def direct(original):
    """Start the worker in this step: drop srun and its options (the worker refuses an unbounded step)."""
    async def start(*cmd, **kwargs):
        if cmd and cmd[0] == 'srun':
            cmd = cmd[cmd.index('unshare'):]
        return await original(*cmd, **kwargs)
    return start


async def measure(runtime, task, kernel, stages, stage_timeout, memory, output):
    source = Path(kernel).read_text()
    digest = hashlib.sha256(source.encode()).hexdigest()
    timeout = len(stages) * (stage_timeout + 30) + 120
    env = enroot_environment.EnrootEnvironment(
        default_image(runtime, task), task=task, runtime=runtime,
        log_dir=output / f'sandbox-{digest[:12]}', memory=str(memory), workspace_size='4g',
        command_timeout=timeout)
    started = time.time()
    async with env:
        result = await env.request('run', command=sandbox_command(source, stages, stage_timeout))
    stdout = result['stdout'].decode(errors='replace')
    row = {'kernel': str(kernel), 'sha256': digest, 'source_bytes': len(source.encode()),
           'host': socket.gethostname(), 'memory_limit_gb': round(memory / 1024**3, 1),
           'sandbox_cpus': runtime.get('sandbox_cpus'), 'runtime_id': runtime.get('runtime_id'),
           'numsim_prebuilt': (env.ready or {}).get('numsim_prebuilt'), 'exit_code': result.get('exit_code'),
           'timed_out': result.get('timed_out'), 'total_s': round(time.time() - started, 1)}
    try:
        row['stages'] = json.loads(stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        row['stdout_tail'] = stdout[-2000:]
        row['stderr_tail'] = str(result.get('stderr', ''))[-2000:]
    return row


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('executor')
    parser.add_argument('output')
    parser.add_argument('task')
    parser.add_argument('kernels', nargs='+')
    parser.add_argument('--stages', default='dump,synccheck,racecheck,numsim')
    parser.add_argument('--gate', action='store_true', help='also run the production gate process')
    parser.add_argument('--stage-timeout', type=int, default=2400)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = json.loads(Path(args.executor).read_text())
    if args.task not in runtime['tasks']:
        raise SystemExit(f'The executor does not list {args.task}')
    job = f"{os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}"
    runtime |= {'runtime_id': runtime.get('runtime_id', '?'), 'validated': True, 'backend': 'enroot',
                'state_directory': f'/tmp/pith-rl-gate-stages-{job}', 'python': sys.executable}
    enroot_environment.asyncio.create_subprocess_exec = direct(asyncio.create_subprocess_exec)
    memory = step_memory_limit()
    stages = args.stages.split(',') + (['gate'] if args.gate else [])
    with (output / 'results.jsonl').open('a') as results:
        for kernel in args.kernels:
            row = await measure(runtime, args.task, kernel, stages, args.stage_timeout, memory, output)
            row |= {'task': args.task, 'step': job}
            results.write(json.dumps(row) + '\n')
            results.flush()
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
