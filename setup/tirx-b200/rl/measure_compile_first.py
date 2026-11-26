"""Operator-only: what compiling first would cost and find, on recorded candidate sources.

For each kernel, one fresh sandbox of the executor's image (the production Enroot worker, as the
CPU gate gets it) runs, in order:
  1. `harness_check.py dump` (source contract, trace, CUDA codegen and PTX), in its own process,
     timed by wait4, with the in-process time of check(path, 'dump') after the imports split out;
  2. unless --no-gate, the production gate request (`cpu_gate`: synccheck then racecheck, and the
     dump diagnostic when a checker is unsupported), timed from the gate's own marks.
Nothing is graded and no result goes anywhere but the output directory.

The worker runs directly in this Slurm step (no nested sandbox step):
  srun ... --cpus-per-task=5 --mem=40G ... <controller python> measure_compile_first.py \
      <executor.json> <output_dir> <list.tsv> [--no-gate-for <sha>,...]
<list.tsv> holds `task<TAB>kernel.py` lines. Each kernel gives one line of <output_dir>/results.jsonl;
kernels already in it are skipped, so a lane can be restarted.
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
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
from examples.tirx_agent import enroot_environment  # noqa: E402
from examples.tirx_agent.checked_evaluator import CPU_GATE_MEMORY, split_gate_timing  # noqa: E402
from examples.tirx_agent.kcoral_evaluator import default_image  # noqa: E402
from measure_gate_stages import direct  # noqa: E402

# Runs the dump child with a hard limit and reports wait4's wall, CPU and peak RSS with its result.
WRAP = r'''
import json, os, subprocess, sys, threading, time
started = time.time()
proc = subprocess.Popen([sys.executable, '/workspace/dump_child.py'], stdout=open('/workspace/dump.out', 'wb'),
                        stderr=open('/workspace/dump.err', 'wb'))
expired = []
timer = threading.Timer(float(sys.argv[1]), lambda: (expired.append(1), proc.kill()))
timer.start()
_, status, usage = os.wait4(proc.pid, 0)
timer.cancel()
row = {'wall_s': round(time.time() - started, 2), 'user_s': round(usage.ru_utime, 2), 'sys_s': round(usage.ru_stime, 2),
       'maxrss_mb': round(usage.ru_maxrss / 1024, 1), 'exit': os.waitstatus_to_exitcode(status),
       'killed_by_timeout': bool(expired)}
try:
    row.update(json.loads(open('/workspace/dump.out').read()))
except Exception:
    row['stderr_tail'] = open('/workspace/dump.err', 'rb').read()[-1500:].decode(errors='replace')
for ext in ('cuda', 'ptx'):
    path = f'/workspace/kernel.{ext}'
    if os.path.exists(path):
        row[ext + '_bytes'] = os.path.getsize(path)
        os.remove(path)
print(json.dumps(row, separators=(',', ':')))
'''

CHILD = r'''
import json, sys, time
started = time.time()
sys.path.insert(0, '/opt')
import harness_check
import tvm_tirx, tvm_tirx.tirx, tirx_harness
from tirx_harness.dump_kernel import dump_module
imported = time.time()
result = harness_check.check('/workspace/kernel.py', 'dump')
done = time.time()
report = result.get('report') if isinstance(result.get('report'), dict) else {}
error = result.get('error') or ''
if not error and report.get('errors'):
    error = '\n'.join(map(str, report['errors']))
print(json.dumps({'import_s': round(imported - started, 2), 'dump_s': round(done - imported, 2),
                  'status': result.get('status'), 'stage': result.get('stage'),
                  'failure_kind': result.get('failure_kind'), 'ok': report.get('ok'),
                  'source_sha256': result.get('source_sha256'),
                  'error_head': error[:1500], 'error_tail': error[-1500:] if len(error) > 1500 else ''},
                 separators=(',', ':')))
'''


def summarize_gate(stdout):
    checks = json.loads(stdout)
    out = {}
    for name, item in checks.items():
        report = item.get('report') if isinstance(item.get('report'), dict) else {}
        out[name] = {'status': item.get('status'), 'stage': item.get('stage'), 'failure_kind': item.get('failure_kind'),
                     'verdict': report.get('verdict'), 'findings_total': report.get('findings_total'),
                     'compile_diagnostic': {k: (v[:600] if isinstance(v, str) else v)
                                            for k, v in (item.get('compile_diagnostic') or {}).items()} or None,
                     'error': (item.get('error') or '')[:600] or None}
    return out


async def measure(runtime, task, kernel, gate, dump_timeout, gate_timeout, output):
    source = Path(kernel).read_text()
    digest = hashlib.sha256(source.encode()).hexdigest()
    env = enroot_environment.EnrootEnvironment(
        default_image(runtime, task), task=task, runtime=runtime, log_dir=output / 'sandboxes' / digest[:12],
        memory=CPU_GATE_MEMORY, workspace_size='2g', command_timeout=max(dump_timeout, gate_timeout) + 30)
    row = {'kernel': str(kernel), 'sha256': digest, 'task': task, 'host': socket.gethostname()}
    started = time.time()
    async with env:
        row['sandbox_ready_s'] = round(time.time() - started, 2)
        setup = ''.join(f'echo {base64.b64encode(text.encode()).decode()} | base64 -d > /workspace/{name}\n'
                        for name, text in (('dump_wrap.py', WRAP), ('dump_child.py', CHILD)))
        await env.request('run', command=setup)
        sent = time.time()
        result = await env.request('run', command=f'cat > /workspace/kernel.py && python3 /workspace/dump_wrap.py {dump_timeout}',
                                   source=source)
        row['dump_request_s'] = round(time.time() - sent, 2)
        stdout = base64.b64decode(result['stdout']).decode(errors='replace') if isinstance(result['stdout'], str) \
            else result['stdout'].decode(errors='replace')
        try:
            row['dump'] = json.loads(stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            row['dump'] = {'unparsed_stdout': stdout[-1500:], 'stderr': str(result.get('stderr'))[-1500:],
                           'exit_code': result.get('exit_code'), 'timed_out': result.get('timed_out')}
        if gate:
            sent = time.time()
            checked = await env.request('cpu_gate', source=source)
            row['gate_request_s'] = round(time.time() - sent, 2)
            stderr = checked['stderr'] if isinstance(checked['stderr'], str) else checked['stderr'].decode(errors='replace')
            _, marks = split_gate_timing(stderr)
            if 'python_start' in marks and 'python_done' in marks:
                row['gate_checks_s'] = round(marks['python_done'] - marks['python_start'], 2)
            row['gate_exit'] = checked.get('exit_code')
            row['gate_timed_out'] = checked.get('timed_out')
            out = checked['stdout']
            out = base64.b64decode(out).decode(errors='replace') if isinstance(out, str) else out.decode(errors='replace')
            try:
                row['gate'] = summarize_gate(out)
            except ValueError:
                row['gate'] = None
                row['gate_stderr_tail'] = stderr[-1500:]
    row['total_s'] = round(time.time() - started, 1)
    return row


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('executor')
    parser.add_argument('output')
    parser.add_argument('kernels', help='TSV of task and kernel path')
    parser.add_argument('--no-gate-for', default='', help='comma-separated sha256 prefixes to dump only')
    parser.add_argument('--dump-timeout', type=int, default=300)
    parser.add_argument('--gate-timeout', type=int, default=620)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = json.loads(Path(args.executor).read_text())
    job = f"{os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}"
    runtime |= {'validated': True, 'backend': 'enroot', 'python': sys.executable,
                'state_directory': f'/tmp/pith-rl-compile-first-{job}'}
    for prepared in runtime['tasks'].values():
        prepared.pop('node', None)  # the worker runs in this step, on this node
    enroot_environment.asyncio.create_subprocess_exec = direct(asyncio.create_subprocess_exec)
    skip_gate = [p for p in args.no_gate_for.split(',') if p]
    results = output / 'results.jsonl'
    done = set()
    if results.exists():
        done = {json.loads(line)['sha256'] for line in results.read_text().splitlines() if line.strip()}
    items = [line.split('\t') for line in Path(args.kernels).read_text().splitlines() if line.strip()]
    with results.open('a') as out:
        for task, kernel in items:
            digest = hashlib.sha256(Path(kernel).read_bytes()).hexdigest()
            if digest in done:
                continue
            gate = not any(digest.startswith(p) for p in skip_gate)
            try:
                row = await measure(runtime, task, kernel, gate, args.dump_timeout, args.gate_timeout, output)
            except Exception as error:  # an infrastructure fault: record it and go on
                row = {'kernel': kernel, 'sha256': digest, 'task': task, 'infrastructure_error': repr(error)[-1500:]}
            row['step'] = job
            out.write(json.dumps(row) + '\n')
            out.flush()
            print(json.dumps({k: row.get(k) for k in ('sha256', 'task', 'total_s', 'gate_checks_s')}
                             | {'dump': {k: row.get('dump', {}).get(k) for k in ('dump_s', 'wall_s', 'failure_kind')}}),
                  flush=True)


if __name__ == '__main__':
    asyncio.run(main())
