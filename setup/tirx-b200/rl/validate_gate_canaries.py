"""One real CPU-gate run through the rollout's path: the executor as a run loads it (validated,
pinned), the image extracted node-locally as launchers do (localize_rootfs.localize), then
make_environment(...).request('cpu_gate') with CheckedEvaluator's memory and the task's gate budget,
as CheckedEvaluator._run_cpu_gate makes it. The worker reads the gate files from <repo> and checks
them against the executor's gate_files pins.

Expectations:
  clean-reduced  both checks pass with verdict clean, and at least one checked fewer CTAs than it
                 launched (the representative-CTA path ran);
  race           racecheck reports checker_findings (the seeded-race control: test_rc0.SOURCE
                 without its cta_sync); since the racecheck-first gate (1cd26389) synccheck may be absent.
  endless        racecheck reports trace_error that names the endless iteration (`*part` of a TIRx value), synccheck absent
  trace          racecheck reports trace_error from the bounded kernel load (450 s / 8 GiB),
                 with "Loading the kernel did not finish" in its error; synccheck absent.
A check absent from the gate's result is recorded as absent.

Kernels: a file; @race, the gemm race control; @slow-load:FILE, FILE with a Python loop that only the load's
time limit ends, put before its `part = txl.alloc_local(...)`. gate11's canaries: gqa_causal_prefill de4f30d659e6
clean-reduced, gemm @race race, and fp8_blockwise_gemm 5270af8c7536 as endless and, with @slow-load, as trace.

usage (a CPU step of an allocation): validate_gate_canaries.py <repo> <executor.json> <task> <kernel> <expect> <out dir> [<local rootfs>]
"""
import asyncio
import hashlib
import json
import socket
import sys
import time
from pathlib import Path

REPO, EXECUTOR, TASK, KERNEL, EXPECT, OUT = sys.argv[1:7]
LOCAL = sys.argv[7] if len(sys.argv) > 7 else None
REPO = Path(REPO).resolve()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'setup/tirx-b200'))
sys.path.insert(0, str(REPO / 'setup/tirx-b200/rl'))
CPU_GATE_MEMORY = '24g'  # production: 64 GB; these kernels peak below 4 GB
from examples.tirx_agent.environment import make_environment  # noqa: E402
from examples.tirx_agent.task_registry import CPU_GATE_SECONDS  # noqa: E402


def source():
    if KERNEL == '@race':
        from test_rc0 import SOURCE  # with the gemm task's buffers, which the gate asks for
        return SOURCE.replace('(8,8)', '(128,128)').replace('    T.cuda.cta_sync()\n', '')
    if KERNEL.startswith('@slow-load:'):
        text, line = Path(KERNEL.split(':', 1)[1]).read_text(), '        part = txl.alloc_local([64], "float32")\n'
        assert text.count(line) == 1
        return text.replace(line, '        for _ in range(10 ** 12):\n            pass\n' + line)
    return Path(KERNEL).read_text()


async def main():
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    runtime = json.loads(Path(EXECUTOR).read_text())
    assert runtime.get('validated') and runtime.get('runtime_id'), 'executor not validated'
    if LOCAL:
        for task in runtime['tasks'].values():
            task['rootfs'] = LOCAL
    else:
        from localize_rootfs import localize
        localize(runtime)
    for task in runtime['tasks'].values():
        task['node'] = socket.gethostname()
    runtime['backend'] = 'enroot'
    image = runtime['tasks'][TASK]['source_image']
    seconds = CPU_GATE_SECONDS  # one limit for every task since gate8
    text = source()
    row = {'executor': str(Path(EXECUTOR).resolve()), 'repo': str(REPO), 'task': TASK, 'kernel': KERNEL,
           'source_sha256': hashlib.sha256(text.encode()).hexdigest(), 'expect': EXPECT,
           'host': socket.gethostname(), 'budget_seconds': seconds, 'image': image,
           'gate_files': {k: v['sha256'][:12] for k, v in runtime['gate_files'].items()}}
    began = time.monotonic()
    env = make_environment(image, task=TASK, runtime=runtime, log_dir=out / 'sandbox', memory=CPU_GATE_MEMORY,
                           workspace_size='2g', command_timeout=seconds)
    async with env:
        checked = await env.request('cpu_gate', source=text)
    row['seconds'] = round(time.monotonic() - began, 1)
    row.update({k: checked.get(k) for k in ('exit_code', 'timed_out', 'truncated', 'oom_kills')})
    ok = False
    try:
        result = json.loads(checked['stdout'])
        row['checks'] = {}
        for mode in ('synccheck', 'racecheck'):
            if mode not in result:
                continue
            item = result[mode]
            norm = (item.get('report') or {}).get('analysis_normalization') or {}
            row['checks'][mode] = {'status': item.get('status'), 'failure_kind': item.get('failure_kind'),
                                   'verdict': (item.get('report') or {}).get('verdict'),
                                   'checked_ctas': norm.get('checked_ctas'),
                                   'launched_ctas': norm.get('launched_ctas'),
                                   'error': str(item.get('error') or '')}
        c = row['checks']
        if EXPECT == 'clean-reduced':
            ok = len(c) == 2 and (all(c[m]['status'] == 'passed' and c[m]['verdict'] == 'clean' for m in c)
                  and any(c[m]['checked_ctas'] is not None and c[m]['launched_ctas'] is not None
                          and c[m]['checked_ctas'] < c[m]['launched_ctas'] for m in c))
        elif EXPECT == 'clean':
            ok = len(c) == 2 and all(c[m]['status'] == 'passed' and c[m]['verdict'] == 'clean' for m in c)
        elif EXPECT == 'race':
            ok = c['racecheck']['failure_kind'] == 'checker_findings'
        elif EXPECT == 'endless':
            ok = (c['racecheck']['failure_kind'] == 'trace_error' and 'synccheck' not in c
                  and '(*part, tld)`: `part` is a TIRx value' in c['racecheck']['error']
                  and 'the iteration never ends' in c['racecheck']['error'])
        elif EXPECT == 'trace':
            ok = (c['racecheck']['failure_kind'] == 'trace_error' and 'synccheck' not in c
                  and 'Loading the kernel did not finish' in c['racecheck']['error'])
        else:
            raise SystemExit(f'unknown expectation {EXPECT}')
    except (KeyError, TypeError, ValueError) as error:
        row['error'] = repr(error)
        row['stdout_tail'] = checked.get('stdout', b'')[-2000:].decode(errors='replace')
        row['stderr_tail'] = str(checked.get('stderr', ''))[-2000:]
    row['ok'] = ok and not checked.get('timed_out') and checked.get('exit_code') == 0
    (out / 'canary.json').write_text(json.dumps(row, indent=2) + '\n')
    print(('CANARY OK ' if row['ok'] else 'CANARY FAILED ') + json.dumps(row), flush=True)
    return 0 if row['ok'] else 1


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
