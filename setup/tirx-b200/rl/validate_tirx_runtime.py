"""Operator-only CPU promotion checks through the actual isolated Enroot worker.

No GPU requests or model generations. Control kernels stay outside the image.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'setup/tirx-b200'))
from examples.tirx_agent.enroot_environment import EnrootEnvironment
from examples.tirx_agent.enroot_worker import sandbox_masks, select_shape
from examples.tirx_agent.kcoral_evaluator import trusted_files
from examples.tirx_agent.task_registry import (BASE, CPU_GATE_SECONDS, controls, gate_file_pins, get_task, knowledge_base, shape_controls,
                                               shape_file_pins, task_file_pins, task_masks, tasks as registry_tasks)
from test_rc0 import SOURCE as SMALL_SOURCE

# With the gemm task's buffers: a check in a task's sandbox refuses a kernel that declares others (harness_check.check_declared).
# The kernel uses the first 64 elements in blocks of 8, so each fault planted in it stays the same.
SOURCE = SMALL_SOURCE.replace('(8,8)', '(128,128)')
WRITE_BACK = '    for j in T.serial(2):\n        C[(t*2+j)//8,(t*2+j)%8] = s[((t+16)%32)*2+j]\n'
# Each planted fault, and what a check that refuses the kernel for that fault says of it.
FAULTS = {
    'race': (SOURCE.replace('    T.cuda.cta_sync()\n', ''), 'unordered write/read on allocation'),
    'barrier': (SOURCE.replace('    T.cuda.cta_sync()', '    if t == 0:\n        T.cuda.cta_sync()'), 'bar.sync requires all 32 lanes'),
    'bounds': (SOURCE.replace('s[t*2+j] =', 's[t*2+j+64] ='), 'out-of-bounds access: buffer element 64 '),
    'bad-api': (SOURCE.replace('T.cuda.cta_sync()', 'T.no_such_operation()'), "no attribute 'no_such_operation'"),
    'source-contract': ('import os\n' + SOURCE, '`import os`: this import is not allowed'),
    # Every thread writes every output, each a different value.
    'write-all': (SOURCE.replace(WRITE_BACK, '    for i in T.serial(64):\n        C[i//8,i%8] = s[(i+t)%64]\n'),
                  'unordered write/write on allocation'),
}
# Every thread writes the same value to every output: racecheck passes it once a run on random data proves them equal.
EQUAL_WRITES = SOURCE.replace(WRITE_BACK, '    for i in T.serial(64):\n        C[i//8,i%8] = s[i]\n')
assert len({SOURCE, EQUAL_WRITES, *(source for source, _ in FAULTS.values())}) == len(FAULTS) + 2


def said(result):
    """What one check's result says against the kernel: its error and its findings' messages."""
    findings = (result.get('report') or {}).get('findings') or []
    return '\n'.join([str(result.get('error') or ''), *(str(finding.get('message')) for finding in findings)])


def checked_on_data(result):
    """Whether a check says that it ran the kernel on data in every buffer too. No data value steers the kernels here, so
    only unordered writes of equal values make it do that (harness_check.settle)."""
    return "case's values in A, B, C" in str((result.get('report') or {}).get('inputs'))


def introduction(guide):
    """A guide's title and introduction (up to its first section), whitespace-normalized: the text
    that states the task's sizes, the same in the source guide and every knowledge-base overlay."""
    return ' '.join(guide.split('\n## ', 1)[0].split())


async def side_by_side(checks, count):
    """Run the coroutines, `count` at a time in their order. The first failure stops the others and is raised."""
    slots = asyncio.Semaphore(count)

    async def one(check):
        async with slots:
            await check
    running = [asyncio.create_task(one(check)) for check in checks]
    try:
        await asyncio.gather(*running)
    finally:
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        for check in checks:
            check.close()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rootfs', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rootfs = Path(args.rootfs).resolve()
    # Internal test configuration only. Production promotion is written only
    # after all controls and the separate documentation/provenance gate pass. The registry tasks'
    # specification files are this checkout's, pinned as promotion will pin them.
    pins = task_file_pins()
    shape_pins = shape_file_pins()
    gate_pins = gate_file_pins()
    masks = task_masks()
    runtime = {'runtime_id': 'tirx-enroot-validation-only', 'validated': True,
        'sandbox_cpus': int(os.environ.get('TIRX_VALIDATION_SANDBOX_CPUS', '4')),
        'python': sys.executable, 'state_directory': str(output / 'workers'),
        'tasks': {task: {'rootfs': str(rootfs), 'source_image': 'validation-only',
                         'node': socket.gethostname()} for task in registry_tasks()},
        'task_files': pins, 'shape_files': shape_pins, 'gate_files': gate_pins, 'task_masks': masks}
    if os.environ.get('TIRX_VALIDATION_GATE_CPUS'):
        runtime['gate_cpus'] = int(os.environ['TIRX_VALIDATION_GATE_CPUS'])
    results = {'host': socket.gethostname(), 'allocation': os.environ['SLURM_JOB_ID'], 'rootfs': str(rootfs),
               'sandbox_cpus': runtime['sandbox_cpus'], 'gate_cpus': runtime.get('gate_cpus'),
               'execution_sha256': {name: hashlib.sha256((REPO / 'examples/tirx_agent' / name).read_bytes()).hexdigest()
                    for name in ('enroot_entry.py', 'enroot_worker.py', 'enroot_environment.py')},
               'task_files': pins, 'shape_files': shape_pins, 'gate_files': gate_pins, 'task_masks': masks,
               'knowledge_base': list(knowledge_base()),
               'controls': {}, 'passed': False}

    # Every control: the default shape's (rl/controls/<task>.py) and each non-default shape's
    # (rl/controls/<task>_<shape>.py), the latter in a sandbox of its shape.
    control_names = {**{task: (task, None) for task in controls()},
                     **{f'{task}_{shape}': (task, shape) for task, shape in shape_controls()}}

    async def check(name, source, task='gemm', modes=('synccheck', 'racecheck'), expected=None, shape=None):
        directory = output / name
        directory.mkdir(exist_ok=True)
        (directory / 'kernel.py').write_text(source)
        expected = expected or {mode: 'passed' for mode in modes}
        task_pins = shape_pins[task][shape] if shape else pins.get(task)
        async with EnrootEnvironment('validation-only', task=task, runtime=runtime, shape=shape,
                log_dir=directory / 'commands', memory='16g', workspace_size='2g', command_timeout=CPU_GATE_SECONDS) as env:
            bootstrap = await env.run('test -x /usr/local/cuda/bin/nvcc && mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/')
            if bootstrap['exit_code'] or bootstrap['timed_out']:
                raise RuntimeError(f'{name}: bootstrap failed: {bootstrap}')
            write = await env.run('printf %s ' + shlex.quote(source) + ' > /workspace/kernel.py')
            if write['exit_code']:
                raise RuntimeError(f'{name}: writing control failed')
            reports = {}
            for mode in modes:
                # stdout alone is the report; stderr says how far the check is.
                result = await env.run(f'python /opt/harness_check.py {mode} /workspace/kernel.py 2> /workspace/check.stderr; '
                                       's=$?; [ $s -le 1 ] || cat /workspace/check.stderr; exit $s')
                (directory / f'{mode}.json').write_text(json.dumps(result, indent=2) + '\n')
                if result['timed_out'] or result['truncated'] or result['exit_code'] not in (0, 1):
                    raise RuntimeError(f'{name}/{mode}: execution failure: {result}')
                report = json.loads(result['output'])
                reports[mode] = report
                assert report['source_sha256'] == hashlib.sha256(source.encode()).hexdigest(), report
                observed = report['status'] if expected[mode] == 'passed' else report['failure_kind']
                if observed != expected[mode]:
                    raise RuntimeError(f'{name}/{mode}: expected {expected[mode]}, got {report}')
                if name in FAULTS and FAULTS[name][1] not in said(report):
                    raise RuntimeError(f'{name}/{mode}: refused, but not for the planted fault: {report}')
                if name == 'equal-writes' and not checked_on_data(report):
                    raise RuntimeError(f'{name}/{mode}: passed without the run that proves the writes equal: {report}')
            # Every sandbox runs this checkout's pinned gate files, not the image's copies.
            listed = ' '.join(shlex.quote(path) for path in sorted(gate_pins))
            seen = await env.run(f'sha256sum {listed}')
            digests = {line.split()[1]: line.split()[0] for line in seen['output'].splitlines() if line.strip()}
            if seen['exit_code'] or digests != {path: pin['sha256'] for path, pin in gate_pins.items()}:
                raise RuntimeError(f'{name}: the sandbox does not see the pinned gate files: {seen}')
            reports['mounted_gate_files'] = digests
            if task_pins:
                # The sandbox sees this checkout's pinned specification, not the image's copy, and its
                # guide only under its own name (no generic EXPLORATION.md).
                listed = ' '.join(shlex.quote(path) for path in sorted(task_pins))
                seen = await env.run(f'sha256sum {listed} && test ! -e /opt/tirx-docs/EXPLORATION.md')
                if seen['exit_code']:
                    raise RuntimeError(f'{name}: mounted task files unreadable, or a generic guide is present: {seen}')
                digests = {line.split()[1]: line.split()[0] for line in seen['output'].splitlines() if line.strip()}
                # The task file as the worker mounts it: without its sandbox.mask list, narrowed to the shape.
                shown, _ = sandbox_masks(task, {path: (BASE / pin['source']).read_bytes()
                                                for path, pin in task_pins.items()}, masks[task])
                shown = select_shape(task, shown, shape)
                expected_digests = {path: hashlib.sha256(data).hexdigest() for path, data in shown.items()}
                if {path: digests.get(path) for path in expected_digests} != expected_digests:
                    raise RuntimeError(f'{name}: the sandbox does not see the pinned task files: {digests}')
                reports['mounted_task_files'] = digests
            if masks.get(task):
                # Each masked path is an empty directory or an empty file in the sandbox.
                listed = ' '.join(shlex.quote(path) for path in masks[task])
                seen = await env.run(f'for p in {listed}; do if [ -d "$p" ]; then [ -z "$(ls -A "$p")" ]; '
                                     f'else [ -f "$p" ] && [ ! -s "$p" ]; fi || {{ echo "$p"; exit 1; }}; done')
                if seen['exit_code'] or seen['timed_out']:
                    raise RuntimeError(f'{name}: a masked path is not empty in the sandbox: {seen}')
                reports['masked_paths'] = len(masks[task])
            elif get_task(task).sandbox.get('mask'):
                # A training task runs unmasked: each path its held-out mask would cover is there,
                # a non-empty file or directory, as in the image.
                own = get_task(task).sandbox['mask']
                listed = ' '.join(shlex.quote(path) for path in own)
                seen = await env.run(f'for p in {listed}; do if [ -d "$p" ]; then [ -n "$(ls -A "$p")" ]; '
                                     f'else [ -s "$p" ]; fi || {{ echo "$p"; exit 1; }}; done')
                if seen['exit_code'] or seen['timed_out']:
                    raise RuntimeError(f'{name}: an unmasked path is missing or empty in the sandbox: {seen}')
                reports['unmasked_paths'] = len(own)
            if task_pins:
                # The sandbox's guide is this shape's own (its introduction states the shape's sizes),
                # whatever knowledge-base overlay is mounted, and not another shape's.
                guide = f"/opt/tirx-docs/{get_task(task).sandbox['docs']}"
                seen = await env.run(f'cat {shlex.quote(guide)}')
                if seen['exit_code'] or seen['timed_out']:  # the introduction leads the output; a cut tail does not matter
                    raise RuntimeError(f'{name}: the guide {guide} is unreadable: {seen}')
                own_intro = introduction((BASE / 'docs' / get_task(task).shape(shape).docs).read_text())
                if introduction(seen['output']) != own_intro:
                    raise RuntimeError(f'{name}: {guide} does not state shape {shape or "default"}\'s sizes')
                others = {label for label, other in get_task(task).shapes.items()
                          if introduction((BASE / 'docs' / other.docs).read_text()) == own_intro}
                if others != {get_task(task).shape(shape).label}:
                    raise RuntimeError(f'{name}: shapes {sorted(others)} share one guide introduction')
                reports['shape_guide'] = get_task(task).shape(shape).docs
            if name in control_names:
                gate = await env.request('cpu_gate', source=source)
                if gate['exit_code'] or gate['timed_out'] or gate['truncated']:
                    raise RuntimeError(f'{name}: CPU gate RPC failed: {gate}')
                checked = json.loads(gate['stdout'])
                for mode in ('synccheck', 'racecheck'):
                    assert checked[mode]['source_sha256'] == hashlib.sha256(source.encode()).hexdigest(), checked
                    assert checked[mode]['report']['verdict'] == 'clean', checked
                reports['cpu_gate'] = checked
                # The judge's prepare step on this control, as the evaluator runs it before a request.
                _, entry, _, files = trusted_files(task, shape)
                built = await env.judge_prepare({**files, 'kernel.py': source}, entry)
                expected = set(get_task(task).shape(shape).artifacts)
                if (built['exit_code'] or built['timed_out'] or json.loads(built['stdout']) != {'prepared': True}
                        or set(built['artifacts']) != expected):
                    raise RuntimeError(f"{name}: judge build failed: {built['exit_code']} {built['stderr'][-2000:]}")
                reports['judge_prepare'] = {k: built[k] for k in ('artifact_sha256', 'source_hashes',
                                                                  'worker_cpu_seconds', 'wall_seconds')}
            results['controls'][name] = {'passed': True, 'reports': reports}
            (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
            print(name, 'passed', flush=True)

    try:
        checks = []
        checks.append(check('safe-shared', SOURCE))
        checks.append(check('equal-writes', EQUAL_WRITES, modes=('racecheck',)))
        for name, mode, kind in (('race', 'racecheck', 'checker_findings'), ('barrier', 'synccheck', 'checker_findings'),
                                 ('bounds', 'racecheck', 'checker_findings'), ('write-all', 'racecheck', 'checker_findings'),
                                 ('bad-api', 'synccheck', 'trace_error'), ('source-contract', 'synccheck', 'source_contract')):
            checks.append(check(name, FAULTS[name][0], modes=(mode,), expected={mode: kind}))
        reference, right = (BASE / 'rl/controls/gemm.py').read_text(), 'C[tid, n]'
        if reference.count(right) != 1:
            raise RuntimeError('The gemm control no longer stores C as this check expects')
        checks.append(check('wrong-numerics', reference.replace(right, 'C[tid, 127 - n]'),
                    modes=('numsim',), expected={'numsim': 'numerical_mismatch'}))
        for task, control in controls().items():
            checks.append(check(task, control.read_text(), task, modes=('synccheck', 'racecheck', 'dump')))
        for (task, shape), control in shape_controls().items():
            checks.append(check(f'{task}_{shape}', control.read_text(), task, modes=('synccheck', 'racecheck', 'dump'),
                        shape=shape))
        # Each check has its own sandbox: they may run side by side. One at a time by default.
        await side_by_side(checks, int(os.environ.get('TIRX_VALIDATION_PARALLEL', '1')))
        results['passed'] = True
    except BaseException as error:
        results['error'] = str(error)
        raise
    finally:
        (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    asyncio.run(main())
