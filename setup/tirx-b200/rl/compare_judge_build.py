"""Our build of each control against the judge's own build of the same trusted bytes.

usage: compare_judge_build.py OUTPUT CASE...   (cases from compare_judge_split.py)

Ours: the evaluator's build step (the worker's prepare step in a promoted Enroot sandbox,
TIRX_ENROOT_CONFIG). Theirs: one kcoral request per case running the same step on the B200
host as remote_executor.prepare_isolated, declared cpu_only, which returns the sha256 of
each exported file. Every exported file (prepare.json, reference.so, candidate.so) must be
byte-identical. Results go to OUTPUT/summary.json.
"""
import asyncio
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from compare_judge_split import cases
from examples.tirx_agent.environment import sandbox_runtime
from examples.tirx_agent.judge_build import build_judge_artifacts, describe
from examples.tirx_agent.kcoral_evaluator import (BASE, KCORAL_HEADERS, check_judge, default_image,
                                                   kcoral_slot, trusted_files)
from kcoral.client import Client, Program


def judge_build(url, files, entry):
    p = Program()
    m = p.upload(kind='module', source=(BASE / 'remote_executor.py').read_text())
    f = p.get_function(module=m, name='prepare_isolated', cpu_only=True)
    p.return_(key='build', value=p.run(fn=f, args=[files, entry, False]))
    with kcoral_slot(kind='other'), Client(url, headers=KCORAL_HEADERS) as client:
        health = check_judge(client)
        result = client.execute(p, timeout_seconds=600, output_limit_bytes=2000000)
    if result.status != 'COMPLETED':
        raise RuntimeError(str(result.error))
    return result.results['build'], {'health': health, 'result': asdict(result)}


async def main():
    output, names = Path(sys.argv[1]), sys.argv[2:]
    output.mkdir(parents=True, exist_ok=True)
    runtime = sandbox_runtime()
    selected = {name: case for name, case in cases().items() if name in names}
    assert set(selected) == set(names), names
    summary = {'runtime_id': runtime['runtime_id'], 'cases': {}}
    for name, (task, source) in selected.items():
        _, entry, _, files = trusted_files(task)
        files = {**files, 'kernel.py': source}
        (output / name).mkdir(exist_ok=True)
        ours = await build_judge_artifacts(runtime, default_image(runtime, task), task, files, entry,
                                           log_dir=output / name / 'build')
        for artifact, data in ours['artifacts'].items():
            (output / name / artifact).write_bytes(data)
        theirs, service = await asyncio.to_thread(judge_build, os.environ['TIRX_KCORAL_URL'], files, entry)
        (output / name / 'ours.json').write_text(json.dumps(describe(ours), indent=2, default=str))
        (output / name / 'judge.json').write_text(json.dumps({'build': theirs, 'service': service}, indent=2))
        same = (ours['exit_code'] == theirs['exit_code'] == 0 and bool(ours['artifact_sha256'])
                and ours['artifact_sha256'] == theirs['artifact_sha256'] and ours['stdout'] == theirs['stdout']
                and ours['source_hashes'] == theirs['source_hashes'])
        summary['cases'][name] = {
            'identical': same, 'ours': ours['artifact_sha256'], 'judge': theirs['artifact_sha256'],
            'stdout': [ours['stdout'], theirs['stdout']],
            'our_cpu_seconds': ours.get('worker_cpu_seconds'), 'our_wall_seconds': ours.get('wall_seconds'),
            'judge_cpu_seconds': theirs.get('worker_cpu_seconds'),
            'judge_request': service['result']['request_id'],
            'kernel_sha256': hashlib.sha256(source.encode()).hexdigest()}
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(name, 'identical' if same else 'DIFFERENT', ours['artifact_sha256'], flush=True)
    summary['passed'] = all(case['identical'] for case in summary['cases'].values())
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if not summary['passed']:
        raise SystemExit('Builds differ')


if __name__ == '__main__':
    asyncio.run(main())
