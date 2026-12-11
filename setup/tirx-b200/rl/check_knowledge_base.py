"""Check in real sandboxes that an executor's tasks see exactly its pinned files, knowledge base included.

usage (inside a CPU step, from the checkout the executor pins):
    check_knowledge_base.py <executor.json> <output directory> [task ...]

For each task (default: every registry task the executor pins files for) it starts a tool sandbox as
an episode does, hashes every pinned path as the sandbox sees it, and compares with the pins (the
task file as the worker shows it, without its mask list). It also lists /opt/tirx-docs. The executor's
rootfs is localized on this node first (localize_rootfs.localize), as the launchers do. Writes
<output>/result.json; exits non-zero on any mismatch.
"""
import asyncio
import hashlib
import json
from pathlib import Path
import shlex
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from examples.tirx_agent.enroot_environment import EnrootEnvironment  # noqa: E402
from examples.tirx_agent.enroot_worker import sandbox_masks  # noqa: E402
from examples.tirx_agent.task_registry import BASE  # noqa: E402
from localize_rootfs import localize  # noqa: E402


async def check(executor, output, tasks):
    results = {'knowledge_base': executor.get('knowledge_base', []), 'tasks': {}, 'passed': False}
    for task in tasks:
        pins = executor['task_files'][task]
        shown, _ = sandbox_masks(task, {path: (BASE / pin['source']).read_bytes() for path, pin in pins.items()},
                                 executor['task_masks'][task])
        expected = {path: hashlib.sha256(data).hexdigest() for path, data in shown.items()}
        async with EnrootEnvironment(executor['tasks'][task]['source_image'], task=task, runtime=executor,
                                     log_dir=output / task, memory='16g', workspace_size='1g',
                                     command_timeout=300) as env:
            listed = ' '.join(shlex.quote(path) for path in sorted(expected))
            seen = await env.run(f'sha256sum {listed}')
            digests = {line.split()[1]: line.split()[0] for line in seen['output'].splitlines() if line.strip()}
            docs = await env.run('ls /opt/tirx-docs')
        results['tasks'][task] = {'matches': digests == expected and not seen['exit_code'],
                                  'files': len(expected), 'docs_listing': docs['output'].split()}
        print(task, results['tasks'][task]['matches'], len(expected), flush=True)
    results['passed'] = all(item['matches'] for item in results['tasks'].values())
    (output / 'result.json').write_text(json.dumps(results, indent=2) + '\n')
    return results['passed']


def main():
    executor = json.loads(Path(sys.argv[1]).read_text())
    output = Path(sys.argv[2]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tasks = sys.argv[3:] or [task for task, pins in executor['task_files'].items() if pins]
    executor['state_directory'] = str(output / 'workers')
    print('localized rootfs', localize(executor), flush=True)
    sys.exit(0 if asyncio.run(check(executor, output, tasks)) else 1)


if __name__ == '__main__':
    main()
