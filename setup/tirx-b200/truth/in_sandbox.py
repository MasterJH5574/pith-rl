"""Run `truth.py collect` in the sandbox image, inside a Slurm job, for one or more checkouts.

  python in_sandbox.py CHECKOUT STATE FILES TREE[,TREE...] [KERNEL ...]

CHECKOUT  a checkout whose sandbox controller runs the image, with its workspace/runtime
STATE     a directory on the node with executor.json (a promoted arm's, for this node)
FILES     a directory with truth.tgz (this folder) and tree-TREE.tgz (setup/tirx-b200 and examples/tirx_agent of a
          commit, from git archive); found-TREE.json is written there, for `truth.py check`

Each kernel is checked in the sandbox of the task it stands for, which alone has that task's files.
"""
import asyncio
import base64
import gzip
import json
from pathlib import Path
import sys
import time

CHUNK = 600000    # of a command's input
PART = 60000      # of a command's output, which the sandbox bounds
RUN = ('cd /workspace && PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 timeout 1700 python truth/truth.py collect '
       '--tree /workspace/{tree} --jobs {jobs} --out /workspace/{tree}.json {only} && gzip -f /workspace/{tree}.json')


async def main(checkout, state, files, trees, *kernels):
    from corpus import CORPUS, TASK
    found = {tree: {} for tree in trees.split(',')}
    for task in sorted({facts.get('task', TASK) for facts in CORPUS.values()}):
        mine = [name for name, facts in CORPUS.items() if facts.get('task', TASK) == task and name in (kernels or CORPUS)]
        if mine:
            await collect(checkout, state, files, task, mine, found)
    for tree, one in found.items():
        (Path(files) / f'found-{tree}.json').write_text(json.dumps(one))


async def collect(checkout, state, files, task, kernels, found):
    """The tools' texts about the kernels of one task, added to found[tree]."""
    checkout, state, files = Path(checkout), Path(state), Path(files)
    sys.path.insert(0, str(checkout))
    from examples.tirx_agent.enroot_environment import EnrootEnvironment
    runtime = {**json.loads((state / 'executor.json').read_text()), 'backend': 'enroot', 'sandbox_cpus': 2,
               'state_directory': str(state / 'workers')}
    (state / 'logs').mkdir(exist_ok=True)
    async with EnrootEnvironment(runtime['tasks'][task]['source_image'], task=task, runtime=runtime, memory='6g',
                                 log_dir=state / 'logs' / f'truth-{task}', workspace_size='2g', command_timeout=2000) as sandbox:
        async def run(command, source=''):
            result = await sandbox.request('run', command=command, source=source)
            return result.get('exit_code'), *(one.decode(errors='replace') if isinstance(one, bytes) else one or ''
                                              for one in (result['stdout'], result.get('stderr')))

        async def put(archive, directory):
            text = base64.b64encode(archive.read_bytes()).decode()
            for start in range(0, len(text), CHUNK):
                await run('cat >> /workspace/up.b64', text[start:start + CHUNK])
            code, _, err = await run(f'mkdir -p {directory} && base64 -d /workspace/up.b64 | tar -xzf - -C {directory}; '
                                     'code=$?; rm /workspace/up.b64; exit $code')
            if code:
                raise RuntimeError(f'{archive.name}: {err}')
        await put(files / 'truth.tgz', '/workspace/truth')
        for tree in found:
            await put(files / f'tree-{tree}.tgz', f'/workspace/{tree}')
            begun = time.monotonic()
            code, _, err = await run(RUN.format(tree=tree, jobs=2, only='--only ' + ' '.join(kernels)))
            print(tree, task, 'exit', code, f'{time.monotonic() - begun:.0f} s', err[-3000:], flush=True)
            text = ''
            while part := (await run(f'base64 -w0 /workspace/{tree}.json.gz | tail -c +{len(text) + 1} | head -c {PART}'))[1]:
                text += part
            found[tree].update(json.loads(gzip.decompress(base64.b64decode(text))))


if __name__ == '__main__':
    asyncio.run(main(*sys.argv[1:]))
