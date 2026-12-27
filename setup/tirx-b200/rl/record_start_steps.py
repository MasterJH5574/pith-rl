"""Operator-only: record the check steps of each start kernel for one executor (examples/tirx_agent/start_steps.py).

Each kernel gets an episode's tool sandbox with "check_reuse", the seeded tools, its bytes at /workspace/kernel.py, and the
command a model gives: harness_check.py probe. The step results that it leaves in the sandbox's store go to
$TIRX_RL_RUNTIME/start-steps, where the runs of the same executor with "check_reuse" find them. A step of every release
whose runs set that option; no judge request.

A kernel whose probe did not pass, or left a step out, is not recorded and makes the exit status 1: its checks run as always.
A record that a run of this setup can use is never replaced: its kernel is not probed again. To make one again, move it away
while no run starts.

usage (see record_start_steps.sh): record_start_steps.py OUTPUT_DIR [--parallel N] [VARIANT...]   (default: every variant)
"""
import argparse
import asyncio
import base64
import gzip
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from examples.tirx_agent import run_tool, start_kernel, start_steps  # noqa: E402
from examples.tirx_agent.task_registry import SANDBOX_MEMORY  # noqa: E402

PROBE_SECONDS = 3600
STORE = start_steps.STORE
# A command's output is captured to 16,000 bytes, so a file leaves the sandbox compressed and in pieces.
PIECE = 12_000
READ = ('import base64,gzip,sys;d=base64.b64encode(gzip.compress(open(sys.argv[1],"rb").read(),mtime=0)).decode();'
        'n=int(sys.argv[2]);print(len(d),d[n:n+{piece}])').format(piece=PIECE)


async def run(env, command):
    """The output of a command that must succeed."""
    result = await env.run(command)
    if result['exit_code'] or result['timed_out'] or result.get('truncated'):
        raise RuntimeError(f'{command[:200]} failed: {str(result)[-600:]}')
    return result['output']


async def read(env, path):
    """The text of a sandbox file."""
    encoded, size = '', None
    while size is None or len(encoded) < size:
        total, piece = (await run(env, f'python3 -c {shlex.quote(READ)} {shlex.quote(path)} {len(encoded)}')).split()
        if size not in (None, int(total)):
            raise RuntimeError(f'{path} changed while it was read')
        size, encoded = int(total), encoded + piece
    return gzip.decompress(base64.b64decode(encoded)).decode()


async def probe(env, variant, parts):
    """The record of one probe in this open sandbox."""
    await run(env, 'mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/')
    await run_tool.seed(env)  # its Python folder is part of a step's name
    await start_kernel.seed(env, variant)
    begun = time.monotonic()
    await run(env, 'cd /workspace && python /opt/harness_check.py probe /workspace/kernel.py > /dev/null')
    seconds = time.monotonic() - begun
    names = (await run(env, f'ls {STORE}')).split()
    return start_steps.record(parts, {name: await read(env, f'{STORE}/{name}') for name in names}, seconds)


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('variants', nargs='*')
    parser.add_argument('--parallel', type=int, default=4, help='kernels probed at a time (an episode sandbox each)')
    args = parser.parse_args()
    from examples.tirx_agent.environment import make_environment, sandbox_runtime
    from examples.tirx_agent.kcoral_evaluator import default_image
    names = args.variants or start_kernel.variants()
    variants = [start_kernel.get_variant(name) for name in dict.fromkeys(names)]
    runtime, slots = sandbox_runtime(), asyncio.Semaphore(args.parallel)

    async def one(variant):
        async with slots:
            try:
                image = default_image(runtime, variant.task)
                kept, said = start_steps.find(variant, image, runtime, variant.shape)
                if kept:
                    print(f"{variant.id}: kept the record made at {said['recorded_at']}, {kept['path']}", flush=True)
                    return True
                async with make_environment(image, task=variant.task, shape=variant.shape, runtime=runtime,
                                            log_dir=args.output / variant.id,
                                            memory=SANDBOX_MEMORY, workspace_size='4g', command_timeout=PROBE_SECONDS,
                                            start_kernel=variant.sha256, check_reuse=True) as env:
                    content = await probe(env, variant, start_steps.identity(variant, image, runtime, variant.shape))
                path = start_steps.save(content)
            except Exception as error:  # noqa: BLE001 (the other kernels still get their record)
                print(f'{variant.id}: NOT recorded: {type(error).__name__}: {str(error)[:800]}', flush=True)
                return False
            print(f"{variant.id}: recorded, {content['seconds']} s, {path}", flush=True)
            return True
    if not all(await asyncio.gather(*map(one, variants))):
        raise SystemExit('Some start kernels have no record; their checks run as always')


if __name__ == '__main__':
    asyncio.run(main())
