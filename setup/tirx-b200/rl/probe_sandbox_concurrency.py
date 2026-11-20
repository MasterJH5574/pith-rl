"""Time the model-facing CPU probe in K concurrent fresh sandboxes, for a given rootfs (diagnostic).

usage: probe_sandbox_concurrency.py <executor.json> <output_dir> <concurrency> [<rootfs>]

Each of K production Enroot sandboxes (validated executor, its sandbox_cpus) runs the episode
bootstrap and then `harness_check.py probe` on the reference GEMM, all at once, as twenty siblings
do after their first draft. An optional <rootfs> replaces the executor's task rootfs (for example a
node-local extraction of the same image); it must carry the same .image-sha256 marker. Never grades.
"""
import asyncio
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.enroot_environment import EnrootEnvironment

REFERENCE = ("from tirx_kernels.gemm.fp16_bf16_gemm import make_kernel\n"
             "gemm = make_kernel('bf16', 128, 128, 128)\n")


async def main():
    runtime = json.loads(Path(sys.argv[1]).read_text()) | {'backend': 'enroot'}
    output, concurrency = Path(sys.argv[2]), int(sys.argv[3])
    output.mkdir(parents=True, exist_ok=True)
    task = runtime['tasks']['gemm']
    if len(sys.argv) > 4:
        rootfs = Path(sys.argv[4]).resolve(strict=True)
        original = Path(task['rootfs'])
        marker = original.with_name(original.name + '.image-sha256').read_text().strip()
        if rootfs.with_name(rootfs.name + '.image-sha256').read_text().strip() != marker:
            raise RuntimeError('The alternative rootfs is not an extraction of the validated image')
        for prepared in runtime['tasks'].values():
            prepared['rootfs'] = str(rootfs)
    image = task['source_image']

    async def one(index):
        started = time.monotonic()
        async with EnrootEnvironment(image, task='gemm', runtime=runtime, log_dir=output / f'sandbox-{index}',
                                     memory='16g', workspace_size='4g', command_timeout=600) as env:
            ready = time.monotonic()
            await env.run('mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/')
            await env.run("cat > /workspace/kernel.py <<'EOF'\n" + REFERENCE + "EOF\n")
            bootstrapped = time.monotonic()
            result = await env.request('run', command='cd /workspace && python /opt/harness_check.py probe kernel.py')
            done = time.monotonic()
        return {'index': index, 'start': round(ready - started, 1), 'bootstrap': round(bootstrapped - ready, 1),
                'probe': round(done - bootstrapped, 1), 'exit': result['exit_code'], 'timed_out': result['timed_out']}

    began = time.monotonic()
    rows = await asyncio.gather(*(one(i) for i in range(concurrency)))
    summary = {'concurrency': concurrency, 'rootfs': runtime['tasks']['gemm']['rootfs'],
               'sandbox_cpus': runtime.get('sandbox_cpus', 2), 'wall': round(time.monotonic() - began, 1),
               'probe_median': statistics.median(r['probe'] for r in rows),
               'probe_max': max(r['probe'] for r in rows),
               'bootstrap_median': statistics.median(r['bootstrap'] for r in rows), 'rows': rows}
    (output / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
