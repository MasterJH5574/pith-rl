"""CPU-only smoke of a sandbox image revision's additions through the actual isolated Enroot worker.

Runs, as an agent would, every added tool, reads every added reference, and confirms that the real
CUDA driver is gone: only the stub links, and the loader's libcuda.so.1 is that stub. usage (inside a CPU Slurm step on the executor's
node): smoke_sandbox_additions.py EXECUTOR_JSON OUTPUT_DIR
"""
import asyncio
import hashlib
import json
import re
import shlex
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from examples.tirx_agent.enroot_environment import EnrootEnvironment
from examples.tirx_agent.task_registry import get_task, task_mounts

WIKI = '/opt/tirx-docs/tirx-wiki/references'


def checks(record, spec, masked=()):
    yield 'time', 'time true && /usr/bin/time true'  # the bash keyword and the added binary
    for name, command in spec['apt']['commands'].items():
        yield 'tool-' + name, command
    yield 'manual-cuda-guide', f"rg -c 'cudaLaunchKernelEx|Thread Block Clusters' {WIKI}/manuals/cuda_programming_guide.rst"
    yield 'tirx-kernels-readme', f'head -n 5 {WIKI}/repos/tirx-kernels/README.md && test -d {WIKI}/repos/tirx-kernels/tirx_kernels'
    # Every image path a guide cites exists (all guides share one image).
    cited = sorted({path for guide in (Path(__file__).resolve().parents[1] / 'docs').glob('*.md')
                    for path in re.findall(r'`(/opt/[^`\s]+)`', guide.read_text())})
    yield 'guide-paths', ' && '.join(f'test -e {shlex.quote(path)}' for path in cited)
    for name, entry in record['repositories'].items():
        if name != 'tirx-kernels':
            yield 'repo-' + name, (f"grep -q {entry['commit']} {entry['destination']}/SNAPSHOT.md && "
                                   f"test $(find {entry['destination']} -type f | wc -l) -eq {entry['files'] + 1}")
    yield 'cute-headers', f'test -n "$(rg -l tcgen05 {WIKI}/repos/cutlass/include/cute)"'
    # Files under this task's sandbox masks read as empty here; promotion verifies every provenance
    # file on the extracted rootfs itself.
    yield 'provenance', ("python -c \"import hashlib, json; d=json.load(open('/opt/task-provenance.json')); "
                         f"masked={list(masked)!r}; "
                         "d={p: h for p, h in d.items() if not any(p == m or p.startswith(m + '/') for m in masked)}; "
                         "bad=[p for p, h in d.items() if hashlib.sha256(open(p, 'rb').read()).hexdigest() != h]; "
                         "assert not bad, bad; print(len(d), 'provenance files verified')\"")
    # Tool commands load libcuda.so.1 from the worker's loader directory, which links NVIDIA's stub;
    # its cuInit fails. No other libcuda is left in the image (find stays off the /run tmpfs).
    yield 'no-real-driver', ("test ! -e /usr/local/cuda/compat && "
                             "case $(readlink -f /run/tirx-loader/libcuda.so.1) in */stubs/libcuda.so) ;; *) exit 1;; esac && "
                             "python -c \"import ctypes; assert ctypes.CDLL('libcuda.so.1').cuInit(0) != 0\" && "
                             "test -z \"$(find / -xdev -name 'libcuda.so*' ! -path '*/stubs/*' 2>/dev/null)\"")
    if 'harness' in record:
        # The replaced harness is the one the sandbox imports, at the pinned commit and NumSim ABI.
        harness = record['harness']
        yield 'harness', (f"test \"$(cat /opt/harness-commit.txt)\" = {harness['commit']} && "
                          "python -c \"import tirx_harness, tirx_harness.numsim.abi as a; "
                          "assert tirx_harness.__file__.startswith('/opt/venv/'), tirx_harness.__file__; "
                          f"assert a.NUMSIM_ABI_VERSION == {harness['numsim_abi']}, a.NUMSIM_ABI_VERSION\"")
    if 'numsim_prebuild' in record:
        # The worker copied the image's NumSim dependency builds into this fresh workspace.
        keys = ' '.join(record['numsim_prebuild']['dependency_keys'])
        yield 'numsim-prebuilt', (f'for k in {keys}; do test -f /workspace/.cache/tirx-numsim/build/dependencies/$k/manifest.json '
                                  '|| exit 1; done && test -f /opt/tirx-numsim-build/manifest.json')
    yield 'stub-link', ("cd /tmp && printf '#include <cuda.h>\\nint main(){return cuInit(0)==CUDA_SUCCESS;}\\n' > s.cu && "
                        "nvcc -arch=sm_100a s.cu -o s -L/usr/local/cuda/lib64/stubs -lcuda && "
                        "nvcc -arch=sm_100a -cubin -o s.cubin s.cu && cuobjdump -sass s.cubin > /dev/null")


async def main():
    executor, output = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    spec = json.loads((Path(__file__).with_name('sandbox-additions.json')).read_text())
    rootfs = Path(executor['tasks']['gemm']['rootfs'])
    record = json.loads((rootfs / 'opt/sandbox-additions.json').read_text())
    executor['state_directory'] = str(output / 'workers')
    results, passed = {}, True
    # Every task the executor carries starts and sees its own guide under its own name, the path its
    # prompt cites, and no generic EXPLORATION.md.
    first = next(iter(executor['tasks']))  # its sandbox also runs the image-wide checks
    for task in executor['tasks']:
        guide = get_task(task).sandbox['docs']
        digest = hashlib.sha256((Path(__file__).resolve().parents[1] / 'docs' / guide).read_bytes()).hexdigest()
        # The other registry tasks' guides, task files and oracles are not even listed: the tasks
        # share one node-local extraction, and the worker shows a private /opt view
        # (enroot_worker.opt_view). Files the image itself carries are left out.
        image = {path for t in executor['tasks'] for path in task_mounts(t)
                 if (rootfs / path.lstrip('/')).is_file() and (rootfs / path.lstrip('/')).stat().st_size > 0}
        others = sorted({path for t in executor['tasks'] for path in task_mounts(t)}
                        - set(task_mounts(task)) - image)
        hidden = ' && '.join([*(f'test -s {path}' for path in sorted(task_mounts(task))),
                              *(f'test ! -e {path}' for path in others)]) or 'true'
        task_checks = [('startup', 'true'),
                       ('guide', f'echo "{digest}  /opt/tirx-docs/{guide}" | sha256sum -c - && '
                                 f'test ! -e /opt/tirx-docs/EXPLORATION.md && {hidden}')]
        async with EnrootEnvironment(executor['tasks'][task]['source_image'], task=task, runtime=executor,
                                     log_dir=output / task, memory='8g', workspace_size='2g',
                                     command_timeout=300) as env:
            for name, command in ([*checks(record, spec, executor.get('task_masks', {}).get(task, ())), task_checks[1]]
                                  if task == first else task_checks):
                seed = (env.ready or {}).get('numsim_prebuilt') or {}
                if name == 'numsim-prebuilt' and not seed.get('seeded') and 'different CPU' in seed.get('reason', ''):
                    # The image was prebuilt on another CPU model (an AMD cpuonly build checked on an
                    # Intel node): the worker skips the seed by design and the workspace builds cold.
                    # Only the image's export is checked; prebuild_numsim_layer.py serves such nodes.
                    print(f"{task}/{name}: seed skipped on this CPU ({seed['reason']})", flush=True)
                    command = 'test -f /opt/tirx-numsim-build/manifest.json'
                result = await env.run(command)
                ok = result['exit_code'] == 0 and not result['timed_out']
                passed &= ok
                results[f'{task}/{name}'] = {'command': command, 'passed': ok, **result}
                print(f'{task}/{name}:', 'ok' if ok else f"FAILED {result}", flush=True)
    (output / 'smoke.json').write_text(json.dumps({'passed': passed, 'results': results}, indent=2) + '\n')
    assert passed, 'smoke checks failed'


if __name__ == '__main__':
    asyncio.run(main())
