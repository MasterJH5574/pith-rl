"""Our build of a candidate for the B200 judge: the judge's own ``prepare`` step on our CPUs.

The trusted worker (``b200_worker.py``/``attention_worker.py``) compiles reference and
candidate for sm_100a, applies the source contract and CPU-side checks, and exports the
libraries its GPU ``measure`` step loads. Here it runs unchanged, in a fresh sandbox laid out
as the judge's (read-only /opt/trusted, writable /work, UID 65534, no GPU device) with the
judge's resource limits, but for CPU time (PREPARE_CPU). The result has the worker's exit code and output, CPU and wall
seconds, the exported artifacts as bytes and their sha256 digests.
"""
import asyncio
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile
import tempfile

from .environment import SandboxInfrastructureError, make_environment

ARTIFACTS = ('prepare.json', 'reference.so', 'candidate.so')
# The prepare step's RLIMIT_CPU (soft, hard) and wall seconds, by large_compile. It is our build of
# the candidate (tvm.compile and export, no GPU), so it has its own budget, not the judge measure's
# kernel budget (90 s; remote_executor._cpu_limits, which still holds the candidate's GPU phases).
# The worker runs as its sandbox's PID 1, so the soft limit's SIGXCPU is dropped and the hard limit's
# SIGKILL ends it (gpu_worker_killed). v12 builds (3422 kernels): p50 5.4 s, p99 24.5 s, max 80.9 s
# (258 s with large_compile); the two the old 95 s ended took 94-99 s and 177-204 s on a cpuonly
# node, and a gdn_decode tvm.compile alone 131 s. 600 s still ends a runaway build, whose outcome kcoral_evaluator._build
# keeps for its retries rather than building it again.
# enroot_worker.py holds a copy (JUDGE_PREPARE_CPU, JUDGE_PREPARE_SECONDS), test_b200 the match.
PREPARE_CPU = {False: (600, 605), True: (850, 855)}
BUILD_TIMEOUT = {False: 660, True: 875}


async def build_judge_artifacts(runtime, image, task, files, entry, *, large_compile=False, log_dir=None):
    if runtime['backend'] == 'enroot':
        # make_environment places the build on a node of the run's sandbox placement, if any.
        async with make_environment(image, task=task, runtime=runtime, log_dir=log_dir, memory='16g',
                                    workspace_size='2g', command_timeout=900) as env:
            return await env.judge_prepare(files, entry, large_compile=large_compile)
    if runtime['backend'] == 'docker':
        return await asyncio.to_thread(docker_prepare, image, files, entry, large_compile)
    raise SandboxInfrastructureError(f"Unknown sandbox backend: {runtime['backend']}")


def docker_command(image, trusted, loader, entry, large_compile):
    """A fresh read-only container as 65534: the judge's paths, environment and limits."""
    cpu = '%d:%d' % PREPARE_CPU[large_compile]
    private = '/work/.kcoral'
    environment = {
        'PATH': '/opt/venv/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin',
        'LD_LIBRARY_PATH': '/run/judge-loader', 'HOME': f'{private}/home',
        'TMPDIR': f'{private}/tmp', 'TMP': f'{private}/tmp', 'TEMP': f'{private}/tmp',
        'XDG_CACHE_HOME': f'{private}/cache', 'CUDA_CACHE_PATH': f'{private}/cuda',
        'TRITON_CACHE_DIR': f'{private}/triton', 'TORCH_EXTENSIONS_DIR': f'{private}/extensions',
        'TVM_FFI_CACHE_DIR': f'{private}/cache/tvm-ffi', 'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONNOUSERSITE': '1', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
        'CUDA_VISIBLE_DEVICES': '', 'NVIDIA_VISIBLE_DEVICES': 'void'}
    # The worker's stdout and stderr go to files; the container's stdout is a tar of the results.
    script = ('mkdir -p /work/.kcoral/home /work/.kcoral/tmp /work/.kcoral/cache /work/.kcoral/cuda '
              '/work/.kcoral/triton /work/.kcoral/extensions /work/.kcoral/shm /work/.result && cd /work && '
              f'/usr/bin/prlimit --as=34359738368 --cpu={cpu} --fsize=1073741824 -- '
              f'/opt/venv/bin/python3 /opt/trusted/{entry} prepare >/work/.result/stdout 2>/work/.result/stderr; '
              'echo $? >/work/.result/exit_code; '
              'for name in ' + ' '.join(ARTIFACTS) + '; do '
              'if [ -f "artifacts/$name" ] && [ ! -L "artifacts/$name" ]; then cp "artifacts/$name" /work/.result/; fi; '
              'done; tar -C /work/.result -cf - .')
    command = ['docker', 'run', '--rm', '-i', '--pull=never', '--runtime=runc', '--network=none',
               '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=65534:65534',
               '--memory=16g', '--cpus=2', '--pids-limit=256',
               '--tmpfs', '/work:rw,exec,size=2g,mode=1777', '--tmpfs', '/tmp:rw,exec,size=2g,mode=1777',
               '-v', f'{trusted}:/opt/trusted:ro', '-v', f'{loader}:/run/judge-loader:ro']
    for key, value in environment.items():
        command += ['-e', f'{key}={value}']
    return command + ['--entrypoint', '/bin/sh', image, '-c', script]


def docker_prepare(image, files, entry, large_compile):
    from .enroot_environment import JUDGE_LOADER
    with tempfile.TemporaryDirectory(prefix='tirx-judge-build-') as directory:
        trusted, loader = Path(directory, 'trusted'), Path(directory, 'loader')
        trusted.mkdir()
        loader.mkdir()
        for name, source in files.items():
            (trusted / name).write_text(source)
            (trusted / name).chmod(0o644)
        trusted.chmod(0o755)
        for name, target in JUDGE_LOADER.items():
            (loader / name).symlink_to(target)
        loader.chmod(0o755)
        try:
            proc = subprocess.run(docker_command(image, trusted, loader, entry, large_compile),
                                  capture_output=True, timeout=BUILD_TIMEOUT[large_compile] + 30)
        except subprocess.TimeoutExpired:
            # The container is killed with its client; the result is never a verdict.
            return {'exit_code': None, 'timed_out': True, 'truncated': False, 'stdout': '', 'stderr': '',
                    'artifacts': {}, 'artifact_sha256': {}, 'large_compile': large_compile,
                    'source_hashes': {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()}}
    if proc.returncode:
        raise SandboxInfrastructureError('Docker judge build failed: ' + proc.stderr.decode(errors='replace')[-2500:])
    results = {}
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as archive:
        for member in archive.getmembers():
            if member.isfile():
                results[Path(member.name).name] = archive.extractfile(member).read()
    artifacts = {name: results[name] for name in ARTIFACTS if name in results}
    return {'exit_code': int(results['exit_code']), 'timed_out': False, 'truncated': False,
            'stdout': results['stdout'].decode(errors='replace'), 'stderr': results['stderr'].decode(errors='replace'),
            'artifacts': artifacts, 'artifact_sha256': {k: hashlib.sha256(v).hexdigest() for k, v in artifacts.items()},
            'large_compile': large_compile,
            'source_hashes': {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()}}


def describe(build):
    """The build without its artifact bytes, for evidence files."""
    return {key: value for key, value in build.items() if key != 'artifacts'}
