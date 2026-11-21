"""Trusted RPC worker, launched in its own Slurm step and outer user namespace.

Only Enroot executes candidate commands. The worker owns a bounded tmpfs
outside the candidate's PID/mount namespaces, so tool calls can share files.

``judge_prepare`` runs the B200 judge's own ``prepare`` step (compile, source
contract and CPU-side checks, library export) in a fresh Enroot sandbox laid
out as the judge's: read-only /opt/trusted, writable /work, sandbox UID 65534,
no GPU device. The judge then only loads and times the exported libraries.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import resource
import selectors
import stat
import subprocess
import sys
import time

# The judge's trusted entry points and the files they may read: remote_executor.py's lists.
JUDGE_ENTRIES = {'b200_worker.py', 'factory_worker.py', 'attention_worker.py'}
JUDGE_FILES = {'b200_worker.py', 'native_reference.py', 'harness_benchmark_common.py', 'kernel.py',
               'gpu_timing.py', 'factory_worker.py', 'factory_contract.py', 'zoo_reference.py',
               'exploration_contract.py', 'attention_worker.py', 'attention_reference.py'}
# What a prepare step exports for the judge's measure step (remote_executor.ARTIFACTS).
JUDGE_ARTIFACTS = ('prepare.json', 'reference.so', 'candidate.so')
JUDGE_ARTIFACT_LIMIT = 64 * 1024**2
# CUDA libraries a sandbox may load from a private read-only loader directory on LD_LIBRARY_PATH.
# libcuda.so.1 is always NVIDIA's stub, never cuda/compat's real driver; no GPU device is present.
# The judge build exposes only the two the compiler must load (never call), so NVRTC and its
# builtins resolve as in the judge; tool commands also get NVRTC and nvJitLink.
JUDGE_LOADER_NAMES = {'libcuda.so.1', 'libcudart.so.13'}
TOOL_LOADER_NAMES = JUDGE_LOADER_NAMES | {'libnvrtc.so.13', 'libnvJitLink.so.13'}
SANDBOX_UID = 65534
# The judge sandbox's private directories and environment (kcoral.support.sandbox).
JUDGE_PRIVATE = '/work/.kcoral'
JUDGE_PRIVATE_DIRECTORIES = ('home', 'tmp', 'cache', 'cuda', 'triton', 'extensions', 'shm')


def become_sandbox_user(argv):
    """Exec argv as UID/GID 65534 of a new user namespace (only that ID is mapped).

    Enroot then starts unprivileged and keeps this ID, which is what the judge's
    workers require; the namespace grants nothing outside the caller's own.
    """
    os.unshare(os.CLONE_NEWUSER)
    Path('/proc/self/setgroups').write_text('deny')
    Path('/proc/self/uid_map').write_text(f'{SANDBOX_UID} 0 1')
    Path('/proc/self/gid_map').write_text(f'{SANDBOX_UID} 0 1')
    os.execvp(argv[0], argv)


def step_memory_limit():
    relative = Path(Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]).relative_to('/')
    current = Path('/sys/fs/cgroup') / relative
    limits = []
    while any(part.startswith('step_') for part in current.parts):
        file = current / 'memory.max'
        if file.exists() and file.read_text().strip() != 'max':
            limits.append(int(file.read_text()))
        current = current.parent
    if not limits:
        raise RuntimeError('A finite Slurm STEP memory cgroup is required')
    return min(limits)


def execute(argv, *, timeout, limit, input_bytes=None, env=None):
    # A regular temporary input file avoids deadlocks when source is larger
    # than a pipe buffer. It is never mounted into the candidate filesystem.
    import tempfile
    with tempfile.TemporaryFile() as source:
        if input_bytes:
            source.write(input_bytes)
            source.seek(0)
        proc = subprocess.Popen(argv, stdin=source, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=env)
        captured = {'stdout': bytearray(), 'stderr': bytearray()}
        totals = {'stdout': 0, 'stderr': 0}
        deadline = time.monotonic() + timeout
        timed_out = False
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ, 'stdout')
                selector.register(proc.stderr, selectors.EVENT_READ, 'stderr')
                while selector.get_map():
                    if time.monotonic() >= deadline:
                        timed_out = True
                        proc.kill()
                        break
                    for key, _ in selector.select(.1):
                        chunk = os.read(key.fileobj.fileno(), 8192)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        name = key.data
                        totals[name] += len(chunk)
                        cap = limit if name == 'stdout' else 16000
                        captured[name].extend(chunk[:max(0, cap - len(captured[name]))])
            if proc.poll() is None:
                proc.wait(timeout=max(.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()
            proc.stderr.close()
        return {'exit_code': proc.returncode, 'timed_out': timed_out,
                'truncated': totals['stdout'] > limit or totals['stderr'] > 16000,
                'stdout': bytes(captured['stdout']), 'stderr': bytes(captured['stderr'])}


def check_loader(loader, rootfs, names):
    """Validate a {library name: path in the rootfs} map before linking it into a sandbox."""
    if not isinstance(loader, dict) or set(loader) != names:
        raise ValueError('Unexpected loader library')
    for name, target in loader.items():
        resolved = (rootfs / str(target).lstrip('/')).resolve()
        if (not isinstance(target, str) or not target.startswith('/usr/local/cuda-') or '..' in target
                or '/compat/' in target or not resolved.is_file() or not resolved.is_relative_to(rootfs)
                or '/compat/' in str(resolved.relative_to(rootfs))
                or (name == 'libcuda.so.1') != (target.endswith('/stubs/libcuda.so'))):
            raise ValueError('Unexpected loader library: ' + name)
    return loader


def link_loader(directory, loader):
    directory.mkdir()
    for name, target in loader.items():
        (directory / name).symlink_to(target)  # resolved inside the sandbox's root


def read_artifact(path):
    """Read one regular file the sandbox exported, never following its links."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, 'rb') as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > JUDGE_ARTIFACT_LIMIT:
            raise RuntimeError('Exported artifact is not a bounded regular file: ' + path.name)
        return handle.read()


def judge_prepare(request, *, args, rootfs, state, entry_script, environment, count):
    """The judge's prepare step in a fresh sandbox; returns its result and exported libraries."""
    files, entry = request['files'], request['entry']
    large_compile = request.get('large_compile') is True
    if entry not in JUDGE_ENTRIES or entry not in files or 'kernel.py' not in files:
        raise ValueError('Unknown trusted entry')
    if set(files) - JUDGE_FILES or not all(isinstance(v, str) for v in files.values()):
        raise ValueError('Unexpected upload name')
    loader = check_loader(request['loader'], rootfs, JUDGE_LOADER_NAMES)
    build = state / f'judge-build-{count}'
    build.mkdir()
    subprocess.run(['mount', '-t', 'tmpfs', '-o', f'size={args.workspace_size},mode=0755,nosuid,nodev',
                    'tmpfs', str(build)], check=True)
    try:
        trusted, work, libraries, system = (build / name for name in ('trusted', 'work', 'loader', 'system'))
        for directory in (trusted, system / 'mounts.d'):
            directory.mkdir(parents=True)
        for name, source in files.items():
            (trusted / name).write_text(source)
        link_loader(libraries, loader)
        # Owned by the worker's UID, which is 65534 inside the sandbox's namespace.
        work.mkdir(mode=0o700)
        for name in JUDGE_PRIVATE_DIRECTORIES:
            (work / '.kcoral' / name).mkdir(parents=True, mode=0o700)
        # x-create makes /opt/trusted and /work as empty mountpoints in the rootfs on first use,
        # like /opt/tirx-exec.py; the rootfs is remounted read-only before the worker runs.
        (system / 'mounts.d/10-judge-build.fstab').write_text(f"""
/proc /proc none rbind,ro,nosuid,nodev,noexec 0 -1
tmpfs /dev tmpfs x-create=dir,rw,nosuid,noexec,size=1m,mode=755 0 -1
/dev/null /dev/null none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/zero /dev/zero none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/random /dev/random none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/urandom /dev/urandom none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/full /dev/full none x-create=file,bind,rw,nosuid,noexec 0 -1
tmpfs /dev/shm tmpfs x-create=dir,rw,nosuid,nodev,noexec,size=16m,mode=1777 0 -1
tmpfs /tmp tmpfs x-create=dir,rw,nosuid,nodev,size={args.workspace_size},mode=1777 0 -1
tmpfs /run tmpfs x-create=dir,rw,nosuid,nodev,noexec,size=1m 0 -1
{libraries} /run/judge-loader none x-create=dir,bind,ro,nosuid,nodev 0 -1
{trusted} /opt/trusted none x-create=dir,bind,ro,nosuid,nodev 0 -1
{work} /work none x-create=dir,bind,rw,nosuid,nodev 0 -1
""".lstrip())
        # The judge's own limits for this worker (remote_executor._sandboxed); the entry
        # installs them as hard limits and prlimit then sets the same soft CPU limit.
        cpu = (850, 855) if large_compile else (90, 95)
        memory, size = 34359738368, 1073741824
        private = {name: f'{JUDGE_PRIVATE}/{name}' for name in JUDGE_PRIVATE_DIRECTORIES}
        command = [
            'unshare', '--mount', '--pid', '--mount-proc', '--fork', '--kill-child', '--net', '--ipc', '--uts',
            sys.executable, str(Path(__file__).resolve()), '--sandbox-user',
            args.enroot, 'start', '--rc', str(state / 'rc'),
            '--mount', f'{entry_script}:/opt/tirx-exec.py:none:bind,ro,nosuid,nodev,x-create=file', rootfs.name,
            '/usr/bin/env', '-i', 'PATH=/opt/venv/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin',
            'LD_LIBRARY_PATH=/run/judge-loader', f"HOME={private['home']}",
            *(f"{key}={private['tmp']}" for key in ('TMPDIR', 'TMP', 'TEMP')),
            f"XDG_CACHE_HOME={private['cache']}", f"CUDA_CACHE_PATH={private['cuda']}",
            f"TRITON_CACHE_DIR={private['triton']}", f"TORCH_EXTENSIONS_DIR={private['extensions']}",
            f"TVM_FFI_CACHE_DIR={private['cache']}/tvm-ffi", 'PYTHONDONTWRITEBYTECODE=1', 'PYTHONNOUSERSITE=1',
            'OMP_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=2', 'CUDA_VISIBLE_DEVICES=', 'NVIDIA_VISIBLE_DEVICES=void',
            '/usr/bin/python3', '/opt/tirx-exec.py', str(memory), str(size), str(cpu[1]),
            '/usr/bin/env', '-C', '/work', '/usr/bin/prlimit', f'--as={memory}', f'--cpu={cpu[0]}:{cpu[1]}',
            f'--fsize={size}', '--', '/opt/venv/bin/python3', '/opt/trusted/' + entry, 'prepare']
        build_environment = environment | {'ENROOT_SYSCONF_PATH': str(system)}
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        started = time.monotonic()
        result = execute(command, timeout=875 if large_compile else 120, limit=1_000_000, env=build_environment)
        elapsed = time.monotonic() - started
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        exported = {}
        if not (result['exit_code'] or result['timed_out']):
            for name in JUDGE_ARTIFACTS:
                data = read_artifact(work / 'artifacts' / name)
                if data is not None:
                    exported[name] = data
        return result | {
            'artifacts': {name: base64.b64encode(data).decode() for name, data in exported.items()},
            'artifact_sha256': {name: hashlib.sha256(data).hexdigest() for name, data in exported.items()},
            'source_hashes': {name: hashlib.sha256(source.encode()).hexdigest() for name, source in files.items()},
            'worker_cpu_seconds': {'user': round(after.ru_utime - before.ru_utime, 3),
                                   'system': round(after.ru_stime - before.ru_stime, 3)},
            'wall_seconds': round(elapsed, 3), 'large_compile': large_compile}
    finally:
        subprocess.run(['umount', str(build)], check=True)
        build.rmdir()


def main():
    if sys.argv[1:2] == ['--sandbox-user']:
        return become_sandbox_user(sys.argv[2:])
    parser = argparse.ArgumentParser()
    parser.add_argument('--enroot', default='/usr/bin/enroot')
    parser.add_argument('--rootfs', required=True)
    parser.add_argument('--state', required=True)
    parser.add_argument('--memory', type=int, required=True)
    parser.add_argument('--workspace-size', type=int, required=True)
    parser.add_argument('--cpus', type=int, default=2)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--task', choices=('gemm', 'attention'), default='gemm')
    parser.add_argument('--loader', required=True, help='JSON {library name: path in the rootfs}')
    args = parser.parse_args()
    if not os.environ.get('SLURM_STEP_ID') or step_memory_limit() > args.memory:
        raise RuntimeError('Worker requires its own bounded CPU Slurm step')
    rootfs = Path(args.rootfs).resolve(strict=True)
    if rootfs == Path('/') or not (rootfs / 'usr/bin/prlimit').exists():
        raise RuntimeError('An explicit prepared root filesystem with prlimit is required')
    state = Path(args.state).resolve(strict=True)
    loader = check_loader(json.loads(args.loader), rootfs, TOOL_LOADER_NAMES)
    # mount is trusted setup, before reading any candidate request. This mount
    # exists only in the worker's private mount namespace.
    subprocess.run(['mount', '--make-rprivate', '/'], check=True)
    workspace = state / 'workspace'
    workspace.mkdir()
    subprocess.run(['mount', '-t', 'tmpfs', '-o', f'size={args.workspace_size},mode=1777,nosuid,nodev',
                    'tmpfs', str(workspace)], check=True)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:args.cpus])
    system = state / 'system'
    (system / 'mounts.d').mkdir(parents=True)
    for directory in ('user', 'runtime', 'home'):
        (state / directory).mkdir()
    link_loader(state / 'loader', loader)
    fstab = rootfs / 'etc/fstab'
    if fstab.exists() and any(line.strip() and not line.lstrip().startswith('#') for line in fstab.read_text().splitlines()):
        raise RuntimeError('Rollout rootfs must not supply additional mounts')
    (system / 'mounts.d/10-isolated.fstab').write_text(f"""
/proc /proc none rbind,ro,nosuid,nodev,noexec 0 -1
tmpfs /dev tmpfs x-create=dir,rw,nosuid,noexec,size=1m,mode=755 0 -1
/dev/null /dev/null none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/zero /dev/zero none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/urandom /dev/urandom none x-create=file,bind,rw,nosuid,noexec 0 -1
tmpfs /dev/shm tmpfs x-create=dir,rw,nosuid,nodev,noexec,size=16m,mode=1777 0 -1
tmpfs /tmp tmpfs x-create=dir,rw,nosuid,nodev,size={args.workspace_size},mode=1777 0 -1
tmpfs /run tmpfs x-create=dir,rw,nosuid,nodev,noexec,size=1m 0 -1
{state / 'loader'} /run/tirx-loader none x-create=dir,bind,ro,nosuid,nodev 0 -1
{workspace} /workspace none x-create=dir,bind,rw,nosuid,nodev 0 -1
""".lstrip())
    rc = state / 'rc'
    rc.write_text('exec "$@"\n')
    entry = Path(__file__).with_name('enroot_entry.py').resolve()
    environment = {'PATH': '/usr/bin:/bin:/usr/sbin:/sbin', 'HOME': str(state / 'home'),
        'ENROOT_SYSCONF_PATH': str(system), 'ENROOT_CONFIG_PATH': str(state / 'user'),
        'ENROOT_RUNTIME_PATH': str(state / 'runtime'), 'ENROOT_DATA_PATH': str(rootfs.parent),
        'ENROOT_MOUNT_HOME': 'no', 'ENROOT_LOGIN_SHELL': 'no', 'ENROOT_ROOTFS_WRITABLE': 'no',
        'NVIDIA_VISIBLE_DEVICES': 'void', 'CUDA_VISIBLE_DEVICES': ''}
    base = ['unshare', '--mount', '--pid', '--mount-proc', '--fork', '--kill-child',
        '--net', '--ipc', '--uts', args.enroot, 'start', '--root', '--rc', str(rc),
        '--mount', f'{entry}:/opt/tirx-exec.py:none:bind,ro,nosuid,nodev,x-create=file', rootfs.name,
        '/usr/bin/env', '-i', 'PATH=/opt/venv/bin:/opt/cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin',
        'HOME=/workspace', 'CARGO_HOME=/workspace/cargo', 'RUSTUP_HOME=/opt/rustup', f'TIRX_TASK={args.task}',
        'CARGO_NET_OFFLINE=true',
        f'OMP_NUM_THREADS={args.cpus}', f'OPENBLAS_NUM_THREADS={args.cpus}',
        'TVM_FFI_CACHE_DIR=/tmp/tvm-ffi', 'TVM_CACHE_DIR=/tmp/tvm-cache', 'LD_LIBRARY_PATH=/run/tirx-loader',
        'CUDA_VISIBLE_DEVICES=', 'NVIDIA_VISIBLE_DEVICES=void',
        '/usr/bin/python3', '/opt/tirx-exec.py', str(args.memory), str(args.workspace_size), str(args.timeout)]
    if args.task == 'attention':
        position = base.index(rootfs.name)
        base[position:position] = ['--mount',
            f'{rootfs}/opt/tirx-docs/ATTENTION.md:/opt/tirx-docs/EXPLORATION.md:none:bind,ro,nosuid,nodev']
    startup = execute(base + ['/bin/true'], timeout=15, limit=16000, env=environment)
    if startup['exit_code'] or startup['timed_out']:
        raise RuntimeError(f'Enroot startup failed: {startup}')
    print(json.dumps({'ready': True, 'memory_limit': step_memory_limit(),
                      'cpus': sorted(os.sched_getaffinity(0))}), flush=True)
    builds = 0
    try:
        while line := sys.stdin.buffer.readline(2_000_001):
            if len(line) > 2_000_000:
                raise RuntimeError('RPC request exceeds limit')
            request = json.loads(line)
            method = request['method']
            if method == 'close':
                break
            if method == 'judge_prepare':
                builds += 1
                result = judge_prepare(request, args=args, rootfs=rootfs, state=state, entry_script=entry,
                                       environment=environment, count=builds)
                if result['exit_code'] or result['timed_out']:
                    health = execute(base + ['/bin/true'], timeout=15, limit=16000, env=environment)
                    if health['exit_code'] or health['timed_out']:
                        result['infrastructure_error'] = 'Independent Enroot startup probe failed'
                result['stdout'] = base64.b64encode(result['stdout']).decode()
                result['stderr'] = result['stderr'].decode(errors='replace')
                print(json.dumps(result), flush=True)
                continue
            if method == 'run':
                argv, limit = ['/bin/bash', '-c', request['command']], 16000
            elif method == 'artifact':
                argv, limit = ['/bin/cat', '/workspace/kernel.py'], 1_000_000
            elif method == 'snapshot':
                argv = ['/bin/tar', '--exclude=./cargo', '--exclude=./.cache', '-C', '/workspace', '-cf', '-', '.']
                limit = 64 * 1024**2
            elif method == 'cpu_gate':
                argv = ['/bin/sh', '-c', 'mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/ && python /opt/cpu_gate.py']
                limit = 1_000_000
            else:
                raise ValueError('Unknown RPC method')
            result = execute(base + argv, timeout=args.timeout, limit=limit, env=environment,
                             input_bytes=request.get('source', '').encode())
            if result['exit_code'] or result['timed_out']:
                health = execute(base + ['/bin/true'], timeout=15, limit=16000, env=environment)
                if health['exit_code'] or health['timed_out']:
                    result['infrastructure_error'] = 'Independent Enroot startup probe failed'
            result['stdout'] = base64.b64encode(result['stdout']).decode()
            result['stderr'] = result['stderr'].decode(errors='replace')
            print(json.dumps(result), flush=True)
    finally:
        subprocess.run(['umount', str(workspace)], check=True)


if __name__ == '__main__':
    main()
