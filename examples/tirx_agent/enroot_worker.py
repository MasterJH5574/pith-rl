"""Trusted RPC worker, launched in its own Slurm step and outer user namespace.

Only Enroot executes candidate commands. The worker owns a bounded tmpfs
outside the candidate's PID/mount namespaces, so tool calls can share files.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--enroot', default='/usr/bin/enroot')
    parser.add_argument('--rootfs', required=True)
    parser.add_argument('--state', required=True)
    parser.add_argument('--memory', type=int, required=True)
    parser.add_argument('--workspace-size', type=int, required=True)
    parser.add_argument('--cpus', type=int, default=2)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--task', choices=('gemm', 'attention'), default='gemm')
    args = parser.parse_args()
    if not os.environ.get('SLURM_STEP_ID') or step_memory_limit() > args.memory:
        raise RuntimeError('Worker requires its own bounded CPU Slurm step')
    rootfs = Path(args.rootfs).resolve(strict=True)
    if rootfs == Path('/') or not (rootfs / 'usr/bin/prlimit').exists():
        raise RuntimeError('An explicit prepared root filesystem with prlimit is required')
    state = Path(args.state).resolve(strict=True)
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
        'TVM_FFI_CACHE_DIR=/tmp/tvm-ffi', 'TVM_CACHE_DIR=/tmp/tvm-cache',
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
    try:
        while line := sys.stdin.buffer.readline(2_000_001):
            if len(line) > 2_000_000:
                raise RuntimeError('RPC request exceeds limit')
            request = json.loads(line)
            method = request['method']
            if method == 'close':
                break
            if method == 'run':
                argv, limit = ['/bin/sh', '-c', request['command']], 16000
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
