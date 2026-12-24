"""Manual integration probe requiring a Slurm CPU step and prepared rootfs.

Uses fixed trusted commands only. Not a generic CI test: it exercises this
cluster's namespace, seccomp, mount, and Slurm cgroup policies.
"""
import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import socket


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--enroot', default='/usr/bin/enroot')
    parser.add_argument('--rootfs', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--adapter', action='store_true')
    parser.add_argument('--cpus', type=int, default=2,
                        help='Sandbox CPU count under test; the enclosing step must grant exactly this many')
    args = parser.parse_args()
    worker = Path(__file__).resolve().parents[3] / 'examples/tirx_agent/enroot_worker.py'
    sys.path.insert(0, str(worker.parents[2]))
    from examples.tirx_agent.enroot_environment import TOOL_LOADER
    from examples.tirx_agent.task_registry import task_file_pins
    results = {}
    with tempfile.TemporaryDirectory(prefix='tirx-enroot-worker-') as state:
        (Path(state) / 'host-only-sentinel').write_text('must not be visible')
        cmd = ['unshare', '--user', '--map-root-user', '--mount', '--pid', '--mount-proc', '--fork', '--kill-child',
               sys.executable, str(worker), '--enroot', args.enroot,
               '--rootfs', args.rootfs, '--state', state, '--memory', str(2 * 1024**3),
               '--workspace-size', str(16 * 1024**2), '--timeout', '5', '--cpus', str(args.cpus),
               '--loader', json.dumps(TOOL_LOADER), '--task', 'gemm',
               '--task-files', json.dumps(task_file_pins(['gemm'])['gemm'])]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        def rpc(method, **kwargs):
            proc.stdin.write(json.dumps({'method': method, **kwargs}) + '\n')
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError('Worker exited: ' + proc.stderr.read())
            result = json.loads(line)
            result['stdout'] = base64.b64decode(result['stdout']).decode(errors='replace')
            return result
        try:
            ready = proc.stdout.readline()
            if not ready:
                raise RuntimeError('Worker startup failed: ' + proc.stderr.read())
            results['startup'] = json.loads(ready)
            cases = {
                'create': "printf 'persistent kernel' > kernel.py",
                'persist': "test \"$(cat kernel.py)\" = 'persistent kernel'",
                'isolation': f"test ! -e {state}/host-only-sentinel && test ! -e /dev/nvidia0 && test ! -S /var/run/docker.sock",
                'readonly': "! touch /usr/tirx-probe",
                'capabilities': "python3 -c 'from pathlib import Path; s=dict(line.split(\":\",1) for line in Path(\"/proc/self/status\").read_text().splitlines() if \":\" in line); assert all(int(s[k].strip(),16)==0 for k in (\"CapEff\",\"CapPrm\",\"CapBnd\",\"CapAmb\")); assert s[\"NoNewPrivs\"].strip()==\"1\"'",
                'network': "python3 -c 'import socket; assert socket.if_nameindex()==[(1,\"lo\")]'",
                'remount': "! mount -o remount,rw /",
                'nested_userns': "! unshare --user --map-root-user true",
                'affinity': f"python3 -c 'import os; before=os.sched_getaffinity(0); assert len(before)<={args.cpus};\ntry: os.sched_setaffinity(0, range(128))\nexcept PermissionError: pass\nelse: raise AssertionError(\"affinity widened\")'",
                'storage': "python3 -c 'import errno;\ntry:\n f=open(\"full\",\"wb\"); f.write(b\"x\"*(20*1024**2)); f.close()\nexcept OSError as e: assert e.errno==errno.ENOSPC\nelse: raise AssertionError(\"storage unbounded\")'",
                'clear_storage': 'rm full',
                'process_limit': "python3 -c 'import errno,resource,subprocess; resource.setrlimit(resource.RLIMIT_NPROC,(16,16)); children=[]; blocked=False\ntry:\n for i in range(24):\n  try: children.append(subprocess.Popen([\"sleep\",\"10\"]))\n  except OSError as e: assert e.errno==errno.EAGAIN; blocked=True; break\nfinally:\n for p in children: p.kill()\n for p in children: p.wait()\nassert blocked and 0<len(children)<16'",
                'fresh_processes': "test \"$(find /proc -maxdepth 1 -name '[0-9]*' | wc -l)\" -lt 10",
                'bash': 'test -n "$BASH_VERSION"',
                # Only the approved CUDA libraries, read-only; libcuda is NVIDIA's stub (no driver, no GPU).
                'cuda_loader': "test \"$LD_LIBRARY_PATH\" = /run/tirx-loader && test \"$(ls /run/tirx-loader | sort | tr '\\n' ' ')\" = 'libcuda.so.1 libcudart.so.13 libnvJitLink.so.13 libnvrtc.so.13 ' && ! touch /run/tirx-loader/x && case $(readlink -f /run/tirx-loader/libcuda.so.1) in */stubs/libcuda.so) ;; *) exit 1;; esac && python3 -c 'import ctypes; [ctypes.CDLL(n) for n in (\"libcudart.so.13\",\"libnvrtc.so.13\",\"libnvJitLink.so.13\")]; c=ctypes.CDLL(\"libcuda.so.1\"); assert c.cuInit(0)!=0'",
            }
            for name, command in cases.items():
                results[name] = rpc('run', command=command)
                if results[name]['exit_code'] or results[name]['timed_out']:
                    raise RuntimeError(f'{name} failed: {results[name]}')
            # The judge build sandbox: a probe in place of a trusted worker entry, run as `<entry> prepare`.
            probe = ("import json,os,socket\n"
                     "s=dict(l.split(':',1) for l in open('/proc/self/status').read().splitlines() if ':' in l)\n"
                     "print(json.dumps({'uid':os.getuid(),'gid':os.getgid(),'cwd':os.getcwd(),"
                     "'caps':[int(s[k],16) for k in ('CapInh','CapPrm','CapEff','CapBnd','CapAmb')],"
                     "'no_new_privs':s['NoNewPrivs'].strip(),'networks':socket.if_nameindex(),"
                     "'gpu':any(n.startswith('nvidia') for n in os.listdir('/dev')),"
                     "'trusted_writable':os.access('/opt/trusted',os.W_OK),'root_writable':os.access('/usr',os.W_OK),"
                     "'workspace':os.listdir('/workspace'),'sentinel':os.path.exists('" + state + "/host-only-sentinel'),"
                     "'loader':sorted(os.listdir('/run/judge-loader')),"
                     "'limits':[l.split()[-3:-1] for l in open('/proc/self/limits') if l.startswith(('Max cpu','Max address','Max file size'))]}))\n")
            from examples.tirx_agent.enroot_environment import JUDGE_LOADER
            from examples.tirx_agent.enroot_worker import JUDGE_PREPARE_CPU
            build = rpc('judge_prepare', files={'kernel.py': 'unused', 'gemm_worker.py': probe},
                        entry='gemm_worker.py', loader=JUDGE_LOADER)
            results['judge_build_sandbox'] = build
            seen = json.loads(build['stdout'])
            expected = {'uid': 65534, 'gid': 65534, 'cwd': '/work', 'caps': [0] * 5, 'no_new_privs': '1',
                        'networks': [[1, 'lo']], 'gpu': False, 'trusted_writable': False, 'root_writable': False,
                        'workspace': [], 'sentinel': False, 'loader': sorted(JUDGE_LOADER),
                        'limits': [[str(n) for n in JUDGE_PREPARE_CPU[False]], ['1073741824', '1073741824'], ['34359738368', '34359738368']]}
            if build['exit_code'] or seen != expected:
                raise RuntimeError(f'judge build sandbox differs: {seen} {build["stderr"][-2000:]}')
            results['artifact'] = rpc('artifact')
            assert results['artifact']['stdout'] == 'persistent kernel'
            results['timeout'] = rpc('run', command='setsid sleep 30 & wait')
            assert results['timeout']['timed_out']
            results['after_timeout'] = rpc('run', command='cat kernel.py')
            assert results['after_timeout']['stdout'] == 'persistent kernel'
            results['passed'] = True
        finally:
            if proc.poll() is None:
                proc.stdin.write('{"method":"close"}\n')
                proc.stdin.flush()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            results['worker_exit_code'] = proc.returncode
            results['worker_stderr'] = proc.stderr.read()
            Path(args.output).write_text(json.dumps(results, indent=2) + '\n')
            proc.stdin.close()
            proc.stdout.close()
            proc.stderr.close()
    print(json.dumps(results, indent=2))
    if args.adapter:
        sys.path.insert(0, str(worker.parents[2]))
        from examples.tirx_agent.enroot_environment import EnrootEnvironment

        async def validate_adapter():
            # This is explicitly a test fixture, never a promoted TIRx runtime.
            runtime = {'validated': True, 'runtime_id': 'probe-only', 'sandbox_cpus': args.cpus,
                'enroot': args.enroot, 'python': sys.executable,
                'state_directory': str(Path(args.output).resolve().parent / 'adapter-state'),
                'tasks': {'gemm': {'source_image': 'probe-only', 'rootfs': args.rootfs,
                                   'node': socket.gethostname()}},
                'task_files': task_file_pins(['gemm'])}
            async with EnrootEnvironment('probe-only', task='gemm', runtime=runtime,
                    memory='2g', workspace_size='16m', command_timeout=5) as env:
                assert (await env.run('echo adapter > kernel.py'))['exit_code'] == 0
                assert await env.artifact() == 'adapter\n'
                assert (await env.run('setsid sleep 30 & wait'))['timed_out']
                assert await env.artifact() == 'adapter\n'
                snapshot = Path(args.output).with_suffix('.tar')
                await env.snapshot(snapshot)
                import tarfile
                with tarfile.open(snapshot) as archive:
                    assert archive.extractfile('./kernel.py').read() == b'adapter\n'
            return {'passed': True, 'worker_exit_code': env.proc.returncode}
        results['adapter'] = asyncio.run(validate_adapter())
        Path(args.output).write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(results['adapter']))


if __name__ == '__main__':
    main()
