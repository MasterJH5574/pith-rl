"""CPU-only, trusted Enroot isolation probe; no generated code is executed."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rootfs', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Run in a CPU Slurm step')
    root = Path(args.rootfs).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='tirx-enroot-probe-') as directory:
        state = Path(directory)
        for name in ('system/mounts.d', 'user', 'runtime', 'home'):
            (state / name).mkdir(parents=True)
        # Override system/user hooks entirely. Never bind host /home, /sys,
        # /dev/shm, network credentials, or a container-daemon socket.
        (state / 'system/mounts.d/10-isolated.fstab').write_text('''
/proc /proc none rbind,ro,nosuid,nodev,noexec 0 -1
tmpfs /dev tmpfs x-create=dir,rw,nosuid,noexec,size=1m,mode=755 0 -1
/dev/null /dev/null none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/zero /dev/zero none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/urandom /dev/urandom none x-create=file,bind,rw,nosuid,noexec 0 -1
tmpfs /dev/shm tmpfs x-create=dir,rw,nosuid,nodev,noexec,size=16m,mode=1777 0 -1
tmpfs /tmp tmpfs x-create=dir,rw,nosuid,nodev,size=16m,mode=1777 0 -1
tmpfs /workspace tmpfs x-create=dir,rw,nosuid,nodev,size=16m,mode=1777 0 -1
tmpfs /run tmpfs x-create=dir,rw,nosuid,nodev,noexec,size=1m 0 -1
'''.lstrip())
        env = {**os.environ, 'ENROOT_SYSCONF_PATH': str(state / 'system'),
               'ENROOT_CONFIG_PATH': str(state / 'user'), 'ENROOT_RUNTIME_PATH': str(state / 'runtime'),
               'ENROOT_DATA_PATH': str(root.parent), 'ENROOT_MOUNT_HOME': 'no',
               'ENROOT_LOGIN_SHELL': 'no', 'ENROOT_ROOTFS_WRITABLE': 'no',
               'NVIDIA_VISIBLE_DEVICES': 'void', 'CUDA_VISIBLE_DEVICES': '',
               'TIRX_PROBE_SECRET': 'must-not-leak'}
        probe = '''
import json, os, pathlib, socket, subprocess
p=pathlib.Path
status=dict(line.split(':',1) for line in p('/proc/self/status').read_text().splitlines() if ':' in line)
readonly=False
try: p('/usr/tirx-probe').write_text('x')
except OSError: readonly=True
print(json.dumps({'uid':os.getuid(),'cap_eff':status['CapEff'].strip(),
 'no_new_privs':status['NoNewPrivs'].strip(),
 'processes':[x.name for x in p('/proc').iterdir() if x.name.isdigit()],
 'interfaces':socket.if_nameindex(), 'host_secret_visible':'TIRX_PROBE_SECRET' in os.environ,
 'gpu_visible':bool(list(p('/dev').glob('nvidia*'))),
 'readonly':readonly,'workspace_bytes':os.statvfs('/workspace').f_blocks*os.statvfs('/workspace').f_frsize,
 'nested_userns_exit':subprocess.run(['unshare','--user','--map-root-user','true'],capture_output=True).returncode}))
'''
        command = ['unshare', '--user', '--map-root-user', '--mount', '--pid', '--mount-proc',
                   '--fork', '--kill-child', '--net', '--ipc', '--uts',
                   'enroot', 'start', '--root', root.name, '/usr/bin/env', '-i',
                   'PATH=/usr/bin:/bin', 'HOME=/workspace', '/usr/bin/python3', '-c', probe]
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
        report = {'exit_code': result.returncode, 'stderr': result.stderr,
                  'stdout': result.stdout, 'host': os.uname().nodename,
                  'step': os.environ['SLURM_STEP_ID']}
        Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
