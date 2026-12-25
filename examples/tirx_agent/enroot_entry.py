"""Trusted final entry: drop privileges and install limits before candidate exec."""
import ctypes
import errno
import os
import resource
import sys


# The standard names of a process's own descriptors, which bash's <(...) and scripts that read /dev/stdin use. The sandbox's
# /dev is an empty tmpfs with a few devices.
DESCRIPTORS = {'fd': '/proc/self/fd', 'stdin': '/proc/self/fd/0', 'stdout': '/proc/self/fd/1', 'stderr': '/proc/self/fd/2'}


def link_descriptors(directory='/dev'):
    """Links to what /proc already shows each process: they reach nothing else. The judge's build sandbox runs as
    another user than its /dev's owner and stays without them."""
    if os.getuid() != 0:
        return
    for name, target in DESCRIPTORS.items():
        try:
            os.symlink(target, os.path.join(directory, name))
        except FileExistsError:
            pass


def main():
    memory, storage, timeout = map(int, sys.argv[1:4])
    program = sys.argv[4:]
    libc = ctypes.CDLL(None, use_errno=True)
    link_descriptors()
    # Root is only a user-namespace mapping, but its namespace capabilities
    # would still permit remounting the runtime. Drop bounding and active sets.
    if libc.prctl(38, 1, 0, 0, 0):  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), 'PR_SET_NO_NEW_PRIVS')
    # The judge's build sandbox runs as unprivileged UID 65534, which lacks CAP_SETPCAP and so
    # cannot shrink its bounding set; it must then hold no capability at all (checked below).
    bounded = True
    for cap in range(64):
        if libc.prctl(24, cap, 0, 0, 0):
            error = ctypes.get_errno()
            if error == errno.EPERM and os.getuid() != 0:
                bounded = False
            elif error != errno.EINVAL:
                raise OSError(error, 'PR_CAPBSET_DROP')
    class Header(ctypes.Structure):
        _fields_ = [('version', ctypes.c_uint32), ('pid', ctypes.c_int)]
    class Data(ctypes.Structure):
        _fields_ = [('effective', ctypes.c_uint32), ('permitted', ctypes.c_uint32), ('inheritable', ctypes.c_uint32)]
    if libc.capset(ctypes.byref(Header(0x20080522, 0)), (Data * 2)()):
        raise OSError(ctypes.get_errno(), 'capset')
    if not bounded:
        with open('/proc/self/status') as status:
            fields = dict(line.split(':', 1) for line in status if ':' in line)
        if any(int(fields[key], 16) for key in ('CapInh', 'CapPrm', 'CapEff', 'CapAmb')):
            raise PermissionError('Unprivileged sandbox user still holds capabilities')
    for kind, value in ((resource.RLIMIT_AS, memory), (resource.RLIMIT_NPROC, 128),
                        (resource.RLIMIT_CPU, timeout), (resource.RLIMIT_FSIZE, storage),
                        (resource.RLIMIT_NOFILE, 1024), (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(kind, (value, value))
    lib = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    context = lib.seccomp_init(0x7fff0000)
    if not context:
        raise RuntimeError('seccomp_init failed')
    try:
        for name in ('sched_setaffinity', 'ptrace', 'process_vm_readv', 'process_vm_writev',
                     'keyctl', 'add_key', 'request_key', 'bpf', 'perf_event_open', 'userfaultfd',
                     'unshare', 'setns', 'mount', 'umount2', 'pivot_root', 'chroot',
                     'fsopen', 'fsconfig', 'fsmount', 'fspick', 'open_tree', 'move_mount', 'mount_setattr'):
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number < 0 or lib.seccomp_rule_add(context, 0x00050000 | errno.EPERM, number, 0):
                raise RuntimeError(f'Cannot restrict {name}')
        # clone3 hides flags behind a pointer: force the libc clone fallback.
        number = lib.seccomp_syscall_resolve_name(b'clone3')
        if number < 0 or lib.seccomp_rule_add(context, 0x00050000 | errno.ENOSYS, number, 0):
            raise RuntimeError('Cannot restrict clone3')
        class Compare(ctypes.Structure):
            _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_int),
                        ('datum_a', ctypes.c_uint64), ('datum_b', ctypes.c_uint64)]
        lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                              ctypes.c_uint, ctypes.POINTER(Compare)]
        number = lib.seccomp_syscall_resolve_name(b'clone')
        for flag in (0x00020000, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000):
            rule = Compare(0, 7, flag, flag)  # SCMP_CMP_MASKED_EQ
            if lib.seccomp_rule_add_array(context, 0x00050000 | errno.EPERM, number, 1, ctypes.byref(rule)):
                raise RuntimeError('Cannot restrict namespace clone')
        if lib.seccomp_load(context):
            raise RuntimeError('Cannot load seccomp policy')
    finally:
        lib.seccomp_release(context)
    # A process group signal reaches the group's processes in every namespace: in the worker's group, `kill 0` in a
    # command ended the worker. The worker itself stops a command by its first process (enroot_worker.execute).
    os.setsid()
    os.chdir('/workspace')
    os.execvpe(program[0], program, os.environ)


if __name__ == '__main__':
    main()
