"""Trusted kcoral entry points. Candidate execution is confined to a fresh bwrap.

An evaluation is one kcoral program. The client has already run the worker's
``prepare`` step (compile for sm_100a, source contract, CPU-side checks) in its
own CPU sandbox and uploads the exported libraries as files, which releases the
GPU lease. ``measure_isolated`` then holds the lease only to load them, test
correctness and time them in a sandbox that has the GPU.
"""

import time as _time

# When kcoral imported this module (under the GPU lease); with the measure marks it splits the
# request's lease hold. All on this worker's monotonic clock.
LOADED = _time.monotonic()
ENTRIES = {'probe_worker.py', 'b200_worker.py', 'factory_worker.py', 'attention_worker.py'}
ALLOWED = {'probe_worker.py', 'b200_worker.py', 'native_reference.py',
           'harness_benchmark_common.py', 'kernel.py', 'gpu_timing.py', 'factory_worker.py', 'factory_contract.py', 'zoo_reference.py', 'exploration_contract.py', 'attention_worker.py', 'attention_reference.py'}
# What a prepare step may hand to its measure step; anything else stays in its sandbox.
ARTIFACTS = ('prepare.json', 'reference.so', 'candidate.so')
# Where the client uploads them, relative to the request workspace.
UPLOADS = 'prepared'

ISOLATION = 'fresh bubblewrap: unshared PID/network/user/mount; readonly runtime and sources'


def _check(files, entry):
    # These bytes come from controller-owned setup files, never model tool arguments.
    if entry not in ENTRIES:
        raise ValueError('Unknown trusted entry')
    if set(files) - ALLOWED:
        raise ValueError('Unexpected upload name')


def _runtime_paths():
    import pathlib
    import tvm_tirx as tvm
    import tvm_tirx.base
    tvm_python = pathlib.Path(tvm.__file__).parent.parent
    tvm_lib = pathlib.Path(tvm.base._LOADED_LIBS["tvm_tirx_compiler"]._name).resolve().parent
    return tvm_python, tvm_lib


def _children():
    """Every child of this process, from all threads, including zombies."""
    import pathlib
    found = set()
    for task in pathlib.Path('/proc/self/task').iterdir():
        try:
            found.update(map(int, (task / 'children').read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            pass
    return found


def _reap_new_children(existing, grace=2.0):
    """Wait for (and after ``grace`` kill) every child not in ``existing``; never block."""
    import os
    import signal
    import time
    deadline, killed = time.monotonic() + grace, False
    while True:
        pending = _children() - existing
        for pid in pending:
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass
        pending = _children() - existing
        if not pending:
            return
        if time.monotonic() >= deadline:
            if killed:
                return  # kcoral still sees it and retires this worker, as before
            for pid in pending:
                try:
                    os.kill(pid, signal.SIGKILL)  # our unreaped child: its PID cannot be reused
                except ProcessLookupError:
                    pass
            deadline, killed = time.monotonic() + grace, True
        time.sleep(0.005)


class _ReapedSandboxTree:
    """Adopt and reap the bwrap PID-namespace init, so a request leaves no child behind.

    With --unshare-pid, bwrap forks a namespace init that forks the program. bwrap exits
    as soon as the program reports its status and never waits for that init, so the init
    (killed by --die-with-parent, so a zombie) is reparented to the nearest child subreaper:
    kcoral's worker supervisor, which then reports a leftover child and retires the worker
    after every request. While this is entered this process is the subreaper, the init is
    reparented here, and leaving reaps it. Nothing inside the sandbox changes.
    """

    def __enter__(self):
        import ctypes
        self._libc = ctypes.CDLL(None, use_errno=True)
        previous = ctypes.c_int(0)
        self._libc.prctl(37, ctypes.byref(previous), 0, 0, 0)  # PR_GET_CHILD_SUBREAPER
        self._restore = previous.value == 0
        # PR_SET_CHILD_SUBREAPER; if refused, launch exactly as before.
        self._adopting = self._libc.prctl(36, 1, 0, 0, 0) == 0
        self._existing = _children()
        return self

    def __exit__(self, *exc):
        try:
            if self._adopting:
                _reap_new_children(self._existing)
        finally:
            if self._adopting and self._restore:
                self._libc.prctl(36, 0, 0, 0, 0)
        return False


def _run_reaped(cmd, env, timeout):
    """Run one sandbox launch; return it, its wall time and the sandbox tree's CPU time.

    RLIMIT_CPU counts system time, which includes direct page reclaim under host memory
    pressure; report both parts. The wall time ends when the launcher returns. The CPU
    time is read after the namespace init is reaped: RUSAGE_CHILDREN only counts waited-for
    descendants, and the sandboxed program's CPU reaches this process through that init
    (bwrap itself never waits for it), so an earlier read sees almost nothing.
    """
    import resource
    import subprocess
    import time
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    with _ReapedSandboxTree():
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        elapsed = time.monotonic() - started
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return proc, elapsed, {'user':round(after.ru_utime-before.ru_utime, 3),
                           'system':round(after.ru_stime-before.ru_stime, 3)}


def _sandboxed(files, entry, args, *, gpu, large_compile, timeout, artifacts=None):
    """Run one trusted worker in a fresh bwrap as uid 65534 under prlimit.

    Returns the worker's result and its sandbox; the caller closes the sandbox.
    """
    import os
    import sys
    from kcoral.support.sandbox import Sandbox

    tvm_python, tvm_lib = _runtime_paths()
    box = Sandbox((tvm_python, tvm_lib))
    try:
        trusted = box.root / 'trusted'
        trusted.mkdir()
        for name, source in files.items():
            (trusted / name).write_text(source)
        cpu_budget = '--cpu=850:855' if large_compile else '--cpu=90:95'
        cmd = box.command(0 if gpu else None, program=('/usr/bin/prlimit', '--as=34359738368', cpu_budget, '--fsize=1073741824', '--', sys.executable, '/opt/trusted/' + entry, *args))
        cmd[1:1] = ['--uid', '65534', '--gid', '65534']
        # Mount trusted programs and immutable input separately from writable /work.
        end = len(cmd) - 1 - cmd[::-1].index('--remount-ro')
        mounts = ['--ro-bind', str(trusted), '/opt/trusted']
        if artifacts is not None:
            mounts += ['--ro-bind', str(artifacts), '/opt/artifacts']
        cmd[end:end] = mounts
        # Inherit only CUDA selection and required loader paths, never credentials.
        env = {k:os.environ[k] for k in ('PATH','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES') if k in os.environ}
        env['OMP_NUM_THREADS']='2'; env['OPENBLAS_NUM_THREADS']='2'
        proc, elapsed, cpu = _run_reaped(cmd, env, timeout)
        return {'exit_code':proc.returncode, 'stdout':proc.stdout, 'stderr':proc.stderr,
                'worker_cpu_seconds':cpu, 'wall_seconds':round(elapsed, 3),
                'trusted_paths':[str(tvm_python),str(tvm_lib)]}, box
    except BaseException:
        box.close()
        raise


def _source_hashes(files):
    import hashlib
    return {k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}


def _device_uuid():
    import torch
    return str(torch.cuda.get_device_properties(0).uuid)


def execute_isolated(files, entry, gpu=True, large_compile=False):
    """One sandboxed worker that holds the GPU lease throughout (operator probes)."""
    _check(files, entry)
    result, box = _sandboxed(files, entry, (), gpu=gpu, large_compile=large_compile,
                             timeout=875 if large_compile else 120)
    box.close()
    del result['wall_seconds']
    return {**result, 'isolation':ISOLATION, 'device_uuid':_device_uuid(),
            'source_hashes':_source_hashes(files)}


def _read_regular(path):
    """Bytes of one regular file, never following a link."""
    import os
    import stat
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise RuntimeError('Prepared artifact is not a regular file: ' + str(path))
        return handle.read()


def _expected_artifacts(entry):
    return set(ARTIFACTS) - ({'reference.so'} if entry == 'attention_worker.py' else set())


def prepare_isolated(files, entry, large_compile=False):
    """Diagnostic only, run ``cpu_only``: the worker's prepare step in a sandbox here.

    Evaluations no longer use it (the client builds and uploads the libraries);
    it returns the digests of what this host exports, to compare the two builds.
    """
    import hashlib
    _check(files, entry)
    result, box = _sandboxed(files, entry, ('prepare',), gpu=False, large_compile=large_compile,
                             timeout=875 if large_compile else 120)
    try:
        digests = {}
        if result['exit_code'] == 0:
            for name in sorted(_expected_artifacts(entry)):
                path = box.workspace / 'artifacts' / name
                if path.exists():
                    digests[name] = hashlib.sha256(_read_regular(path)).hexdigest()
    finally:
        box.close()
    return {**result, 'artifact_sha256': digests, 'source_hashes': _source_hashes(files)}


def measure_isolated(files, entry, manifest):
    """GPU step: load the libraries the client's trusted build uploaded, then test and time them.

    The program first uploads them as files under ``UPLOADS`` of the request workspace (this
    process's working directory; file uploads release the GPU lease). ``manifest`` gives their
    sha256 digests and whether the compile used the large budget. The worker's measure step
    checks the compiler version, timer and resolved sm_100a target recorded at build time and
    loads the libraries through the same ``Executable`` path ``tvm.compile`` returns.
    """
    import hashlib
    import os
    import pathlib
    import shutil
    import tempfile
    started = _time.monotonic()
    _check(files, entry)
    digests = manifest['artifact_sha256']
    if set(digests) != _expected_artifacts(entry):
        raise RuntimeError('Unexpected prepared artifact set')
    large_compile = manifest['large_compile'] is True
    artifacts = pathlib.Path(tempfile.mkdtemp(prefix='tirx-prepared-'))
    try:
        for name, digest in digests.items():
            data = _read_regular(pathlib.Path(UPLOADS) / name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError('Prepared artifact does not match its manifest: ' + name)
            (artifacts / name).write_bytes(data)
            os.chmod(artifacts / name, 0o444)
        result, box = _sandboxed(files, entry, ('measure',), gpu=True, large_compile=large_compile,
                                 timeout=875 if large_compile else 120, artifacts=artifacts)
        box.close()
    finally:
        shutil.rmtree(artifacts, ignore_errors=True)
    device_uuid = _device_uuid()
    return {'isolation':ISOLATION, 'trusted_paths':result['trusted_paths'], 'source_hashes':_source_hashes(files),
            'artifact_sha256':digests, 'worker_step':'measure', 'exit_code':result['exit_code'],
            'stdout':result['stdout'], 'stderr':result['stderr'], 'worker_cpu_seconds':result['worker_cpu_seconds'],
            'wall_seconds':result['wall_seconds'], 'device_uuid':device_uuid,
            'marks':{'module':LOADED, 'measure':[started, _time.monotonic()]}}
