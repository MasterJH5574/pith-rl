"""Trusted kcoral entry points. Candidate execution is confined to a fresh bwrap.

An evaluation is one kcoral program. The client has already run the worker's
``prepare`` step (compile for sm_100a, source contract, CPU-side checks) in its
own CPU sandbox and uploads the exported libraries as files, which releases the
GPU lease. Two runs then measure them in one fresh sandbox that has the GPU:
``prepare_measure`` (declared ``cpu_only``, so without the lease) verifies the
uploads, starts the sandbox and lets ``measure_launcher.py`` import the runtime;
``measure_prepared`` (under the lease) tells it to go and collects the report.
``measure_isolated`` is the same measure as a single GPU run, and what
``measure_prepared`` runs if the launcher is gone before go.
"""

import time as _time

# When kcoral imported this module (under the GPU lease); with the measure marks it splits the
# request's lease hold. All on this worker's monotonic clock.
LOADED = _time.monotonic()
# The registry tasks' judge entries (setup/tirx-b200/tasks: each shape's worker) and their trusted
# files. This file is uploaded with every request and imports nothing of ours, so the lists are
# spelled out; test_registry_sandbox.py requires them to match the registry.
REGISTRY_ENTRIES = {'silu_and_mul_worker.py', 'add_rmsnorm_worker.py', 'mxfp8_quantize_worker.py',
                    'nvfp4_quantize_worker.py', 'gdn_decode_worker.py', 'grouped_fp8_gemm_worker.py'}
REGISTRY_FILES = {'task_worker.py', 'oracle_common.py', 'quant_formats.py', 'silu_mul_reference.py',
                  'add_rmsnorm_reference.py', 'mxfp8_reference.py', 'nvfp4_reference.py', 'gdn_decode_reference.py',
                  'grouped_fp8_gemm_reference.py'}
ENTRIES = {'probe_worker.py', 'b200_worker.py', 'factory_worker.py', 'attention_worker.py'} | REGISTRY_ENTRIES
# Runs an entry's measure step in the split measure; never an entry itself.
LAUNCHER = 'measure_launcher.py'
ALLOWED = {'probe_worker.py', 'b200_worker.py', 'native_reference.py',
           'harness_benchmark_common.py', 'kernel.py', 'gpu_timing.py', 'factory_worker.py', 'factory_contract.py', 'zoo_reference.py', 'exploration_contract.py', 'attention_worker.py', 'attention_reference.py',
           LAUNCHER} | REGISTRY_ENTRIES | REGISTRY_FILES
# What a prepare step may hand to its measure step; anything else stays in its sandbox.
ARTIFACTS = ('prepare.json', 'reference.so', 'candidate.so')
# Entries whose prepare step exports no reference library (the reference is computed in the measure).
NO_REFERENCE_LIBRARY = {'attention_worker.py'} | REGISTRY_ENTRIES
# Where the client uploads them, relative to the request workspace.
UPLOADS = 'prepared'

ISOLATION = 'fresh bubblewrap: unshared PID/network/user/mount; readonly runtime and sources'
# Split measure: seconds from launch to the launcher's ready line (startup and imports only;
# the measure keeps its own budget from go), and how long the launcher waits for go before it
# exits by itself (it only sleeps in select). kcoral does not bound the lease wait between the
# runs, so this is far above any seen; a launcher gone before go falls back to a single run.
READY_TIMEOUT = 120
GO_TIMEOUT = 7200
# Split measure: the launcher's phase lines (measure_launcher.Progress), for timeout attribution
# only. The directory is made in the request workspace and bound writable into the sandbox, so
# the file outlives a killed sandbox and kcoral can return its tail with a timeout (the request's
# optional progress_file, PROGRESS_FILE here; kcoral_evaluator.PROGRESS_FILE matches it).
PROGRESS_DIR = 'tirx-progress'
PROGRESS_NAME = 'phases.log'
PROGRESS_FILE = PROGRESS_DIR + '/' + PROGRESS_NAME
SANDBOX_PROGRESS = '/opt/progress'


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


def _sandbox_launch(files, program, *, gpu, large_compile, artifacts=None, progress=None):
    """A fresh sandbox holding ``files``, and the command that runs ``program`` in it.

    The program runs as uid 65534 under prlimit, with the GPU when ``gpu``. ``progress``, a
    directory, is bound writable at SANDBOX_PROGRESS. Returns (sandbox, command, environment,
    trusted_paths); the caller closes the sandbox.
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
        cmd = box.command(0 if gpu else None, program=('/usr/bin/prlimit', '--as=34359738368', cpu_budget, '--fsize=1073741824', '--', sys.executable, *program))
        cmd[1:1] = ['--uid', '65534', '--gid', '65534']
        # Mount trusted programs and immutable input separately from writable /work.
        end = len(cmd) - 1 - cmd[::-1].index('--remount-ro')
        mounts = ['--ro-bind', str(trusted), '/opt/trusted']
        if artifacts is not None:
            mounts += ['--ro-bind', str(artifacts), '/opt/artifacts']
        if progress is not None:
            mounts += ['--bind', str(progress), SANDBOX_PROGRESS]
        cmd[end:end] = mounts
        # Inherit only CUDA selection and required loader paths, never credentials.
        env = {k:os.environ[k] for k in ('PATH','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES') if k in os.environ}
        env['OMP_NUM_THREADS']='2'; env['OPENBLAS_NUM_THREADS']='2'
        return box, cmd, env, [str(tvm_python), str(tvm_lib)]
    except BaseException:
        box.close()
        raise


def _sandboxed(files, entry, args, *, gpu, large_compile, timeout, artifacts=None):
    """Run one trusted worker in a fresh bwrap as uid 65534 under prlimit.

    Returns the worker's result and its sandbox; the caller closes the sandbox.
    """
    box, cmd, env, trusted_paths = _sandbox_launch(files, ('/opt/trusted/' + entry, *args), gpu=gpu,
                                                   large_compile=large_compile, artifacts=artifacts)
    try:
        proc, elapsed, cpu = _run_reaped(cmd, env, timeout)
        return {'exit_code':proc.returncode, 'stdout':proc.stdout, 'stderr':proc.stderr,
                'worker_cpu_seconds':cpu, 'wall_seconds':round(elapsed, 3),
                'trusted_paths':trusted_paths}, box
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
    return set(ARTIFACTS) - ({'reference.so'} if entry in NO_REFERENCE_LIBRARY else set())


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


def _stage_artifacts(entry, manifest):
    """Verify the uploaded libraries against ``manifest`` and copy them, read-only, to a new directory.

    Returns (directory, digests, large_compile); the caller removes the directory.
    """
    import hashlib
    import os
    import pathlib
    import shutil
    import tempfile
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
    except BaseException:
        shutil.rmtree(artifacts, ignore_errors=True)
        raise
    return artifacts, digests, large_compile


def _budget(large_compile):
    """Wall seconds a measure may run, matching its prlimit CPU budget."""
    return 875 if large_compile else 120


def _progress_dir():
    """A fresh PROGRESS_DIR in the request workspace, writable by the sandbox user; None if it
    cannot be made (the measure then runs without phase lines)."""
    import os
    import pathlib
    try:
        directory = pathlib.Path(PROGRESS_DIR).resolve()
        directory.mkdir(exist_ok=True)
        os.chmod(directory, 0o777)
        log = directory / PROGRESS_NAME
        log.write_text('')
        os.chmod(log, 0o666)
        return directory
    except OSError:
        return None


def _measure_envelope(files, digests, result, device_uuid, marks):
    return {'isolation':ISOLATION, 'trusted_paths':result['trusted_paths'], 'source_hashes':_source_hashes(files),
            'artifact_sha256':digests, 'worker_step':'measure', 'exit_code':result['exit_code'],
            'stdout':result['stdout'], 'stderr':result['stderr'], 'worker_cpu_seconds':result['worker_cpu_seconds'],
            'wall_seconds':result['wall_seconds'], 'device_uuid':device_uuid, 'marks':marks}


def measure_isolated(files, entry, manifest):
    """GPU step: load the libraries the client's trusted build uploaded, then test and time them.

    The program first uploads them as files under ``UPLOADS`` of the request workspace (this
    process's working directory; file uploads release the GPU lease). ``manifest`` gives their
    sha256 digests and whether the compile used the large budget. The worker's measure step
    checks the compiler version, timer and resolved sm_100a target recorded at build time and
    loads the libraries through the same ``Executable`` path ``tvm.compile`` returns.
    """
    import shutil
    started = _time.monotonic()
    _check(files, entry)
    artifacts, digests, large_compile = _stage_artifacts(entry, manifest)
    try:
        result, box = _sandboxed(files, entry, ('measure',), gpu=True, large_compile=large_compile,
                                 timeout=_budget(large_compile), artifacts=artifacts)
        box.close()
    finally:
        shutil.rmtree(artifacts, ignore_errors=True)
    device_uuid = _device_uuid()
    return _measure_envelope(files, digests, result, device_uuid,
                             {'module':LOADED, 'measure':[started, _time.monotonic()]})


def _text(data):
    """Decode captured output as subprocess.run(text=True) does."""
    import locale
    return data.decode(locale.getpreferredencoding(False)).replace('\r\n', '\n').replace('\r', '\n')


def _until_ready(proc, deadline):
    """Read the launcher's stdout and stderr until its first stdout line, EOF or ``deadline``.

    Returns (line, stdout after the line, stderr so far); line is None on EOF or timeout.
    Both pipes are drained, so a chatty import cannot block the launcher on a full pipe.
    """
    import os
    import selectors
    out, err = bytearray(), bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ, out)
        selector.register(proc.stderr, selectors.EVENT_READ, err)
        while b'\n' not in out and selector.get_map():
            remaining = deadline - _time.monotonic()
            if remaining <= 0:
                break
            for key, _ in selector.select(remaining):
                chunk = os.read(key.fd, 65536)
                if chunk:
                    key.data.extend(chunk)
                else:
                    selector.unregister(key.fileobj)
    if b'\n' not in out:
        return None, bytes(out), bytes(err)
    line, _, rest = bytes(out).partition(b'\n')
    return line, rest, bytes(err)


class _PreparedMeasure:
    """One launched measure sandbox, from prepare_measure to measure_prepared.

    It owns the launcher process, the subreaper that adopts the bwrap namespace init, the
    sandbox and the staged libraries. ``close`` kills and reaps whatever still runs and frees
    the rest; it runs on every failure, after the measure, and when kcoral drops the handle
    (the engine clears its values before the worker checks for children).
    """

    def __init__(self, files, entry, digests):
        self.files, self.entry, self.digests = files, entry, digests
        self.proc = self.tree = self.box = self.artifacts = None
        self.cpu_before = self.launcher = self.trusted_paths = None
        self.large_compile, self.wall, self.marks = False, 0.0, {}
        self.stdout, self.stderr = b'', b''
        self.result = None  # set when the launcher exited before go
        self.closed = False

    def reap(self):
        """Kill the launcher if it runs, wait for it and reap the namespace init."""
        try:
            if self.proc is not None:
                if self.proc.poll() is None:
                    self.proc.kill()  # bwrap; --die-with-parent takes the namespace down
                self.proc.wait()
                for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
        finally:
            tree, self.tree = self.tree, None
            if tree is not None:
                tree.__exit__(None, None, None)

    def cpu(self):
        import resource
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        return {'user':round(after.ru_utime-self.cpu_before.ru_utime, 3),
                'system':round(after.ru_stime-self.cpu_before.ru_stime, 3)}

    def close(self):
        import shutil
        if self.closed:
            return
        self.closed = True
        try:
            self.reap()
        finally:
            if self.box is not None:
                self.box.close()
            if self.artifacts is not None:
                shutil.rmtree(self.artifacts, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def prepare_measure(files, entry, manifest):
    """cpu_only step of the split measure: everything before the GPU work, without the lease.

    Verifies and stages the uploads as measure_isolated does, then starts the same sandbox
    with the GPU device and the same prlimits, running ``measure_launcher.py <entry>``: it
    imports the runtime without touching the GPU and reports ``ready``. Returns the handle
    for measure_prepared. If the launcher exits first (for example killed by its CPU limit),
    the handle carries that exit as the measure's result. Missing ``ready`` within
    READY_TIMEOUT, or any error here, kills and reaps the sandbox and raises.
    """
    import resource
    import subprocess
    started = _time.monotonic()
    _check(files, entry)
    if LAUNCHER not in files:
        raise ValueError('The split measure needs the trusted launcher')
    artifacts, digests, large_compile = _stage_artifacts(entry, manifest)
    prepared = _PreparedMeasure(files, entry, digests)
    prepared.artifacts, prepared.large_compile = artifacts, large_compile
    try:
        progress = _progress_dir()
        program = ('/opt/trusted/' + LAUNCHER, entry, str(GO_TIMEOUT))
        if progress is not None:
            program += (str(_budget(large_compile)), SANDBOX_PROGRESS + '/' + PROGRESS_NAME)
        prepared.box, cmd, env, prepared.trusted_paths = _sandbox_launch(
            files, program, gpu=True, large_compile=large_compile, artifacts=artifacts, progress=progress)
        prepared.cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        prepared.tree = _ReapedSandboxTree().__enter__()
        launched = _time.monotonic()
        prepared.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE)
        line, prepared.stdout, prepared.stderr = _until_ready(prepared.proc, launched + READY_TIMEOUT)
        prepared.wall = _time.monotonic() - launched
        if line is not None and line.startswith(b'ready '):
            import json
            prepared.launcher = json.loads(line[len(b'ready '):])
        elif line is not None:
            raise RuntimeError('Unexpected measure launcher output: ' + _text(line)[:200])
        else:
            try:  # both pipes closed: the launcher is exiting
                prepared.proc.wait(timeout=max(1.0, launched + READY_TIMEOUT - _time.monotonic()))
            except subprocess.TimeoutExpired:
                raise RuntimeError(f'The measure launcher was not ready within {READY_TIMEOUT} s: '
                                   + _text(prepared.stderr)[-2000:]) from None
            # It exited before ready: that exit is the measure's result, as in a single run.
            out, err = prepared.proc.communicate()
            prepared.wall = _time.monotonic() - launched
            prepared.reap()
            prepared.result = {'exit_code':prepared.proc.returncode, 'stdout':_text(prepared.stdout + out),
                               'stderr':_text(prepared.stderr + err), 'worker_cpu_seconds':prepared.cpu(),
                               'wall_seconds':round(prepared.wall, 3), 'trusted_paths':prepared.trusted_paths}
            prepared.close()
        prepared.marks = {'module':LOADED, 'prepare':[started, _time.monotonic()]}
        if prepared.result is None:
            prepared.marks['launcher'] = prepared.launcher
        return prepared
    except BaseException:
        prepared.close()
        raise


def measure_prepared(prepared):
    """GPU step of the split measure: start the prepared sandbox's measure and collect it.

    Writes ``go``; the measure has its own CPU-and-wall budget (120 s, or 875 s for a large
    compile) from that moment, so no wait for the lease counts against it. Then reaps the
    sandbox and returns the envelope measure_isolated returns, with prepare/measure marks.
    wall_seconds is the sandbox's own time: launch to ready plus go to exit. A launcher that
    exited after ready (no go within GO_TIMEOUT, or killed) cannot measure: the measure then
    runs as measure_isolated under this lease, and marks['fallback'] records the launcher's exit.
    """
    import subprocess
    started = _time.monotonic()
    fallback = None
    try:
        if prepared.result is None and (prepared.closed or prepared.proc.poll() is not None):
            out = err = b''
            if not prepared.closed:
                out, err = prepared.proc.communicate()
            fallback = {'reason':'The measure launcher exited before go',
                        'launcher_exit_code':prepared.proc.returncode,
                        'launcher_stdout':_text(prepared.stdout + out)[-2000:],
                        'launcher_stderr':_text(prepared.stderr + err)[-2000:]}
        elif prepared.result is None:
            go = _time.monotonic()
            try:
                out, err = prepared.proc.communicate(b'go\n', timeout=_budget(prepared.large_compile))
            except subprocess.TimeoutExpired:
                prepared.proc.kill()
                prepared.proc.communicate()
                raise
            ended = _time.monotonic()
            prepared.reap()
            prepared.result = {'exit_code':prepared.proc.returncode, 'stdout':_text(prepared.stdout + out),
                               'stderr':_text(prepared.stderr + err), 'worker_cpu_seconds':prepared.cpu(),
                               'wall_seconds':round(prepared.wall + ended - go, 3),
                               'trusted_paths':prepared.trusted_paths}
            prepared.marks['go'] = go
    finally:
        prepared.close()
    if fallback is not None:
        envelope = measure_isolated(prepared.files, prepared.entry, {'artifact_sha256':prepared.digests,
                                                                     'large_compile':prepared.large_compile})
        envelope['marks'] = {**prepared.marks, 'fallback':fallback, 'measure':[started, _time.monotonic()]}
        return envelope
    device_uuid = _device_uuid()
    return _measure_envelope(prepared.files, prepared.digests, prepared.result, device_uuid,
                             {**prepared.marks, 'measure':[started, _time.monotonic()]})
