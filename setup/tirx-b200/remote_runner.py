"""Trusted kcoral entry points of the kernel runner (run_kernel.py): the model's own GPU runs.

Separate from remote_executor.py, which evaluations upload unchanged: a run request never uploads
or reaches an evaluator worker, an oracle, a reference or a test case. One request is one kcoral
program in two runs, the split of remote_executor's prepare_measure/measure_prepared:

- ``compile_user`` (``cpu_only``: no GPU lease) verifies the model's uploaded files, compiles the
  kernel for sm_100a in a fresh bwrap without a GPU device, then starts the run sandbox (with the
  GPU device) whose runner imports its runtime without touching the GPU and reports ``ready``;
- ``run_user`` (under the GPU lease) sends ``go``: the kernel is launched once with the model's
  inputs, then optionally timed or profiled, and the printed result and saved arrays come back.
- ``compare_case`` (``cpu_only``, a --task-case request's only): ``compile_user`` makes the task's public
  case after the compile (``_make_case``), and this compares the launch's outputs with it after the lease.

Both sandboxes are kcoral's (remote_executor's layout): uid 65534, no network, read-only runtime,
this request's private /work, prlimit on CPU time, address space and file size. A compile failure
returns from ``run_user`` before any GPU work. The launch is killed at RUN_SECONDS; before that, a
launch the GPU has had unfinished for RUN_LAUNCH_DEADLINE_SECONDS ends the run (run_kernel.launch).

Device check: on ``go`` the launcher (tool_launcher.wait_for_go) initialises the CUDA driver before any of
the request's code runs and reports it as its first stdout line. A device that does not initialise ends
the request as ``device_unavailable`` (device_failure): the service's failure, which the controller
retries once and never counts as the model's run.

Shown later: a request with --expect, --show or --save-only (manifest shown_later) also ends in ``compare_case``. The run
sandbox keeps what the expressions see (run_kernel.show_later), and they are evaluated after the lease; the run's time
limit covers both parts.

TIRx: the sandboxes see this machine's TIRx with the fix that the sandbox image has (tvm_tirx_patch.py), mounted
read-only over the installed files. When the installed TIRx is neither the pinned one nor one with the fix, a request
ends as ``unavailable``: a kernel compiled here could differ from the evaluated one, and that is not the kernel's fault.

Canary: after a run that timed out, reached its launch deadline or ended by a signal or a CUDA error,
``run_user`` runs a tiny GPU computation with a known result in a fresh sandbox: gpu_check.py, and at any doubt
in it the full check (run_kernel.py --stage canary), which alone can fail the GPU. If that fails, a marker on this host
makes later run requests check the GPU first and refuse while it still fails; evaluations are not
affected by the marker.
"""

import time as _time

LOADED = _time.monotonic()
TRUSTED = ('run_kernel.py', 'endless_iteration.py', 'gpu_timing.py', 'harness_benchmark_common.py', 'tool_launcher.py', 'gpu_check.py',
           'tvm_tirx_patch.py')
# A run_kernel request with --task-case (manifest task_case) brings the task's public case as well: this
# file and what it reads, all of which the task's own sandbox shows the model.
TASK_CASE = 'public_case.py'
CASE = '.case'                          # in the sandboxes' /work: the launch's outputs, for compare_case
CASE_LIMIT = 512 * 1024**2
TASK_CASE_VALUES = 'task-case.npz'      # beside the compiled kernel: run_kernel.TASK_CASE_VALUES
UPLOADS = 'user'
ISOLATION = 'fresh bubblewrap: unshared PID/network/user/mount; readonly runtime; the model\'s files only'
COMPILE_SECONDS = 120
CASE_SECONDS = 120                      # making the task case (_make_case), apart from the compile's limits
RUN_SECONDS = 90                        # wall clock, from go (or the tool's start)
# Each process of a sandbox may use this much CPU time (prlimit, all its threads added; the launcher's imports
# before go count): SIGXCPU at the first (exit 152), SIGKILL at the second. gpu_run.py's messages name both limits.
CPU_SECONDS, CPU_KILL_SECONDS = 90, 95
# The per-launch deadline of a plain GPU run's checked launch (run_kernel.py: DEADLINE_ENV, its exit codes
# and stderr line; spelled out here, test_launch_deadline requires them to match), when the client asks
# for it (manifest launch_deadline: the RL config's "launch_deadline"). Fixed, since the model's inputs have
# any size: about 280 times the slowest correct evaluated launch seen (35.9 ms). Profiled and sanitized runs
# (the tools' applications, --profile's child) get no deadline.
RUN_LAUNCH_DEADLINE_SECONDS = 10
DEADLINE_ENV = 'TIRX_LAUNCH_DEADLINE_SECONDS'
DEADLINE_EXITS = {86: 'exceeded', 87: 'not_started'}
DEADLINE_LINE = 'tirx-run-launch-deadline'
# Set for a shown_later run whose expressions may use the Python files beside FILE there (manifest helpers_later: the RL
# config's "helpers_later"; run_kernel.show_later).
HELPERS_LATER_ENV = 'TIRX_HELPERS_LATER'
# Set for a run whose process ends at once after its last line (manifest quick_exit: the RL config's "quick_exit";
# run_kernel.quick_exit).
QUICK_EXIT_ENV = 'TIRX_QUICK_EXIT'
FILE_LIMIT = 32 * 1024**2
ARRAYS = '.out/run-output.npz'
ARRAY_LIMIT = 4 * 1024**2 + 64 * 1024  # run_kernel.SAVE_LIMIT + SAVE_HEADERS
TEXT_LIMIT = 24000


def _children():
    import pathlib
    found = set()
    for task in pathlib.Path('/proc/self/task').iterdir():
        try:
            found.update(map(int, (task / 'children').read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            pass
    return found


def _reap_new_children(existing, grace=2.0):
    import os
    import signal
    deadline, killed = _time.monotonic() + grace, False
    while True:
        for pid in _children() - existing:
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass
        pending = _children() - existing
        if not pending:
            return
        if _time.monotonic() >= deadline:
            if killed:
                return
            for pid in pending:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            deadline, killed = _time.monotonic() + grace, True
        _time.sleep(0.005)


class _Reaped:
    """Adopt and reap the bwrap namespace init, as remote_executor._ReapedSandboxTree does."""

    def __enter__(self):
        import ctypes
        self._libc = ctypes.CDLL(None, use_errno=True)
        previous = ctypes.c_int(0)
        self._libc.prctl(37, ctypes.byref(previous), 0, 0, 0)
        self._restore = previous.value == 0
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


def _relative(name):
    import pathlib
    path = pathlib.PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in ('', '.', '..') for part in path.parts):
        raise ValueError('Invalid user file path: ' + name)
    return path


def _user_files(manifest):
    """{relative path: bytes} of the uploaded files, each checked against its manifest digest."""
    import hashlib
    import os
    import pathlib
    import stat
    files, total = {}, 0
    for name, digest in sorted(manifest['files'].items()):
        relative = _relative(name)
        fd = os.open(pathlib.Path(UPLOADS) / relative, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, 'rb') as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise RuntimeError('Uploaded file is not a regular file: ' + name)
            data = handle.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError('Uploaded file does not match its manifest: ' + name)
        total += len(data)
        files[str(relative)] = data
    if total > FILE_LIMIT:
        raise RuntimeError('Uploaded files exceed the limit')
    return files


SHOWN_LATER = 'shown.pickle'            # in CASE: run_kernel.SHOWN_LATER
SHOWING = 'tirx-showing'                # run_kernel.SHOWING
SHOW_START_SECONDS = 5                  # allowed to the second sandbox's start, beyond the run's time limit
READY_SECONDS = 120
CANARY_SECONDS = 60
QUICK_CHECK_SECONDS = 10                # gpu_check.py takes well under 1 s
QUICK_CHECK_OK = 'gpu check ok'         # gpu_check.OK
MARKED = 'marked unhealthy'
UNHEALTHY = 'tirx-run-gpu-unhealthy.json'
# The launcher's device check after go (tool_launcher.DEVICE_LINE, DEVICE_FAILED; spelled out here,
# test_run_tool requires them to match): the first stdout line after go, before any of the request's
# code runs.
DEVICE_LINE = 'tirx-device-check'
DEVICE_FAILED = 88
CUDA_ERRORS = ('CUDA_ERROR', 'cudaError', 'illegal memory access', 'illegal instruction', 'misaligned address',
               'unspecified launch failure', 'an illegal', 'Xid')


# The launcher's lines before go (tool_launcher.READY and PREPARING; test_run_tool requires them to match). The expressions of
# a run_kernel request run before them and may print anything, also text without a newline.
READY = 'tirx-ready'
PREPARING = 'tirx-preparing'
NOT_LAUNCHED = '{tool}: the run ended before {what}'
NOT_LAUNCHED_IN_TIME = '{tool}: stopped at its time limit before {what}'


def _until_ready(proc, deadline):
    """(the launcher's ready report or None, whether it came to its own imports, the other stdout, stderr so far),
    draining both pipes until ready, their end or the deadline."""
    import json
    import os
    import re
    import selectors
    out, err, ready = bytearray(), bytearray(), None
    pattern = re.compile(b'(.?)' + READY.encode() + rb' (\{[^\n]*\})\n')
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ, out)
        selector.register(proc.stderr, selectors.EVENT_READ, err)
        while ready is None and selector.get_map():
            remaining = deadline - _time.monotonic()
            if remaining <= 0:
                break
            for key, _ in selector.select(remaining):
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                key.data.extend(chunk)
                start = max(0, len(out) - len(chunk) - 4096)
                for line in list(pattern.finditer(bytes(out[start:]))) if key.data is out else ():
                    try:
                        ready = json.loads(line[2])
                    except ValueError:  # not the launcher's
                        continue
                    out[start + line.start():start + line.end()] = line[1] and line[1] + b'\n'
                    break
    text, preparing = re.subn(b'(.?)' + PREPARING.encode() + b'\n', lambda m: m[1] and m[1] + b'\n', bytes(out))
    return ready, bool(preparing), text, bytes(err)


def _start(prepared, launched, tool, what, shown=None):
    """Wait for the started sandbox's ready. Without it, prepared.result is the request's outcome: 'unavailable' when our
    own imports did not finish in time, else what the process printed, and never exit code 0: nothing was launched."""
    import subprocess
    prepared.ready, preparing, prepared.stdout, prepared.stderr = _until_ready(prepared.proc, launched + READY_SECONDS)
    seconds = round(_time.monotonic() - launched, 3)
    if prepared.ready is not None:
        prepared.ready = {**prepared.ready, 'seconds': seconds}
        return
    late = False
    try:  # its output has ended, or its time has
        prepared.proc.wait(timeout=max(0.0, launched + READY_SECONDS - _time.monotonic()))
    except subprocess.TimeoutExpired:
        late = True
        prepared.proc.kill()
    out, err = prepared.proc.communicate()
    shown = shown or _text
    text, code, stderr = shown(prepared.stdout + out), prepared.proc.returncode, shown(prepared.stderr + err)
    if late and preparing:
        prepared.result = {'step': 'unavailable', 'error': 'the run was not ready in time', 'stderr': stderr[-4000:]}
        return
    if late or code == 0:
        note = (NOT_LAUNCHED_IN_TIME if late else NOT_LAUNCHED).format(tool=tool, what=what)
        text, code = text + ('\n' if text and not text.endswith('\n') else '') + note + '\n', 1
    prepared.result = {'exit_code': code, 'stdout': text, 'stderr': stderr, 'timed_out': False, 'wall_seconds': seconds}


def _text(data, limit=TEXT_LIMIT):
    return data.decode(errors='replace')[-limit:]


class _Prepared:
    """One request's compiled kernel and started run sandbox, from compile_user to run_user."""

    def __init__(self):
        self.result = None      # set when there is nothing to run on the GPU
        self.compile = None
        self.proc = self.box = self.tree = self.artifacts = None
        self.stdout = self.stderr = b''
        self.ready = None
        self.deadline = None    # the checked launch's deadline (seconds) this run was started with
        self.case = None        # a --task-case run's files for compare_case, once it has launched
        self.beside = {}        # the request's Python files, whose functions its expressions may call in compare_case
        self.later = None       # a shown_later run's (file, seconds left, stdout, stderr) for compare_case

    def close(self):
        import shutil
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        if self.tree is not None:
            self.tree.__exit__(None, None, None)
            self.tree = None
        if self.box is not None:
            self.box.close()
            self.box = None
        if self.artifacts is not None:
            shutil.rmtree(self.artifacts, ignore_errors=True)
            self.artifacts = None


# The start of every problem below. A run it ends is 'unavailable': never the kernel's fault, and not counted.
TIRX_UNUSABLE = "this machine's TIRx cannot be used: "


def _tirx_files(trusted):
    """({installed TIRx file: its patched bytes}, None), or ({}, why this machine's TIRx cannot be used)."""
    import pathlib
    try:
        import tvm_tirx as tvm
    except (ImportError, RuntimeError, OSError) as error:  # absent, or its library does not load
        return {}, f'{TIRX_UNUSABLE}it cannot be imported: {type(error).__name__}: {error}'
    patch = _tirx_patch(trusted)
    package = pathlib.Path(tvm.__file__).parent
    try:
        return {package / file: data for file, data in patch.patched_files(package).items()}, None
    except patch.UnknownTirx as error:
        return {}, TIRX_UNUSABLE + str(error)


def _tirx_patch(trusted):
    import types
    patch = types.ModuleType('tvm_tirx_patch')
    exec(compile(trusted['tvm_tirx_patch.py'], 'tvm_tirx_patch.py', 'exec'), patch.__dict__)
    return patch


def _tirx_sha256(trusted):
    """{file: sha256 of what the sandboxes see of it} of the files that tvm_tirx_patch.py changes."""
    import hashlib
    import pathlib
    import tvm_tirx as tvm
    mounted, package = _tirx_files(trusted)[0], pathlib.Path(tvm.__file__).parent
    return {file: hashlib.sha256(mounted.get(package / file) or (package / file).read_bytes()).hexdigest()
            for file in _tirx_patch(trusted).SOURCE_SHA256}


def _names_tirx(entry):
    """The result of a GPU request says which TIRx its kernels were compiled with (tirx_sha256; None if unknown)."""
    import functools
    import inspect
    parameters = inspect.signature(entry)

    @functools.wraps(entry)
    def run(*args, **kwargs):
        result = entry(*args, **kwargs)
        try:
            found = _tirx_sha256(parameters.bind(*args, **kwargs).arguments['trusted'])
        except Exception:  # a record only: it never loses a finished run
            found = None
        return {**result, 'tirx_sha256': found}
    return run


def _command(trusted, files, args, *, gpu, artifacts=None, program=None, env_extra=None, binds=()):
    """(box, command, environment) of a fresh sandbox holding the model's files in /work that runs
    run_kernel.py with ``args`` (or ``program``, an argv); the caller closes the box."""
    import os
    import pathlib
    import sys
    import tvm_tirx as tvm
    import tvm_tirx.base
    from kcoral.support.sandbox import Sandbox
    extra = set(trusted) - set(TRUSTED)
    if not set(TRUSTED) <= set(trusted) or (extra and TASK_CASE not in extra) or any('/' in name for name in extra):
        raise ValueError('Unexpected trusted files')
    tvm_python = pathlib.Path(tvm.__file__).parent.parent
    tvm_lib = pathlib.Path(tvm.base._LOADED_LIBS['tvm_tirx_compiler']._name).resolve().parent
    box = Sandbox((tvm_python, tvm_lib))
    try:
        directory = box.root / 'trusted'
        directory.mkdir()
        for name, source in trusted.items():
            (directory / name).write_text(source)
        for name, data in files.items():
            target = box.workspace / _relative(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        program = ('/usr/bin/prlimit', '--as=34359738368', f'--cpu={CPU_SECONDS}:{CPU_KILL_SECONDS}', '--fsize=1073741824', '--',
                   *(program or (sys.executable, '/opt/trusted/run_kernel.py', *args)))
        cmd = box.command(0 if gpu else None, program=program)
        cmd[1:1] = ['--uid', '65534', '--gid', '65534']
        end = len(cmd) - 1 - cmd[::-1].index('--remount-ro')
        mounts = ['--ro-bind', str(directory), '/opt/trusted']
        for number, (path, data) in enumerate(_tirx_files(trusted)[0].items()):
            source = box.root / f'tirx-{number}.py'
            source.write_bytes(data)
            source.chmod(0o444)
            mounts += ['--ro-bind', str(source), str(path)]
        if artifacts is not None:
            mounts += ['--ro-bind', str(artifacts), '/opt/artifacts']
        for path in binds:  # a tool's own install tree, read-only at its host path
            mounts += ['--ro-bind', str(path), str(path)]
        cmd[end:end] = mounts
        env = {k: os.environ[k] for k in ('PATH', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES') if k in os.environ}
        env['OMP_NUM_THREADS'] = '2'
        env['OPENBLAS_NUM_THREADS'] = '2'
        # No huge pages for numpy's arrays, as remote_executor.SANDBOX_ENV: on this host under memory
        # pressure each such fault runs synchronous compaction (150-430 us of system time per fault).
        env['NUMPY_MADVISE_HUGEPAGE'] = '0'
        env.update(env_extra or {})
        return box, cmd, env
    except BaseException:
        box.close()
        raise


def _launch(trusted, files, args, *, gpu, timeout, artifacts=None, program=None, env_extra=None, binds=(),
            text_limit=TEXT_LIMIT):
    """Run run_kernel.py (or ``program``) to completion in a fresh sandbox; returns (result, box), the
    caller closes it. Each output keeps its last ``text_limit`` characters."""
    import subprocess
    box, cmd, env = _command(trusted, files, args, gpu=gpu, artifacts=artifacts, program=program,
                             env_extra=env_extra, binds=binds)
    started = _time.monotonic()
    try:
        with _Reaped():
            proc = subprocess.run(cmd, env=env, capture_output=True, timeout=timeout)
        result = {'exit_code': proc.returncode, 'stdout': _text(proc.stdout, text_limit),
                  'stderr': _text(proc.stderr, text_limit), 'timed_out': False}
    except subprocess.TimeoutExpired as expired:
        result = {'exit_code': None, 'timed_out': True, 'stdout': _text(expired.stdout or b'', text_limit),
                  'stderr': _text(expired.stderr or b'', text_limit)}
    except BaseException:
        box.close()
        raise
    result['wall_seconds'] = round(_time.monotonic() - started, 3)
    return result, box


def _keep_compiled(box):
    """A host directory with what the compile stage left in ``box``: the kernel and its description. The model's code ran in that sandbox, so only regular files are taken, through no link."""
    import os
    import pathlib
    import shutil
    import stat
    import tempfile
    kept = pathlib.Path(tempfile.mkdtemp(prefix='tirx-run-'))
    try:
        directory = os.open(box.workspace / '.compiled', os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
        try:
            for name in ('kernel.so', 'kernel.json'):
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                with os.fdopen(fd, 'rb') as source, open(kept / name, 'wb') as target:
                    if not stat.S_ISREG(os.fstat(fd).st_mode):
                        raise RuntimeError(f'the compile left no regular file {name}')
                    shutil.copyfileobj(source, target, 1 << 20)
                (kept / name).chmod(0o444)
        finally:
            os.close(directory)
        return kept
    except BaseException:
        shutil.rmtree(kept, ignore_errors=True)
        raise


def _make_case(trusted, artifacts):
    """Put the task case's values beside the compiled kernel, in a sandbox of its own: with its own limits, so that a
    compile that ends within its limits is never stopped for our work. None, or the outcome when there are no values:
    run_kernel's own refusal (exit 2), else step 'case' for a failure of ours, `too_long` when a limit stopped it."""
    import shutil
    result, box = _launch(trusted, {}, ['--stage', 'case', '--compiled', '/opt/artifacts', '--out', '/work/.compiled', '-',
                                        '--task-case'], gpu=False, timeout=CASE_SECONDS, artifacts=artifacts)
    try:
        if result['exit_code'] == 0:
            shutil.copyfile(box.workspace / '.compiled' / TASK_CASE_VALUES, artifacts / TASK_CASE_VALUES)
            (artifacts / TASK_CASE_VALUES).chmod(0o444)
            return None
    finally:
        box.close()
    if result['exit_code'] == 2:
        return {**result, 'step': 'run'}
    return {**result, 'step': 'case', 'too_long': result['timed_out'] or result['exit_code'] in (-9, -24, 137, 152)}


def compile_user(trusted, manifest, args):
    """cpu_only: compile the model's kernel without a GPU device, then start the run sandbox up to
    its `ready` (imports done, GPU untouched). Returns the handle for run_user."""
    import hashlib
    import subprocess
    started = _time.monotonic()
    prepared = _Prepared()
    try:
        if manifest.get('launch_deadline', False) not in (True, False):
            raise ValueError('launch_deadline must be true or false')
        for name in ('quick_exit', 'helpers_later'):
            if manifest.get(name, False) not in (True, False):
                raise ValueError(f'{name} must be true or false')
        files = _user_files(manifest)
        problem = _tirx_files(trusted)[1]
        if problem is not None:
            prepared.result = {'step': 'unavailable', 'error': problem}
            return prepared
        result, box = _launch(trusted, files, ['--stage', 'compile', '--out', '/work/.compiled', *args],
                              gpu=False, timeout=COMPILE_SECONDS)
        try:
            prepared.compile = {**result, 'step': 'compile'}
            if result['exit_code'] != 0:
                prepared.result = prepared.compile
                return prepared
            prepared.artifacts = _keep_compiled(box)
            prepared.compile['kernel_sha256'] = hashlib.sha256((prepared.artifacts / 'kernel.so').read_bytes()).hexdigest()
        finally:
            box.close()
        case = []
        if manifest.get('task_case') or manifest.get('helpers_later'):
            prepared.beside = {name: data for name, data in files.items() if name.endswith('.py')}
        if manifest.get('task_case'):
            case = ['--out', '/work/' + CASE]
            failed = _make_case(trusted, prepared.artifacts)
            if failed is not None:
                prepared.result = failed
                prepared.close()
                return prepared
        prepared.box, cmd, env = _command(trusted, files,
                                          ['--stage', 'run', '--wait-go', '--compiled', '/opt/artifacts', *case,
                                           *(['--out', '/work/' + CASE] if manifest.get('shown_later') else []), *args],
                                          gpu=True, artifacts=prepared.artifacts,
                                          env_extra={
                                              **({DEADLINE_ENV: str(RUN_LAUNCH_DEADLINE_SECONDS)}
                                                 if manifest.get('launch_deadline') else {}),
                                              **({QUICK_EXIT_ENV: '1'} if manifest.get('quick_exit') else {}),
                                              **({HELPERS_LATER_ENV: '1'} if manifest.get('helpers_later') else {})} or None)
        if manifest.get('launch_deadline'):
            prepared.deadline = RUN_LAUNCH_DEADLINE_SECONDS
        prepared.tree = _Reaped().__enter__()
        launched = _time.monotonic()
        prepared.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE)
        _start(prepared, launched, 'run_kernel', 'the kernel was launched')
        if prepared.result is not None:  # e.g. an input the runner refused
            prepared.result.setdefault('step', 'run')
            prepared.close()
        prepared.compile['marks'] = [started, _time.monotonic()]
        return prepared
    except BaseException:
        prepared.close()
        raise


def _device_uuid():
    import torch
    return str(torch.cuda.get_device_properties(0).uuid)


def _unhealthy_path():
    import pathlib
    import tempfile
    return pathlib.Path(tempfile.gettempdir()) / UNHEALTHY


def _canary(trusted, marks, reason):
    """The GPU check; its start, end and ``reason`` are recorded in ``marks``. The quick check can only pass: unless it
    does, and always for a GPU marked unhealthy, the full check decides and the quick one's end is kept as 'quick'."""
    span = {'reason': reason, 'start': _time.monotonic()}
    marks.setdefault('canaries', []).append(span)
    quick = None if reason == MARKED else _quick_check(trusted)
    if quick is not None and quick['ok']:
        span.update(end=_time.monotonic(), quick=True)
        return quick
    result, box = _launch(trusted, {}, ['--stage', 'canary', '-'], gpu=True, timeout=CANARY_SECONDS)
    box.close()
    span['end'] = _time.monotonic()
    return {**result, 'ok': result['exit_code'] == 0 and 'canary ok' in result['stdout'],
            **({'quick': quick} if quick is not None else {})}


def _quick_check(trusted):
    """gpu_check.py's result; 'ok' only for its exit 0 with its line as the whole of what it printed."""
    import sys
    try:
        result, box = _launch(trusted, {}, (), gpu=True, timeout=QUICK_CHECK_SECONDS,
                              program=(sys.executable, '-I', '/opt/trusted/gpu_check.py'))
        box.close()
    except Exception as error:
        return {'ok': False, 'error': f'{type(error).__name__}: {error}'[:500]}
    lines = result['stdout'].splitlines()
    return {**result, 'ok': result['exit_code'] == 0 and len(lines) == 1 and lines[0].startswith(QUICK_CHECK_OK + ';')}


def launch_deadline(result, deadline, seconds):
    """{'outcome', 'waited_seconds', 'limit_seconds'} when the run ended at its launch deadline. The exit
    code and the line come from the run's own process, which runs the model's code, so this trusts them
    only as far as this side can check: the run was started with a deadline (``deadline`` seconds, else
    None), the line names that limit, and the process ran at least that long after go (``seconds``, our
    clock). That takes a deadline exit code and, as the last such line on stderr, run_kernel's deadline line
    with the same outcome."""
    code = result.get('exit_code')
    if deadline is None or code not in DEADLINE_EXITS or seconds < deadline:
        return None
    lines = [line for line in str(result.get('stderr') or '').splitlines() if line.startswith(DEADLINE_LINE + ' ')]
    if not lines:
        return None
    fields = dict(part.partition('=')[::2] for part in lines[-1].split()[1:])
    try:
        found = {'outcome': fields['outcome'], 'waited_seconds': float(fields['waited']),
                 'limit_seconds': float(fields['limit'])}
    except (KeyError, ValueError):
        return None
    if found['outcome'] != DEADLINE_EXITS[code] or abs(found['limit_seconds'] - deadline) > 1e-6:
        return None
    return found


def device_check(out):
    """(outcome, stdout without the line) of the launcher's stdout after go (bytes): outcome is 'ok',
    the failure's text, or None when the first line is not the device check's."""
    line, newline, rest = out.partition(b'\n')
    prefix = DEVICE_LINE.encode() + b' '
    if not newline or not line.startswith(prefix):
        return None, out
    word = line[len(prefix):].decode(errors='replace')
    if word == 'ok':
        return 'ok', rest
    if word.startswith('failed'):
        return word[len('failed'):].strip() or 'failed', rest
    return None, out


def device_failure(code, out):
    """(the device's failure before any of the request's code ran, or None; stdout without the check's
    line). Only the launcher writes the first line after go, and on a failure it exits DEVICE_FAILED
    without running anything else."""
    check, out = device_check(out)
    if check not in (None, 'ok') and code == DEVICE_FAILED:
        return check, out
    return None, out


# Phase times, for the records only: the sandbox's trusted code appends "NAME MONOTONIC_SECONDS" lines to
# MARKS (tool_launcher.mark). The candidate's or the model's code runs beside it and could write there
# too, so nothing may decide anything by them.
MARKS = ('.kcoral', 'tirx-marks')       # in the sandbox's /work
MARKS_LIMIT = 16 * 1024


def _sandbox_marks(box, since):
    """[[name, monotonic seconds]] of the sandbox's MARKS file from ``since`` to now, in its order; lines
    that are not marks are left out, and [] when there is no such regular file. Never raises."""
    import os
    import re
    import stat
    try:
        directory = os.open(box.workspace / MARKS[0], os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
        try:
            fd = os.open(MARKS[1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        finally:
            os.close(directory)
        with os.fdopen(fd, 'rb') as handle:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return []
            lines = handle.read(MARKS_LIMIT).decode('ascii', 'replace').splitlines()
        found = [re.fullmatch(r'([a-z_]{1,24}(?: \d{1,3})?) (\d{1,12}\.\d{1,6})', line) for line in lines]
        return [[m[1], float(m[2])] for m in found
                if m and since - 0.001 <= float(m[2]) <= _time.monotonic() + 0.001]
    except Exception:
        return []


def _device_unavailable(error, err):
    """The outcome of a request whose GPU did not initialise: nothing of the request ran there."""
    return {'step': 'device_unavailable', 'error': f'the GPU did not initialise before the run: {error}',
            'stderr': _text(err, 4000)}


def _suspect(result):
    """Why a run's end could have left the GPU unusable (a timeout, a launch deadline, a signal or a CUDA
    error), or None when it could not."""
    code = result.get('exit_code')
    if result.get('timed_out'):
        return 'timeout'
    if result.get('launch_deadline'):
        return 'launch deadline'
    if not isinstance(code, int) or code < 0 or code > 128:
        return f'exit {code}'
    if code not in (0, 2, 3):
        text = result.get('stderr', '') + result.get('stdout', '')
        return next((f'exit {code} with {word!r}' for word in CUDA_ERRORS if word in text), None)
    return None


@_names_tirx
def run_user(prepared, trusted, manifest, args):
    """Under the GPU lease: `go` to the prepared sandbox, collect the result, check the GPU after a
    suspect end."""
    import base64
    import json
    import subprocess
    started = _time.monotonic()
    marks = {'module': LOADED}
    try:
        marker = _unhealthy_path()
        if marker.exists():
            check = _canary(trusted, marks, MARKED)
            if not check['ok']:
                return {'step': 'unavailable', 'error': 'the GPU failed its check after an earlier run',
                        'canary': check, 'marks': marks}
            marker.unlink(missing_ok=True)
        if prepared.result is not None:
            return {**prepared.result, 'compile': _brief(prepared.compile), 'marks': marks}
        prepared.proc.stdin.write(b'go\n')
        prepared.proc.stdin.flush()
        marks['go'] = go = _time.monotonic()
        try:
            out, err = prepared.proc.communicate(timeout=RUN_SECONDS)
            result = {'exit_code': prepared.proc.returncode, 'timed_out': False}
        except subprocess.TimeoutExpired:
            prepared.proc.kill()
            out, err = prepared.proc.communicate()
            result = {'exit_code': None, 'timed_out': True}
        marks.update(exit=_time.monotonic(), phases=_sandbox_marks(prepared.box, started),
                     **({'quick_exit': True} if manifest.get('quick_exit') else {}))
        failure, out = device_failure(result['exit_code'], out)
        if failure is not None:
            prepared.close()
            marks['run'] = [started, _time.monotonic()]
            return {**_device_unavailable(failure, prepared.stderr + err), 'compile': _brief(prepared.compile),
                    'marks': marks}
        result.update(stdout=_text(prepared.stdout + out), stderr=_text(prepared.stderr + err), step='run',
                      wall_seconds=round(_time.monotonic() - started, 3), ready=prepared.ready)
        deadline = launch_deadline(result, prepared.deadline, _time.monotonic() - go)
        if deadline is not None:
            result['launch_deadline'] = deadline
        arrays = prepared.box.workspace / ARRAYS
        if arrays.is_file() and not arrays.is_symlink() and arrays.stat().st_size <= ARRAY_LIMIT:
            result['arrays'] = base64.b64encode(arrays.read_bytes()).decode()
        if manifest.get('task_case') and result['exit_code'] == 0:
            result['task_case'] = True
            outputs = prepared.box.workspace / CASE / 'outputs.npz'
            if outputs.is_file() and not outputs.is_symlink() and outputs.stat().st_size <= CASE_LIMIT:
                prepared.case = {**prepared.beside, CASE + '/outputs.npz': outputs.read_bytes(),
                                 CASE + '/kernel.json': (prepared.artifacts / 'kernel.json').read_bytes()}
        if manifest.get('shown_later') and result['exit_code'] == 0:
            later = prepared.box.workspace / CASE / SHOWN_LATER
            if later.is_file() and not later.is_symlink() and later.stat().st_size <= CASE_LIMIT:
                result['shown_later'] = True
                prepared.later = (later.read_bytes(), RUN_SECONDS - (marks['exit'] - go), result['stdout'], result['stderr'])
        prepared.close()
        marks['reaped'] = _time.monotonic()
        reason = _suspect(result)
        if reason:
            result['canary'] = _canary(trusted, marks, reason)
            if not result['canary']['ok']:
                marker.write_text(json.dumps({'at': _time.time(), 'canary': result['canary']}))
        marks['run'] = [started, _time.monotonic()]
        return {**result, 'compile': _brief(prepared.compile), 'device_uuid': _device_uuid(),
                'isolation': ISOLATION, 'marks': marks}
    finally:
        prepared.close()


def compare_case(trusted, prepared, args):
    """cpu_only, after a --task-case launch and once its outcome is returned: compares the outputs it kept with
    the case's expected values, and evaluates the request's expressions, in a sandbox without the GPU
    (run_kernel.py --stage compare). Never raises: the launch's outcome stands without it."""
    import base64
    if prepared.later is not None:
        return _show_later(trusted, prepared, args)
    files, prepared.case = prepared.case, None
    if files is None:
        return {}
    started = _time.monotonic()
    try:
        result, box = _launch(trusted, files, ['--stage', 'compare', '--compiled', '/work/' + CASE, *args], gpu=False,
                              timeout=COMPILE_SECONDS)
        found = {'case': result}
        try:
            arrays = box.workspace / ARRAYS
            if arrays.is_file() and not arrays.is_symlink() and arrays.stat().st_size <= ARRAY_LIMIT:
                found['arrays'] = base64.b64encode(arrays.read_bytes()).decode()
        finally:
            box.close()
    except Exception as error:
        found = {'case_error': f'{type(error).__name__}: {error}'[:500]}
    return {**found, 'case_marks': [started, _time.monotonic()]}


def _show_later(trusted, prepared, args):
    """compare_case for a shown_later run: its outcome's stdout, stderr, end and arrays, as if one process had made
    them. Without 'shown' when the sandbox never came to the model's expressions (run_kernel's first line, SHOWING, is
    missing; nothing of the model's runs before it): a failure of ours."""
    import base64
    (state, left, stdout, stderr), prepared.later = prepared.later, None
    started = _time.monotonic()
    try:
        result, box = _launch(trusted, {**prepared.beside, CASE + '/' + SHOWN_LATER: state}, ['--stage', 'compare', '--compiled', '/work/' + CASE, *args],
                              gpu=False, timeout=max(0, left) + SHOW_START_SECONDS, text_limit=1 << 40)  # cut below
        try:
            first, _, printed = result['stdout'].partition('\n')
            if first != SHOWING:
                # run_kernel says on stdout why it ended.
                found = {'case_error': f'exit {result["exit_code"]}: {result["stderr"][-500:]}\nstdout: {result["stdout"][-500:]}'}
            else:
                found = {'shown': True, 'exit_code': result['exit_code'], 'timed_out': result['timed_out'],
                         'stdout': (stdout + printed)[-TEXT_LIMIT:], 'stderr': (stderr + result['stderr'])[-TEXT_LIMIT:]}
                arrays = box.workspace / ARRAYS
                if arrays.is_file() and not arrays.is_symlink() and arrays.stat().st_size <= ARRAY_LIMIT:
                    found['arrays'] = base64.b64encode(arrays.read_bytes()).decode()
        finally:
            box.close()
    except Exception as error:
        found = {'case_error': f'{type(error).__name__}: {error}'[:500]}
    return {**found, 'case_marks': [started, _time.monotonic()]}


def _brief(compiled):
    return {k: compiled.get(k) for k in ('exit_code', 'wall_seconds', 'kernel_sha256', 'marks')} if compiled else None


# ---- the tirx-harness kcoral tools (evolution/remote): their requests, run in our sandboxes ------
#
# Same functions and outcome dictionaries as tirx-harness's kcoral_tool_worker.py, whose requests the
# workspace shims build with the harness's own code; but each command runs in a fresh kcoral bwrap
# (uid 65534, no network, the request's files only in /work) under RUN_SECONDS, never as the server's
# user in a host temporary directory. A Python request is split like run_kernel's: its sandbox starts
# and imports in the cpu_only prepare_python, and run_python runs it under the lease. A profiler
# request (ncu, nsys) compiles a run_kernel.py application, and builds ncu's launch shim, in the
# cpu_only prepare_profile, and renders its report in the cpu_only render_profile; only the capture runs
# under the lease. The sanitizer and IKET compile theirs in prepare_sanitizer and prepare_iket.

TOOL_TEXT_LIMIT = 64 * 1024
REPORT_LIMIT = 32 * 1024**2
FETCH_LIMIT = 16 * 1024**2
REPORT = '/tmp/capture.ncu-rep'          # /tmp in the sandbox is /work/.kcoral/tmp on this host
IKET_OUTPUT = '/tmp/iket-output'


def _archive_files(archive):
    """{relative path: bytes} of a harness inputs archive (kcoral_tool.pack_inputs)."""
    import io
    import tarfile
    files, total = {}, 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:') as tar:
        for member in tar:
            if not member.isfile():
                raise ValueError(f'input is not a regular file: {member.name!r}')
            data = tar.extractfile(member).read()
            total += len(data)
            files[str(_relative(member.name))] = data
    if total > FILE_LIMIT:
        raise RuntimeError('Uploaded files exceed the limit')
    return files


def _tool_env(overrides):
    env = {k: v for k, v in (overrides or {}).items() if k not in ('CUDA_VISIBLE_DEVICES', 'KCORAL_DIR')}
    env['KCORAL_DIR'] = '/work'
    # What a script printed must be out of its buffers when a limit kills it: for the launcher, the Pythons it
    # starts and the application of a profiler alike.
    env.setdefault('PYTHONUNBUFFERED', '1')
    return env


def _tool_text(data):
    return data.decode(errors='replace')[-TOOL_TEXT_LIMIT:]


def _device_errors(output):
    """{'device_errors': ...} of Compute Sanitizer's whole output: the first error it printed that names a device
    instruction, how many it printed of that kind at that place and by how many threads, how many in all, and how many errors its
    print limit left out. The
    returned text keeps only the end of the output, where a failed launch leaves host frames and follow-up API errors."""
    import re
    output = output.decode(errors='replace')
    found = re.findall(r'^========= (\S.*)\n=========     at (.+)\n=========     by (thread .+)\n'
                       r'((?:=========     (?!Saved |    ).+\n)*)', output, re.MULTILINE)
    if not found:
        return {}
    kind, place, thread, rest = (text[:500] for text in found[0])
    same = [one[2] for one in found if one[:2] == found[0][:2]]
    return {'device_errors': {'kind': kind, 'at': place, 'by': thread, 'same': len(same), 'threads': len(set(same)),
                              'more': [line.removeprefix('=========').strip() for line in rest.splitlines()],
                              'total': len(found),
                              # Of any kind: the summary does not say which errors its print limit left out.
                              'unprinted': sum(int(n) for n in re.findall(
                                  r'^========= ERROR SUMMARY: (\d+) errors? (?:was|were) not printed', output, re.MULTILINE))}}


def _executable(name, *fallbacks):
    import glob
    import os
    import shutil
    found = shutil.which(name)
    for pattern in fallbacks:
        if found is None:
            found = next(iter(sorted(glob.glob(pattern))), None)
    if found is None:
        raise RuntimeError(f'{name} is not installed in the remote server environment')
    return os.path.abspath(found)


def _check_gpu(trusted, marks):
    """None when GPU runs may go ahead, else the 'unavailable' outcome (the GPU failed its check, or this machine's
    TIRx is not one that a kernel may be compiled with)."""
    problem = _tirx_files(trusted)[1]
    if problem is not None:
        return {'step': 'unavailable', 'error': problem, 'returncode': 1, 'stdout': '', 'stderr': '', 'marks': marks}
    marker = _unhealthy_path()
    if marker.exists():
        check = _canary(trusted, marks, MARKED)
        if not check['ok']:
            return {'step': 'unavailable', 'error': 'the GPU failed its check after an earlier run',
                    'canary': check, 'returncode': 1, 'stdout': '', 'stderr': '', 'marks': marks}
        marker.unlink(missing_ok=True)
    return None


def _after(trusted, result, marks):
    """The GPU check after a suspect end; marks the GPU unhealthy when it fails."""
    import json
    reason = _suspect(result)
    if reason:
        result['canary'] = _canary(trusted, marks, reason)
        if not result['canary']['ok']:
            _unhealthy_path().write_text(json.dumps({'at': _time.time(), 'canary': result['canary']}))
    return result


def _tool_run(trusted, archive, program, overrides, *, collect, binds=(), files=None, artifacts=None,
              scan=None):
    """Run ``program`` once with the GPU in a fresh sandbox holding the request's files (``files``, or
    those of ``archive``) and, when given, a compiled kernel at /opt/artifacts; ``collect`` (box
    workspace -> dict) gathers its artifacts, ``scan`` (whole stdout -> dict) facts that the kept end of the
    output may lack. Returns the outcome."""
    import subprocess
    started = _time.monotonic()
    marks = {'module': LOADED, 'run': [started]}
    unavailable = _check_gpu(trusted, marks)
    if unavailable:
        return unavailable
    box, cmd, env = _command(trusted, _archive_files(archive) if files is None else files, (), gpu=True,
                             program=program, env_extra=_tool_env(overrides), binds=binds, artifacts=artifacts)
    try:
        try:
            marks['go'] = _time.monotonic()  # the tool starts; its application's own marks are in 'phases'
            with _Reaped():
                try:
                    proc = subprocess.run(cmd, env=env, capture_output=True, timeout=RUN_SECONDS)
                finally:
                    marks['exit'] = _time.monotonic()
            result = {'exit_code': proc.returncode, 'timed_out': False, 'stdout': _tool_text(proc.stdout),
                      'stderr': _tool_text(proc.stderr)}
            printed = proc.stdout
        except subprocess.TimeoutExpired as expired:
            result = {'exit_code': None, 'timed_out': True, 'stdout': _tool_text(expired.stdout or b''),
                      'stderr': _tool_text(expired.stderr or b'')}
            printed = expired.stdout or b''
        result.update(scan(printed) if scan else {})
        marks.update(reaped=_time.monotonic(), phases=_sandbox_marks(box, marks['go']))
        result.update(collect(box.workspace))
        marks['collected'] = _time.monotonic()
    finally:
        box.close()
    result['wall_seconds'] = round(_time.monotonic() - started, 3)
    _after(trusted, result, marks)
    result['returncode'] = 124 if result['timed_out'] else result['exit_code']
    marks['run'].append(_time.monotonic())
    return {**result, 'device_uuid': _device_uuid(), 'isolation': ISOLATION, 'marks': marks}


def _collect(root, names, limit):
    """(files, missing) under ``root`` for the relative ``names`` (files or directories), as the
    harness's collect_files, within ``limit`` bytes in all."""
    files, missing, total = {}, [], 0
    for name in names:
        path = root.joinpath(*_relative(name).parts)
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f'artifact escapes input directory or is a symlink: {name}')
        found = False
        for entry in sorted(path.rglob('*')) if path.is_dir() else [path]:
            if entry.is_symlink() or not entry.resolve().is_relative_to(root.resolve()) or not entry.is_file():
                continue
            total += entry.stat().st_size
            if total > limit:
                raise RuntimeError(f'returned files exceed {limit // 1024**2} MiB')
            files[entry.relative_to(root).as_posix()] = entry.read_bytes()
            found = True
        if not found:
            missing.append(name)
    return files, missing


# Compiles prepared before the lease (precompile.py; the RL config's "precompile_python"). What the prepare
# sandbox wrote is the model's data: only regular files of these names and sizes are taken, unread, into the
# directory the script's own sandbox mounts read-only.
PRECOMPILED = '.prepared'               # in the prepare sandbox's /work
PRECOMPILED_NAME = r'[0-9a-f]{64}\.(compile|nvrtc)'
PRECOMPILED_FILES = 64
PRECOMPILED_BYTES = 256 * 1024**2
PRECOMPILE_GRACE = 20                   # past its own deadline, the time a last compile may finish in
EVENTS = ('.kcoral', 'tirx-compiles')   # in the sandbox's /work: precompile.EVENTS
EVENTS_BYTES = 64 * 1024


def _events(box, directory, name):
    """The JSON lines (small objects) of a sandbox's compile record, for this side's record only: the sandbox's
    code could write there too, so nothing may decide anything by them. Never raises."""
    import json
    import os
    import stat
    found = []
    try:
        parent = os.open(box.workspace / directory, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        finally:
            os.close(parent)
        with os.fdopen(fd, 'rb') as handle:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return []
            for line in handle.read(EVENTS_BYTES).splitlines():
                try:
                    event = json.loads(line)
                    # As the server encodes the response: a lone surrogate or NaN would fail the whole request.
                    json.dumps(event, ensure_ascii=False, allow_nan=False).encode()
                except (ValueError, RecursionError):
                    continue
                if isinstance(event, dict) and all(isinstance(v, (str, int, float, bool)) for v in event.values()):
                    found.append(event)
    except Exception:
        pass
    return found


def _precompile(trusted, files, arguments, overrides, options, directory):
    """Compile the request's kernels in a sandbox without a GPU device and collect what it stored in
    ``directory``. Returns the record of it; any failure leaves the script to compile for itself."""
    import os
    import re
    import stat
    import sys
    started = _time.monotonic()
    record = {'seconds': None, 'files': 0, 'bytes': 0}
    try:
        seconds = options['seconds']
        done, box = _launch(trusted, files, (), gpu=False, timeout=seconds + PRECOMPILE_GRACE, artifacts=directory,
                            program=(sys.executable, '/opt/artifacts/precompile.py', '/work/' + PRECOMPILED, str(seconds),
                                     options['mode'], '/opt/trusted/tool_launcher.py', *arguments),
                            env_extra=_tool_env(overrides))
        try:
            record.update(exit_code=done['exit_code'], timed_out=done['timed_out'])
            root = box.workspace / PRECOMPILED
            if root.is_symlink() or not root.is_dir():
                return record
            record['events'] = _events(box, PRECOMPILED, 'events')
            for name in sorted(os.listdir(root)):
                if not re.fullmatch(PRECOMPILED_NAME, name):
                    continue
                try:
                    fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                except OSError:  # a link, or gone
                    continue
                with os.fdopen(fd, 'rb') as handle:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    if record['files'] >= PRECOMPILED_FILES or record['bytes'] + info.st_size > PRECOMPILED_BYTES:
                        break
                    data = handle.read(info.st_size)
                (directory / name).write_bytes(data)
                (directory / name).chmod(0o444)
                record['files'] += 1
                record['bytes'] += len(data)
        finally:
            box.close()
    except Exception as error:
        record['error'] = f'{type(error).__name__}: {error}'[:500]
    finally:
        record['seconds'] = round(_time.monotonic() - started, 3)
    return record


# The time limit of one launch in a request's script, when the client asks for it (tool_launcher.LAUNCH_LIMIT_ENV; it ends
# as a run's launch deadline does, launch_deadline).
LAUNCH_LIMIT_ENV = 'TIRX_SCRIPT_LAUNCH_SECONDS'


def prepare_python(trusted, archive, arguments, overrides, precompile=None, limited=False):
    """cpu_only: start the request's Python sandbox up to `ready` (imports done, GPU untouched). With
    ``precompile`` ({'source', 'seconds', 'mode'}), also compile the kernels the request sent, meanwhile, in a
    sandbox of their own without a GPU device; the script's compiles find them (precompile.py). ``limited``: one launch
    of the script may take RUN_LAUNCH_DEADLINE_SECONDS on the GPU."""
    import subprocess
    prepared = _Prepared()
    try:
        files = _archive_files(archive)
        if precompile is not None:
            import pathlib
            import tempfile
            prepared.artifacts = pathlib.Path(tempfile.mkdtemp(prefix='tirx-run-'))
            (prepared.artifacts / 'precompile.py').write_text(precompile['source'])
        prepared.box, cmd, env = _command(trusted, files, (), gpu=True, artifacts=prepared.artifacts,
                                          program=(__import__('sys').executable, '/opt/trusted/tool_launcher.py',
                                                   *arguments),
                                          env_extra={**_tool_env(overrides), **({
                                              LAUNCH_LIMIT_ENV: str(RUN_LAUNCH_DEADLINE_SECONDS)} if limited else {})})
        if limited:
            prepared.deadline = RUN_LAUNCH_DEADLINE_SECONDS
        prepared.tree = _Reaped().__enter__()
        launched = _time.monotonic()
        prepared.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE)
        if precompile is not None:
            prepared.compile = _precompile(trusted, files, arguments, overrides, precompile, prepared.artifacts)
            launched += prepared.compile['seconds']
        _start(prepared, launched, 'kcoral_python', 'the program was started', _tool_text)
        if prepared.result is not None:
            prepared.close()
        return prepared
    except BaseException:
        prepared.close()
        raise


@_names_tirx
def run_python(prepared, trusted):
    """Under the GPU lease: run the prepared Python request; harness outcome plus stdout/stderr."""
    import subprocess
    started = _time.monotonic()
    marks = {'module': LOADED, 'run': [started]}
    if prepared.compile is not None:
        marks['precompile'] = {'prepare': prepared.compile}
    try:
        unavailable = _check_gpu(trusted, marks)
        if unavailable:
            return unavailable
        if prepared.result is not None:
            if prepared.result.get('step') == 'unavailable':
                return {**prepared.result, 'marks': marks}
            result = prepared.result
        else:
            prepared.proc.stdin.write(b'go\n')
            prepared.proc.stdin.flush()
            marks['go'] = _time.monotonic()
            try:
                out, err = prepared.proc.communicate(timeout=RUN_SECONDS)
                result = {'exit_code': prepared.proc.returncode, 'timed_out': False}
            except subprocess.TimeoutExpired:
                prepared.proc.kill()
                out, err = prepared.proc.communicate()
                result = {'exit_code': None, 'timed_out': True}
            marks.update(exit=_time.monotonic(), phases=_sandbox_marks(prepared.box, started))
            if prepared.compile is not None:
                marks['precompile']['script'] = _events(prepared.box, *EVENTS)
            failure, out = device_failure(result['exit_code'], out)
            if failure is not None:
                prepared.close()
                return {**_device_unavailable(failure, prepared.stderr + err), 'returncode': 1, 'stdout': '',
                        'files': {}, 'missing': [], 'marks': marks}
            result.update(stdout=_tool_text(prepared.stdout + out), stderr=_tool_text(prepared.stderr + err),
                          wall_seconds=round(_time.monotonic() - started, 3), ready=prepared.ready)
            deadline = launch_deadline(result, prepared.deadline, marks['exit'] - marks['go'])
            if deadline is not None:
                result['launch_deadline'] = deadline
            prepared.close()
            marks['reaped'] = _time.monotonic()
            _after(trusted, result, marks)
        result['returncode'] = 124 if result['timed_out'] else result['exit_code']
        marks['run'].append(_time.monotonic())
        return {**result, 'files': {}, 'missing': [], 'device_uuid': _device_uuid(), 'isolation': ISOLATION,
                'marks': marks}
    finally:
        prepared.close()


DETAILS_LIMIT = 2 * 1024**2             # the saved text summary of a report (REPORT.txt)
LOG_LINES = 30                          # of Nsight Compute's own log, after an error it reports
SUMMARY_KERNELS = 12                    # profiled launches listed in the short summary
# Details-page metrics of the short summary (sections of ncu's default set): (section, name, label).
SUMMARY_METRICS = (
    ('GPU Speed Of Light Throughput', 'Duration', 'duration'),
    ('GPU Speed Of Light Throughput', 'Compute (SM) Throughput', 'SM throughput'),
    ('GPU Speed Of Light Throughput', 'Memory Throughput', 'memory throughput'),
    ('GPU Speed Of Light Throughput', 'DRAM Throughput', 'DRAM throughput'),
    ('Occupancy', 'Achieved Occupancy', 'achieved occupancy'),
    ('Occupancy', 'Theoretical Occupancy', 'theoretical occupancy'),
    ('Launch Statistics', 'Registers Per Thread', 'registers/thread'),
    ('Launch Statistics', 'Dynamic Shared Memory Per Block', 'dynamic shared memory/block'),
)
# Metrics chosen with --metrics are in a section of their own: a summary without them read "none of these sections
# measured", and an episode noted that chosen metrics are rejected.
CHOSEN_METRICS = 'Command line profiler metrics'
SUMMARY_OTHER = 12                      # metrics listed of a launch beside SUMMARY_METRICS


def _application(application):
    """argv of a profiled application: this host's Python for `python`/`python3`, or for a bare
    script (`app.py`, which is not executable as uploaded)."""
    import re
    import sys
    if application and re.fullmatch(r'(\S*/)?python3?(\.\d+)?', application[0]):
        return [sys.executable, *application[1:]]
    if application and application[0].endswith('.py') and not application[0].startswith('-'):
        return [sys.executable, *application]
    return list(application)


def _run_kernel_application(trusted, files, application):
    """When the profiled application is run_kernel.py (`python [/workspace/.tirx/]run_kernel.py FILE
    ...`): the kernel is compiled first, without the GPU, as for a run; returns (argv of the trusted
    runner's run stage, the compiled kernel's directory, None), or (None, None, the compile outcome)
    when it did not compile; (None, None, None) for any other application."""
    import pathlib
    import shutil
    import sys
    argv = _application(application)
    if len(argv) < 2 or argv[0] != sys.executable or pathlib.PurePosixPath(argv[1]).name != 'run_kernel.py':
        return None, None, None
    args, skip = [], False
    for arg in argv[2:]:
        if skip:
            skip = False
            continue
        if arg in ('--save', '--stage', '--out', '--compiled'):
            skip = True
            continue
        if arg.split('=', 1)[0] in ('--save', '--stage', '--out', '--compiled') or arg in (
                '--profile', '--profiled', '--wait-go', '--cpu'):
            continue
        # Workspace paths as uploaded: /workspace/X is /work/X here, or /work/<name> for a file sent
        # by itself (--send uploads a file under its own name).
        if arg.startswith('/workspace/'):
            relative = arg[len('/workspace/'):]
            if relative not in files and pathlib.PurePosixPath(relative).name in files:
                relative = pathlib.PurePosixPath(relative).name
            arg = '/work/' + relative
        args.append(arg)
    args += ['--save', '/work/.out/run-output.npz']
    problem = _tirx_files(trusted)[1]
    if problem is not None:
        return None, None, {'step': 'unavailable', 'error': problem, 'returncode': 1, 'stdout': '', 'stderr': ''}
    result, box = _launch(trusted, files, ['--stage', 'compile', '--out', '/work/.compiled', *args], gpu=False,
                          timeout=COMPILE_SECONDS)
    try:
        if result['exit_code'] != 0:
            return None, None, {**result, 'step': 'compile', 'returncode': result['exit_code'] or 1,
                                'stdout': _tool_text(result['stdout'].encode()),
                                'stderr': _tool_text(result['stderr'].encode())}
        artifacts = _keep_compiled(box)
    finally:
        box.close()
    failed = _make_case(trusted, artifacts) if '--task-case' in args else None
    if failed is not None:
        shutil.rmtree(artifacts, ignore_errors=True)
        return None, None, {**failed, 'returncode': failed['exit_code'] or 1,
                            'stdout': _tool_text(failed['stdout'].encode()), 'stderr': _tool_text(failed['stderr'].encode())}
    return [sys.executable, '/opt/trusted/run_kernel.py', '--stage', 'run', '--compiled', '/opt/artifacts',
            *args], artifacts, None


SHIM = '.kcoral-profiler/launch_shim.so'


def _launch_shim(trusted):
    """run_kernel.LAUNCH_SHIM built in a sandbox without the GPU (bytes), or None: preloaded into a
    profiled application, it lets Nsight Compute replay kernels with more than 48 KiB of dynamic
    shared memory (see run_kernel.py)."""
    import hashlib
    import os
    import pathlib
    import sys
    import tempfile
    # Built once per runner source on this host (a sandbox start and a compile, about 0.6 s), then
    # read back: the key is the trusted run_kernel.py that holds the shim's source.
    key = hashlib.sha256(trusted['run_kernel.py'].encode()).hexdigest()[:16]
    cached = pathlib.Path(tempfile.gettempdir()) / f'tirx-launch-shim-{key}.so'
    if cached.is_file() and not cached.is_symlink() and cached.stat().st_size:
        return cached.read_bytes()
    code = ('import sys; sys.path.insert(0, "/opt/trusted"); import run_kernel; '
            'print(run_kernel.launch_shim("/work/.shim") or "")')
    result, box = _launch(trusted, {}, (), gpu=False, timeout=60, program=[sys.executable, '-c', code])
    try:
        path = box.workspace / '.shim' / 'launch_shim.so'
        if result['exit_code'] != 0 or not path.is_file() or path.is_symlink():
            return None
        data = path.read_bytes()
    finally:
        box.close()
    try:  # written whole under a private name, then renamed: a reader never sees part of it
        with tempfile.NamedTemporaryFile(dir=cached.parent, prefix='.tirx-launch-shim-', delete=False) as handle:
            handle.write(data)
        os.replace(handle.name, cached)
    except OSError:
        pass
    return data


def _profiler_log(workspace):
    """The end of Nsight Compute's own log files (it names them after an error), or ''."""
    root = workspace / '.kcoral' / 'tmp'
    lines = []
    for path in sorted(root.glob('nsight-compute-*.log')) if root.is_dir() else []:
        if path.is_file() and not path.is_symlink():
            text = path.read_bytes()[-64 * 1024:].decode(errors='replace').splitlines()
            lines += [f'{path.name}:'] + [line[:300] for line in text[-LOG_LINES:]]
    return '\n'.join(lines)


def _ncu_launches(details):
    """{launch: {'name', 'grid', 'block', 'values': {(section, metric): (value, unit)}}} of an NCU
    report's details page as text (``ncu --import R --page details``), in report order."""
    import re
    launches, launch, section, spans, header_seen = {}, None, '', None, False
    for line in details.splitlines():
        found = re.match(r'^  (\S.*?) \((\d+, \d+, \d+)\)x\((\d+, \d+, \d+)\), Context', line)
        if found:
            launch = launches.setdefault(len(launches), {'name': found.group(1), 'grid': f'({found.group(2)})',
                                                         'block': f'({found.group(3)})', 'values': {}})
            section, spans = '', None
            continue
        found = re.match(r'^\s+Section: (.+?)\s*$', line)
        if found:
            section, spans, header_seen = found.group(1), None, False
            continue
        if re.match(r'^\s*-+( +-+)+\s*$', line):
            if spans is None:
                spans = [match.span() for match in re.finditer(r'-+', line)]
            else:
                header_seen = not header_seen
            continue
        if launch is None or spans is None or not header_seen or len(spans) < 3:
            continue
        starts = [start for start, _ in spans] + [len(line)]
        cells = [line[starts[i]:starts[i + 1]].strip() for i in range(len(spans))]
        if cells[0] and cells[0] != 'Metric Name':
            launch['values'][(section, cells[0])] = (cells[-1], cells[1])
    return launches


def _ncu_summary(details):
    """A short text summary of an NCU report's details page: per profiled launch, its name, grid,
    block, duration, throughputs, occupancy and resources (what its sections measured), and the metrics
    chosen with --metrics; without any of these, the metrics of its other sections."""
    launches = _ncu_launches(details)
    lines, failed = [], False
    for key, launch in list(launches.items())[:SUMMARY_KERNELS]:
        parts = []
        for section, name, label in SUMMARY_METRICS:
            found = launch['values'].get((section, name))
            if found is None:
                found = next((v for (s, n), v in launch['values'].items() if n == name), None)
            if found is not None:
                value, unit = found
                failed = failed or 'nan' in value.lower()
                parts.append(f'{label} {value} {unit}'.rstrip())
        summarized = {name for _, name, _ in SUMMARY_METRICS}
        others = [(n, v) for (s, n), v in launch['values'].items()
                  if n not in summarized and (s == CHOSEN_METRICS or not parts)]
        failed = failed or any('nan' in value.lower() for _, (value, _) in others[:SUMMARY_OTHER])
        parts += [f'{n} {value} {unit}'.rstrip() for n, (value, unit) in others[:SUMMARY_OTHER]]
        if len(others) > SUMMARY_OTHER:
            parts.append(f'{len(others) - SUMMARY_OTHER} more metrics in the text form')
        name = launch['name'] if len(launch['name']) <= 80 else launch['name'][:77] + '...'
        lines.append(f'[{key}] {name} grid {launch["grid"]} block {launch["block"]}: '
                     + ('; '.join(parts) or 'no table of metric values for this launch in the text form'))
    if len(launches) > SUMMARY_KERNELS:
        lines.append(f'... {len(launches) - SUMMARY_KERNELS} more profiled launches in the report')
    if failed:
        lines.append('nan values: the profiler could not measure that launch; its log is above when it wrote one')
    return '\n'.join(lines)


def _profiler(kind):
    """(the profiler's executable, the paths its sandbox must bind) of 'ncu' or 'nsys'."""
    import glob
    import pathlib
    if kind == 'ncu':
        return _executable('ncu', '/opt/nvidia/nsight-compute/*/ncu', '/usr/local/cuda/bin/ncu'), ()
    # The install tree itself, not CUDA's `nsys` wrapper script, which looks for that tree in /opt/nvidia
    # (a directory kcoral's sandbox does not bind); the tree is bound read-only.
    installed = sorted(glob.glob('/opt/nvidia/nsight-systems/*/bin/nsys'))
    tool = installed[-1] if installed else _executable('nsys', '/usr/local/cuda/bin/nsys')
    root = _install_root(tool, 'nsight-systems')
    if root is None and pathlib.Path('/opt/nvidia/nsight-systems').is_dir():
        root = pathlib.Path('/opt/nvidia/nsight-systems')
    return tool, (root,) if root is not None else ()


def prepare_profile(trusted, archive, application, shim=False):
    """cpu_only: the profilers' work that needs no GPU, done before their run takes the lease: a
    run_kernel.py application's compile (_run_kernel_application), the profiler's version line and,
    for ncu (``shim``), the launch shim. Returns the handle ncu or nsys takes as ``prepared``, which then
    carries the captured report to render_profile. (In the 128K rollouts of 2026-12, that compile inside
    the profiler's run held the lease a median 6.6 s per run_kernel.py capture.)"""
    tool, binds = _profiler('ncu' if shim else 'nsys')
    program, artifacts, failed = _run_kernel_application(trusted, _archive_files(archive), application)
    prepared = {'program': program, 'artifacts': str(artifacts) if artifacts is not None else None,
                'failed': failed, 'shim': None, 'shim_seconds': 0.0}
    if failed is None:
        prepared['tool_version'] = _version(trusted, tool, binds)
        if shim:
            built = _time.monotonic()
            prepared['shim'] = _launch_shim(trusted)
            prepared['shim_seconds'] = round(_time.monotonic() - built, 3)
    return prepared


def render_profile(trusted, prepared):
    """cpu_only, after the capture and once its outcome is returned: the captured report's text form
    ('details') and short summary, rendered in a sandbox without the GPU, since the report is the model's
    data. Never raises: a report that does not render comes back without them."""
    render = prepared.pop('render', None)
    if render is None:
        return {}
    started = _time.monotonic()
    rendered = _rendered(trusted, render)
    return {**rendered, 'render_marks': [started, _time.monotonic()]}


def _rendered(trusted, render):
    """render_profile's text form and summary, or the 'render_error' that left them out."""
    try:
        if render['kind'] == 'ncu':
            name, seconds, summarize = 'capture.ncu-rep', 60, _ncu_summary
            arguments = ['--import', '/work/' + name, '--page', 'details']
        else:
            name, seconds, summarize = 'capture.nsys-rep', 90, _nsys_summary
            arguments = ['stats', '--report', ','.join(NSYS_SUMMARY), '--format', 'column', '--force-export', 'true',
                         '/work/' + name]
        tool, binds = _profiler(render['kind'])
        details, box = _launch(trusted, {name: render['report']}, (), gpu=False, timeout=seconds, binds=binds,
                               text_limit=DETAILS_LIMIT, program=[tool, *arguments])
        box.close()
        if details['exit_code'] == 0:
            return {'details': details['stdout'], 'summary': summarize(details['stdout'])}
        return {'render_error': f"exit {details['exit_code']}, timed out {details['timed_out']}"}
    except Exception as error:
        return {'render_error': f'{type(error).__name__}: {error}'[:500]}


@_names_tirx
def ncu(trusted, archive, ncu_args, application, overrides, prepared):
    """Under the GPU lease: an Nsight Compute capture; the report comes back as bytes. ``prepared`` is
    prepare_profile's handle: an application that is run_kernel.py profiles that kernel's launch, compiled
    there (without the GPU) as for a run. render_profile then makes the report's details page and summary."""
    tool, binds = _profiler('ncu')
    files, shim, artifacts = _archive_files(archive), prepared['shim'], prepared['artifacts']
    if prepared['failed'] is not None:
        return {**prepared['failed'], 'report': None, 'device_uuid': _device_uuid(), 'isolation': ISOLATION}
    preload = []
    if shim is not None:  # set inside the sandbox (bwrap itself runs on the host, without /work)
        files = {**files, SHIM: shim}
        preload = ['/usr/bin/env', 'LD_PRELOAD=' + ' '.join(filter(None, [(overrides or {}).get('LD_PRELOAD'),
                                                                           '/work/' + SHIM]))]
        overrides = {k: v for k, v in (overrides or {}).items() if k != 'LD_PRELOAD'}

    def collect(workspace):
        path = workspace / '.kcoral' / 'tmp' / 'capture.ncu-rep'
        found = {'log': _profiler_log(workspace)}
        if path.is_file() and not path.is_symlink():
            return {**found, 'report': path.read_bytes()}
        return {**found, 'report': None}

    try:
        outcome = _tool_run(trusted, archive, [*preload, tool, '--config-file', '0', '--export', REPORT, *ncu_args,
                                               *(prepared['program'] or _application(application))],
                            overrides, collect=collect, binds=binds, files=files, artifacts=artifacts)
    finally:
        if artifacts is not None:
            __import__('shutil').rmtree(artifacts, ignore_errors=True)
    outcome['tool_version'] = prepared['tool_version']
    outcome['launch_shim'] = shim is not None
    outcome['launch_shim_seconds'] = prepared['shim_seconds']
    if not outcome.get('log'):
        outcome.pop('log', None)
    if outcome.get('report'):
        prepared['render'] = {'kind': 'ncu', 'report': outcome['report']}
        if len(outcome['report']) > REPORT_LIMIT:
            outcome['report'] = None
            outcome['report_error'] = (f'the report exceeds {REPORT_LIMIT // 1024**2} MiB; profile fewer launches '
                                       '(-k regex:NAME, -c COUNT) or fewer sections')
    return outcome


# The workspace's own path of run_kernel.py: a sanitizer's or IKET's application `python <this> FILE ...`
# runs the trusted copy, compiled first as for a profiler (the workspace shim gives other paths to it,
# such as .tirx/run_kernel.py, as this one).
RUN_KERNEL_PATH = '/workspace/.tirx/run_kernel.py'


def _trusted_application(trusted, files, arguments, start):
    """(arguments with the application at ``start`` run as the trusted run_kernel.py when it is
    `python /workspace/.tirx/run_kernel.py ...`, the compiled kernel's directory, the compile outcome
    when it failed)."""
    import re
    application = arguments[start:]
    if (len(application) < 2 or not re.fullmatch(r'(\S*/)?python3?(\.\d+)?', application[0])
            or application[1] != RUN_KERNEL_PATH):
        return arguments, None, None
    program, artifacts, failed = _run_kernel_application(trusted, files, application)
    if failed is not None:
        return None, None, failed
    return [*arguments[:start], *program], artifacts, None


def _python_start(arguments):
    """Index of the first Python interpreter followed by something to run, or None."""
    import re
    for index, token in enumerate(arguments[:-1]):
        if re.fullmatch(r'(\S*/)?python3?(\.\d+)?', token):
            return index
    return None


def prepare_sanitizer(trusted, archive, arguments):
    """cpu_only: the compile of a sanitizer's run_kernel.py application, before its run takes the lease.
    Returns the handle compute_sanitizer takes as ``prepared``."""
    return _prepare_trusted(trusted, archive, arguments, _python_start(arguments))


def prepare_iket(trusted, archive, arguments):
    """cpu_only: prepare_sanitizer for an IKET request, whose application follows `--`."""
    return _prepare_trusted(trusted, archive, arguments, arguments.index('--') + 1)


def _prepare_trusted(trusted, archive, arguments, start):
    artifacts = failed = None
    if start is not None:
        arguments, artifacts, failed = _trusted_application(trusted, _archive_files(archive), arguments, start)
    return {'arguments': arguments, 'artifacts': str(artifacts) if artifacts is not None else None, 'failed': failed}


@_names_tirx
def compute_sanitizer(trusted, archive, fetch, overrides, prepared):
    """Under the GPU lease: Compute Sanitizer with the arguments of ``prepared`` (prepare_sanitizer's
    handle); ``fetch`` names files under /work to return. An application that is the workspace's
    run_kernel.py checks that kernel's launch, compiled in prepare_sanitizer (without the GPU) as for a run."""
    tool = _executable('compute-sanitizer', '/usr/local/cuda/bin/compute-sanitizer')
    files, arguments, artifacts = _archive_files(archive), prepared['arguments'], prepared['artifacts']
    if prepared['failed'] is not None:
        return {**prepared['failed'], 'files': {}, 'missing': [], 'device_uuid': _device_uuid(),
                'isolation': ISOLATION}

    def collect(workspace):
        found, missing = _collect(workspace, fetch, FETCH_LIMIT)
        return {'files': found, 'missing': missing}

    try:
        return _tool_run(trusted, archive, [tool, *arguments], overrides, collect=collect, files=files,
                         artifacts=artifacts, scan=_device_errors)
    finally:
        if artifacts is not None:
            __import__('shutil').rmtree(artifacts, ignore_errors=True)


@_names_tirx
def iket(trusted, archive, overrides, prepared):
    """Under the GPU lease: an IKET profile with the arguments of ``prepared`` (prepare_iket's handle); its
    output directory comes back as files. An application that is the workspace's run_kernel.py profiles
    that kernel's launch, compiled in prepare_iket as for a run."""
    import sys
    tool = _executable('run-iket', str(__import__('pathlib').Path(sys.executable).with_name('run-iket')))
    files, arguments, artifacts = _archive_files(archive), prepared['arguments'], prepared['artifacts']
    if prepared['failed'] is not None:
        return {**prepared['failed'], 'files': {}, 'missing': [], 'device_uuid': _device_uuid(),
                'isolation': ISOLATION}
    if artifacts is None:
        boundary = arguments.index('--')
        arguments = [*arguments[:boundary + 1], *_application(arguments[boundary + 1:])]
    overrides = {'TVM_IKET_OFFICIAL_PROFILE': 'cutlass-4.6.0', **(overrides or {})}

    def collect(workspace):
        root = workspace / '.kcoral' / 'tmp' / 'iket-output'
        names = [p.name for p in sorted(root.iterdir())] if root.is_dir() else []
        found, _ = _collect(root, names, FETCH_LIMIT)
        return {'files': found, 'missing': [] if found else ['IKET output']}

    try:
        return _tool_run(trusted, archive, [tool, '--output-dir', IKET_OUTPUT, *arguments], overrides,
                         collect=collect, files=files, artifacts=artifacts)
    finally:
        if artifacts is not None:
            __import__('shutil').rmtree(artifacts, ignore_errors=True)


NSYS_REPORT = '/tmp/capture'            # nsys adds .nsys-rep
NSYS_SUMMARY = ('cuda_gpu_kern_sum', 'cuda_api_sum', 'cuda_gpu_mem_time_sum')


def _install_root(executable, marker):
    """The install tree of a tool outside what kcoral's sandbox binds (``marker`` in its path)."""
    import pathlib
    real = pathlib.Path(executable).resolve()
    for parent in real.parents:
        if parent.parent.name == marker:
            return parent
    return None


def _nsys_summary(stats):
    """The kernel table of `nsys stats` output (cuda_gpu_kern_sum), cut to its first rows."""
    lines = stats.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(' ** ') and 'cuda_gpu_kern_sum' in line), None)
    if start is None:
        return ''
    table = []
    for line in lines[start + 1:]:
        if line.startswith((' ** ', 'Processing [')):
            break
        table.append(line.rstrip()[:240])
    while table and not table[-1].strip():
        table.pop()
    while table and not table[0].strip():
        table.pop(0)
    if len(table) > SUMMARY_KERNELS + 3:
        table = table[:SUMMARY_KERNELS + 3] + [f'... {len(table) - SUMMARY_KERNELS - 3} more rows in the summary file']
    return '\n'.join(table)


@_names_tirx
def nsys(trusted, archive, nsys_args, application, overrides, prepared):
    """Under the GPU lease: an Nsight Systems profile; the report comes back as bytes. ``prepared`` is
    prepare_profile's handle, as for ncu; render_profile then makes the text form and summary of the
    report's CUDA tables (nsys stats)."""
    tool, binds = _profiler('nsys')
    options = list(nsys_args)
    # CPU sampling and context switches need host perf privileges the sandbox does not have.
    if not any(o.split('=', 1)[0] in ('-s', '--sample') for o in options):
        options += ['--sample=none']
    if not any(o.split('=', 1)[0] == '--cpuctxsw' for o in options):
        options += ['--cpuctxsw=none']
    files, artifacts = _archive_files(archive), prepared['artifacts']
    if prepared['failed'] is not None:
        return {**prepared['failed'], 'report': None, 'device_uuid': _device_uuid(), 'isolation': ISOLATION}

    def collect(workspace):
        path = workspace / '.kcoral' / 'tmp' / 'capture.nsys-rep'
        if path.is_file() and not path.is_symlink():
            if path.stat().st_size > REPORT_LIMIT:
                return {'report': None, 'report_error': f'the report exceeds {REPORT_LIMIT // 1024**2} MiB'}
            return {'report': path.read_bytes()}
        return {'report': None}

    try:
        outcome = _tool_run(trusted, archive, [tool, 'profile', '--output', NSYS_REPORT, '--force-overwrite', 'true',
                                               *options, *(prepared['program'] or _application(application))],
                            overrides, collect=collect, binds=binds, files=files, artifacts=artifacts)
    finally:
        if artifacts is not None:
            __import__('shutil').rmtree(artifacts, ignore_errors=True)
    outcome['tool_version'] = prepared['tool_version']
    # nsys redraws a progress bar with carriage returns while it writes the report; keep its last state.
    for stream in ('stdout', 'stderr'):
        if isinstance(outcome.get(stream), str):
            outcome[stream] = '\n'.join(line.rsplit('\r', 1)[-1] if '\r' in line else line
                                        for line in outcome[stream].split('\n'))
    if outcome.get('report'):
        prepared['render'] = {'kind': 'nsys', 'report': outcome['report']}
    return outcome


def _version(trusted, tool, binds=()):
    """The tool's own version line, asked in a sandbox without the GPU (prepare_profile is cpu_only)."""
    try:
        done, box = _launch(trusted, {}, (), gpu=False, timeout=30, binds=binds, program=[tool, '--version'])
        box.close()
        if done['timed_out']:
            return 'unknown (TimeoutExpired)'
        return ' '.join((done['stdout'] or done['stderr']).split())[-200:]
    except Exception as error:  # informational only
        return f'unknown ({type(error).__name__})'
