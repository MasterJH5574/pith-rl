"""Trusted launcher of a kcoral_python request's script in its GPU sandbox (remote_runner.py).

remote_runner.prepare_python starts it during a cpu_only run, as remote_executor.prepare_measure
starts measure_launcher.py: it imports the common runtime (NumPy, Torch, TVM) without touching the
GPU, prints its ready line and waits. On `go`, sent under the GPU lease, it runs the request's Python
arguments as `python ARGS...` would: a script, `-c CODE` or `-m MODULE`, with their arguments.
Arguments with an interpreter option it does not handle are run by a new interpreter instead
(without the head start). Nothing here may touch the GPU before `go`; tvm_ffi's Torch bridge would
call cuInit on import, so its setup is deferred to `go`.

On `go`, before any of the request's code runs, it initialises the CUDA driver (device_check) and
prints one line, `tirx-device-check ok` or `tirx-device-check failed ERROR`, as the first stdout line
after `go`; on a failure it exits DEVICE_FAILED without running anything else. remote_runner reads
that line (device_failure): the GPU machine failing to initialise its device is the service's fault,
never the model's. The request's code runs only after the line, so it cannot write it first.

With LAUNCH_LIMIT_ENV set, a kernel launch of the request's code that the GPU has not finished that many seconds after it
began ends the process, as run_kernel.py's launch deadline does (LaunchLimit).

usage: tool_launcher.py PYTHON_ARGS...
"""
import os
import sys
import time

PRELOAD = ('numpy', 'ml_dtypes', 'torch', 'tvm_ffi', 'tvm_tirx', 'tvm_tirx.tirx', 'tvm_tirx.codegen',
           'tirx_kernels', 'tirx_kernels.tirx_lite')
DEFER_BRIDGE = 'TVM_FFI_DISABLE_TORCH_C_DLPACK'
# Its lines before go: when its imports begin (what precedes them can be an expression of the model's, run_kernel.py) and
# when it is ready. Marked, so that no output of that code is taken for them (remote_runner._until_ready).
PREPARING, READY = 'tirx-preparing', 'tirx-ready'
GO_TIMEOUT = 7200
NOT_READY, TIMED_OUT = 75, 124
DEVICE_LINE = 'tirx-device-check'
DEVICE_FAILED = 88
# Interpreter options that need no handling here (they only matter for a fresh interpreter).
IGNORED = {'-B', '-s', '-E', '-q', '-d', '-v', '-b', '-bb', '-R', '-P'}

# Python's own error names only the class.
KERNEL_NOT_COMPILED = ('kcoral_python: @txl.kernel() returns a Kernel object, which holds the traced kernel. It is not compiled, '
                       'so it cannot be called. KERNEL.compile() returns the compiled kernel, which is called with the '
                       "kernel's arguments: KERNEL.compile()(A, B, C).")

# The request's compiles prepared off the lease (precompile.py, mounted with their directory only for a
# request that prepares them; remote_runner.prepare_python).
PRECOMPILE = '/opt/artifacts/precompile.py'

# Phase times for the request's record only (remote_runner._sandbox_marks reads the file once the
# process has ended). Nothing here or there decides anything by them.
MARKS = '/work/.kcoral/tirx-marks'


def mark(name):
    """Append this moment to MARKS; nothing happens where that directory does not exist."""
    try:
        fd = os.open(MARKS, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        with os.fdopen(fd, 'w') as handle:
            handle.write(f'{name} {time.monotonic():.4f}\n')
    except Exception:  # never the run's failure, whatever its code has done to this process
        pass


# The time limit of one launch (remote_runner.prepare_python sets it; taken out of the environment, so that the request's
# code and what it starts are as without it), and how a breach is told: run_kernel's exit code and line.
LAUNCH_LIMIT_ENV = 'TIRX_SCRIPT_LAUNCH_SECONDS'
DEADLINE_EXCEEDED, DEADLINE_LINE = 86, 'tirx-run-launch-deadline'
NOT_FINISHED = 600  # CUDA_ERROR_NOT_READY


class LaunchLimit:
    """Ends the process when one launch of a TIRx Executable runs too long on the GPU.

    An event goes before and after each launch on the default stream, and a thread looks at them: the script's launches
    stay asynchronous, and nothing waits. The time of a launch counts from when the thread first sees its start event done,
    so neither the launches queued before it nor other work ahead of it count, however long all of them take together."""

    def __init__(self, seconds, cuda=None, poll=.1, clock=time.monotonic):
        import collections
        import ctypes
        self.seconds, self.poll, self.clock, self.pointer, self.byref = seconds, poll, clock, ctypes.c_void_p, ctypes.byref
        self.cuda = cuda or ctypes.CDLL('libcuda.so.1')
        self.pending, self.free, self.context = collections.deque(), collections.deque(), None

    def event(self):
        """An event recorded now, or None where that is not possible (no context yet, or it failed)."""
        event = self.free.popleft() if self.free else self.pointer()
        if not event and self.cuda.cuEventCreate(self.byref(event), 2):  # without a timestamp
            return None
        return None if self.cuda.cuEventRecord(event, None) else event

    def guard(self, launch):
        import functools

        @functools.wraps(launch)
        def guarded(*args, **options):
            start = self.event()
            result = launch(*args, **options)
            end = self.event()
            if end is not None:
                self.pending.append((start, end))
                if self.context is None:
                    self.watch()
            return result
        return guarded

    def watch(self):
        import threading
        self.context = self.pointer()
        self.cuda.cuCtxGetCurrent(self.byref(self.context))
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        self.cuda.cuCtxSetCurrent(self.context)
        began = None  # when the oldest unfinished launch was first seen to have begun
        while True:
            time.sleep(self.poll)
            while self.pending:
                start, end = self.pending[0]
                if self.cuda.cuEventQuery(end) != NOT_FINISHED:
                    self.pending.popleft()
                    self.free.extend(event for event in (start, end) if event is not None)
                    began = None
                    continue
                now = self.clock()
                if began is None:
                    if start is None or self.cuda.cuEventQuery(start) != NOT_FINISHED:
                        began = now
                elif now - began > self.seconds and self.cuda.cuEventQuery(end) == NOT_FINISHED:
                    self.stop(now - began)
                break

    def stop(self, waited):
        os.write(2, f'\n{DEADLINE_LINE} outcome=exceeded waited={waited:.3f} limit={self.seconds:g}\n'.encode())
        os._exit(DEADLINE_EXCEEDED)


def limit_launches(seconds):
    """Put every call of a TIRx Executable in this process under LaunchLimit."""
    codegen = sys.modules.get('tvm_tirx.codegen')
    if seconds and codegen is not None:
        codegen.Executable.__call__ = LaunchLimit(float(seconds)).guard(codegen.Executable.__call__)


def gpu_touched():
    found = {}
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        found['torch_cuda_initialized'] = True
    devices = []
    for fd in os.listdir('/proc/self/fd'):
        try:
            target = os.readlink(f'/proc/self/fd/{fd}')
        except OSError:
            continue
        if target.startswith('/dev/nvidia'):
            devices.append(target)
    if devices:
        found['nvidia_files'] = sorted(devices)
    return found


def device_check():
    """None when the CUDA driver initialises (cuInit) and has a device, else what failed."""
    import ctypes
    try:
        cuda = ctypes.CDLL('libcuda.so.1')
    except OSError as error:
        return f'libcuda.so.1 could not be loaded: {error}'

    def failed(call, code):
        name = ctypes.c_char_p()
        if cuda.cuGetErrorName(code, ctypes.byref(name)) == 0 and name.value:
            return f'{call} returned {name.value.decode(errors="replace")} ({code})'
        return f'{call} returned {code}'

    code = cuda.cuInit(0)
    if code != 0:
        return failed('cuInit', code)
    count = ctypes.c_int(0)
    code = cuda.cuDeviceGetCount(ctypes.byref(count))
    if code != 0:
        return failed('cuDeviceGetCount', code)
    if count.value < 1:
        return 'cuDeviceGetCount found no device'
    return None


def checked_device(check=device_check):
    """After go: print the device line; None when the request may run, else DEVICE_FAILED."""
    error = check()
    if error is None:
        print(f'{DEVICE_LINE} ok', flush=True)
        return None
    print(f'{DEVICE_LINE} failed {" ".join(str(error).split())}', flush=True)
    return DEVICE_FAILED


def install_prepared(path):
    """Let this process's compiles find the request's prepared ones, which arrive before go. Touches no GPU."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('_tirx_precompile', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install(os.path.dirname(path))


def wait_for_go(preload=PRELOAD):
    """Import `preload` without touching the GPU, print `ready`, block until `go` on stdin.
    Returns None on go with a working device, else the exit code to leave with, never 0: nothing ran
    (NOT_READY when the request ended before go, DEVICE_FAILED when the device did not initialise)."""
    import importlib
    import json
    import select
    started = time.monotonic()
    deferred = DEFER_BRIDGE not in os.environ
    if deferred:
        os.environ[DEFER_BRIDGE] = '1'
    print(PREPARING, flush=True)
    saved = os.dup(1)
    os.dup2(2, 1)
    failed = {}
    try:
        for name in preload:
            try:
                importlib.import_module(name)
            except Exception as error:
                failed[name] = type(error).__name__
        if os.path.isfile(PRECOMPILE):
            try:
                install_prepared(PRECOMPILE)
            except Exception as error:  # the script then compiles as without it
                failed['precompile'] = type(error).__name__
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)
    if deferred:
        del os.environ[DEFER_BRIDGE]
    touched = gpu_touched()
    if touched:
        print('launcher: the GPU was touched before go: ' + repr(touched), file=sys.stderr)
        return NOT_READY
    print(READY + ' ' + json.dumps({'import_seconds': round(time.monotonic() - started, 3), 'failed': failed}),
          flush=True)
    readable, _, _ = select.select([sys.stdin], [], [], GO_TIMEOUT)
    line = sys.stdin.readline() if readable else None
    if line is None:
        return TIMED_OUT
    if line.strip() != 'go':
        return NOT_READY  # EOF: the request ended before its GPU step
    mark('go')
    code = checked_device()
    if code is not None:
        return code
    mark('device_ready')
    if deferred:
        bridge = sys.modules.get('tvm_ffi._optional_torch_c_dlpack')
        if bridge is not None:
            bridge._LIB = bridge.load_torch_c_dlpack_extension()
            bridge.patch_torch_cuda_stream_protocol()
    mark('bridge_ready')
    return None


def target(argv):
    """(kind, value, args) of `python ARGV`: ('c', code, args), ('m', module, args),
    ('script', path, args), or None when an option needs a fresh interpreter."""
    i = 0
    while i < len(argv):
        option = argv[i]
        if option in IGNORED or option == '-u':
            i += 1
        elif option == '--':
            i += 1
            break
        elif option in ('-c', '-m'):
            if i + 1 >= len(argv):
                return None
            return option[1], argv[i + 1], argv[i + 2:]
        elif option.startswith(('-c', '-m')) and len(option) > 2:
            return option[1], option[2:], argv[i + 1:]
        elif option.startswith('-'):
            return None
        else:
            break
    if i >= len(argv):
        return None
    return 'script', argv[i], argv[i + 1:]


def run(argv):
    import runpy
    chosen = target(argv)
    if chosen is None:
        os.execv(sys.executable, [sys.executable, *argv])
    kind, value, args = chosen
    if '-u' in argv[:argv.index(value) if value in argv else len(argv)]:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    if kind == 'c':
        sys.argv = ['-c', *args]
        sys.path.insert(0, '')
        exec(compile(value, '<string>', 'exec'), {'__name__': '__main__', '__builtins__': __builtins__})
    elif kind == 'm':
        sys.argv = [value, *args]
        sys.path.insert(0, os.getcwd())
        runpy.run_module(value, run_name='__main__', alter_sys=True)
    else:
        sys.argv = [value, *args]
        sys.path.insert(0, os.path.dirname(os.path.abspath(value)))
        runpy.run_path(value, run_name='__main__')
    return 0


def name_the_cause(error):
    """Add KERNEL_NOT_COMPILED to the error of a script that called a @txl.kernel() object."""
    if str(error) == "'Kernel' object is not callable" and 'tirx_kernels.tirx_lite.entry' in sys.modules:
        error.add_note(KERNEL_NOT_COMPILED)


def main(argv):
    seconds = os.environ.pop(LAUNCH_LIMIT_ENV, None)
    code = wait_for_go()
    if code is not None:
        return code
    limit_launches(seconds)
    try:
        return run(argv)
    except TypeError as error:
        name_the_cause(error)
        raise
    finally:
        mark('app_end')


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
