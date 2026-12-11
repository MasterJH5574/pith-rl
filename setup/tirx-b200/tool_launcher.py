"""Trusted launcher of a kcoral_python request's script in its GPU sandbox (remote_runner.py).

remote_runner.prepare_python starts it during a cpu_only run, as remote_executor.prepare_measure
starts measure_launcher.py: it imports the common runtime (NumPy, Torch, TVM) without touching the
GPU, prints `ready` and waits. On `go`, sent under the GPU lease, it runs the request's Python
arguments as `python ARGS...` would: a script, `-c CODE` or `-m MODULE`, with their arguments.
Arguments with an interpreter option it does not handle are run by a new interpreter instead
(without the head start). Nothing here may touch the GPU before `go`; tvm_ffi's Torch bridge would
call cuInit on import, so its setup is deferred to `go`.

usage: tool_launcher.py PYTHON_ARGS...
"""
import os
import sys

PRELOAD = ('numpy', 'ml_dtypes', 'torch', 'tvm_ffi', 'tvm_tirx', 'tvm_tirx.tirx', 'tvm_tirx.codegen',
           'tirx_kernels', 'tirx_kernels.tirx_lite')
DEFER_BRIDGE = 'TVM_FFI_DISABLE_TORCH_C_DLPACK'
GO_TIMEOUT = 7200
NOT_READY, TIMED_OUT = 75, 124
# Interpreter options that need no handling here (they only matter for a fresh interpreter).
IGNORED = {'-B', '-s', '-E', '-q', '-d', '-v', '-b', '-bb', '-R', '-P'}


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


def wait_for_go(preload=PRELOAD):
    """Import `preload` without touching the GPU, print `ready`, block until `go` on stdin.
    Returns None on go, else the exit code to leave with (0 when the request ended before go)."""
    import importlib
    import json
    import select
    import time
    started = time.monotonic()
    deferred = DEFER_BRIDGE not in os.environ
    if deferred:
        os.environ[DEFER_BRIDGE] = '1'
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    failed = {}
    try:
        for name in preload:
            try:
                importlib.import_module(name)
            except Exception as error:
                failed[name] = type(error).__name__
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
    print('ready ' + json.dumps({'import_seconds': round(time.monotonic() - started, 3), 'failed': failed}),
          flush=True)
    readable, _, _ = select.select([sys.stdin], [], [], GO_TIMEOUT)
    line = sys.stdin.readline() if readable else None
    if line is None:
        return TIMED_OUT
    if line.strip() != 'go':
        return 0  # EOF: the request ended before its GPU step
    if deferred:
        bridge = sys.modules.get('tvm_ffi._optional_torch_c_dlpack')
        if bridge is not None:
            bridge._LIB = bridge.load_torch_c_dlpack_extension()
            bridge.patch_torch_cuda_stream_protocol()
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


def main(argv):
    code = wait_for_go()
    if code is not None:
        return code
    return run(argv)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
