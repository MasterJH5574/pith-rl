"""Trusted measure launcher: imports before the GPU lease, the worker's measure step after it.

remote_executor.prepare_measure starts this in the measure sandbox during a cpu_only run, so
the request does not hold kcoral's GPU lease while Python starts and imports. Before ``go``
it must not touch the GPU (kcoral watches only its own process, not this one):

- It imports what the measure steps import, except modules that initialize CUDA on import
  (flashinfer.testing does; time_fn imports it after ``go``). Writes to stdout during the
  imports go to stderr, so stdout carries only the protocol and the worker's report.
- ``import tvm_ffi`` calls torch.cuda.is_available() (cuInit) to set up its optional Torch
  DLPack bridge. That setup is deferred with TVM_FFI_DISABLE_TORCH_C_DLPACK and run after
  ``go`` exactly as the import would have run it, so the worker sees the same state.
- A self-check then requires that Torch has not initialized CUDA and no /dev/nvidia* file is
  open; otherwise it exits with NOT_READY.

It prints one line, ``ready <json>``, and blocks on stdin. On ``go`` (sent under the GPU lease)
it runs the entry's own ``__main__`` with argv ``<entry> measure``, so the worker's report,
traceback and exit code are what a direct ``python <entry> measure`` would give. On EOF it
exits 0, and after go_timeout seconds without ``go`` it exits TIMED_OUT, in both cases
without touching the GPU.

With a measure budget and a progress file (remote_executor binds one from the request
workspace), it also records where the measure is, for timeout attribution only: one flushed
``TIRX_PHASE <json>`` line per step (Progress) at imports done, go, each load of a prepared
library, each kernel launch and device sync before timing, and around each timing call, never
inside one. Timing runs the original functions: the step hooks (PhaseHooks) are removed before
the first timing call. A watchdog thread (Watchdog) blocks on one Event.wait until shortly
before the budget runs out; if the measure is still running then, it records the current step
and whether the GPU stream still has pending work, and exits. Nothing of this reaches stdout,
stderr or the worker's report.

usage: measure_launcher.py <entry> <go_timeout_seconds> [<budget_seconds> <progress_file>]
"""
import json
import os
import sys
import threading
import time

TRUSTED = '/opt/trusted'
# The worker entries with a measure step (remote_executor.ENTRIES, with its registry task entries).
ENTRIES = {'probe_worker.py', 'b200_worker.py', 'factory_worker.py', 'attention_worker.py',
           'silu_and_mul_worker.py', 'add_rmsnorm_worker.py', 'mxfp8_quantize_worker.py', 'nvfp4_quantize_worker.py',
           'gdn_decode_worker.py', 'grouped_fp8_gemm_worker.py'}
# What the measure steps import, in their order; none of these initializes CUDA on import.
PRELOAD = ('numpy', 'ml_dtypes', 'torch', 'tvm_ffi', 'tvm_tirx', 'tvm_tirx.tirx', 'tvm_tirx.codegen',
           'harness_benchmark_common', 'gpu_timing', 'factory_contract', 'attention_reference')
DEFER_BRIDGE = 'TVM_FFI_DISABLE_TORCH_C_DLPACK'
BAD_USAGE, NOT_READY, TIMED_OUT = 2, 75, 124
# Each progress line: this prefix, a space and one JSON object with at least 'phase', 't'
# (seconds since the launcher started) and 'wall' (epoch seconds). kcoral_evaluator parses it.
MARKER = 'TIRX_PHASE'
# The watchdog wakes this long before the measure budget (remote_executor._budget, counted
# from go) runs out, or a tenth of the budget when that is shorter, so its line is written
# before the sandbox is killed.
WATCHDOG_MARGIN_SECONDS = 10.0
# How long the watchdog waits for the stream query before writing without it.
STREAM_QUERY_SECONDS = 2.0


class Progress:
    """Flushed, timestamped phase lines in an append-only file; a no-op without one.

    It also holds the step the measure is in (call, target), which the watchdog reports.
    A failed write is dropped: progress is evidence, never part of the measure.
    """

    def __init__(self, path=None, clock=time.monotonic):
        self.clock, self.origin = clock, clock()
        self.lock = threading.Lock()
        self.call = self.target = self.last_launch = None
        self.phase = 'start'
        self.handle = None
        if path:
            try:
                self.handle = open(path, 'a', buffering=1)
            except OSError:
                self.handle = None

    def mark(self, phase, **fields):
        self.phase = phase
        if self.handle is None:
            return
        record = {'phase': phase, 't': round(self.clock() - self.origin, 3), 'wall': round(time.time(), 3), **fields}
        line = MARKER + ' ' + json.dumps(record, separators=(',', ':'), default=str) + '\n'
        with self.lock:
            try:
                self.handle.write(line)
                self.handle.flush()
            except (OSError, ValueError):
                pass


def _target(path):
    """'candidate' or 'reference' for a prepared library's path, else 'other'."""
    name = os.path.basename(str(path))
    return {'candidate.so': 'candidate', 'reference.so': 'reference'}.get(name, 'other')


class PhaseHooks:
    """Wrap the measure steps every worker shares to record them in ``progress``.

    tvm_ffi.load_module (a prepared library), tvm_tirx's Executable (construction and calls:
    a kernel launch) and Device.sync are wrapped until the first timing call; gpu_timing's
    samples_ms is wrapped outside its loop. Each wrapped call writes an 'enter' and an 'exit'
    line and calls the original with the same arguments. A hook that cannot be installed is
    skipped; the worker runs as without it.
    """

    def __init__(self, progress):
        self.progress = progress
        self.targets = {}  # id(module or executable) -> 'candidate' | 'reference' | 'other'
        self.steps = []    # (owner, name, original), removed before timing
        self.timing = []

    def install(self):
        for hook in (self._load, self._executable, self._sync, self._samples):
            try:
                hook()
            except Exception:
                pass
        return self

    def remove_steps(self):
        steps, self.steps = self.steps, []
        for owner, name, original in reversed(steps):
            setattr(owner, name, original)

    def remove(self):
        self.remove_steps()
        timing, self.timing = self.timing, []
        for owner, name, original in reversed(timing):
            setattr(owner, name, original)

    def _patch(self, owner, name, make, where):
        original = getattr(owner, name)
        setattr(owner, name, make(original))
        where.append((owner, name, original))

    def _run(self, phase, target, function, args, kwargs):
        progress = self.progress
        previous = progress.call, progress.target
        progress.call, progress.target = phase, target
        progress.mark(phase, event='enter', target=target)
        try:
            return function(*args, **kwargs)
        finally:
            progress.mark(phase, event='exit', target=target)
            progress.call, progress.target = previous

    def _load(self):
        import tvm_ffi
        hooks = self

        def make(original):
            def load_module(path, *args, **kwargs):
                target = _target(path)
                module = hooks._run('load', target, original, (path, *args), kwargs)
                hooks.targets[id(module)] = target
                return module
            return load_module
        self._patch(tvm_ffi, 'load_module', make, self.steps)

    def _executable(self):
        from tvm_tirx.codegen import Executable
        hooks = self

        def make_init(original):
            def __init__(executable, mod, *args, **kwargs):
                original(executable, mod, *args, **kwargs)
                hooks.targets[id(executable)] = hooks.targets.get(id(mod), 'other')
            return __init__

        def make_call(original):
            def __call__(executable, *args, **kwargs):
                target = hooks.targets.get(id(executable), 'other')
                hooks.progress.last_launch = target
                return hooks._run('launch', target, original, (executable, *args), kwargs)
            return __call__
        self._patch(Executable, '__init__', make_init, self.steps)
        self._patch(Executable, '__call__', make_call, self.steps)

    def _sync(self):
        from tvm_tirx.runtime import Device
        hooks = self

        def make(original):
            def sync(device, *args, **kwargs):
                return hooks._run('sync', hooks.progress.last_launch, original, (device, *args), kwargs)
            return sync
        self._patch(Device, 'sync', make, self.steps)

    def _samples(self):
        import gpu_timing
        hooks = self

        def make(original):
            def samples_ms(function, *args, **kwargs):
                # The timed calls run the original functions: no hook inside the timing loop.
                hooks.remove_steps()
                target = hooks.targets.get(id(function), 'baseline')
                return hooks._run('timing', target, original, (function, *args), kwargs)
            return samples_ms
        self._patch(gpu_timing, 'samples_ms', make, self.timing)


class Watchdog:
    """One daemon thread blocked in ``event.wait(seconds)``: no polling, so no CPU or GIL use
    while the measure runs. ``cancel`` wakes it and it exits; if the wait times out first it
    calls ``fire`` once and exits."""

    def __init__(self, seconds, fire, event=None):
        self.seconds, self.fire = seconds, fire
        self.event = threading.Event() if event is None else event
        self.fired = False
        self.thread = threading.Thread(target=self._run, name='tirx-watchdog', daemon=True)

    def start(self):
        self.thread.start()
        return self

    def cancel(self):
        self.event.set()

    def _run(self):
        if self.event.wait(timeout=self.seconds):
            return
        self.fired = True
        try:
            self.fire()
        except Exception:
            pass


def watchdog_seconds(budget):
    """When the watchdog wakes, in seconds from go: before the budget, by the margin."""
    return budget - min(WATCHDOG_MARGIN_SECONDS, budget / 10)


def _driver_stream_busy():
    """Whether the legacy default stream (TVM's stream 0) has pending work, from the CUDA
    driver; False if this process never made the device's primary context active; None if
    unknown."""
    import ctypes
    try:
        cuda = ctypes.CDLL('libcuda.so.1')
    except OSError:
        return None
    device, flags, active, context = ctypes.c_int(), ctypes.c_uint(), ctypes.c_int(), ctypes.c_void_p()
    if cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), 0):
        return None
    if cuda.cuDevicePrimaryCtxGetState(device, ctypes.byref(flags), ctypes.byref(active)):
        return None
    if not active.value:
        return False
    if cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), device):
        return None
    try:
        if cuda.cuCtxPushCurrent_v2(context):
            return None
        try:
            status = cuda.cuStreamQuery(None)
        finally:
            cuda.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))
    finally:
        cuda.cuDevicePrimaryCtxRelease_v2(device)
    return {0: False, 600: True}.get(status)  # CUDA_SUCCESS, CUDA_ERROR_NOT_READY


def stream_busy():
    """Whether the GPU stream the measure launches on still has pending work, or None."""
    torch = sys.modules.get('torch')
    try:
        if torch is not None and torch.cuda.is_initialized():
            return not torch.cuda.current_stream().query()
    except Exception:
        pass
    try:
        return _driver_stream_busy()
    except Exception:
        return None


def _bounded(function, seconds):
    """function() in a helper thread, or None if it fails or takes longer than ``seconds``."""
    result = {}

    def run():
        try:
            result['value'] = function()
        except Exception:
            pass
    helper = threading.Thread(target=run, daemon=True)
    helper.start()
    helper.join(seconds)
    return result.get('value')


def _task_state(tid):
    """(state, wchan) of one thread of this process, from /proc."""
    state = wchan = None
    try:
        with open(f'/proc/self/task/{tid}/stat') as handle:
            state = handle.read().rsplit(')', 1)[1].split()[0]
        with open(f'/proc/self/task/{tid}/wchan') as handle:
            wchan = handle.read().strip() or None
    except (OSError, IndexError):
        pass
    return state, wchan


def _pressure(resource):
    """{'some': avg10, 'full': avg10} from /proc/pressure/<resource>, or None."""
    try:
        with open(f'/proc/pressure/{resource}') as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    found = {}
    for line in lines:
        kind, *fields = line.split()
        for field in fields:
            if field.startswith('avg10='):
                found[kind] = float(field[len('avg10='):])
    return found or None


def watchdog_record(progress, main_tid, query=stream_busy):
    """What the watchdog writes: the measure's step, the GPU stream's state, the main thread's
    scheduler state and the host's pressure."""
    state, wchan = _task_state(main_tid)
    return {'event': 'watchdog', 'call': progress.call, 'target': progress.target,
            'last_phase': progress.phase, 'last_launch': progress.last_launch,
            'stream_busy': _bounded(query, STREAM_QUERY_SECONDS), 'main_state': state, 'main_wchan': wchan,
            'pressure': {'io': _pressure('io'), 'memory': _pressure('memory')}}


def _preload():
    """Import PRELOAD with fd 1 pointed at stderr; return (imported, failed) names.

    A module that fails here is left out of sys.modules, so the worker's own import after
    ``go`` fails (or succeeds) just as it does without the launcher.
    """
    import importlib
    imported, failed = [], {}
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        for name in PRELOAD:
            try:
                importlib.import_module(name)
                imported.append(name)
            except Exception as error:
                failed[name] = type(error).__name__
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)
    return imported, failed


def gpu_touched():
    """Evidence that this process has touched the GPU: Torch's CUDA state and driver files."""
    found = {}
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        found['torch_cuda_initialized'] = True
    devices = []
    for fd in os.listdir('/proc/self/fd'):
        try:
            target = os.readlink(f'/proc/self/fd/{fd}')
        except OSError:
            continue  # the descriptor listdir itself used
        if target.startswith('/dev/nvidia'):
            devices.append(target)
    if devices:
        found['nvidia_files'] = sorted(devices)
    return found


def _restore_bridge():
    """Run the tvm_ffi bridge setup its import skipped, as the import would have."""
    bridge = sys.modules.get('tvm_ffi._optional_torch_c_dlpack')
    if bridge is not None:
        bridge._LIB = bridge.load_torch_c_dlpack_extension()
        bridge.patch_torch_cuda_stream_protocol()


def _wait_for_go(timeout):
    """'go', 'eof', 'timeout' or the unexpected line."""
    import select
    readable, _, _ = select.select([sys.stdin], [], [], timeout)
    if not readable:
        return 'timeout'
    line = sys.stdin.readline()
    return 'eof' if line == '' else line.strip()


def main(argv):
    if len(argv) not in (3, 5) or argv[1] not in ENTRIES:
        print('measure_launcher: usage: measure_launcher.py <entry> <go_timeout_seconds> '
              '[<budget_seconds> <progress_file>]', file=sys.stderr)
        return BAD_USAGE
    entry, go_timeout = argv[1], float(argv[2])
    budget, progress_path = (float(argv[3]), argv[4]) if len(argv) == 5 else (None, None)
    started = time.monotonic()
    progress = Progress(progress_path)
    deferred = DEFER_BRIDGE not in os.environ
    if deferred:
        os.environ[DEFER_BRIDGE] = '1'
    imported, failed = _preload()
    if deferred:
        del os.environ[DEFER_BRIDGE]
    touched = gpu_touched()
    if touched:
        print('measure_launcher: the GPU was touched before go: ' + repr(touched), file=sys.stderr)
        return NOT_READY
    progress.mark('imports_done', failed=sorted(failed))
    print('ready ' + json.dumps({'import_seconds': round(time.monotonic() - started, 3),
                                 'imported': imported, 'failed': failed,
                                 'bridge_deferred': deferred}), flush=True)
    command = _wait_for_go(go_timeout)
    if command == 'eof':
        return 0
    if command == 'timeout':
        print(f'measure_launcher: no go within {go_timeout:g} s', file=sys.stderr)
        return TIMED_OUT
    if command != 'go':
        print('measure_launcher: unexpected command ' + repr(command[:80]), file=sys.stderr)
        return BAD_USAGE
    progress.mark('go', budget=budget)
    watchdog = hooks = None
    if progress.handle is not None:
        hooks = PhaseHooks(progress).install()
        if budget:
            main_tid = threading.get_native_id()
            watchdog = Watchdog(watchdog_seconds(budget),
                                lambda: progress.mark('watchdog', **watchdog_record(progress, main_tid))).start()
    outcome = 'error'
    try:
        if deferred:
            _restore_bridge()
        import runpy
        path = os.path.join(TRUSTED, entry)
        sys.argv = [path, 'measure']
        try:
            runpy.run_path(path, run_name='__main__')
        except SystemExit as stop:
            outcome = f'exit {stop.code}'
            raise
        outcome = 'returned'
        return 0
    finally:
        if watchdog is not None:
            watchdog.cancel()
        if hooks is not None:
            hooks.remove()
        progress.mark('done', outcome=outcome)


if __name__ == '__main__':
    sys.exit(main(sys.argv))
