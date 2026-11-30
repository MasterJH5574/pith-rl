"""SIGTERM cleanup for processes that run episodes: tear down their sandboxes before exiting.

A Slurm cancel or preemption sends SIGTERM (srun then returns 143). Python's default action ends
the process at once, so an episode's `async with` sandboxes never reach __aexit__ and their Enroot
Slurm steps (enroot_environment.EnrootEnvironment) outlive it. install() replaces that with a
handler that cancels every tracked episode task on its event loop, waits at most cleanup_seconds()
for their __aexit__ to close the sandboxes (srun, then its step), and then lets the signal take
effect as before: the previous Python handler is called, or the process dies of SIGTERM.

signal.signal works only in the main thread. The rollout actor builds its data source there
(one_step.BoundedGroupDataSource installs the handler) while episodes run on event loops in other
threads, so the handler hands cancellation to each loop thread-safely and waits on the main
thread. When the episodes run on the main thread's own loop it cannot block that loop: it
schedules the cleanup on it and exits from there.
"""
import asyncio
from contextlib import contextmanager
import os
import signal
import threading
import time

CLEANUP_SECONDS = 20

_lock = threading.Lock()
_episodes = {}  # task -> its event loop
_previous = None
_installed = False
_terminating = threading.Event()


def cleanup_seconds():
    """The bound on SIGTERM cleanup; PITH_TIRX_SIGTERM_CLEANUP_SECONDS overrides 20 (stay below
    Slurm's KillWait, after which SIGKILL ends everything)."""
    value = float(os.environ.get('PITH_TIRX_SIGTERM_CLEANUP_SECONDS', str(CLEANUP_SECONDS)))
    if value <= 0:
        raise ValueError('PITH_TIRX_SIGTERM_CLEANUP_SECONDS must be positive')
    return value


def terminating():
    """Whether SIGTERM cleanup is under way; sandboxes then shorten their close waits."""
    return _terminating.is_set()


def install():
    """Install the SIGTERM handler once per process; True when it is installed. A no-op (False)
    off the main thread, where Python cannot install signal handlers."""
    global _installed, _previous
    if threading.current_thread() is not threading.main_thread():
        return _installed
    with _lock:
        if not _installed:
            _previous = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _on_sigterm)
            _installed = True
    return True


def track():
    """Within a running episode task: SIGTERM cancels this task so its sandboxes close. Returns the
    function that stops tracking it, for the episode's finally."""
    task = asyncio.current_task()
    with _lock:
        _episodes[task] = asyncio.get_running_loop()

    def release():
        with _lock:
            _episodes.pop(task, None)
    return release


@contextmanager
def tracked():
    """track() as a context manager."""
    release = track()
    try:
        yield
    finally:
        release()


def _cancel(loop, tasks):
    def cancel():
        for task in tasks:
            task.cancel()
    try:
        loop.call_soon_threadsafe(cancel)
    except RuntimeError:
        pass  # that loop is closed: nothing of it is left to clean up


def _on_sigterm(signum, frame):
    if _terminating.is_set():
        return  # cleanup is under way; its own bound ends it
    _terminating.set()
    with _lock:
        episodes = dict(_episodes)
    by_loop = {}
    for task, loop in episodes.items():
        by_loop.setdefault(loop, []).append(task)
    print(f'SIGTERM: closing the sandboxes of {len(episodes)} episode(s) '
          f'(at most {cleanup_seconds():.0f}s)', flush=True)
    try:
        here = asyncio.get_running_loop()
    except RuntimeError:
        here = None
    if here is not None:
        # The handler interrupted this thread's own loop, which must run the cleanup.
        here.call_soon_threadsafe(lambda: here.create_task(_clean_up_async(by_loop, here)))
        return
    deadline = time.monotonic() + cleanup_seconds()
    for loop, tasks in by_loop.items():
        _cancel(loop, tasks)
    tasks = [task for tasks in by_loop.values() for task in tasks]
    while time.monotonic() < deadline and not all(task.done() for task in tasks):
        time.sleep(0.05)
    _finish(tasks)


async def _clean_up_async(by_loop, here):
    deadline = time.monotonic() + cleanup_seconds()
    for loop, tasks in by_loop.items():
        if loop is here:
            for task in tasks:
                task.cancel()
        else:
            _cancel(loop, tasks)
    tasks = [task for tasks in by_loop.values() for task in tasks]
    try:
        while time.monotonic() < deadline and not all(task.done() for task in tasks):
            await asyncio.sleep(0.05)
    finally:
        # Also when the loop shuts down first (its main task ended with the cancelled episodes).
        _finish(tasks)


def _finish(tasks):
    """Let the SIGTERM take effect as it would have without this handler."""
    left = sum(not task.done() for task in tasks)
    print('SIGTERM: sandboxes closed' if not left else f'SIGTERM: {left} episode(s) still closing; exiting',
          flush=True)
    previous = _previous
    if callable(previous):
        previous(signal.SIGTERM, None)
        return
    if previous == signal.SIG_IGN:
        return
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGTERM)
