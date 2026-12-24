"""The GPU tools' way out of the sandbox from inside any command (a pipeline, a script, a loop).

The sandbox has no network. A tool process writes its request (request.json and inputs.tar) as a
new directory under REQUESTS; the Enroot worker, which watches that directory while the command
runs, marks it accepted and passes it to the controller, which counts the run, sends it to the GPU
and answers with response.json: the output, the exit code and the files to save. This module is the
sandbox side: it writes the request, waits for the answer (with time limits, so a command never hangs
on a controller or worker that is gone), saves the files and returns the output and exit code.

While it waits it prints, ahead of the run's output (_show_wait), that it waits (the worker pauses the sandbox's
per-command time limit while a request is out; the tools' --help says so) and, when the controller reports it, the
request's place in the queue for a GPU slot. A tool stopped by SIGTERM, SIGINT or SIGHUP while it
waits (a `timeout` around it) writes `cancel` in its request directory: a request not yet sent to the
GPU is withdrawn, so nothing runs and nothing is counted; one already sent runs to its end and counts,
and its output is written to result.txt in the request directory, whose path the tool prints.
"""
import base64
import json
import os
from pathlib import Path
import posixpath
import shutil
import signal
import stat
import sys
import time
import uuid

# TIRX_GPU_REQUESTS moves the directory for tests; the worker only ever serves /workspace/.tirx/requests.
REQUESTS = Path(os.environ.get('TIRX_GPU_REQUESTS', '/workspace/.tirx/requests'))
ACCEPT_SECONDS = 15      # a worker that serves requests marks a new one accepted within a second
ANSWER_SECONDS = 3600    # hard cap on one GPU request, queueing on the GPU included
POLL_SECONDS = 0.1
WORKSPACE = str(REQUESTS.parent.parent)
# A stopped tool waits this long to learn whether its request was withdrawn (TIRX_GPU_CANCEL_SECONDS: tests).
try:
    CANCEL_SECONDS = min(max(float(os.environ.get('TIRX_GPU_CANCEL_SECONDS', '5')), 0.0), 5.0)
except ValueError:
    CANCEL_SECONDS = 5.0
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
WAITING = '[{tool}: waiting for a GPU]'
QUEUED = '[{tool}: queued for a GPU slot, position {position}]'
QUEUED_UNORDERED = '[{tool}: queued for a GPU slot]'
# A judge outage looked like a normal queue in 12 commands of an NVFP4 run.
UNANSWERED = '[{tool}: the GPU service does not answer or takes no requests: {tries} tries in a row have failed so far]'
ANSWERS = '[{tool}: the GPU service takes requests again; waiting for a GPU]'
WITHDRAWN = '{tool}: stopped by {signal} before the run reached the GPU; nothing ran and the run was not counted.'
WITHDRAWN_UNKNOWN = ('{tool}: stopped by {signal} after the connection to the GPU service was lost. It is not known whether '
                     'the run took place; it gave no result and was not counted.')
CONTINUES = ('{tool}: stopped by {signal} after the run was sent to the GPU. The run continues and counts; its '
             'output will be written to {path}')


class Unavailable(Exception):
    """No worker took the request: this command does not reach the GPU (see the tool's message)."""


class Stopped(BaseException):
    """A stop signal arrived while the tool waited for its request."""

    def __init__(self, signum):
        super().__init__(signum)
        self.signum = signum


def _stop(signum, frame):
    raise Stopped(signum)


def _show(line):
    print(line, file=sys.stderr, flush=True)


def _show_wait(line):
    """Print a line about the wait on the stdout of the command's shell (PID 1 of the sandbox), else on stderr. A
    command's stderr is shown after all of its stdout, where the line would follow the run's result and read as its
    cause; the tool's own stdout may be a pipe or a file that is to hold the run's output only."""
    try:
        fd = os.open(f'/proc/{os.environ.get("TIRX_GPU_COMMAND_PID", 1)}/fd/1', os.O_WRONLY | os.O_NONBLOCK | os.O_NOCTTY)
        try:
            if stat.S_ISFIFO(os.fstat(fd).st_mode):
                os.write(fd, (line + '\n').encode())
                return
        finally:
            os.close(fd)
    except OSError:
        pass
    _show(line)


def _response(directory):
    try:
        return json.loads((directory / 'response.json').read_text())
    except (OSError, ValueError):
        return None


def _status(directory, tool, shown):
    """Print the request's queue place, or that the GPU service does not answer, when the controller reported a new one;
    the status shown."""
    try:
        status = json.loads((directory / 'status.json').read_text())
    except (OSError, ValueError):
        return shown
    if not isinstance(status, dict) or status == shown:
        return shown
    if status.get('state') == 'unanswered' and isinstance(status.get('tries'), int):
        _show_wait(UNANSWERED.format(tool=tool, tries=status['tries']))
        return status
    if status.get('state') == 'answers':
        _show_wait(ANSWERS.format(tool=tool))
        return status
    if status.get('state') != 'queued':
        return shown
    position = status.get('position')
    _show_wait(QUEUED.format(tool=tool, position=position) if isinstance(position, int) and position > 0
          else QUEUED_UNORDERED.format(tool=tool))
    return status


def _stopped(directory, tool, signum, cancel_seconds):
    """After a stop signal: withdraw the request. The response when one came (withdrawn, or finished
    meanwhile), else None (the run continues); prints which."""
    for number in STOP_SIGNALS:  # the tool is ending: a second signal must not cut this short
        signal.signal(number, signal.SIG_IGN)
    name = signal.Signals(signum).name
    try:
        os.close(os.open(directory / 'cancel', os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644))
    except OSError:
        pass
    deadline = time.monotonic() + cancel_seconds
    while time.monotonic() < deadline:
        response = _response(directory)
        if response is not None:
            if response.get('cancelled'):
                _show((WITHDRAWN_UNKNOWN if response.get('unknown') else WITHDRAWN).format(tool=tool, signal=name))
            return response
        time.sleep(POLL_SECONDS)
    if not (directory / 'accepted').exists():  # nobody took it, and with `cancel` there no worker will
        _show(WITHDRAWN.format(tool=tool, signal=name))
        return {'exit_code': 1, 'cancelled': True, 'output': ''}
    _show(CONTINUES.format(tool=tool, signal=name, path=directory / 'result.txt'))
    return None


def call(request, inputs=b'', *, root=None, accept_seconds=ACCEPT_SECONDS, answer_seconds=ANSWER_SECONDS,
         cancel_seconds=CANCEL_SECONDS):
    """Send one request; its response dictionary. Raises Unavailable when nobody accepts it, and
    SystemExit(128 + signal) when a stop signal ends the wait (see the module docstring)."""
    root = Path(root or REQUESTS)
    tool = request.get('tool', 'GPU tool')
    name = f'{os.getpid()}-{uuid.uuid4().hex[:12]}'
    staging, directory = root / ('.' + name), root / name
    try:
        root.mkdir(parents=True, exist_ok=True)
        staging.mkdir()
        (staging / 'inputs.tar').write_bytes(inputs)
        (staging / 'request.json').write_text(json.dumps(request))
        os.rename(staging, directory)  # complete before the worker can see it
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise Unavailable() from None
    keep = False
    previous = {}
    for number in STOP_SIGNALS:  # a signal ignored already (nohup's SIGHUP) stays ignored
        try:
            if signal.getsignal(number) is not signal.SIG_IGN:
                previous[number] = signal.signal(number, _stop)
        except ValueError:  # not the main thread: no handlers, as before
            break
    try:
        try:
            deadline = time.monotonic() + accept_seconds
            while not (directory / 'accepted').exists():
                if (directory / 'response.json').exists():
                    break
                if time.monotonic() > deadline:
                    raise Unavailable()
                time.sleep(POLL_SECONDS)
            if not (directory / 'response.json').exists():
                _show_wait(WAITING.format(tool=tool))
            shown = None
            deadline = time.monotonic() + answer_seconds
            while not (directory / 'response.json').exists():
                if time.monotonic() > deadline:
                    keep = True
                    return {'exit_code': 1, 'output': f'{tool}: no answer from the GPU service within '
                                                       f'{answer_seconds} s; the run may still be counted, and its '
                                                       f'output will be written to {directory / "result.txt"}'}
                shown = _status(directory, tool, shown)
                time.sleep(POLL_SECONDS)
            return json.loads((directory / 'response.json').read_text())
        except Stopped as stop:
            response = _stopped(directory, tool, stop.signum, cancel_seconds)
            keep = response is None
            if response is not None and not response.get('cancelled'):
                _print(response)  # it finished as the tool stopped: shown as usual
            raise SystemExit(128 + stop.signum) from None
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
        if not keep:
            shutil.rmtree(directory, ignore_errors=True)


def save(response):
    """Write the response's files (workspace paths only); the lines saying what was saved."""
    lines, failed = [], False
    for entry in response.get('files') or []:
        path = entry.get('path', '')
        error = None
        if not isinstance(path, str) or posixpath.normpath(path) != path or not (path + '/').startswith(WORKSPACE + '/'):
            error = f'{path} is not a path under {WORKSPACE}'
        elif os.path.lexists(path) and not entry.get('overwrite'):
            error = 'already exists (use -f to replace)'
        else:
            try:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_bytes(base64.b64decode(entry.get('data', '')))
            except OSError as problem:
                error = str(problem)
        if error is None:
            if entry.get('saved'):
                lines.append(entry['saved'])
        else:
            lines.append(f'{entry.get("failed") or "could not save " + path}: {error}')
            failed = failed or bool(entry.get('required'))
    return lines, failed


def _print(response):
    """Save the response's files and print its output; whether a required file failed to save."""
    lines, failed = save(response)
    text = '\n'.join(filter(None, [str(response.get('output') or '').rstrip('\n'), *lines]))
    if text:
        print(text, flush=True)
    sys.stdout.flush()
    return failed


def run(request, inputs=b''):
    """Send, save, print: the exit code for the tool to return. Raises Unavailable."""
    response = call(request, inputs)
    failed = _print(response)
    code = response.get('exit_code')
    code = code if isinstance(code, int) and 0 <= code < 256 else 1
    return code or (1 if failed else 0)
