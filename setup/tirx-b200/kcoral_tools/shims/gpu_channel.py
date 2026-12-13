"""The GPU tools' way out of the sandbox from inside any command (a pipeline, a script, a loop).

The sandbox has no network. A tool process writes its request (request.json and inputs.tar) as a
new directory under REQUESTS; the Enroot worker, which watches that directory while the command
runs, marks it accepted and passes it to the controller, which counts the run, sends it to the GPU
and answers with response.json: the output, the exit code and the files to save. This module is the
sandbox side: it writes the request, waits for the answer (with time limits, so a command never hangs
on a controller or worker that is gone), saves the files and returns the output and exit code.
"""
import base64
import json
import os
from pathlib import Path
import posixpath
import shutil
import time
import uuid

# TIRX_GPU_REQUESTS moves the directory for tests; the worker only ever serves /workspace/.tirx/requests.
REQUESTS = Path(os.environ.get('TIRX_GPU_REQUESTS', '/workspace/.tirx/requests'))
ACCEPT_SECONDS = 15      # a worker that serves requests marks a new one accepted within a second
ANSWER_SECONDS = 3600    # hard cap on one GPU request, queueing on the GPU included
POLL_SECONDS = 0.1
WORKSPACE = str(REQUESTS.parent.parent)


class Unavailable(Exception):
    """No worker took the request: this command does not reach the GPU (see the tool's message)."""


def call(request, inputs=b'', *, root=None, accept_seconds=ACCEPT_SECONDS, answer_seconds=ANSWER_SECONDS):
    """Send one request; its response dictionary. Raises Unavailable when nobody accepts it."""
    root = Path(root or REQUESTS)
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
    try:
        deadline = time.monotonic() + accept_seconds
        while not (directory / 'accepted').exists():
            if (directory / 'response.json').exists():
                break
            if time.monotonic() > deadline:
                raise Unavailable()
            time.sleep(POLL_SECONDS)
        deadline = time.monotonic() + answer_seconds
        while not (directory / 'response.json').exists():
            if time.monotonic() > deadline:
                return {'exit_code': 1, 'output': f'{request.get("tool", "GPU tool")}: no answer from the GPU service '
                                                   f'within {answer_seconds} s; the run may still be counted.'}
            time.sleep(POLL_SECONDS)
        return json.loads((directory / 'response.json').read_text())
    finally:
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


def run(request, inputs=b''):
    """Send, save, print: the exit code for the tool to return. Raises Unavailable."""
    import sys
    response = call(request, inputs)
    lines, failed = save(response)
    text = '\n'.join(filter(None, [str(response.get('output') or '').rstrip('\n'), *lines]))
    if text:
        print(text, flush=True)
    code = response.get('exit_code')
    code = code if isinstance(code, int) and 0 <= code < 256 else 1
    sys.stdout.flush()
    return code or (1 if failed else 0)
