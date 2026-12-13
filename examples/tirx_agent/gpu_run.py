"""Controller side of the GPU tools (config "run_kernel"), an A/B arm.

The model types one of the GPU tools as a whole run_command:
- the tirx-harness kcoral CLIs (evolution/remote, vendored in setup/tirx-b200/kcoral_tools and
  seeded into /workspace/.tirx): `kcoral_python.py`, `kcoral_ncu.py`, `kcoral_compute_sanitizer.py`
  and `kcoral_iket.py`, with the server implicit;
- `run_kernel.py FILE ...`, the one-kernel convenience (values, --expect, --bench, --profile).
The sandbox has no network, so the controller takes these command shapes out of the sandbox.
`intercept` recognizes them. For a harness tool, the workspace shim parses the arguments and packs
the --send inputs with the harness's own code (`--prepare-request`); GpuRunner reads that request
from a workspace snapshot and sends it as one kcoral program whose functions (remote_runner.py)
match the harness worker's but run each command in a fresh sandbox on the GPU. For run_kernel it
reads FILE, the Python files beside it and --inputs. Outputs return as the command's output, and
returned files (an NCU report, fetched sanitizer logs, IKET traces, run_kernel's arrays) are written
into the workspace. Any other command, a --help run, run_kernel --cpu, or these commands inside a
pipeline, run in the sandbox as before (the shims then explain the whole-command rule).

What evaluate depends on is untouched: its requests upload remote_executor.py and its own files
exactly as before; run requests upload remote_runner.py, run_kernel.py and the timing helpers,
never an oracle, reference, test input or evaluation worker. Both kinds take kcoral's exclusive
GPU lease for their GPU work, so a run never overlaps an evaluation's timed work, and both share
our client's in-flight slots and lease turns (kcoral_evaluator.kcoral_slot, KCORAL_HEADERS):
a run can delay an evaluation but not change what it measures or decides.
"""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import posixpath
import re
import shlex
import tarfile
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from . import episode_clock
from .kcoral_evaluator import (KCORAL_HEADERS, EvaluationInfrastructureError, JUDGE_BUSY, check_judge,
                               execute_or_busy, judge_wait_seconds, kcoral_slot)
from . import run_tool

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
TRUSTED = {'run_kernel.py': BASE / 'run_kernel.py', 'gpu_timing.py': BASE / 'gpu_timing.py',
           'harness_benchmark_common.py': BASE / 'upstream/benchmark_common.py',
           'tool_launcher.py': BASE / 'tool_launcher.py'}
TOOLS = ('kcoral_python', 'kcoral_ncu', 'kcoral_nsys', 'kcoral_compute_sanitizer', 'kcoral_iket')
# GPU runs a request of each tool counts for (profilers replay and hold the GPU longer).
TOOL_COST = {'kcoral_python': 1, 'kcoral_ncu': 2, 'kcoral_nsys': 2, 'kcoral_compute_sanitizer': 2, 'kcoral_iket': 2}
TOOL_DIR = '/workspace/.tirx'
REQUEST_DIR = TOOL_DIR + '/request'
SHOWN_BYTES = 12000
WRITE_CHUNK = 1024 * 1024
WORKSPACE = '/workspace'
JUDGE_WORK = '/work'
SAVED = '/work/.out/run-output.npz'
DEFAULT_SAVE = '/workspace/run-output.npz'
FILE_LIMIT = 32 * 1024**2
DEFAULT_LIMIT = 40  # GPU runs per episode (config "gpu_run_limit")
PROFILE_COST = 2
REQUEST_SECONDS = 600
PYTHONS = ('python', 'python3', '/opt/venv/bin/python', '/opt/venv/bin/python3', '/usr/bin/python3')
SHELL_SYNTAX = set('|&;<>()')
CRASH_SIGNALS = {4: 'SIGILL', 5: 'SIGTRAP', 6: 'SIGABRT', 7: 'SIGBUS', 8: 'SIGFPE', 9: 'SIGKILL',
                 11: 'SIGSEGV', 24: 'SIGXCPU', 31: 'SIGSYS'}


def intercept(command, cwd=WORKSPACE):
    """(tool, arguments) when `command` is a whole GPU run of a GPU tool (its path as seen from
    `cwd`), else None."""
    if '`' in command or '$' in command or '\n' in command:
        return None
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    if len(tokens) < 2 or tokens[0] not in PYTHONS:
        return None
    path = posixpath.normpath(posixpath.join(cwd, tokens[1]))
    if not path.startswith(TOOL_DIR + '/'):
        return None
    tool = path[len(TOOL_DIR) + 1:].removesuffix('.py')
    if tool not in ('run_kernel', *TOOLS) or path != f'{TOOL_DIR}/{tool}.py':
        return None
    if any(token and set(token) <= SHELL_SYNTAX for token in tokens):
        return None
    argv = tokens[2:]
    if tool == 'run_kernel':
        if any(flag in argv for flag in ('--cpu', '-h', '--help')):
            return None
    else:
        wrapper = argv[:argv.index('--')] if '--' in argv else argv
        if any(flag in wrapper for flag in ('-h', '--help', '--prepare-request')):
            return None
    return tool, argv


# A GPU tool command at the end of a run_command: at the start of its last line or after && or ;.
GPU_END = re.compile(r'(?:^|&&|;)[ \t]*((?:python3?|/opt/venv/bin/python3?|/usr/bin/python3)[ \t]+'
                     r'\S*\.tirx/\w+\.py(?:[ \t].*)?)$')
OUTPUT_FILTER = re.compile(r'[ \t]*\|[ \t]*(head|tail)(?:[ \t]+(?:-n[ \t]*|--lines=)?-?(\d+))?[ \t]*$')
MERGED = re.compile(r'[ \t]+2>&1[ \t]*$')
CWD_FILE = TOOL_DIR + '/.cwd'


def split_command(command):
    """(prefix, separator, GPU command, output filter) of a run_command whose last command is a GPU tool.

    The commands before it (joined to it by &&, ; or a new line) run in the sandbox first, as the shell
    would run them; after it only `2>&1` and one `| head [-n] N` or `| tail [-n] N` may follow, applied
    to its output. The filter is (head|tail, lines) or None. None when the command does not end so.
    """
    text = command.rstrip()
    head, newline, last = text.rpartition('\n')
    match = GPU_END.search(last)
    if match is None:
        return None
    gpu = match.group(1)
    before = last[:match.start(1)].rstrip()
    separator = '\n'
    if before.endswith('&&'):
        separator, before = '&&', before[:-2].rstrip()
    elif before.endswith(';'):
        separator, before = ';', before[:-1].rstrip()
    elif before:
        return None
    if separator != '\n' and not before:
        return None
    prefix = head + newline + before if before else head
    output_filter = None
    found = OUTPUT_FILTER.search(gpu)
    if found:
        output_filter = (found.group(1), int(found.group(2) or 10))
        gpu = gpu[:found.start()]
    gpu = MERGED.sub('', gpu)
    return prefix.strip() and prefix, separator, gpu, output_filter


def filtered(text, output_filter):
    """The output as `| head -n N` or `| tail -n N` would leave it, keeping the GPU-runs line."""
    if output_filter is None:
        return text
    kind, count = output_filter
    lines = text.splitlines()
    header = lines[:1] if lines and lines[0].startswith('[GPU runs used') else []
    body = lines[len(header):]
    body = body[:count] if kind == 'head' else (body[-count:] if count else [])
    return '\n'.join(header + body)


def _tool_shaped(gpu):
    """Whether `gpu` names a GPU tool by path (absolute, or relative to a directory still unknown)."""
    try:
        tokens = shlex.split(gpu)
    except ValueError:
        return False
    if len(tokens) < 2 or tokens[0] not in PYTHONS:
        return False
    name = posixpath.basename(tokens[1]).removesuffix('.py')
    return posixpath.basename(posixpath.dirname(tokens[1])) == '.tirx' and name in ('run_kernel', *TOOLS)


def absolute_arguments(argv, cwd):
    """run_kernel's FILE, --inputs and --save as workspace paths seen from `cwd`."""
    if cwd == WORKSPACE:
        return list(argv)
    valued = {'--entry', '--set', '--inputs', '--fill', '--raw', '--show', '--expect', '--atol', '--rtol', '--save',
              '--reps', '--ctas'}
    out, expect, positional = [], None, False
    for arg in argv:
        if expect is not None:
            out.append(posixpath.join(cwd, arg) if expect in ('--inputs', '--save') else arg)
            expect = None
        elif arg in valued:
            out.append(arg)
            expect = arg
        elif arg.split('=', 1)[0] in ('--inputs', '--save') and '=' in arg:
            option, value = arg.split('=', 1)
            out.append(f'{option}={posixpath.join(cwd, value)}')
        elif not arg.startswith('-') and not positional:
            out.append(posixpath.join(cwd, arg))
            positional = True
        else:
            out.append(arg)
    return out


def _parser():
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument('file')
    parser.add_argument('--inputs')
    parser.add_argument('--save', default=DEFAULT_SAVE)
    return parser


def workspace_path(path):
    """The normalized absolute workspace path of a path the model gave (relative to /workspace)."""
    resolved = posixpath.normpath(posixpath.join(WORKSPACE, path))
    if not resolved.startswith(WORKSPACE + '/'):
        raise ValueError(f'{path} is outside {WORKSPACE}')
    return resolved


def judge_arguments(argv, save):
    """The arguments for the GPU machine: workspace paths as /work paths there, and the arrays saved
    where remote_runner collects them."""
    out, skip = [], False
    for index, arg in enumerate(argv):
        if skip:
            skip = False
            continue
        if arg == '--save':
            skip = True
            continue
        if arg.startswith('--save='):
            continue
        out.append(arg.replace(WORKSPACE + '/', JUDGE_WORK + '/'))
    return out + ['--save', SAVED]


def selected_files(archive, file, inputs):
    """{workspace-relative path: bytes}: FILE, the .py files in its directory and --inputs."""
    wanted_dir = posixpath.dirname(file)
    members = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            path = workspace_path(member.name)
            if (path == file or path == inputs
                    or (posixpath.dirname(path) == wanted_dir and path.endswith('.py'))):
                members[path] = tar.extractfile(member).read()
    return members


class GpuRunner:
    def __init__(self, url, directory, *, limit=DEFAULT_LIMIT):
        self.url = url
        self.directory = Path(directory)
        self.limit = limit
        self.used = 0
        self.trusted = {name: path.read_text() for name, path in TRUSTED.items()}
        self.module = (BASE / 'remote_runner.py').read_text()

    def refused(self, message, code=2):
        return {'exit_code': code, 'timed_out': False, 'truncated': False, 'output': message}

    async def __call__(self, environment, argv):
        try:
            options, _ = _parser().parse_known_args(argv)
            file = workspace_path(options.file)
            inputs = workspace_path(options.inputs) if options.inputs else None
            save = workspace_path(options.save)
        except (argparse.ArgumentError, ValueError, SystemExit) as error:
            return self.refused(f'run_kernel: {error}')
        # A profiled run holds the GPU about twice as long and counts as two runs.
        cost = PROFILE_COST if '--profile' in argv else 1
        if self.used + cost > self.limit:
            left = self.limit - self.used
            return self.refused(f'run_kernel: not enough GPU runs left in this episode ({left} of {self.limit}; '
                                f'this run needs {cost}). --cpu runs still work.')
        with tempfile.TemporaryDirectory() as scratch:
            tar = Path(scratch) / 'workspace.tar'
            try:
                await environment.snapshot(tar)
            except Exception as error:  # a workspace over the snapshot limit
                return self.refused(f'run_kernel: could not read the workspace to send the files: {error}')
            files = selected_files(tar.read_bytes(), file, inputs)
        for path, what in ((file, 'FILE'), (inputs, '--inputs')):
            if path is not None and path not in files:
                return self.refused(f'run_kernel: {what} {path} is not a regular file in {WORKSPACE}')
        if sum(map(len, files.values())) > FILE_LIMIT:
            return self.refused(f'run_kernel: the files to send exceed {FILE_LIMIT // 1024**2} MiB')
        self.used += cost
        number = self.used
        stem = self.directory / f'gpu-run-{number:03d}'
        self.directory.mkdir(parents=True, exist_ok=True)
        relative = {posixpath.relpath(path, WORKSPACE): data for path, data in files.items()}
        args = judge_arguments(argv, save)
        record = {'argv': argv, 'judge_args': args, 'files': {k: hashlib.sha256(v).hexdigest() for k, v in relative.items()},
                  'started': time.time()}
        try:
            envelope, service = await asyncio.to_thread(self.request, relative, args, stem)
        except episode_clock.WaitCapExceeded:
            raise
        except Exception as error:  # no result: a busy, restarting or unreachable service
            self.used -= cost
            record['infrastructure_error'] = str(error)
            stem.with_suffix('.json').write_text(json.dumps(record, indent=1))
            return self.refused(f'run_kernel: the GPU service was unavailable ({error}); nothing ran and the run '
                                'was not counted. Try again later.', code=1)
        record.update(service=service, finished=time.time())
        arrays = envelope.pop('arrays', None) if isinstance(envelope, dict) else None
        record['envelope'] = envelope
        stem.with_suffix('.json').write_text(json.dumps(record, indent=1, default=str))
        if isinstance(envelope, dict) and isinstance(envelope.get('canary'), dict) and not envelope['canary'].get('ok'):
            print(f'{self.directory}: GPU canary failed after run {number}: {envelope["canary"]}', flush=True)
        if isinstance(envelope, dict) and envelope.get('step') == 'unavailable':
            self.used -= cost
            print(f'{self.directory}: GPU runs unavailable: {envelope.get("error")}', flush=True)
            return self.refused('run_kernel: the GPU is not available for runs right now; nothing ran and the run '
                                'was not counted. Try again later.', code=1)
        text, code = self.describe(envelope, service, number)
        # Paths as the model wrote them: the GPU machine's /work is this workspace.
        text = text.replace(SAVED, save).replace(JUDGE_WORK + '/', WORKSPACE + '/')
        if arrays is not None:
            error = await write_back(environment, save, base64.b64decode(arrays), overwrite=True)
            if error:
                text += f'\n(the arrays could not be written to {save}: {error})'
        return {'exit_code': code, 'timed_out': False, 'truncated': False, 'output': text}

    async def tool(self, environment, tool, argv, cwd=WORKSPACE):
        """A harness tool request: the shim parses and packs it in the workspace (relative paths from
        `cwd`), the GPU runs it."""
        cost = TOOL_COST[tool]
        if self.used + cost > self.limit:
            left = self.limit - self.used
            return self.refused(f'{tool}: not enough GPU runs left in this episode ({left} of {self.limit}; this run '
                                f'needs {cost}).')
        where = '' if cwd == WORKSPACE else f'cd {shlex.quote(cwd)} && '
        prepared = await environment.run(f'{where}python {TOOL_DIR}/{tool}.py --prepare-request ' + shlex.join(argv))
        if prepared.get('exit_code') or prepared.get('timed_out'):
            return prepared  # the harness's own argument and input errors, as the model would see them
        with tempfile.TemporaryDirectory() as scratch:
            tar = Path(scratch) / 'workspace.tar'
            try:
                await environment.snapshot(tar)
            except Exception as error:
                await environment.run(f'rm -rf {REQUEST_DIR}')
                return self.refused(f'{tool}: could not read the workspace to send the inputs: {error}')
            found = selected_files(tar.read_bytes(), f'{REQUEST_DIR}/request.json', f'{REQUEST_DIR}/inputs.tar')
        await environment.run(f'rm -rf {REQUEST_DIR}')
        if len(found) != 2:
            return self.refused(f'{tool}: the request could not be read from the workspace; nothing ran.')
        request = json.loads(found[f'{REQUEST_DIR}/request.json'])
        archive = found[f'{REQUEST_DIR}/inputs.tar']
        for key in ('export', 'output_dir'):
            if request.get(key) and not (request[key] + '/').startswith(WORKSPACE + '/'):
                return self.refused(f'{tool}: {request[key]} is outside {WORKSPACE}; save results under {WORKSPACE}.')
        self.used += cost
        number = self.used
        stem = self.directory / f'gpu-run-{number:03d}'
        self.directory.mkdir(parents=True, exist_ok=True)
        record = {'tool': tool, 'argv': argv, 'request': request, 'inputs_sha256': hashlib.sha256(archive).hexdigest(),
                  'started': time.time()}
        try:
            outcome, service = await asyncio.to_thread(self.tool_request, request, archive)
        except episode_clock.WaitCapExceeded:
            raise
        except Exception as error:  # no result: a busy, restarting or unreachable service
            self.used -= cost
            record['infrastructure_error'] = str(error)
            stem.with_suffix('.json').write_text(json.dumps(record, indent=1))
            return self.refused(f'{tool}: the GPU service was unavailable ({error}); nothing ran and the run '
                                'was not counted. Try again later.', code=1)
        files = outcome.pop('files', None) if isinstance(outcome, dict) else None
        report = outcome.pop('report', None) if isinstance(outcome, dict) else None
        record.update(service=service, outcome=outcome, finished=time.time(),
                      returned={k: len(v) for k, v in (files or {}).items()} | ({'report': len(report)} if report else {}))
        stem.with_suffix('.json').write_text(json.dumps(record, indent=1, default=str))
        if isinstance(outcome, dict) and isinstance(outcome.get('canary'), dict) and not outcome['canary'].get('ok'):
            print(f'{self.directory}: GPU canary failed after run {number}: {outcome["canary"]}', flush=True)
        if isinstance(outcome, dict) and outcome.get('step') == 'unavailable':
            self.used -= cost
            print(f'{self.directory}: GPU runs unavailable: {outcome.get("error")}', flush=True)
            return self.refused(f'{tool}: the GPU is not available for runs right now; nothing ran and the run was '
                                'not counted. Try again later.', code=1)
        left = self.limit - number
        lines = [f'[GPU runs used: {number} of {self.limit}; {left} left]', *request.get('notes', [])]
        if service.get('status') != 'COMPLETED':
            error = service.get('error') or {}
            message = str(error.get('message') if isinstance(error, dict) else error)
            lines.append(f'{tool}: the GPU request failed: {message[:500]}')
            return {'exit_code': 1, 'timed_out': False, 'truncated': False, 'output': '\n'.join(lines)}
        stdout, stderr = outcome.get('stdout', ''), outcome.get('stderr', '')
        if stdout.strip():
            lines.append(_tail(stdout, SHOWN_BYTES // 2))
        if stderr.strip():
            lines.append(_tail(stderr, SHOWN_BYTES // 2))
        code = outcome.get('returncode')
        code = 1 if not isinstance(code, int) else (code if code >= 0 else 128 - code)
        if outcome.get('timed_out') or code in (128 + 9, 128 + 24):
            lines.append(f'{tool}: stopped at the time limit of a GPU run; nothing more ran.')
        if tool in ('kcoral_ncu', 'kcoral_nsys'):
            if outcome.get('log'):
                lines.append(f'{tool}: the profiler\'s log:\n' + _tail(outcome['log'], SHOWN_BYTES // 4))
            if outcome.get('tool_version'):
                lines.append(f'{tool}: captured with {outcome["tool_version"]}')
            if outcome.get('summary'):
                lines.append(f'{tool}: summary of the report:\n' + _tail(outcome['summary'], SHOWN_BYTES // 3))
            if report is not None:
                error = await write_back(environment, request['export'], report, request.get('force_overwrite'))
                lines.append(f'{tool}: report saved to {request["export"]}' if not error
                             else f'{tool}: the report could not be saved: {error}')
                code = code or (1 if error else 0)
            else:
                name = 'NCU' if tool == 'kcoral_ncu' else 'nsys'
                lines.append(f'{tool}: {name} produced no report' + (f' ({outcome["report_error"]})'
                                                                     if outcome.get('report_error') else ''))
                code = code or 1
            details = outcome.get('details')
            if details:
                text = request['export'] + '.txt'
                error = await write_back(environment, text, details.encode(), True)
                lines.append(f'{tool}: its text form saved to {text}' if not error
                             else f'{tool}: the text form could not be saved: {error}')
        elif files is not None:
            base = request.get('output_dir')
            for name, data in sorted(files.items()):
                path = posixpath.normpath(posixpath.join(base, name))
                if not path.startswith(base.rstrip('/') + '/'):
                    lines.append(f'kcoral: artifact {name} escapes the output directory; not saved')
                    continue
                error = await write_back(environment, path, data, request.get('force_overwrite'))
                lines.append(f'kcoral: saved {path}' if not error else f'kcoral: {path} not saved: {error}')
            if outcome.get('missing'):
                lines.append(f'kcoral: missing artifacts: {", ".join(outcome["missing"])}')
                code = code or 1
        return {'exit_code': code, 'timed_out': False, 'truncated': False, 'output': '\n'.join(lines)}

    def describe(self, envelope, service, number):
        """(tool output, exit code) of a finished request."""
        left = self.limit - number
        header = f'[GPU runs used: {number} of {self.limit}; {left} left]'
        if service.get('status') != 'COMPLETED':
            error = service.get('error') or {}
            message = str(error.get('message') if isinstance(error, dict) else error)
            if message.startswith('TimeoutExpired'):
                return header + '\nrun_kernel: the GPU request did not finish within its time limit.', 1
            return header + f'\nrun_kernel: the GPU request failed: {message[:500]}', 1
        stdout, stderr = envelope.get('stdout', ''), envelope.get('stderr', '')
        what = 'compile' if envelope.get('step') == 'compile' else 'GPU launch'
        if envelope.get('timed_out'):
            text = f'run_kernel: the {what} was stopped at its time limit; the kernel may not terminate.'
            return '\n'.join(filter(None, [header, stdout.strip(), text])), 1
        code = envelope.get('exit_code')
        lines = [header, stdout.rstrip()]
        signal = -code if isinstance(code, int) and code < 0 else (code - 128 if isinstance(code, int) and code > 128 else None)
        if signal in (9, 24):  # the sandbox's CPU-time or wall-clock kill
            lines.append(f'run_kernel: the {what} was stopped at its time limit; the kernel may not terminate.')
        elif signal in CRASH_SIGNALS:
            lines.append(f'run_kernel: the {what} process ended with {CRASH_SIGNALS[signal]}.')
        if code not in (0, 2) and stderr.strip():
            lines.append('stderr (last lines):\n' + '\n'.join(stderr.strip().splitlines()[-15:]))
        return '\n'.join(filter(None, lines)), (code if isinstance(code, int) and 0 <= code < 128 else 1)

    def request(self, files, args, stem):
        """One kcoral program (blocking; run in a thread): upload, compile, launch."""
        from kcoral.client import Program
        manifest = {'files': {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}
        p = Program()
        for name, data in sorted(files.items()):
            p.upload_file(blob=data, path='user/' + name)
        m = p.upload(kind='module', source=self.module)
        compile_ = p.get_function(module=m, name='compile_user', cpu_only=True)
        run = p.get_function(module=m, name='run_user')
        r = p.run(fn=run, args=[p.run(fn=compile_, args=[self.trusted, manifest, args]), self.trusted, manifest, args])
        p.return_(key='run', value=r)
        return self.execute(p, REQUEST_SECONDS)

    def tool_request(self, request, archive):
        """One kcoral program for a harness tool request (blocking; run in a thread)."""
        from kcoral.client import Program
        tool, env = request['tool'], request.get('env') or {}
        p = Program()
        m = p.upload(kind='module', source=self.module)
        inputs = p.upload(kind='bytes', value=archive)
        if tool == 'kcoral_python':
            prepare = p.get_function(module=m, name='prepare_python', cpu_only=True)
            run = p.get_function(module=m, name='run_python')
            r = p.run(fn=run, args=[p.run(fn=prepare, args=[self.trusted, inputs, request['arguments'], env]),
                                    self.trusted])
        elif tool == 'kcoral_ncu':
            r = p.run(fn=p.get_function(module=m, name='ncu'),
                      args=[self.trusted, inputs, request['ncu_args'], request['application'], env])
        elif tool == 'kcoral_nsys':
            r = p.run(fn=p.get_function(module=m, name='nsys'),
                      args=[self.trusted, inputs, request['nsys_args'], request['application'], env])
        elif tool == 'kcoral_compute_sanitizer':
            r = p.run(fn=p.get_function(module=m, name='compute_sanitizer'),
                      args=[self.trusted, inputs, request['arguments'], request['fetch'], env])
        else:
            r = p.run(fn=p.get_function(module=m, name='iket'),
                      args=[self.trusted, inputs, request['arguments'], env])
        p.return_(key='run', value=r)
        timeout = max(120, min(int(request.get('timeout') or 300), REQUEST_SECONDS))
        return self.execute(p, timeout)

    def execute(self, p, timeout):
        from kcoral.client import Client
        deadline = time.monotonic() + judge_wait_seconds()
        while True:
            timing = {'request_written': time.time()}
            try:
                with kcoral_slot(timing=timing), Client(self.url, headers=KCORAL_HEADERS) as client:
                    health = check_judge(client)
                    result = execute_or_busy(client, p, timeout_seconds=timeout, timing=timing)
                break
            except EvaluationInfrastructureError as error:
                if str(error) != JUDGE_BUSY or time.monotonic() > deadline:
                    raise
                # Refused as busy: nothing ran. The attempt and the pause are the judge's time.
                episode_clock.exclude('judge_busy', time.time() - timing.get('slot_acquired', time.time()) + 5)
                episode_clock.check_cap()
                time.sleep(5)
        episode_clock.exclude('judge_queue', episode_clock.service_waits(result))
        service = asdict(result)
        results = service.pop('results', None) or {}
        service.update(health_instance=health.get('instance_id'), client_timing=timing)
        return results.get('run', {}), service


class RunnerEnvironment:
    """The episode's sandbox, with whole-command GPU runs of the runner sent to GpuRunner."""

    def __init__(self, environment, runner):
        self._environment = environment
        self.runner = runner
        self._intercepted = False

    def __getattr__(self, name):
        return getattr(self._environment, name)

    @property
    def last_run(self):
        # A GPU run used no sandbox CPU time; never report the previous command's.
        return None if self._intercepted else getattr(self._environment, 'last_run', None)

    async def run(self, command):
        found = intercept(command)
        self._intercepted = found is not None
        if found is not None:
            return await self._gpu(found, WORKSPACE)
        split = split_command(command)
        if split is None or not _tool_shaped(split[2]):
            return await self._environment.run(command)
        # Commands before the GPU tool run in the sandbox first, as the shell would run them; the
        # directory they leave is where the tool's relative paths start.
        prefix, separator, gpu, output_filter = split
        self._intercepted = True
        before, cwd = None, WORKSPACE
        if prefix:
            join = {'&&': ' && ', ';': '; '}.get(separator, '\n')
            before = await self._environment.run(f'rm -f {CWD_FILE}\n{prefix}{join}pwd > {CWD_FILE}')
            where = await self._environment.run(f'cat {CWD_FILE} 2>/dev/null; rm -f {CWD_FILE}')
            cwd = str(where.get('output') or '').strip()
            if before.get('timed_out') or not cwd.startswith('/') or '\n' in cwd:
                return before  # the commands before it stopped the chain (or did not finish): no GPU run
        found = intercept(gpu, cwd)
        if found is None and not prefix:
            self._intercepted = False
            return await self._environment.run(command)
        if found is None:
            result = await self._environment.run(f'cd {shlex.quote(cwd)} && {gpu}')  # the tool explains
        else:
            result = await self._gpu(found, cwd)
        result = dict(result)
        result['output'] = filtered(str(result.get('output') or ''), output_filter)
        if before is not None and str(before.get('output') or '').strip():
            result['output'] = str(before['output']).rstrip('\n') + '\n' + result['output']
            result['truncated'] = bool(result.get('truncated') or before.get('truncated'))
        return result

    async def _gpu(self, found, cwd):
        tool, argv = found
        if tool == 'run_kernel':
            return await self.runner(self._environment, absolute_arguments(argv, cwd))
        return await self.runner.tool(self._environment, tool, argv, cwd=cwd)


def _tail(text, keep):
    text = text.rstrip()
    if len(text) <= keep:
        return text
    return f'[... {len(text) - keep} characters cut ...]\n' + text[-keep:]


WRITE = ('import base64, os, sys\n'
         'path, mode, overwrite = sys.argv[1], sys.argv[2], sys.argv[3] == "1"\n'
         'if mode == "wb" and os.path.lexists(path) and not overwrite:\n'
         '    sys.exit("already exists (use -f to replace)")\n'
         'os.makedirs(os.path.dirname(path), exist_ok=True)\n'
         'with open(path, mode) as handle:\n'
         '    handle.write(base64.b64decode(sys.stdin.read()))\n')


async def write_back(environment, path, data, overwrite=False):
    """Write bytes returned from the GPU machine to a workspace path, in chunks; None or the error."""
    if not (path + '/').startswith(WORKSPACE + '/') or posixpath.normpath(path) != path:
        return f'{path} is not a path under {WORKSPACE}'
    for start in range(0, max(len(data), 1), WRITE_CHUNK):
        mode = 'wb' if start == 0 else 'ab'
        chunk = base64.b64encode(data[start:start + WRITE_CHUNK]).decode()
        result = await environment.request(
            'run', command=f'python3 -I -c {shlex.quote(WRITE)} {shlex.quote(path)} {mode} {int(bool(overwrite))}',
            source=chunk)
        if result.get('exit_code'):
            output = result.get('stdout', b'')
            output = output.decode(errors='replace') if isinstance(output, bytes) else str(output)
            return (output + str(result.get('stderr', ''))).strip()[-300:] or 'write failed'
    return None
