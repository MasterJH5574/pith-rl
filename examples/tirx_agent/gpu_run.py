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
never a test input of an evaluation. A run_kernel --task-case request also uploads the task's public NumSim
case (case_files), which the task's sandbox already shows the model. Both kinds take kcoral's exclusive
GPU lease for their GPU work, so a run never overlaps an evaluation's timed work, and both share
our client's in-flight slots and lease turns (kcoral_evaluator.kcoral_slot, KCORAL_HEADERS):
a run can delay an evaluation but not change what it measures or decides.
"""
import argparse
import asyncio
import base64
import contextvars
import hashlib
import importlib.util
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
from .kcoral_evaluator import (KCORAL_HEADERS, EvaluationInfrastructureError, JUDGE_BUSY, JUDGE_DISCONNECTED,
                               check_judge, execute_or_busy, judge_ready, judge_wait_seconds, kcoral_slot)
from . import api_hints
from . import run_tool
from .judge_build import PREPARE_CPU
from .kcoral_evaluator import RequestCancelled, precheck_judge

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
TRUSTED = {'run_kernel.py': BASE / 'run_kernel.py', 'gpu_timing.py': BASE / 'gpu_timing.py',
           'harness_benchmark_common.py': BASE / 'upstream/benchmark_common.py',
           'tool_launcher.py': BASE / 'tool_launcher.py', 'gpu_check.py': BASE / 'gpu_check.py',
           'endless_iteration.py': BASE / 'endless_iteration.py', 'tvm_tirx_patch.py': BASE / 'tvm_tirx_patch.py'}
# The RL config's "precompile_python" (default false: no part of a request changes). "files" compiles the kernels
# of the Python files sent with a kcoral_python request in its cpu_only step, "script" also runs the script there
# until it needs the GPU; the script's compiles under the lease then find them (setup/tirx-b200/precompile.py).
PRECOMPILE = BASE / 'precompile.py'
PRECOMPILE_MODES = ('files', 'script')
PRECOMPILE_SECONDS = 70  # after this the prepare step starts no compile; remote_runner.PRECOMPILE_GRACE ends it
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
FILE_LIMIT = 32 * 1024**2
DEFAULT_LIMIT = 40  # GPU runs per episode (config "gpu_run_limit")
PROFILE_COST = 2
REQUEST_SECONDS = 600
CASE_SECONDS = 120  # remote_runner.CASE_SECONDS, added to a profiler request that makes the task case
RETRY_SECONDS = 5  # between two tries to reach a busy or lost judge
UNANSWERED_TRIES = 3  # as many tries in a row without an answer are told to the waiting tool, then each time they double
# Expected GPU lease hold of a request, for our client queue order (kcoral_evaluator.queue_key): the
# median holds of 2026-12-11..13 (judge-wait analysis: run_kernel 1.7 s, kcoral_python 4.9 s, the
# profilers 5.1 s).
GPU_RUN_LEASE_SECONDS = {'run_kernel': 2.0, 'kcoral_python': 5.0, 'profiler': 5.0}
PYTHONS = ('python', 'python3', '/opt/venv/bin/python', '/opt/venv/bin/python3', '/usr/bin/python3')
SHELL_SYNTAX = set('|&;<>()')
# The line run_kernel.py --check-args ends a refused run with (run_kernel.CHECKED).
CHECKED = 'run_kernel: checked before the GPU run: nothing ran on the GPU and the run was not counted.'
# The first line of what run_kernel.py says about imports before a run (run_kernel.IMPORT_NOTE).
IMPORT_NOTE = 'run_kernel accepts these imports; evaluate refuses them in kernel.py:'
# In the check's answer: the run takes the task case, since it is timed and gives no inputs (run_kernel.times_task_case).
TAKES_TASK_CASE = 'run_kernel: this run takes --task-case'
# The channel request being served (serve): its RequestControl, read in the request's thread by execute.
# A tool killed by a signal while its request waits for a slot withdraws it (gpu_channel.py); the
# controller can stop it only until the program is sent, after which it runs and is counted.
CONTROL = contextvars.ContextVar('gpu_request_control', default=None)
CANCELLED = '{tool}: the request was withdrawn before it reached the GPU: nothing ran and it was not counted.'
# The same after an attempt that was sent and got no answer (may_have_run).
CANCELLED_UNKNOWN = ('{tool}: the request was withdrawn after the connection to the GPU service was lost. It is not known '
                     'whether it ran; it gave no result and was not counted.')
UNAVAILABLE = '{tool}: the GPU service was unavailable ({error}); {ran} and the run was not counted. Try again later.'
# A request whose GPU did not initialise before any of the request's code ran (remote_runner.device_failure):
# the service's failure, retried once, then refused and not counted.
DEVICE_UNAVAILABLE = 'device_unavailable'
# A harness tool's run that one of its limits ended (remote_runner RUN_SECONDS, CPU_SECONDS): {what} is the
# script, or the tool with the application it ran.
RUN_SECONDS, CPU_SECONDS, CPU_KILL_SECONDS = 90, 90, 95
NOT_THE_QUEUE = 'Time in the queue is not counted.'
STOPPED = {
    'wall': '{tool}: exit 124: {what} itself ran for ' + f'{RUN_SECONDS} s, the full time limit of a GPU run (wall-clock '
            f'time on the GPU machine), and was stopped. {NOT_THE_QUEUE}',
    'cpu': '{tool}: exit 152: {what} itself used ' + f'{CPU_SECONDS} s of CPU time, the full limit of one process in a GPU '
           'run, and was stopped. CPU time adds up all threads and includes the imports and any thread that spins while '
           f'it waits for the GPU. {NOT_THE_QUEUE}',
    'launch': '{tool}: exit 124: {what} was stopped: one kernel launch in it had run on the GPU for '
              '{seconds:g} s, the full time limit of one launch.',
    'kill': '{tool}: exit 137: {what} was killed (SIGKILL){after}. A GPU run is limited to '
            f'{RUN_SECONDS} s of wall-clock time and {CPU_SECONDS} s of CPU time per process, and a process that goes on '
            f'is killed at {CPU_KILL_SECONDS} s of CPU time. {NOT_THE_QUEUE}',
}
SHOWN_ABOVE = ' The output above is what it had printed by then.'
PRINTED_NOTHING = ' It had printed nothing by then.'
# run_kernel's compile (remote_runner.compile_user and prepare_profile) has its own limits and precedes any launch.
COMPILE_STOPPED = ('{tool}: the compile was stopped at its time limit (' + f'{CPU_SECONDS} s of CPU time or 120 s of '
                   'wall-clock time); the kernel was not launched. This says nothing about whether the kernel is correct. '
                   '{evaluate}' + NOT_THE_QUEUE)
# Left out for a kernel chosen with --entry, which evaluate does not compile. The limit is higher for a verified unrolled
# loop (judge_build.PREPARE_CPU).
EVALUATE_COMPILE = (f"evaluate compiles the task's kernel, once its CPU checks have passed, with a longer limit: at least "
                    f'{PREPARE_CPU[False][0]} s of CPU time. ')
# run_kernel.STAGE_NOTE's lines: where the compile was, shown only for one that its limit stopped.
STAGE_NOTES = re.compile(r'^run_kernel: compile: (.*)\n?', re.MULTILINE)
DEADLINE_NOTE = re.compile(r'\n?^tirx-run-launch-deadline outcome=.*\n?', re.MULTILINE)  # for remote_runner.launch_deadline
# What Compute Sanitizer said first about the device (remote_runner._device_errors). Causal prefill episode 4 ran it five
# times and saw only the end of its output: host frames and the API errors that followed.
DEVICE_ERROR = ('{tool}: the first device error in its output: {kind} at {at}, by {by}{more}. It printed this error at this '
                'place {same} time{s}, for {threads} thread{ts}; device errors printed: {total}.{limit}')
PRINT_LIMIT = ' It reached its print limit: {unprinted} more errors were not printed.'
NO_LINE_INFO = ' The kernel is compiled without line information, so the place is a byte of the machine code, not a line of the file.'
DEVICE_FAILED = ('{tool}: the GPU service failed before running your command; this run was not counted. '
                 'Try again later.')
# The compile step runs in a sandbox without a GPU device (remote_runner.compile_user), where importing
# Torch warns that cudaGetDeviceCount failed (Error 304). The warning says nothing about the kernel, and
# shown beside a compile error it reads as a broken GPU (r ep7 gpu-run-012, -020), so it is left out.
COMPILE_CUDA_WARNING = re.compile(
    r'^\S*torch/cuda/__init__\.py:\d+: UserWarning: CUDA initialization: .*cudaGetDeviceCount.*\n'
    r'(?:  return torch\._C\._cuda_getDeviceCount\(\) > 0\n?)?', re.MULTILINE)
# A --task-case run whose comparison (remote_runner.compare_case) did not finish: ours, not the kernel's.
NOT_COMPARED = ('run_kernel: the launch finished, but the comparison of its outputs with the task case did not; this '
                'says nothing about the kernel.')
# The same for a run whose --save-only, --expect and --show are evaluated after it (remote_runner._show_later).
NOT_SHOWN = ('run_kernel: the launch finished, but its results could not be shown because of a problem in the GPU service; '
             'this says nothing about the kernel, and the run was not counted.')
# A limit ended such an evaluation (its outcome has 'shown'): the launch had finished, so the kernel terminates.
EXPRESSIONS_STOPPED = ('run_kernel: the GPU launch finished; evaluating the expressions of --save-only, --expect and --show was '
                       'stopped at the run\'s time limit.')


def not_compared(argv):
    """NOT_COMPARED, naming the options of the run that the comparison's step would have evaluated."""
    given = [flag for flag in ('--expect', '--show', '--save-only')
             if any(arg == flag or arg.startswith(flag + '=') for arg in argv)]
    if not given:
        return NOT_COMPARED
    return f'{NOT_COMPARED} {" and ".join(filter(None, [", ".join(given[:-1]), given[-1]]))} ' \
           f'{"were" if given[1:] else "was"} not evaluated.'


# The task case's values could not be made (remote_runner._make_case): ours too, so the run is not counted.
NO_CASE = ('{tool}: making the task case {how}. This says nothing about the kernel, which was compiled and not launched; the '
           'run was not counted. A run with inputs of its own (--set, --inputs or --fill) needs no task case.')


def no_case(tool, outcome):
    return NO_CASE.format(tool=tool, how='took too long and was stopped' if outcome.get('too_long') else 'failed')


def first_device_error(tool, found):
    """DEVICE_ERROR of an outcome's device_errors."""
    return DEVICE_ERROR.format(
        tool=tool, **{k: found[k] for k in ('kind', 'at', 'by', 'same', 'threads', 'total')}, s='' if found['same'] == 1 else 's',
        ts='' if found['threads'] == 1 else 's', more=''.join(f'; {line}' for line in found['more'][:4]),
        limit=PRINT_LIMIT.format(unprinted=found['unprinted']) if found.get('unprinted') else '') + (
            NO_LINE_INFO if re.fullmatch(r'\S+\+0x[0-9a-f]+', found['at']) else '')


def compile_stopped(tool, stderr, argv):
    """COMPILE_STOPPED for the run with these arguments, with the last thing the compile said it was doing."""
    evaluate = '' if any(arg.startswith('--en') for arg in argv) else EVALUATE_COMPILE
    notes = STAGE_NOTES.findall(stderr)
    return COMPILE_STOPPED.format(tool=tool, evaluate=evaluate) + (f' At its last report, {notes[-1]}.' if notes else '')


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


def _run_kernel_module():
    """run_kernel.py, for its argument parser: one list of options for the tool and this side of it."""
    import sys
    spec = importlib.util.spec_from_file_location('_tirx_run_kernel', TRUSTED['run_kernel.py'])
    module = importlib.util.module_from_spec(spec)
    path = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = path  # it adds the sandbox's directory
    return module


RUN_KERNEL = _run_kernel_module()


def absolute_arguments(argv, cwd):
    """run_kernel's arguments with every option under its full name, and FILE, --inputs and --save as absolute paths seen
    from `cwd`."""
    return RUN_KERNEL.full_arguments(argv, cwd)


def _options(argv):
    """run_kernel's arguments, parsed as run_kernel.py does; ValueError with argparse's message."""
    def refuse(message):
        raise ValueError(message)
    parser = RUN_KERNEL.command_line()
    parser.error = refuse
    return parser.parse_known_args(argv)[0]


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


def results_lost(envelope):
    """Whether a finished launch's text was lost with the step that evaluates its expressions (NOT_SHOWN): the model gets
    nothing of the run, through a failure of ours."""
    return isinstance(envelope, dict) and bool(envelope.get('shown_later')) and not envelope.get('shown')


def shown_later(args):
    """Whether a run's expressions are evaluated after the GPU lease (run_kernel.show_later, which can still decide
    otherwise). Options may be shortened as argparse allows."""
    given = lambda *flags: any(arg.startswith(flags) for arg in args)
    return given('--e', '--sh', '--save-') and not given('--task', '--b', '--p')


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


def run_cost(argv):
    """GPU runs a run_kernel request counts for: a profiled run holds the GPU about twice as long."""
    return PROFILE_COST if '--profile' in argv else 1


async def finish(environment, result, writes):
    """A whole command's result: the returned files written into the workspace, with their lines."""
    lines = [result['output']] if result.get('output') else []
    code = result['exit_code']
    for write in writes:
        error = await write_back(environment, write['path'], write['data'], write.get('overwrite'))
        if error:
            lines.append(write['failed'].replace('{error}', error))
            code = code or (1 if write.get('required') else 0)
        elif write.get('saved'):
            lines.append(write['saved'])
    return {**result, 'exit_code': code, 'output': '\n'.join(lines)}


CHANNEL_INPUT_LIMIT = FILE_LIMIT + 1024**2  # a tar of at most FILE_LIMIT bytes of files, with headers


def channel_request(event):
    """(tool, argv, cwd, inputs archive) of a channel event, checked; ValueError when malformed."""
    request = event.get('request') if isinstance(event, dict) else None
    if not isinstance(request, dict):
        raise ValueError('the request is not a JSON object')
    tool, argv, cwd = request.get('tool'), request.get('argv'), request.get('cwd')
    if tool not in ('run_kernel', *TOOLS):
        raise ValueError(f'unknown tool {tool!r}')
    if not isinstance(argv, list) or not all(isinstance(arg, str) and '\x00' not in arg for arg in argv):
        raise ValueError('argv must be a list of strings')
    if not isinstance(cwd, str) or not cwd.startswith('/') or posixpath.normpath(cwd) != cwd or '\x00' in cwd:
        raise ValueError('cwd must be a normalized absolute path')
    try:
        archive = base64.b64decode(event.get('inputs') or '', validate=True)
    except (ValueError, TypeError):
        raise ValueError('the inputs are not base64') from None
    if len(archive) > CHANNEL_INPUT_LIMIT:
        raise ValueError(f'the inputs exceed {FILE_LIMIT // 1024**2} MiB')
    if archive:
        try:
            with tarfile.open(fileobj=io.BytesIO(archive), mode='r:') as tar:
                for member in tar:
                    if not member.isfile() or member.name.startswith('/') or '..' in member.name.split('/'):
                        raise ValueError(f'input {member.name!r} is not a regular file with a relative path')
        except tarfile.TarError as error:
            raise ValueError(f'the inputs are not a tar archive: {error}') from None
    return tool, argv, cwd, archive


def _shim():
    import importlib
    import sys
    for path in (str(BASE / 'kcoral_tools'), str(BASE / 'kcoral_tools/shims')):
        if path not in sys.path:
            sys.path.insert(0, path)
    return importlib.import_module('tool_shim')


def harness_request(tool, argv, cwd, archive=b''):
    """The request of a harness tool's argv run in `cwd` with these inputs, parsed by the tool's own code
    (the shim's request_for and use_sent_paths); or the text of its argument error. `-e NAME` must carry
    its value here: the controller's own environment is never read."""
    import contextlib
    shim, errors = _shim(), io.StringIO()
    try:
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(errors):
            request, send, _ = shim.request_for(tool, argv, cwd, own_environment=False)
            shim.use_sent_paths(tool, request, send, shim.archive_names(archive), cwd)
    except SystemExit as error:
        text = errors.getvalue().replace(' --remote REMOTE', '') or str(error.code)
        return text.rstrip() + f'\nExample:\n  python {TOOL_DIR}/{tool}.py {shim.EXAMPLES[tool]}'
    return request


def case_files(task, size=None):
    """{name: text} of the task's public NumSim case for run_kernel --task-case: public_case.py, the oracle
    modules the task's sandbox mounts under /opt (task_registry.task_mounts), and the task's entry."""
    from .task_registry import get_task
    spec = get_task(task)
    entry = {'name': task, 'parameters': list(spec.parameters), 'oracle': {'module': spec.shape(size).oracle.get('module')}}
    return {**{name: (BASE / name).read_text() for name in ('public_case.py', *spec.trusted_files)},
            'public_case.json': json.dumps(entry)}


class GpuRunner:
    """The episode's GPU runs: one at a time (a lock), counted against `limit`, each recorded under
    `directory`. Reached by a whole command (__call__, tool) or from inside any command through the
    request channel (serve)."""

    def __init__(self, url, directory, *, limit=DEFAULT_LIMIT, launch_deadline=True, precompile=False, task=None,
                 size=None, quick_exit=False, helpers_later=False):
        self.url = url
        self.directory = Path(directory)
        self.limit = limit
        # The checked launch's deadline (remote_runner.RUN_LAUNCH_DEADLINE_SECONDS); False sends none, so the
        # run is exactly as before it (the RL config's "launch_deadline").
        self.launch_deadline = launch_deadline
        self.quick_exit = quick_exit  # a finished run's process ends at once (the RL config's "quick_exit")
        self.helpers_later = helpers_later  # shown_later also with the model's Python files ("helpers_later")
        self.precompile = ({'source': PRECOMPILE.read_text(), 'seconds': PRECOMPILE_SECONDS, 'mode': precompile}
                           if precompile else None)
        self.used = 0
        self.trusted = {name: path.read_text() for name, path in TRUSTED.items()}
        self.case = case_files(task, size) if task else None  # run_kernel --task-case
        self.module = (BASE / 'remote_runner.py').read_text()
        self.lock = asyncio.Lock()

    def refused(self, message, code=2):
        return {'exit_code': code, 'timed_out': False, 'truncated': False, 'output': message}

    async def __call__(self, environment, argv):
        """run_kernel as a whole command: its files from a workspace snapshot."""
        try:
            argv = absolute_arguments(argv, WORKSPACE)
            options = _options(argv)
            file = workspace_path(options.file)
            inputs = workspace_path(options.inputs) if options.inputs else None
            save = workspace_path(options.save)
        except (argparse.ArgumentError, ValueError, SystemExit) as error:
            return self.refused(f'run_kernel: {error}')
        if self.used + run_cost(argv) > self.limit:
            return self.refused(self.no_runs_left('run_kernel', run_cost(argv)))
        checked, note, task_case = await self.check_arguments(environment, argv)
        if checked is not None:
            return checked
        if task_case and self.case is not None:
            argv = [*argv, '--task-case']
        with tempfile.TemporaryDirectory() as scratch:
            tar = Path(scratch) / 'workspace.tar'
            try:
                await environment.snapshot(tar)
            except Exception as error:  # a workspace over the snapshot limit
                return self.refused(f'run_kernel: could not read the workspace to send the files: {error}')
            files = selected_files(tar.read_bytes(), file, inputs)
        async with self.lock:
            result, writes = await self._run(argv, files, file, inputs, save)
        if note:
            result = {**result, 'output': '\n'.join([note, *([result['output']] if result.get('output') else [])])}
        return await finish(environment, result, writes)

    async def check_arguments(self, environment, argv):
        """run_kernel's own check of its arguments, in the sandbox before the GPU run (run_kernel.py
        --check-args): (its result when the run is certain to fail on the GPU, which then does not run and
        is not counted, else None; what it says about FILE's imports; whether the run takes the task case). A check
        that does not finish or ends otherwise lets the run go ahead."""
        result = await environment.run(f'python {TOOL_DIR}/run_kernel.py {shlex.join([*argv, "--check-args"])}')
        output = str(result.get('output') or '')
        if result.get('timed_out') or not result.get('exit_code') or CHECKED not in output:
            return (None, output[output.index(IMPORT_NOTE):].strip() if IMPORT_NOTE in output else '',
                    TAKES_TASK_CASE in output.splitlines())
        return {'exit_code': result['exit_code'], 'timed_out': False, 'truncated': bool(result.get('truncated')),
                'output': output}, '', False

    def no_runs_left(self, tool, cost):
        left = self.limit - self.used
        return (f'{tool}: not enough GPU runs left in this episode ({left} of {self.limit}; this run needs {cost}).'
                + (' --cpu runs still work.' if tool == 'run_kernel' else ''))

    def cancelled(self, tool, record=None, stem=None, error=None):
        """The reply to a request withdrawn before it was sent (RequestCancelled): nothing ran, not counted. `unknown` when
        it had been sent before and the connection was lost: it may have run."""
        unknown = may_have_run(error)
        if record is not None:
            record.update(cancelled=True, finished=time.time(), client_timing=getattr(error, 'client_timing', None))
            stem.with_suffix('.json').write_text(json.dumps(record, indent=1, default=str))
        return {**self.refused((CANCELLED_UNKNOWN if unknown else CANCELLED).format(tool=tool), code=1), 'cancelled': True,
                **({'unknown': True} if unknown else {})}

    def unavailable(self, tool, error):
        """The reply to a request that got no result: a busy, restarting or unreachable service."""
        ran = ('the request had been sent, so it is not known whether it ran. It gave no result' if may_have_run(error)
               else 'nothing ran')
        return self.refused(UNAVAILABLE.format(tool=tool, error=error, ran=ran), code=1)

    async def _run(self, argv, files, file, inputs, save):
        """A run_kernel request with its files ({workspace path: bytes}): (result, files to write)."""
        cost = run_cost(argv)
        if _withdrawn():
            return self.cancelled('run_kernel'), []
        if self.used + cost > self.limit:
            return self.refused(self.no_runs_left('run_kernel', cost)), []
        for path, what in ((file, 'FILE'), (inputs, '--inputs')):
            if path is not None and path not in files:
                return self.refused(f'run_kernel: {what} {path} is not a regular file in {WORKSPACE}'), []
        if sum(map(len, files.values())) > FILE_LIMIT:
            return self.refused(f'run_kernel: the files to send exceed {FILE_LIMIT // 1024**2} MiB'), []
        self.used += cost
        number = self.used
        stem = self.directory / f'gpu-run-{number:03d}'
        self.directory.mkdir(parents=True, exist_ok=True)
        relative = {posixpath.relpath(path, WORKSPACE): data for path, data in files.items()}
        args = judge_arguments(argv, save)
        record = {'argv': argv, 'judge_args': args, 'files': {k: hashlib.sha256(v).hexdigest() for k, v in relative.items()},
                  'started': time.time()}
        # A run refunded below for a reason of ours (the GPU unavailable, or never starting the launch):
        # its time is not the model's either (episode_clock 'judge_infra_failure').
        clock = episode_clock.CLOCK.get()
        mark = clock.mark() if clock is not None else None
        try:
            envelope, service = await self._attempts(lambda: self.request(relative, args, stem), record)
        except episode_clock.WaitCapExceeded:
            self.used -= cost  # the cap ended the wait: nothing ran, so the run is not counted
            raise
        except RequestCancelled as error:
            self.used -= cost
            return self.cancelled('run_kernel', record, stem, error), []
        except Exception as error:  # no result: a busy, restarting or unreachable service
            self.used -= cost
            record['infrastructure_error'] = str(error)
            record['client_timing'] = getattr(error, 'client_timing', None)
            stem.with_suffix('.json').write_text(json.dumps(record, indent=1, default=str))
            return self.unavailable('run_kernel', error), []
        record.update(service=service, finished=time.time())
        arrays = envelope.pop('arrays', None) if isinstance(envelope, dict) else None
        record['envelope'] = envelope
        stem.with_suffix('.json').write_text(json.dumps(record, indent=1, default=str))
        if isinstance(envelope, dict) and isinstance(envelope.get('canary'), dict) and not envelope['canary'].get('ok'):
            print(f'{self.directory}: GPU canary failed after run {number}: {envelope["canary"]}', flush=True)
        if isinstance(envelope, dict) and envelope.get('step') == 'unavailable':
            self.used -= cost
            if mark is not None:
                clock.exclude_since('judge_infra_failure', mark)
            print(f'{self.directory}: GPU runs unavailable: {envelope.get("error")}', flush=True)
            return self.refused('run_kernel: the GPU is not available for runs right now; nothing ran and the run '
                                'was not counted. Try again later.', code=1), []
        if device_unavailable(envelope):
            self.used -= cost
            if mark is not None:
                clock.exclude_since('judge_infra_failure', mark)
            print(f'{self.directory}: GPU device failed before run {number}: {envelope.get("error")}', flush=True)
            return self.refused(DEVICE_FAILED.format(tool='run_kernel'), code=1), []
        if isinstance(envelope, dict) and (envelope.get('launch_deadline') or {}).get('outcome') == 'not_started':
            # The GPU never began the launch (remote_runner.launch_deadline): the service's fault, as above.
            self.used -= cost
            if mark is not None:
                clock.exclude_since('judge_infra_failure', mark)
            return self.refused('run_kernel: the GPU service was unavailable (the GPU did not start the launch); '
                                'nothing ran and the run was not counted. Try again later.', code=1), []
        if isinstance(envelope, dict) and envelope.get('step') == 'case':
            self.used -= cost
            if mark is not None:
                clock.exclude_since('judge_infra_failure', mark)
            print(f'{self.directory}: no task case for run {number}: {envelope.get("stderr")}', flush=True)
            return self.refused(no_case('run_kernel', envelope), code=1), []
        if results_lost(envelope) and service.get('status') == 'COMPLETED':
            self.used -= cost
            if mark is not None:
                clock.exclude_since('judge_infra_failure', mark)
            print(f'{self.directory}: results of run {number} lost: {envelope.get("case_error")}', flush=True)
            number = self.used
        text, code = self.describe(envelope, service, number, argv)
        # API feedback (api_hints): a trace or load that failed on a T/txl name that does not exist names the
        # closest existing ones, right after the header, so the output's cut keeps it.
        source = files.get(file) if file and file.endswith('.py') else files.get(WORKSPACE + '/kernel.py')
        text = with_name_hint(text, (envelope or {}).get('stdout', '') + (envelope or {}).get('stderr', '')
                              if isinstance(envelope, dict) else '', source)
        # Paths as the model wrote them: the GPU machine's /work is this workspace.
        text = text.replace(SAVED, save).replace(JUDGE_WORK + '/', WORKSPACE + '/')
        writes = []
        if arrays is not None:
            writes.append({'path': save, 'data': base64.b64decode(arrays), 'overwrite': True,
                           'failed': f'(the arrays could not be written to {save}: {{error}})'})
        return {'exit_code': code, 'timed_out': False, 'truncated': False, 'output': text}, writes

    async def tool(self, environment, tool, argv, cwd=WORKSPACE):
        """A harness tool request as a whole command: the shim parses and packs it in the workspace
        (relative paths from `cwd`), the GPU runs it."""
        cost = TOOL_COST[tool]
        if self.used + cost > self.limit:
            return self.refused(self.no_runs_left(tool, cost))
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
        async with self.lock:
            result, writes = await self._tool(tool, argv, request, found[f'{REQUEST_DIR}/inputs.tar'])
        return await finish(environment, result, writes)

    async def _tool(self, tool, argv, request, archive):
        """A harness tool request (the shim's parse) and its inputs: (result, files to write)."""
        cost = TOOL_COST[tool]
        if _withdrawn():
            return self.cancelled(tool), []
        if self.used + cost > self.limit:
            return self.refused(self.no_runs_left(tool, cost)), []
        for key in ('export', 'output_dir'):
            if request.get(key) and not (request[key] + '/').startswith(WORKSPACE + '/'):
                return self.refused(f'{tool}: {request[key]} is outside {WORKSPACE}; save results under {WORKSPACE}.'), []
        self.used += cost
        number = self.used
        stem = self.directory / f'gpu-run-{number:03d}'
        self.directory.mkdir(parents=True, exist_ok=True)
        record = {'tool': tool, 'argv': argv, 'request': request, 'inputs_sha256': hashlib.sha256(archive).hexdigest(),
                  'started': time.time()}
        clock = episode_clock.CLOCK.get()
        mark = clock.mark() if clock is not None else None
        try:
            outcome, service = await self._attempts(lambda: self.tool_request(request, archive), record)
        except episode_clock.WaitCapExceeded:
            self.used -= cost  # the cap ended the wait: nothing ran, so the run is not counted
            raise
        except RequestCancelled as error:
            self.used -= cost
            return self.cancelled(tool, record, stem, error), []
        except Exception as error:  # no result: a busy, restarting or unreachable service
            self.used -= cost
            record['infrastructure_error'] = str(error)
            record['client_timing'] = getattr(error, 'client_timing', None)
            stem.with_suffix('.json').write_text(json.dumps(record, indent=1, default=str))
            return self.unavailable(tool, error), []
        files = outcome.pop('files', None) if isinstance(outcome, dict) else None
        report = outcome.pop('report', None) if isinstance(outcome, dict) else None
        record.update(service=service, outcome=outcome, finished=time.time(),
                      returned={k: len(v) for k, v in (files or {}).items()} | ({'report': len(report)} if report else {}))
        stem.with_suffix('.json').write_text(json.dumps(record, indent=1, default=str))
        if isinstance(outcome, dict) and isinstance(outcome.get('canary'), dict) and not outcome['canary'].get('ok'):
            print(f'{self.directory}: GPU canary failed after run {number}: {outcome["canary"]}', flush=True)
        if device_unavailable(outcome):
            self.used -= cost
            if mark is not None:
                clock.exclude_since('judge_infra_failure', mark)
            print(f'{self.directory}: GPU device failed before run {number}: {outcome.get("error")}', flush=True)
            return self.refused(DEVICE_FAILED.format(tool=tool), code=1), []
        if isinstance(outcome, dict) and outcome.get('step') == 'unavailable':
            self.used -= cost
            print(f'{self.directory}: GPU runs unavailable: {outcome.get("error")}', flush=True)
            return self.refused(f'{tool}: the GPU is not available for runs right now; nothing ran and the run was '
                                'not counted. Try again later.', code=1), []
        if isinstance(outcome, dict) and outcome.get('step') == 'case':
            self.used -= cost
            if mark is not None:
                clock.exclude_since('judge_infra_failure', mark)
            print(f'{self.directory}: no task case for run {number}: {outcome.get("stderr")}', flush=True)
            return self.refused(no_case(tool, outcome), code=1), []
        missing = missing_file(tool, outcome, report, files) if service.get('status') == 'COMPLETED' else None
        if missing:
            self.used -= cost
            _shim()  # puts its directory on the path
            import gpu_precheck
            lines = [*request.get('notes', []), MISSING_FILE_RUN.format(tool=tool, path=missing)]
            if missing == gpu_precheck.RUN_KERNEL:
                lines.append(gpu_precheck.RUN_KERNEL_IN_SCRIPT.format(tool=tool))
            return self.refused('\n'.join(lines), code=outcome['returncode']), []
        left = self.limit - number
        lines = [f'[GPU runs used: {number} of {self.limit}; {left} left]', *request.get('notes', [])]
        if service.get('status') != 'COMPLETED':
            error = service.get('error') or {}
            message = str(error.get('message') if isinstance(error, dict) else error)
            lines.append(f'{tool}: the GPU request failed: {message[:500]}')
            return {'exit_code': 1, 'timed_out': False, 'truncated': False, 'output': '\n'.join(lines)}, []
        stdout, said = outcome.get('stdout', ''), outcome.get('stderr', '')
        stderr = STAGE_NOTES.sub('', said)
        deadline = outcome.get('launch_deadline') if tool == 'kcoral_python' else None
        if deadline:
            stderr = DEADLINE_NOTE.sub('', stderr)
        found = api_hints.hint(stdout + stderr, archive_kernel(archive))
        if found:
            lines.append(found)
        if outcome.get('device_errors'):
            lines.append(first_device_error(tool, outcome['device_errors']))
        if stdout.strip():
            lines.append(_tail(stdout, SHOWN_BYTES // 2))
        if stderr.strip():
            lines.append(_tail(stderr, SHOWN_BYTES // 2))
        code = outcome.get('returncode')
        code = 1 if not isinstance(code, int) else (code if code >= 0 else 128 - code)
        if deadline:
            code = 124
        limit = 'launch' if deadline else 'wall' if outcome.get('timed_out') else {128 + 24: 'cpu', 128 + 9: 'kill'}.get(code)
        if limit in ('wall', 'cpu') and outcome.get('step') == 'compile':
            lines.append(compile_stopped(tool, said, argv))
        elif limit:
            wall = outcome.get('wall_seconds')
            lines.append(STOPPED[limit].format(
                tool=tool, what='the script' if tool == 'kcoral_python' else 'the tool with the program it ran',
                after=f' after {wall:.0f} s' if isinstance(wall, (int, float)) else '',
                seconds=(deadline or {}).get('limit_seconds', 0))
                + (SHOWN_ABOVE if stdout.strip() or stderr.strip() else PRINTED_NOTHING))
        writes = []
        if tool in ('kcoral_ncu', 'kcoral_nsys'):
            if outcome.get('log'):
                lines.append(f'{tool}: the profiler\'s log:\n' + _tail(outcome['log'], SHOWN_BYTES // 4))
            if outcome.get('tool_version'):
                lines.append(f'{tool}: captured with {outcome["tool_version"]}')
            if outcome.get('summary'):
                lines.append(f'{tool}: summary of the report:\n' + _tail(outcome['summary'], SHOWN_BYTES // 3))
            if report is not None:
                writes.append({'path': request['export'], 'data': report, 'overwrite': request.get('force_overwrite'),
                               'saved': f'{tool}: report saved to {request["export"]}',
                               'failed': f'{tool}: the report could not be saved: {{error}}', 'required': True})
            else:
                name = 'NCU' if tool == 'kcoral_ncu' else 'nsys'
                lines.append(f'{tool}: {name} produced no report' + (f' ({outcome["report_error"]})'
                                                                     if outcome.get('report_error') else ''))
                said = f'{stdout}\n{stderr}\n{outcome.get("log") or ""}'
                lines.extend(filter(None, [nothing_profiled(tool, request, said), own_errors(tool, said)]))
                code = code or 1
            if outcome.get('details'):
                text = request['export'] + '.txt'
                writes.append({'path': text, 'data': outcome['details'].encode(), 'overwrite': True,
                               'saved': f'{tool}: its text form saved to {text}',
                               'failed': f'{tool}: the text form could not be saved: {{error}}'})
        elif files is not None:
            base = request.get('output_dir')
            for name, data in sorted(files.items()):
                path = posixpath.normpath(posixpath.join(base, name))
                if not path.startswith(base.rstrip('/') + '/'):
                    lines.append(f'kcoral: artifact {name} escapes the output directory; not saved')
                    continue
                writes.append({'path': path, 'data': data, 'overwrite': request.get('force_overwrite'),
                               'saved': f'kcoral: saved {path}', 'failed': f'kcoral: {path} not saved: {{error}}'})
            if outcome.get('missing'):
                lines.append(f'kcoral: missing artifacts: {", ".join(outcome["missing"])}')
                code = code or 1
        return {'exit_code': code, 'timed_out': False, 'truncated': False, 'output': '\n'.join(lines)}, writes

    async def serve(self, event, control=None):
        """One request from the channel (a GPU tool inside any command; gpu_channel.py): the reply the
        tool prints and saves. The request is the model's data: only its tool, argv, directory and
        inputs are read, and the request itself is rebuilt from the argv as the tool's own parser
        does, with the same checks as a whole command. `control` (a RequestControl, from the
        sandbox's RPC) withdraws the request while it waits for a slot and reports its queue place."""
        token = CONTROL.set(control)
        try:
            return await self._serve(event)
        finally:
            CONTROL.reset(token)

    async def _serve(self, event):
        try:
            tool, argv, cwd, archive = channel_request(event)
        except ValueError as error:
            return {'exit_code': 2, 'output': f'GPU request refused: {error}'}
        if tool == 'run_kernel':
            try:
                argv = absolute_arguments(argv, cwd)
                options = _options(argv)
                file = workspace_path(options.file)
                inputs = workspace_path(options.inputs) if options.inputs else None
                save = workspace_path(options.save)
                files = selected_files(archive, file, inputs)
            except (argparse.ArgumentError, ValueError, SystemExit, tarfile.TarError) as error:
                return {'exit_code': 2, 'output': f'run_kernel: {error}'}
            async with self.lock:
                result, writes = await self._run(argv, files, file, inputs, save)
        else:
            parsed = harness_request(tool, argv, cwd, archive)
            if isinstance(parsed, str):
                return {'exit_code': 2, 'output': parsed}
            async with self.lock:
                result, writes = await self._tool(tool, argv, parsed, archive)
        return {'exit_code': result['exit_code'], 'output': result['output'],
                **{key: True for key in ('cancelled', 'unknown') if result.get(key)},
                'files': [{**write, 'data': base64.b64encode(write['data']).decode()} for write in writes]}

    async def _attempts(self, call, record):
        """(outcome, service) of call() run in a thread, sent once more when the GPU did not initialise
        before the request ran (device_unavailable); each such failure is kept in the run's record."""
        clock = episode_clock.CLOCK.get()
        mark = clock.mark() if clock is not None else None
        outcome, service = await asyncio.to_thread(call)
        if device_unavailable(outcome):
            if mark is not None:
                clock.exclude_since('judge_infra_failure', mark)  # the failed attempt is the service's time
            record['device_failures'] = [{'outcome': outcome, 'service': service}]
            outcome, service = await asyncio.to_thread(call)
        return outcome, service

    def describe(self, envelope, service, number, argv=()):
        """(tool output, exit code) of a finished request for the run with these arguments."""
        left = self.limit - number
        header = f'[GPU runs used: {number} of {self.limit}; {left} left]'
        if service.get('status') != 'COMPLETED':
            error = service.get('error') or {}
            message = str(error.get('message') if isinstance(error, dict) else error)
            if message.startswith('TimeoutExpired'):
                return header + '\nrun_kernel: the GPU request did not finish within its time limit.', 1
            return header + f'\nrun_kernel: the GPU request failed: {message[:500]}', 1
        stdout, said = envelope.get('stdout', ''), envelope.get('stderr', '')
        stderr = STAGE_NOTES.sub('', said)
        what = 'compile' if envelope.get('step') == 'compile' else 'expression' if envelope.get('shown') else 'GPU launch'
        # The launch deadline (remote_runner.launch_deadline) ends a launch that may not terminate sooner
        # than the run's time limit: the same outcome, so the same text.
        stopped = (compile_stopped('run_kernel', said, argv) if what == 'compile' else
                   EXPRESSIONS_STOPPED if what == 'expression' else
                   f'run_kernel: the {what} was stopped at its time limit; the kernel may not terminate.')
        if envelope.get('timed_out') or envelope.get('launch_deadline'):
            text = stopped
            return '\n'.join(filter(None, [header, stdout.strip(), text])), 1
        code = envelope.get('exit_code')
        lines = [header, stdout.rstrip()]
        signal = -code if isinstance(code, int) and code < 0 else (code - 128 if isinstance(code, int) and code > 128 else None)
        if signal == 24 or (signal == 9 and what != 'compile'):  # the sandbox's CPU-time or wall-clock kill
            lines.append(stopped)
        elif signal in CRASH_SIGNALS:
            lines.append(f'run_kernel: the {what} process ended with {CRASH_SIGNALS[signal]}.')
        case = envelope.get('case') or {}
        if case.get('exit_code') in (0, 1, 2):
            lines.append(case.get('stdout', '').rstrip())
            code, stderr = case['exit_code'], case.get('stderr', '')
        elif envelope.get('task_case'):
            lines.append(not_compared(argv))  # the exit code stays the launch's: ours failed, not the run
        if envelope.get('step') == 'compile':
            stderr = COMPILE_CUDA_WARNING.sub('', stderr)
        if results_lost(envelope):
            lines.append(NOT_SHOWN)  # the exit code stays the launch's
        if code not in (0, 2) and stderr.strip():
            lines.append('stderr (last lines):\n' + '\n'.join(stderr.strip().splitlines()[-15:]))
        return '\n'.join(filter(None, lines)), (code if isinstance(code, int) and 0 <= code < 128 else 1)

    def request(self, files, args, stem):
        """One kcoral program (blocking; run in a thread): upload, compile, launch."""
        from kcoral.client import Program
        manifest = {'files': {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}
        if self.launch_deadline:
            manifest['launch_deadline'] = True  # remote_runner.compile_user
        if self.quick_exit:
            manifest['quick_exit'] = True  # remote_runner.compile_user
        trusted, case = self.trusted, self.case is not None and _options(args).task_case
        if case:
            manifest['task_case'] = True  # remote_runner.run_user
            trusted = {**trusted, **self.case}
        later = not case and shown_later(args)
        if later:
            manifest['shown_later'] = True
            if self.helpers_later:
                manifest['helpers_later'] = True  # remote_runner.compile_user
        p = Program()
        for name, data in sorted(files.items()):
            p.upload_file(blob=data, path='user/' + name)
        m = p.upload(kind='module', source=self.module)
        compile_ = p.get_function(module=m, name='compile_user', cpu_only=True)
        run = p.get_function(module=m, name='run_user')
        prepared = p.run(fn=compile_, args=[trusted, manifest, args])
        p.return_(key='run', value=p.run(fn=run, args=[prepared, trusted, manifest, args]))
        if case or later:  # after the lease, and after the launch's own result is returned
            compare = p.get_function(module=m, name='compare_case', cpu_only=True)
            p.return_(key='rendered', value=p.run(fn=compare, args=[trusted, prepared, args]))
        return self.execute(p, REQUEST_SECONDS, GPU_RUN_LEASE_SECONDS['run_kernel'],
                            'profile' if '--profile' in args else 'gpu_run')

    def tool_request(self, request, archive):
        """One kcoral program for a harness tool request (blocking; run in a thread)."""
        from kcoral.client import Program
        tool, env = request['tool'], request.get('env') or {}
        trusted, application = self.trusted, request.get('application') or request.get('arguments') or []
        if (self.case is not None and tool != 'kcoral_python' and '--task-case' in application
                and any(posixpath.basename(token) == 'run_kernel.py' for token in application)):
            trusted = {**trusted, **self.case}  # for the compile, which makes the case's values
        p = Program()
        m = p.upload(kind='module', source=self.module)
        inputs = p.upload(kind='bytes', value=archive)
        if tool == 'kcoral_python':
            prepare = p.get_function(module=m, name='prepare_python', cpu_only=True)
            run = p.get_function(module=m, name='run_python')
            options = [self.precompile or None, True] if self.launch_deadline else [self.precompile] if self.precompile else []
            r = p.run(fn=run, args=[p.run(fn=prepare, args=[self.trusted, inputs, request['arguments'], env, *options]),
                                    self.trusted])
        elif tool in ('kcoral_ncu', 'kcoral_nsys'):
            # A run_kernel.py application's compile (and ncu's launch shim) need no GPU, nor does
            # rendering the report: they run in cpu_only runs before and after, so the lease is held for
            # the capture only. The capture is returned before the rendering, which then cannot lose it.
            prepare = p.get_function(module=m, name='prepare_profile', cpu_only=True)
            prepared = p.run(fn=prepare, args=[trusted, inputs, request['application'], tool == 'kcoral_ncu'])
            name, options = ('ncu', request['ncu_args']) if tool == 'kcoral_ncu' else ('nsys', request['nsys_args'])
            capture = p.get_function(module=m, name=name)
            render = p.get_function(module=m, name='render_profile', cpu_only=True)
            r = p.run(fn=capture, args=[self.trusted, inputs, options, request['application'], env, prepared])
        else:
            name = 'sanitizer' if tool == 'kcoral_compute_sanitizer' else 'iket'
            prepare = p.get_function(module=m, name='prepare_' + name, cpu_only=True)
            prepared = p.run(fn=prepare, args=[trusted, inputs, request['arguments']])
            if name == 'sanitizer':
                r = p.run(fn=p.get_function(module=m, name='compute_sanitizer'),
                          args=[self.trusted, inputs, request['fetch'], env, prepared])
            else:
                r = p.run(fn=p.get_function(module=m, name='iket'), args=[self.trusted, inputs, env, prepared])
        p.return_(key='run', value=r)
        if tool in ('kcoral_ncu', 'kcoral_nsys'):
            p.return_(key='rendered', value=p.run(fn=render, args=[self.trusted, prepared]))
        timeout = max(120, min(int(request.get('timeout') or 300), REQUEST_SECONDS))
        if trusted is not self.trusted:
            timeout += CASE_SECONDS  # not taken from the profiler's time
        python = tool == 'kcoral_python'
        if python and self.precompile:
            timeout += PRECOMPILE_SECONDS + 30  # the prepare step's time is not taken from the script's
        return self.execute(p, timeout, GPU_RUN_LEASE_SECONDS['kcoral_python' if python else 'profiler'],
                            'gpu_run' if python else 'profile')

    def execute(self, p, timeout, lease_seconds=None, kind='gpu_run'):
        """The request's (outcome, service). Until judge_wait_seconds after its start a request that got no answer is sent
        again: one refused as busy always, one whose connection was lost once the judge is ready again (judge_ready). When
        the request had been sent by then, that is done only once: it can have run, and even be what closed the judge. The
        model's run is one run in every case, its script starts from the same files, and it sees only the last attempt."""
        from kcoral.client import Client
        from kcoral.errors import TransportError
        deadline = time.monotonic() + judge_wait_seconds()
        retry = False
        attempts = []  # each attempt's client timing, kept on the error of one that fails
        control = CONTROL.get()
        cancelled = control.cancelled if control is not None else None
        failed, told = 0, UNANSWERED_TRIES  # tries in a row that the judge did not answer, and at how many to say so next
        while True:
            timing = {'request_written': time.time(), 'busy_retries': len(attempts)}
            attempts.append(timing)
            try:
                precheck_judge(self.url, kind, timing)  # an unreachable judge never holds a slot
                # A resubmission after a busy refusal is a retry: the front of our client queue.
                with kcoral_slot(timing=timing, lease_seconds=lease_seconds, retry=retry, kind=kind, cancelled=cancelled,
                                 on_queued=control.queued if control is not None and not retry else None), \
                        Client(self.url, headers=KCORAL_HEADERS) as client:
                    if cancelled is not None and cancelled.is_set():
                        raise RequestCancelled()  # withdrawn as the slot came free: still nothing sent
                    health = check_judge(client)
                    timing['request_sent'] = time.time()
                    failed, told = 0, UNANSWERED_TRIES
                    result = execute_or_busy(client, p, timeout_seconds=timeout, timing=timing)
                break
            except (TransportError, EvaluationInfrastructureError) as error:  # TransportError: from the health check
                error.client_timing = attempts
                lost = isinstance(error, TransportError) or str(error) == JUDGE_DISCONNECTED
                if lost:
                    # No answer came (the judge or our tunnel dropped it, or the judge is silent): the time is the judge's.
                    since = timing.get('slot_acquired', timing.get('judge_silent_since', time.time()))
                    episode_clock.exclude('judge_busy', time.time() - since)
                    timing['connection_lost'] = str(error)[:200]
                    if sum('request_sent' in attempt for attempt in attempts if 'connection_lost' in attempt) > 1:
                        raise
                elif str(error) != JUDGE_BUSY:
                    raise
                else:  # nothing ran
                    timing['refused_busy'] = True
                    episode_clock.exclude('judge_busy', time.time() - timing.get('slot_acquired', time.time()))
                failed += lost
                while True:
                    if time.monotonic() > deadline:
                        raise
                    if failed >= told and control is not None:
                        control.send({'state': 'unanswered', 'tries': failed})
                        told = 2 * failed
                    paused = time.time()
                    try:
                        if cancelled is None:
                            time.sleep(RETRY_SECONDS)
                        elif cancelled.wait(RETRY_SECONDS):
                            stopped = RequestCancelled()  # withdrawn before the resubmission
                            stopped.client_timing = attempts
                            raise stopped from None
                        ready = not lost or judge_ready(self.url)
                    finally:
                        episode_clock.exclude('judge_busy', time.time() - paused)
                    episode_clock.check_cap()
                    if ready:
                        if told > UNANSWERED_TRIES and control is not None:
                            control.send({'state': 'answers'})
                        failed, told = 0, UNANSWERED_TRIES
                        break
                    failed += 1
                retry = retry or 'slot_acquired' in timing
            except Exception as error:  # any other judge error (e.g. a KCoralError other than 503)
                error.client_timing = attempts
                raise
        if len(attempts) > 1:
            timing['connections_lost'] = [attempt for attempt in attempts if 'connection_lost' in attempt]
        episode_clock.exclude('judge_queue', episode_clock.service_waits(result))
        service = asdict(result)
        results = service.pop('results', None) or {}
        service.update(health_instance=health.get('instance_id'), client_timing=timing)
        return rendered_outcome(results, service), service


def rendered_outcome(results, service):
    """The request's outcome: the 'run' result with what the cpu_only rendering after it returned
    (remote_runner.render_profile, compare_case). When kcoral stopped that rendering itself (it saw a CUDA call, or could
    not watch for one), the capture stands without its text form: the request completed, and `service`
    keeps the error as render_error. Any other failure, such as a GPU error found while the lease was
    given up, stays the request's."""
    outcome, error = results.get('run', {}), service.get('error')
    if ('run' in results and service.get('status') == 'FAILED' and isinstance(error, dict)
            and error.get('instruction_op') == 'run' and error.get('kind') in ('gpu_access', 'unavailable')):
        service.update(status='COMPLETED', error=None, render_error=error)
    rendered = results.get('rendered')
    return {**outcome, **rendered} if isinstance(outcome, dict) and isinstance(rendered, dict) else outcome


class RequestControl:
    """One channel request's control from the sandbox's RPC (enroot_environment): `cancelled` is set when
    the tool that sent it was stopped (its withdrawal), and queued(position) sends its place in our client
    queue back to the waiting tool, as execute does when the judge does not answer (send). Both are called from the
    request's thread; `report` must be safe to call from any thread."""

    def __init__(self, report=None):
        import threading
        self.cancelled = threading.Event()
        self.report = report

    def queued(self, position):
        self.send({'state': 'queued', 'position': position})

    def send(self, status):
        if self.report is not None:
            try:
                self.report(status)
            except Exception:  # a report is a courtesy: never the request's failure
                pass


def _withdrawn():
    control = CONTROL.get()
    return control is not None and control.cancelled.is_set()


def may_have_run(error):
    """Whether a request without a result (its error) was sent in one of its attempts and not refused as busy: whether
    the judge ran it is not known then."""
    return any('request_sent' in attempt and 'refused_busy' not in attempt
               for attempt in getattr(error, 'client_timing', None) or ())


# What a profiler or sanitizer itself prints around an application that ended at once.
TOOL_LINES = re.compile(r'==ERROR== The application returned an error code \(\d+\)\.|==PROF== (?:Connected to|Disconnected from) '
                        r'process \d+(?: \(/[\w./+-]+\))?|==WARNING== No kernels were profiled\.|========= COMPUTE-SANITIZER|'
                        r'========= ERROR SUMMARY: 0 errors|========= Error: Target application returned an error')
MISSING_FILE = re.compile(r"\S*python3?(?:\.\d+)?: can't open file '(/workspace/[^'\s]+)': \[Errno 2\] No such file or directory|"
                          r'\S*sh: (?:line \d+: )?(/workspace/[^:\s]+): No such file or directory')
MISSING_FILE_RUN = ('{tool}: {path} does not exist on the GPU machine, which has no /workspace, and the command printed '
                    'nothing else. The run was not counted.')


def missing_file(tool, outcome, report, files):
    """The /workspace file whose absence is all that a tool's run shows, else None: a run that returned anything else is
    counted, so that no result comes without a count."""
    if tool == 'kcoral_python' or report is not None or files or not isinstance(outcome, dict):
        return None
    if outcome.get('timed_out') or not outcome.get('returncode') or outcome.get('missing'):
        return None
    text = '\n'.join(str(outcome.get(key) or '') for key in ('stdout', 'log')) + '\n' + STAGE_NOTES.sub('', outcome.get('stderr') or '')
    paths = []
    for line in filter(None, map(str.strip, text.splitlines())):
        found = MISSING_FILE.fullmatch(line)
        if found:
            paths.append(found[1] or found[2])
        elif not TOOL_LINES.fullmatch(line):
            return None
    return paths[0] if len(paths) == 1 else None


# ncu's options that choose which launches it profiles.
LAUNCH_CHOICE = re.compile(r'(--launch-count|--launch-skip|--launch-skip-before-match|--kernel-name|--kernel-id|'
                           r'--range-filter|-c|-s|-k)(=.*)?|-[cs]\d+')
NOTHING_PROFILED = '{tool}: ncu profiled no launch. The command chooses which launches it profiles: {options}'


OWN_ERRORS = '{tool}: ncu\'s own error: {errors}'
APPLICATION_ERROR = 'The application returned an error code'


def own_errors(tool, text):
    """OWN_ERRORS: the first ==ERROR== lines of an ncu without a report, else ''. Scripts keep the last lines of the output,
    which named no cause (four commands of an MXFP8 run). That the application failed is not ncu's own error."""
    found = re.findall(r'^==ERROR== +(\S.*?)\s*$', text, re.M) if tool == 'kcoral_ncu' else []
    found = [line[:300] for line in dict.fromkeys(found) if not line.startswith(APPLICATION_ERROR)]
    return OWN_ERRORS.format(tool=tool, errors=' / '.join(found[:3])) if found else ''


def nothing_profiled(tool, request, text):
    """NOTHING_PROFILED for an ncu that found no launch among those its options choose, else ''."""
    if tool != 'kcoral_ncu' or 'No kernels were profiled' not in text:
        return ''
    arguments, chosen = request.get('ncu_args') or [], []
    for i, argument in enumerate(arguments):
        found = LAUNCH_CHOICE.fullmatch(argument)
        if found:
            alone = found[1] is None or found[2]
            chosen.append(argument if alone else shlex.join(arguments[i:i + 2]))
    return NOTHING_PROFILED.format(tool=tool, options=' '.join(chosen)) if chosen else ''


def device_unavailable(outcome):
    """Whether the GPU did not initialise before the request's code ran (remote_runner.device_failure)."""
    return isinstance(outcome, dict) and outcome.get('step') == DEVICE_UNAVAILABLE


class RunnerEnvironment:
    """The episode's sandbox, with whole-command GPU runs of the runner sent to GpuRunner."""

    gpu_tools = True  # the episode has the GPU tools (core.TIMEOUT_NOTE_GPU_TOOLS)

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
        if getattr(self._environment, 'gpu_channel', False):
            # The sandbox serves the GPU tools' requests from inside any command (gpu_channel.py):
            # pipes, scripts, loops and background jobs all reach the GPU, one request at a time.
            self._intercepted = False
            return await self._environment.run(command, gpu=self.runner.serve)
        # Without the channel (an older worker): a GPU tool reaches the GPU only as the command's
        # last command, which the controller takes over.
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


def archive_kernel(archive):
    """The text of the workspace's kernel.py in a request's inputs archive, or None."""
    try:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            member = next((m for m in tar.getmembers() if m.isfile() and m.name.rsplit('/', 1)[-1] == 'kernel.py'), None)
            return tar.extractfile(member).read().decode(errors='replace') if member else None
    except Exception:  # an unreadable archive: no hint
        return None


def with_name_hint(text, output, source):
    """text with api_hints' line for output's failure inserted after its first line (the runs header)."""
    if isinstance(source, bytes):
        source = source.decode(errors='replace')
    found = api_hints.hint(output, source) if source else ''
    if not found:
        return text
    head, _, rest = text.partition('\n')
    return f'{head}\n{found}\n{rest}' if rest else f'{head}\n{found}'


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
