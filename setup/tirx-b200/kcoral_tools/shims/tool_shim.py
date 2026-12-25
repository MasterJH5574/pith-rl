"""Workspace side of the GPU tools: the tirx-harness kcoral CLIs (evolution/remote), whose requests
the controller sends to the GPU machine.

Each tool keeps the harness CLI, except that the server is implicit (no --remote). Parsing, checks
and input packing are the harness's own code. Run as the last command of a run_command, the
controller runs the request on the GPU and returns its output; anywhere else (piped into another
command, redirected, inside a script) this only checks the arguments and prints the command to run.
`--prepare-request` is the controller's mode: it writes the parsed request and the packed inputs
under .tirx/request/ for the controller to send. For kcoral_ncu and kcoral_nsys it first applies a
profiler's own command line given after '--' (`-- ncu OPTIONS APP`) as capture options, matches a
plain `-k NAME` as a kernel-name prefix, reads other forms of ncu's options (ncu_options), and sends
run_kernel.py's FILE when the application is run_kernel.py. A script given to
kcoral_compute_sanitizer without `python` runs with it. A Python interpreter named first after
kcoral_python's '--' is left out (the arguments after '--' are Python's own), and a profiled
run_kernel.py given by another path ending in .tirx/run_kernel.py or tk/run_kernel.py runs as
/workspace/.tirx/run_kernel.py. A sent file named by its
absolute path here is given by its path there (use_sent_paths). Before a request goes to the GPU,
gpu_precheck.py answers here one that is certain to fail there.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import posixpath
import re
import shlex
import sys

HERE = Path(__file__).resolve().parent
# The seeded tools keep evolution/ beside this file; the repository keeps it one level up.
sys.path[:0] = [str(HERE)] + ([str(HERE.parent)] if not (HERE / 'evolution').is_dir() else [])
REQUEST = HERE / 'request'
INPUT_LIMIT = 32 * 1024**2
NOTE = ('In this workspace: the server is implicit (no --remote). The tool works from any command, script '
        'or pipeline; GPU runs go one at a time. Each run is '
        'stopped after 90 s on the GPU, or when one of its processes has used 90 s of CPU time (all threads '
        "added), and counts against the episode's GPU runs; ncu, nsys, "
        'compute-sanitizer and iket runs count as two. kcoral_ncu and kcoral_nsys print a short summary '
        'of the report and save its text form beside it, with .txt added; with the application '
        'python /workspace/.tirx/run_kernel.py FILE ..., they profile that kernel\'s launch. Waiting for a GPU, '
        "and the run itself, do not count toward the sandbox's per-command time limit, but they do count toward a "
        '`timeout` you put around the command. A run stopped while it '
        'waits is withdrawn and not counted; one already on the GPU finishes and counts, and the tool prints '
        'where its output is written.')
EXAMPLES = {
    'kcoral_python': '--send /workspace/kernel.py --send /workspace/test.py -- test.py',
    'kcoral_ncu': ('--send /workspace/kernel.py -o /workspace/profile.ncu-rep -f -- '
                   'python /workspace/.tirx/run_kernel.py /workspace/kernel.py --task-case'),
    'kcoral_nsys': ('--send /workspace/kernel.py -o /workspace/profile.nsys-rep -f -- '
                    'python /workspace/.tirx/run_kernel.py /workspace/kernel.py --task-case'),
    'kcoral_compute_sanitizer': ('--send /workspace/kernel.py -- --tool memcheck '
                                 'python /workspace/.tirx/run_kernel.py /workspace/kernel.py --task-case'),
    'kcoral_iket': '--send /workspace/test.py --output-dir /workspace/iket -- profile -- python test.py',
}
WHOLE_COMMAND = ('{tool}: a GPU tool runs on the GPU only as the last command of a run_command, with at most '
                 '2>&1 and | head -n N or | tail -n N after it (not piped into other commands, redirected or '
                 'run from a script). Nothing ran. Run it as:\n  {command}')
PROFILERS = {'kcoral_ncu': 'ncu', 'kcoral_nsys': 'nsys'}
PYTHON = re.compile(r'(\S*/)?python3?(\.\d+)?')  # python, python3, /opt/venv/bin/python, ...
RUN_KERNEL = '/workspace/.tirx/run_kernel.py'
RUN_KERNEL_MISSING = re.compile(r"[/'\"]run_kernel\.py['\"]")  # a missing file of exactly this name
RUN_KERNEL_PATHS = ('.tirx/run_kernel.py', 'tk/run_kernel.py')  # other paths the model gives it by
# A run's limit on the GPU (remote_runner.RUN_SECONDS). The harness's --timeout is the kcoral request's
# limit and never extends it.
RUN_SECONDS = 90
TIMEOUT_HELP = f'accepted, 1-3600 (default: 300); it does not extend a run: each run is stopped after {RUN_SECONDS} s on the GPU'
TIMEOUT_NOTE = '{tool}: --timeout {value} does not extend the run: each run is stopped after ' + f'{RUN_SECONDS} s on the GPU.'
# ncu options that choose which launches to profile: with one of them, the model chose the launches.
NCU_LAUNCH_OPTIONS = ('-c', '--launch-count', '-s', '--launch-skip', '--launch-skip-before-match')
BENCH_DROPPED = ('kcoral_ncu: --bench was dropped from the run_kernel.py application, so ncu profiles its one '
                 'checked launch. With --bench, ncu also replays and profiles every timed launch, which usually '
                 f'runs past the {RUN_SECONDS} s limit. To keep --bench, give ncu a launch count (-c N).')


def module(tool):
    import importlib
    return importlib.import_module(f'evolution.remote.{tool}')


def with_remote(argv):
    """The harness CLI requires --remote; the server here is implicit."""
    return ['--remote', 'implicit', *argv]


def help_text(tool):
    tool_module = module(tool)
    harness_wrapper_args = tool_module.add_wrapper_args

    def wrapper_args(parser):
        # The harness's own options, with --timeout described as it works here.
        harness_wrapper_args(parser)
        for action in parser._actions:
            if '--timeout' in action.option_strings:
                action.help = TIMEOUT_HELP

    out = io.StringIO()
    tool_module.add_wrapper_args = wrapper_args
    try:
        with contextlib.redirect_stdout(out):
            try:
                tool_module.parse_args(['--help'])
            except SystemExit:
                pass
    finally:
        tool_module.add_wrapper_args = harness_wrapper_args
    lines = []
    skip = False
    for line in out.getvalue().splitlines():
        if line.strip().startswith('--remote'):
            skip = True
            continue
        line = line.replace(' --remote REMOTE', '')
        if skip and line.startswith('    ') and not line.lstrip().startswith('-'):
            continue
        skip = False
        lines.append(line)
    example = f'Example:\n  python /workspace/.tirx/{tool}.py {EXAMPLES[tool]}'
    return '\n'.join(lines) + '\n\n' + example + '\n\n' + NOTE


class _Usage(io.TextIOBase):
    """stderr without the implicit --remote in argparse's usage lines."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        return self.stream.write(text.replace(' --remote REMOTE', ''))

    def flush(self):
        self.stream.flush()


def _application_start(tokens):
    """Index of the application in a profiler's own command line (its options come first), or None."""
    for index, token in enumerate(tokens):
        if PYTHON.fullmatch(token) or (token.endswith('.py') and not token.startswith('-')):
            return index
    return None


def profiler_command_line(tool, argv, notes):
    """argv with a profiler's own command line after '--' (`-- ncu OPTIONS APP ...`) applied: its
    options move before '--', except the report path, which the tool's own -o names."""
    if tool not in PROFILERS or '--' not in argv:
        return argv
    boundary = argv.index('--')
    application = argv[boundary + 1:]
    if application and posixpath.basename(application[0]) == PROFILERS[tool]:
        inner = application[1:]
    elif application and application[0].startswith('-') and application[0] != '--':
        inner = application  # the profiler's options right after '--', without its name
    else:
        return argv
    if tool == 'kcoral_nsys' and inner[:1] == ['profile']:
        inner = inner[1:]
    start = _application_start(inner)
    if start is None and inner is application:
        return argv  # options and an application ncu or nsys itself tells apart, as before
    if start is None:
        sys.exit(f'{tool}: put {PROFILERS[tool]} options before \'--\' and the application after it, e.g.\n'
                 f'  python /workspace/.tirx/{tool}.py {EXAMPLES[tool]}')
    if '--' in inner[:start]:  # `OPTIONS -- APPLICATION`: the '--' ends the profiler's options
        end, start = start, inner.index('--') + 1
        while inner[start].startswith('-') and '--' in inner[start:end]:  # `OPTIONS -- OPTIONS -- APPLICATION`
            start = inner.index('--', start) + 1
    options, skip = [], False
    managed = {'-o', '--export', '--output', '-f', '--force-overwrite'}
    for token in inner[:start]:
        if token == '--':
            continue
        if skip:
            skip = False
            continue
        name = token.split('=', 1)[0]
        if name in managed:
            # Every -o takes a value, and so does nsys's -f/--force-overwrite; ncu's -f does not.
            takes = name in ('-o', '--export', '--output') or tool == 'kcoral_nsys'
            skip = takes and '=' not in token
            continue
        options.append(token)
    if options:
        notes.append(f'{tool}: the {PROFILERS[tool]} options after \'--\' were applied: {shlex.join(options)}')
    return [*argv[:boundary], *options, '--', *inner[start:]]


METRIC = re.compile(r'(\w+:)?[a-z][a-z0-9]*__[\w.*]+')  # ncu's unit__name.rollup


def _options_end(tool, arguments):
    """Where the tool's own options end in `arguments`, or None when the pre-check refuses or cannot place one."""
    import gpu_precheck
    try:
        return gpu_precheck.check_options(tool, arguments)
    except Exception:
        return None


def ncu_options(argv, notes):
    """kcoral_ncu's argv with the forms of an ncu option that can mean one thing only written as ncu takes them:
    metrics given with -e (a name with a dot or * is no variable's), with -m or by several --metrics as one --metrics
    list, `-s NAME` as `--section NAME`, and ncu options after run_kernel.py's arguments and a second '--',
    which run_kernel.py does not take, before the first one."""
    if '--' not in argv:
        return argv
    boundary = argv.index('--')
    given, application = argv[:boundary], argv[boundary + 1:]
    if '--' in application and any(posixpath.basename(token) == 'run_kernel.py' for token in application[:2]):
        end = application.index('--')
        trailing = application[end + 1:]
        if trailing and _options_end('kcoral_ncu', trailing) == len(trailing):
            notes.append(f"kcoral_ncu: the ncu options after the application were applied: {shlex.join(trailing)}. "
                         "Put them before '--'.")
            given, application = [*given, *trailing], application[:end]
    out, metrics, forms, sections, at = [], [], [], [], None
    tokens = iter(given)
    for token in tokens:
        name, equals, value = token.partition('=')
        if name not in ('-e', '--env', '-m', '--metrics', '-s'):
            out.append(token)
            continue
        if not equals:
            value = next(tokens, None)
            if value is None:
                out.append(token)
                continue
        listed = value.split(',')
        if name == '--metrics' or name == '-m' and all(map(METRIC.fullmatch, listed)) or name in ('-e', '--env') and all(
                METRIC.fullmatch(metric) and re.search('[.*]', metric) for metric in listed):
            at = len(out) if at is None else at
            metrics.append(value)
            forms.append(name)
        elif name == '-s' and re.fullmatch(r'[A-Z]\w*', value):
            out += ['--section', value]
            sections.append(value)
        else:
            out += [token] if equals else [token, value]
    if metrics:
        out[at:at] = ['--metrics', ','.join(metrics)]
    if '-e' in forms or '--env' in forms:
        notes.append('kcoral_ncu: the metrics given with -e were passed as --metrics NAME,NAME; -e sets an environment '
                     'variable.')
    elif '-m' in forms:
        notes.append('kcoral_ncu: the metrics given with -m were passed as --metrics NAME,NAME; ncu has no -m.')
    elif len(forms) > 1:
        notes.append('kcoral_ncu: the --metrics options were joined into one, --metrics NAME,NAME; ncu takes it once.')
    if sections:
        notes.append(f"kcoral_ncu: -s was read as --section for {', '.join(sections)}; ncu's -s is --launch-skip.")
    return [*out, '--', *application]


def sanitizer_python(arguments, notes):
    """compute-sanitizer's arguments with `python` before a script given as the application itself, which the
    sanitizer cannot start ("Error launching target app.")."""
    end = _options_end('kcoral_compute_sanitizer', arguments)
    if end is None or end >= len(arguments) or not arguments[end].endswith('.py'):
        return arguments
    notes.append(f'kcoral_compute_sanitizer: the application was run as `python {arguments[end]}`.')
    return [*arguments[:end], 'python', *arguments[end:]]


def kernel_name_prefix(ncu_args, notes):
    """A plain `-k NAME` (or --kernel-name NAME) as a prefix match of kernel names (regex:^NAME)."""
    out, rewrite = [], False
    for token in ncu_args:
        if rewrite:
            rewrite = False
            if not re.match(r'(regex|mangled|demangled):', token):
                notes.append(f'kcoral_ncu: -k {token} matches kernels whose name starts with {token}')
                token = 'regex:^' + re.escape(token)
            out.append(token)
            continue
        if token in ('-k', '--kernel-name'):
            rewrite = True
        elif token.startswith('--kernel-name=') and not re.match(r'--kernel-name=(regex|mangled|demangled):', token):
            name = token.split('=', 1)[1]
            notes.append(f'kcoral_ncu: -k {name} matches kernels whose name starts with {name}')
            token = '--kernel-name=regex:^' + re.escape(name)
        out.append(token)
    return out


def without_bench(application, ncu_args, notes):
    """A profiled run_kernel.py application without --bench (and its --reps N) when ncu was given no
    launch selection: ncu then profiles the checked launch, as run_kernel.py --profile does, instead
    of replaying every timed launch (in the 128K rollouts of 2026-12, 70 of the 74 such captures that
    reached the profiler ran into the run's limit and returned no report)."""
    tokens = list(application)
    start = 1 if tokens[:1] and PYTHON.fullmatch(tokens[0]) else 0
    if len(tokens) <= start or posixpath.basename(tokens[start]) != 'run_kernel.py' or '--bench' not in tokens:
        return application
    if any(token in NCU_LAUNCH_OPTIONS or token.split('=', 1)[0] in NCU_LAUNCH_OPTIONS
           or re.fullmatch(r'-[cs]\d+', token) for token in ncu_args):
        return application
    if any(token == '--bench' and re.fullmatch(r'-?\d+(\.\d+)?', after) for token, after in zip(tokens, tokens[1:])):
        return application  # run_kernel.py refuses the number and says that it was --bench's
    kept, skip = tokens[:start + 1], False
    for token in tokens[start + 1:]:
        if skip:
            skip = False
        elif token == '--bench' or token.startswith('--reps='):
            pass
        elif token == '--reps':
            skip = True
        else:
            kept.append(token)
    notes.append(BENCH_DROPPED)
    return kept


RUN_KERNEL_VALUED = {'--entry', '--set', '--inputs', '--fill', '--raw', '--show', '--expect', '--atol', '--rtol',
                     '--save', '--save-only', '--reps', '--ctas'}


def python_arguments(argv, notes):
    """kcoral_python's argv with a Python interpreter named first after '--' left out: the arguments
    after '--' are Python's own, so `-- python3 test.py` runs test.py."""
    if '--' not in argv:
        return argv
    boundary = argv.index('--')
    after = argv[boundary + 1:]
    if len(after) < 2 or not PYTHON.fullmatch(after[0]):
        return argv
    notes.append(f"kcoral_python: the arguments after '--' are Python's own: {after[0]} is left out and "
                 f'they run as `python {shlex.join(after[1:])}`')
    return [*argv[:boundary + 1], *after[1:]]


def _python_at(tokens):
    """Index of the first Python interpreter followed by something to run, or None."""
    for index, token in enumerate(tokens[:-1]):
        if PYTHON.fullmatch(token):
            return index
    return None


def application_start(tool, arguments):
    """Index in a sanitizer's or IKET's arguments where a Python application starts, or None."""
    if tool == 'kcoral_iket':
        if '--' not in arguments:
            return None
        start = arguments.index('--') + 1
        return start if start < len(arguments) - 1 and PYTHON.fullmatch(arguments[start]) else None
    return _python_at(arguments)


def trusted_run_kernel(tool, arguments, notes):
    """The sanitizer's or IKET's arguments with a run_kernel.py path ending in .tirx/run_kernel.py or
    tk/run_kernel.py given as /workspace/.tirx/run_kernel.py, which the GPU machine runs as its own."""
    start = application_start(tool, arguments)
    if start is None:
        return arguments
    path = arguments[start + 1]
    if path == RUN_KERNEL or not any(path == end or path.endswith('/' + end) for end in RUN_KERNEL_PATHS):
        return arguments
    notes.append(f'{tool}: {path} runs as {RUN_KERNEL}')
    return [*arguments[:start + 1], RUN_KERNEL, *arguments[start + 2:]]


def run_kernel_application(tool, request):
    """The profiled application when it is run_kernel.py (python run_kernel.py FILE ...), else None."""
    if tool in PROFILERS:
        return request['application']
    if tool in ('kcoral_compute_sanitizer', 'kcoral_iket'):
        start = application_start(tool, request['arguments'])
        if start is not None and request['arguments'][start + 1] == RUN_KERNEL:
            return request['arguments'][start:]
    return None


def run_kernel_inputs(application):
    """The local files run_kernel.py reads (FILE, --inputs) when it is the profiled application."""
    tokens = list(application)
    if tokens[:1] and PYTHON.fullmatch(tokens[0]):
        tokens = tokens[1:]
    if not tokens or posixpath.basename(tokens[0]) != 'run_kernel.py':
        return []
    found, expect, positional = [], None, False
    for token in tokens[1:]:
        if expect is not None:
            if expect == '--inputs':
                found.append(token)
            expect = None
        elif token in RUN_KERNEL_VALUED:
            expect = token
        elif token.startswith('--inputs='):
            found.append(token.split('=', 1)[1])
        elif not token.startswith('-') and not positional:
            found.append(token)
            positional = True
    return [Path(path) for path in found if Path(path).is_file()]


def _absolute(path, cwd):
    return posixpath.normpath(posixpath.join(cwd, str(path)))


def valueless_environment(argv):
    """The first `-e NAME` without a value among argv's options as the harness parses them (also `-fe NAME`), or None."""
    import argparse
    from evolution.remote.kcoral_tool import add_wrapper_args
    parser = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    add_wrapper_args(parser)
    parser.add_argument('-f', action='store_true')
    args, _ = parser.parse_known_args(with_remote(argv[:argv.index('--')] if '--' in argv else argv))
    return next((entry for entry in args.env if '=' not in entry), None)


def request_for(tool, argv, cwd, own_environment=True):
    """(request, --send paths, notes) of a tool's command line run in directory `cwd`: parsed as the
    harness does, with its checks. Without own_environment (the controller) `-e NAME` must carry its value: this
    process's environment is not the workspace's. The controller rebuilds every request this way from the argv and
    directory the tool sent, so a request is never more than this command line allows. Argument
    errors exit (SystemExit) as argparse does."""
    notes = []
    if tool == 'kcoral_python':
        argv = python_arguments(argv, notes)
    argv = profiler_command_line(tool, argv, notes)
    if tool == 'kcoral_ncu':
        argv = ncu_options(argv, notes)
    bare = None if own_environment else valueless_environment(argv)  # after the options were moved
    if bare is not None:
        sys.exit(f'{tool}: -e {bare}: give the variable as NAME=VALUE')
    parsed = module(tool).parse_args(with_remote(argv))
    request = {'tool': tool}
    if tool == 'kcoral_python':
        args, arguments = parsed
        request['arguments'] = arguments
    elif tool in PROFILERS:
        args, profiler_args, application = parsed
        output = _absolute(args.export if tool == 'kcoral_ncu' else args.output, cwd)
        if tool == 'kcoral_ncu':
            request.update(ncu_args=kernel_name_prefix(profiler_args, notes))
            application = without_bench(application, request['ncu_args'], notes)
        else:
            request.update(nsys_args=profiler_args)
        request.update(application=application, export=output, force_overwrite=args.force_overwrite)
    elif tool == 'kcoral_compute_sanitizer':
        args, forwarded = parsed
        forwarded = trusted_run_kernel(tool, sanitizer_python(forwarded, notes), notes)
        request.update(arguments=forwarded, fetch=args.fetch, force_overwrite=args.force_overwrite,
                       output_dir=_absolute(args.output_dir, cwd) if args.output_dir else None)
    else:  # kcoral_iket
        args, forwarded = parsed
        forwarded = trusted_run_kernel(tool, forwarded, notes)
        request.update(arguments=forwarded, output_dir=_absolute(args.output_dir, cwd),
                       force_overwrite=args.force_overwrite)
    wrapper = argv[:argv.index('--')] if '--' in argv else argv
    if args.timeout > RUN_SECONDS and any(token.split('=', 1)[0] == '--timeout' for token in wrapper):
        notes.append(TIMEOUT_NOTE.format(tool=tool, value=args.timeout))
    request.update(env=args.env, timeout=args.timeout, notes=notes)
    return request, list(args.send), notes


def archive_names(archive):
    """The names of the files in an inputs archive."""
    import tarfile
    if not archive:
        return set()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        return {posixpath.normpath(member.name) for member in tar if member.isfile()}


def sent_as(path, send, names, cwd):
    """The archive name of the sent file with this absolute path, or None: a file is sent under its
    own name, a directory's files under their paths in it (pack_inputs)."""
    path = posixpath.normpath(path)
    for sent in (_absolute(item, cwd) for item in send):
        name = posixpath.basename(sent) if path == sent else posixpath.relpath(path, sent)
        if (path == sent or path.startswith(sent + '/')) and name in names:
            return name
    return None


def use_sent_paths(tool, request, send, names, cwd):
    """Gives a sent file that the request's command names by its absolute path here (an argument, or --option=PATH)
    by its path on the GPU machine, which has no /workspace; and notes it. `names`: the inputs archive's. The shim
    does this for its checks and the controller for the run. run_kernel.py's arguments are mapped there."""
    key = 'application' if tool in PROFILERS else 'arguments'
    if any(posixpath.basename(token) == 'run_kernel.py' for token in request[key]):
        return
    out = []
    for token in request[key]:
        option, equals, path = token.rpartition('=') if token.startswith('--') else ('', '', token)
        name = sent_as(path, send, names, cwd) if path.startswith('/') else None
        if name is not None:
            note = f'{tool}: {path} was sent and is /work/{name} on the GPU machine; the command uses that path'
            if note not in request['notes']:
                request['notes'].append(note)
            token = f'{option}{equals}/work/{name}'
        out.append(token)
    request[key] = out


def resolved_environment(argv):
    """argv with each wrapper `-e NAME` (copy the local value) written as NAME=VALUE, from this
    sandbox's environment: the controller never reads its own environment for a request."""
    out, boundary = [], argv.index('--') if '--' in argv else len(argv)
    expect = False
    for index, token in enumerate(argv):
        if index >= boundary:
            out.append(token)
        elif expect:
            expect = False
            out.append(token if '=' in token or token not in os.environ else f'{token}={os.environ[token]}')
        elif token in ('-e', '--env'):
            expect = True
            out.append(token)
        elif token.startswith('--env=') and '=' not in token[len('--env='):]:
            name = token[len('--env='):]
            out.append(f'--env={name}={os.environ[name]}' if name in os.environ else token)
        elif token.startswith('-e') and not token.startswith('--') and len(token) > 2 and '=' not in token:
            name = token[2:]
            out.append(f'-e{name}={os.environ[name]}' if name in os.environ else token)
        else:
            out.append(token)
    return out


def pack(tool, request, send):
    """The inputs archive: the --send paths and, for a profiled run_kernel.py, its FILE and --inputs."""
    from evolution.remote.kcoral_tool import pack_inputs
    send = [Path(path) for path in send]
    application = run_kernel_application(tool, request)
    if application is not None:  # run_kernel.py's FILE and --inputs travel with it, as for a run
        sent = {path.resolve() for path in send if path.exists()}
        names = {path.name for path in send}
        for path in run_kernel_inputs(application):
            if path.resolve() not in sent and path.name not in names:
                send.append(path)
                names.add(path.name)
    try:
        archive = pack_inputs(send)
    except ValueError as error:
        sys.exit(f'{tool}: ValueError: {error}')
    if len(archive) > INPUT_LIMIT:
        sys.exit(f'{tool}: the --send inputs take {len(archive) / 1024**2:.1f} MiB; the limit is '
                 f'{INPUT_LIMIT // 1024**2} MiB')
    return archive


def sent_paths(tool, request, send):
    """{archive name: workspace path} of the packed inputs (as pack_inputs names them)."""
    send = [Path(path) for path in send]
    application = run_kernel_application(tool, request)
    if application is not None:
        names = {path.name for path in send}
        send += [path for path in run_kernel_inputs(application) if path.name not in names]
    found = {}
    for path in send:
        if path.is_dir():
            for entry in sorted(path.rglob('*')):
                if entry.is_file() and '__pycache__' not in entry.parts:
                    found[entry.relative_to(path).as_posix()] = str(entry.absolute())
        elif path.is_file():
            found[path.name] = str(path.absolute())
    return found


def refusal(tool, request, send, archive):
    """The text and exit code of a request certain to fail on the GPU (gpu_precheck.py), or None."""
    try:
        import gpu_precheck
        local = sent_paths(tool, request, send)
        refused = gpu_precheck.check(tool, request, archive, local=local, cwd=os.getcwd())
    except Exception:  # the check itself failed: the request goes to the GPU as before
        return None
    if refused is None:
        return None
    text, code = refused.args
    lines = [*request.get('notes', []), text]
    if 'No such file or directory' in text and tool == 'kcoral_python' and RUN_KERNEL_MISSING.search(text):
        # Without the line about --send: a SwiGLU episode went on wrapping it in kcoral_python.
        lines.append(f'{tool}: do not run run_kernel.py with {tool}. Run it directly: python {RUN_KERNEL} FILE ... '
                     '(it sends the kernel to the GPU itself).')
    elif 'No such file or directory' in text and gpu_precheck.RUN_KERNEL in text:
        lines.append(gpu_precheck.RUN_KERNEL_IN_SCRIPT.format(tool=tool))
    elif 'No such file or directory' in text:
        names = ', '.join(sorted(local)) if local else None
        lines.append(f'{tool}: the files sent with --send are in /work, the directory the command runs in, under '
                     f'their own names: {names}' if names else f'{tool}: no files were sent with --send')
    elif text.startswith('ModuleNotFoundError'):
        lines.append(f'{tool}: a module in the workspace reaches the GPU only when it is sent with --send')
    lines.append(f'{tool}: {gpu_precheck.NOT_RUN}')
    return '\n'.join(lines), code


def check_output(tool, request):
    """The local checks of the report path (as the harness CLI makes them)."""
    if tool in PROFILERS:
        output = Path(request['export'])
        if output.is_dir():
            sys.exit(f'{tool}: ValueError: -o must name a local file, not a directory: {output}')
        if os.path.lexists(output) and not request['force_overwrite']:
            sys.exit(f'{tool}: ValueError: output already exists (use -f to replace): {output}')


def prepare(tool, argv):
    """Parse as the harness does, apply its local checks, pack the inputs; write the request (the
    controller's whole-command path)."""
    request, send, _ = request_for(tool, argv, os.getcwd())
    check_output(tool, request)
    archive = pack(tool, request, send)
    use_sent_paths(tool, request, send, archive_names(archive), os.getcwd())
    refused = refusal(tool, request, send, archive)
    if refused is not None:
        print(refused[0], file=sys.stderr)
        return refused[1]
    REQUEST.mkdir(exist_ok=True)
    (REQUEST / 'inputs.tar').write_bytes(archive)
    (REQUEST / 'request.json').write_text(json.dumps(request))
    print('request prepared')
    return 0


def main(tool):
    argv = sys.argv[1:]
    sys.stderr = _Usage(sys.stderr)
    try:
        if argv[:1] == ['--prepare-request']:
            return prepare(tool, argv[1:])
        if '-h' in argv or '--help' in argv:
            print(help_text(tool))
            return 0
        argv = resolved_environment(argv)
        request, send, _ = request_for(tool, argv, os.getcwd())  # the harness's own argument errors
        check_output(tool, request)
        archive = pack(tool, request, send)
        use_sent_paths(tool, request, send, archive_names(archive), os.getcwd())
        refused = refusal(tool, request, send, archive)
        if refused is not None:
            print(refused[0], file=sys.stderr)
            return refused[1]
        if request.get('task_case'):  # the controller parses argv again
            at = max(i for i, token in enumerate(argv) if posixpath.basename(token) == 'run_kernel.py')
            argv = [*argv[:at + 1], '--task-case', *argv[at + 1:]]
    except SystemExit as error:
        if error.code == 2:  # an argument error: show a command that works
            print(f'Example:\n  python /workspace/.tirx/{tool}.py {EXAMPLES[tool]}', file=sys.stderr)
        raise
    import gpu_channel
    try:
        return gpu_channel.run({'tool': tool, 'argv': argv, 'cwd': os.getcwd()}, archive)
    except gpu_channel.Unavailable:
        pass
    where = os.getcwd()
    command = ('' if where == '/workspace' else f'cd {shlex.quote(where)} && ') + \
        f'python /workspace/.tirx/{tool}.py {shlex.join(argv)}'
    print(WHOLE_COMMAND.format(tool=tool, command=command), file=sys.stderr)
    return 2
