"""The workspace's check of a GPU tool request before it goes to the GPU (tool_shim.py).

A request certain to fail on the GPU machine is answered here, in the sandbox, with the error the
GPU would print, and nothing goes to the GPU: a script that was not sent, a Python syntax error, an
import of a workspace module that was not sent, a shell script that was not sent or that runs a
workspace file, a profiler or sanitizer option that does not exist, an ncu --launch-skip past the
only launch, and a profiled run_kernel.py whose arguments its own check (run_kernel.py --check-args) refuses.
A check refuses only what is certain to fail there. Anything it cannot decide (an absolute path
outside the workspace, a module the GPU machine may have, a Python version other than the GPU's)
goes to the GPU.

What the GPU machine runs (remote_runner.py): the sent files under their archive names in /work,
the command's directory; `python X` with the GPU's Python, kcoral_python's script through
tool_launcher.py (runpy.run_path), whose sys.path starts with the script's directory. /workspace
does not exist there.
"""
import ast
import importlib.machinery
import importlib.util
import io
import posixpath
import re
import shlex
import subprocess
import sys
import tarfile
import traceback
import warnings
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPU_PYTHON = (3, 12)  # the GPU machine's Python: syntax and imports are checked only by the same version
WORK = '/work'
NOT_RUN = 'checked before the GPU run: nothing ran on the GPU and the run was not counted.'
# Absolute paths with nothing there when the GPU run starts: no /workspace on the GPU machine, and its
# /tmp is the run's own new directory.
ABSENT = ('/workspace', '/tmp')
PYTHON = re.compile(r'(\S*/)?python3?(\.\d+)?')
# After the error of a first word such as `timeout` of a command line, which names a file: '/work/timeout'.
COMMAND_AS_SCRIPT = ("\nkcoral_python: the arguments after '--' are Python's own, so {word} was taken as the file name of a "
                     'Python script, not as a command')
# tool_launcher.py's interpreter options that need no handling (its IGNORED), and -u.
IGNORED = {'-B', '-s', '-E', '-q', '-d', '-v', '-b', '-bb', '-R', '-P', '-u'}
RUN_KERNEL = '/workspace/.tirx/run_kernel.py'
RUN_KERNEL_SECONDS = 90
RUN_KERNEL_IN_SCRIPT = ('{tool}: the GPU machine has no /workspace. {tool} runs ' + RUN_KERNEL + ' there only as the command '
                        f'after the options itself (python {RUN_KERNEL} FILE ...), not from a script.')
SHELL = re.compile(r'(/usr)?(/bin/)?(ba|da)?sh')
# Commands of a shell script that make no directory and print nothing of their own (check_shell), and those that only
# pass on what they are piped.
SHELL_PLAIN = {'set', 'export', 'cd', 'echo', 'true', ':', 'exit'}
SHELL_FILTERS = {'tail', 'head', 'grep'}
LAUNCH_SKIP = ('--launch-skip', '--launch-skip-before-match', '-s')
ONE_LAUNCH = ('{given} skips every launch: run_kernel.py without --bench launches the kernel once, so ncu would '
              'profile nothing.')
# In run_kernel.py's own check (its TAKES_TASK_CASE): the launch takes the task case.
TAKES_TASK_CASE = 'run_kernel: this run takes --task-case'
# run_kernel.py's arguments the GPU machine drops or sets itself for a profiled run (remote_runner.py
# _run_kernel_application): with their values, and alone.
RUN_KERNEL_DROPPED = {'--save', '--stage', '--out', '--compiled'}
RUN_KERNEL_FLAGS_DROPPED = {'--profile', '--profiled', '--wait-go', '--cpu', '--check-args'}

# The options of the GPU machine's Nsight Compute 2026.3.1 and Compute Sanitizer 2026.3.0 (their
# --help, the same versions as in this image): name -> whether it takes a value.
NCU_VALUED = (
    '--app-replay-buffer --app-replay-match --app-replay-mode --apply-rules --cache-control --call-stack-type '
    '--check-exit-code --chips --clock-control --communicator --communicator-shmem-num-peers '
    '--communicator-tcp-hostname --communicator-tcp-num-peers --communicator-tcp-port --config-file '
    '--config-file-path --devices --export --filter-mode --graph-profiling --hostname --import --import-sass '
    '--import-source --injection-path-32 --injection-path-64 --kernel-id --kernel-name --kernel-name-base --kill '
    '--launch-count --launch-skip --launch-skip-before-match --lockstep-nvtx-exclude --lockstep-nvtx-include '
    '--log-file --max-connections --metric-distribution-groups --metrics --mode --mps --mps-num-clients '
    '--mps-timeout --native-exclude --native-include --nvtx-exclude --nvtx-include --nvtx-push-pop-scope --page '
    '--pipeline-boost-state --pm-sampling-buffer-size --pm-sampling-interval --pm-sampling-max-passes --port '
    '--preload-library --print-details --print-kernel-base --print-metric-instances --print-metric-name '
    '--print-nvtx-rename --print-source --print-summary --print-units --process-id --profile-from-start '
    '--python-exclude --python-include --query-metrics-collection --query-metrics-mode --range-filter '
    '--range-replay-options --rename-kernels --rename-kernels-export --rename-kernels-path --replay-mode '
    '--resolve-source-file --rule --section --section-folder --section-folder-recursive --set --source-folders '
    '--target-processes --target-processes-filter --warp-samples-per-interval --warp-sampling-buffer-size '
    '--warp-sampling-interval --warp-sampling-max-passes -c -i -k -o -p -s').split()
NCU_FLAGS = (
    '--call-stack --csv --disable-extra-suffixes --disable-pm-warp-sampling --disable-profiler-start-stop '
    '--force-overwrite --forward-signals --help --list-chips --list-injection-path-32 --list-injection-path-64 '
    '--list-metrics --list-rules --list-sections --list-sets --lockstep-kernel-launch --null-stdin --nvtx '
    '--open-in-ui --print-fp --print-metric-attribution --print-rule-details --query-metrics --quiet '
    '--section-folder-restore --support-32bit --verbose --version -f -h -v').split()
SANITIZER_VALUED = (
    '--backtrace-short --check-api-memory-access --check-bulk-copy --check-device-heap --check-exit-code '
    '--check-tensor-ops --check-warpgroup-mma --coredump-behavior --coredump-name --demangle '
    '--destroy-on-device-error --error-exitcode --force-synchronization-limit --initcheck-address-space '
    '--injection-path --injection-path32 --kernel-name --kernel-name-exclude --language --launch-count '
    '--launch-skip --launch-timeout --leak-check --log-file --max-connections --missing-barrier-init-is-fatal '
    '--mode --num-callers-device --num-callers-host --num-cuda-barriers --nvtx --padding --port --prefix '
    '--preload-library --print-level --print-limit --racecheck-continue-on-deadlock --racecheck-deadlock-timeout '
    '--racecheck-detect-level --racecheck-filter-cluster-id --racecheck-memcpy-async --racecheck-num-workers '
    '--racecheck-report --racecheck-trace-sync --read --report-api-errors --report-device-side-allocation-failure '
    '--require-cuda-init --save --show-backtrace --strip-paths --suppressions --target-processes '
    '--target-processes-filter --tool --track-stream-ordered-races --unused-memory-threshold '
    '--unused-shared-memory-report-limit -c -s').split()
SANITIZER_FLAGS = (
    '--check-cache-control --check-optix --check-optix-leaks --detect-missing-module-unload --dump-kernel-launches '
    '--force-blocking-launches --generate-coredump --help --ignore-getprocaddress-notfound --kill '
    '--print-session-details --quiet --save-session-details --support-32bit --track-unused-memory --version --xml '
    '-h -q -v').split()
OPTIONS = {
    'kcoral_ncu': {**{name: True for name in NCU_VALUED}, **{name: False for name in NCU_FLAGS}},
    'kcoral_compute_sanitizer': {**{name: True for name in SANITIZER_VALUED},
                                 **{name: False for name in SANITIZER_FLAGS}},
}
SANITIZER_TOOLS = ('memcheck', 'racecheck', 'synccheck', 'initcheck')


class Refused(Exception):
    """A request certain to fail on the GPU: args are (the error as the GPU prints it, exit code)."""


class _Undecided(Exception):
    pass


def archive_files(archive):
    """{archive name: bytes} of the packed inputs."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:') as tar:
        for member in tar:
            if member.isfile():
                files[posixpath.normpath(member.name)] = tar.extractfile(member).read()
    return files


class Gpu:
    """The sent files as the GPU run sees them, in /work."""

    def __init__(self, files):
        self.files = files
        self.directories = {'.'}
        for name in files:
            parent = posixpath.dirname(name)
            while parent:
                self.directories.add(parent)
                parent = posixpath.dirname(parent)

    def where(self, path):
        """('file' | 'directory' | 'absent', its path relative to /work, its absolute path there), or
        None when it cannot be told here (an absolute path outside /work and /workspace)."""
        if path.startswith('/'):
            absolute = posixpath.normpath(path)
            if any(absolute == top or absolute.startswith(top + '/') for top in ABSENT):
                return 'absent', None, absolute
            if absolute != WORK and not absolute.startswith(WORK + '/'):
                return None
            relative = posixpath.relpath(absolute, WORK)
        else:
            relative = posixpath.normpath(path)
            if relative == '..' or relative.startswith('../'):
                return None
            absolute = posixpath.normpath(posixpath.join(WORK, relative))
        if relative in self.files:
            return 'file', relative, absolute
        if relative in self.directories:
            return 'directory', relative, absolute
        return 'absent', relative, absolute

    def module(self, directories, name):
        """What `import name` may find among the sent files in these directories (relative to /work):
        None, its path when it is exactly one plain module file NAME.py, else True."""
        found = []
        for directory in directories:
            prefix = '' if directory in ('', '.') else directory + '/'
            for path in self.files:
                if not path.startswith(prefix):
                    continue
                first = path[len(prefix):].split('/', 1)
                if first[0] == name or (len(first) == 1 and first[0].split('.', 1)[0] == name):
                    found.append(path)
        if not found:
            return None
        if len(found) == 1 and found[0].endswith('/' + name + '.py') or found == [name + '.py']:
            return found[0]
        return True


def python_target(argv):
    """tool_launcher.target: (kind, value, args) of `python ARGV`, or None when the launcher starts a new
    interpreter for it (an option it does not handle)."""
    i = 0
    while i < len(argv):
        option = argv[i]
        if option in IGNORED:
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


def _compiled(source, filename):
    """The AST of `source`, or Refused with Python's own syntax error text."""
    if sys.version_info[:2] != GPU_PYTHON:
        raise _Undecided()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            compile(source, filename, 'exec', dont_inherit=True)
            return ast.parse(source, filename)
        except (SyntaxError, ValueError) as error:
            text = ''.join(traceback.format_exception_only(type(error), error)).rstrip()
            raise Refused(text, 1) from None


def _installed(name):
    """Whether `name` imports from this Python's own library (not from the workspace)."""
    if name in sys.builtin_module_names or name in getattr(sys, 'stdlib_module_names', ()):
        return True
    paths = [p for p in sys.path if p and p != '.' and not p.startswith('/workspace') and not p.startswith(str(HERE))]
    try:
        return importlib.machinery.PathFinder.find_spec(name, paths) is not None
    except (ImportError, ValueError):
        return True


def _local_module(name, directories):
    """Whether `name` is a module in one of these workspace directories (name.py or a package)."""
    for directory in directories:
        if directory is None:
            continue
        base = Path(directory)
        if (base / f'{name}.py').is_file() or (base / name).is_dir():
            return True
    return False


def _added_path(statement):
    """The literal path of a leading `sys.path.insert(i, 'PATH')` or `sys.path.append('PATH')`, else None."""
    if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)):
        return None
    call = statement.value
    function = call.func
    if not (isinstance(function, ast.Attribute) and function.attr in ('insert', 'append')
            and isinstance(function.value, ast.Attribute) and function.value.attr == 'path'
            and isinstance(function.value.value, ast.Name) and function.value.value.id == 'sys'):
        return None
    if call.keywords or len(call.args) != (2 if function.attr == 'insert' else 1):
        return None
    path = call.args[-1]
    return path.value if isinstance(path, ast.Constant) and isinstance(path.value, str) else None


def check_imports(tree, gpu, directory, local_directories, env):
    """Refused when the script's leading imports name a workspace module that was not sent, or a sent
    one that does not compile. Only the imports before the first other statement are read (anything
    else may change what imports find), except `sys.path.insert/append` of a literal path. The scan
    stops at the first import of a sent module (its own code runs first) and at a module that is
    neither installed here nor in the workspace (the GPU machine may have it)."""
    if any(name in (env or {}) for name in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONSTARTUP')):
        return
    directories = [directory]
    for statement in tree.body:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            continue
        if isinstance(statement, ast.ImportFrom) and statement.module == '__future__':
            continue
        added = _added_path(statement)
        if added is not None:
            absolute = posixpath.normpath(posixpath.join(WORK, added))
            if any(absolute == top or absolute.startswith(top + '/') for top in ABSENT):
                continue  # nothing there on the GPU machine
            if absolute != WORK and not absolute.startswith(WORK + '/'):
                return
            directories.append(posixpath.relpath(absolute, WORK))
            continue
        if isinstance(statement, ast.Import):
            names = [alias.name.split('.')[0] for alias in statement.names]
        elif isinstance(statement, ast.ImportFrom) and statement.level == 0 and statement.module:
            names = [statement.module.split('.')[0]]
        else:
            return
        for name in names:
            found = gpu.module(directories, name)
            if found is not None:
                if isinstance(found, str) and not _installed(name):
                    _compiled(gpu.files[found], posixpath.join(WORK, found))  # import compiles it first
                return  # a sent module: its own code runs first
            if _installed(name):
                continue
            if not _local_module(name, local_directories):
                return  # neither here nor in the workspace: the GPU machine may have it
            raise Refused(f"ModuleNotFoundError: No module named '{name}'", 1)


def check_python(argv, gpu, *, local, cwd, env, launcher):
    """Refused when `python ARGV` on the GPU machine fails before it runs anything: a script that is not
    there, a syntax error, or a leading import of a workspace module that was not sent. `launcher`:
    run through tool_launcher.py (kcoral_python), else by the GPU's `python` command."""
    chosen = python_target(argv)
    if chosen is None:
        return
    kind, value, _ = chosen
    if kind == 'm':
        return
    if kind == 'c':
        tree = _compiled(value, '<string>')
        check_imports(tree, gpu, '.', [cwd], env)
        return
    found = gpu.where(value)
    if found is None:
        return
    state, relative, absolute = found
    if state == 'absent':
        if launcher:
            text = f"FileNotFoundError: [Errno 2] No such file or directory: '{absolute}'"
            raise Refused(text + (COMMAND_AS_SCRIPT.format(word=value) if re.fullmatch(r'[\w-]+', value) else ''), 1)
        raise Refused(f"python: can't open file '{absolute}': [Errno 2] No such file or directory", 2)
    if state != 'file':
        return
    data = gpu.files[relative]
    if data[:4] == importlib.util.MAGIC_NUMBER or zipfile.is_zipfile(io.BytesIO(data)):
        return
    tree = _compiled(data, value)
    source = local.get(relative)
    check_imports(tree, gpu, posixpath.dirname(relative), [source and str(Path(source).parent), cwd], env)


def _shell_commands(text):
    """(words, whether it is piped into) of each simple command of a shell text, its redirections left out; _Undecided at
    anything else."""
    if '`' in text or '$(' in text:  # also in double quotes, where bash runs it
        raise _Undecided()
    lines = [line for line in text.replace('\\\n', ' ').split('\n') if not line.lstrip().startswith('#')]
    lexer = shlex.shlex(' ; '.join(lines), posix=True, punctuation_chars='();<>|&')
    lexer.whitespace_split, lexer.commenters = True, ''
    commands, target = [([], False)], False
    for word in lexer:  # ValueError at an open quote: undecided, as any error here
        if set(word) <= set(';|&'):
            commands.append(([], word in ('|', '|&')))
        elif set(word) <= set('();<>|&'):
            if not re.fullmatch(r'>>?&?|&>>?', word):
                raise _Undecided()
            target = True
        elif target:
            target = False
        else:
            commands[-1][0].append(word)
    return [command for command in commands if command[0]]


def check_shell(argv, gpu):
    """Refused when `bash ARGV` names a script that was not sent, or when all that a script (or -c text) does besides
    SHELL_PLAIN is to run Python files of /workspace, which the GPU machine does not have."""
    i = 1
    while i < len(argv) and re.fullmatch(r'-[eluvx]+', argv[i]):
        i += 1
    if i >= len(argv):
        return
    if re.fullmatch(r'-[eluvx]*c', argv[i]):
        text = argv[i + 1]
    elif argv[i].startswith(('-', '+')):  # another option of the shell
        return
    else:
        found = gpu.where(argv[i])
        if found is None:
            return
        state, relative, _ = found
        if state == 'absent':
            raise Refused(f'{argv[0]}: {argv[i]}: No such file or directory', 127)
        if state != 'file':
            return
        text = gpu.files[relative].decode()
    missing = None
    for words, piped in _shell_commands(text):
        while words and (re.fullmatch(r'[A-Za-z_]\w*=.*', words[0], re.S) or words[0] in ('exec', 'env', 'time')):
            words = words[1:]
        if len(words) > 2 and words[0] == 'timeout' and re.fullmatch(r'\d+[smh]?', words[1]):
            words = words[2:]
        if words and words[0] == 'echo' and '$' in ' '.join(words):
            return  # prints something of the GPU machine
        if not words or words[0] in SHELL_PLAIN or piped and words[0] in SHELL_FILTERS:
            continue
        chosen = python_target(words[1:]) if PYTHON.fullmatch(words[0]) else None
        if chosen is None or chosen[0] != 'script' or '$' in chosen[1] or not chosen[1].startswith('/workspace/'):
            return
        missing = missing or (words[0], chosen[1])
    if missing:
        raise Refused(f"{missing[0]}: can't open file '{missing[1]}': [Errno 2] No such file or directory", 2)


def check_options(tool, options):
    """Refused at the first option the GPU machine's profiler or sanitizer does not have; the options
    end at the first word that is not an option or its value. Returns the index where they end."""
    known = OPTIONS[tool]
    i = 0
    while i < len(options):
        token = options[i]
        if not token.startswith('-') or token == '-' or re.fullmatch(r'-\d+(\.\d+)?', token):
            return i
        name, equals, _ = token.partition('=')
        if name in known:
            valued = known[name]
        elif not name.startswith('--') and name[:2] in known and known[name[:2]]:
            valued, equals = False, '='  # -c1: a short option with its value attached
        else:
            matches = {known[option] for option in known if option.startswith(name) and name.startswith('--')}
            if len(matches) > 1:
                raise _Undecided()  # an abbreviation of options with and without values
            if not matches:
                if tool == 'kcoral_ncu':
                    raise Refused(f"==ERROR== unrecognised option '{name}'. Use --help for further details.", 1)
                raise Refused(f"unrecognised option '{name}'", 1)
            valued = matches.pop()
        if valued and not equals:
            if i + 1 >= len(options):
                return i + 1
            if tool == 'kcoral_compute_sanitizer' and name == '--tool' and options[i + 1] not in SANITIZER_TOOLS:
                raise Refused("the argument for option '--tool' is invalid", 1)
            i += 2
        else:
            if tool == 'kcoral_compute_sanitizer' and name == '--tool' and token[len(name) + 1:] not in SANITIZER_TOOLS:
                raise Refused("the argument for option '--tool' is invalid", 1)
            i += 1
    return i


def run_kernel_arguments(application):
    """run_kernel.py's arguments when `application` is `python /workspace/.tirx/run_kernel.py ...` (or a
    path the GPU machine runs as it), with what the GPU machine drops left out; else None."""
    if len(application) < 2 or not PYTHON.fullmatch(application[0]):
        return None
    if posixpath.basename(application[1]) != 'run_kernel.py':
        return None
    out, skip = [], False
    for arg in application[2:]:
        if skip:
            skip = False
            continue
        if arg in RUN_KERNEL_DROPPED:
            skip = True
            continue
        if arg.split('=', 1)[0] in RUN_KERNEL_DROPPED or arg in RUN_KERNEL_FLAGS_DROPPED:
            continue
        out.append(arg)
    return out


def check_run_kernel(arguments, cwd, profiled):
    """Refused when run_kernel.py's own check (--check-args, on the CPU here) refuses its arguments; else whether the
    launch, when it is `profiled`, takes the task case, as with run_kernel.py --profile."""
    script = HERE / 'run_kernel.py'
    if not script.is_file():
        return False
    try:
        done = subprocess.run([sys.executable, str(script), *arguments, *(['--profile'] if profiled else []), '--check-args'],
                              cwd=cwd, capture_output=True, text=True, timeout=RUN_KERNEL_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        return False
    marker = 'run_kernel: checked before the GPU run'
    text = '\n'.join(line for line in (done.stdout + done.stderr).splitlines() if not line.startswith(marker))
    if done.returncode and marker in done.stdout + done.stderr:
        raise Refused(text.strip(), done.returncode)
    return TAKES_TASK_CASE in done.stdout.splitlines()


def application_of(tool, request):
    """(the profiler's or sanitizer's options, the application) of a request; None when they cannot be
    told apart here."""
    if tool == 'kcoral_ncu':
        return request['ncu_args'], request['application']
    if tool == 'kcoral_nsys':
        return None, request['application']
    arguments = request['arguments']
    if tool == 'kcoral_iket':
        boundary = arguments.index('--')
        return None, arguments[boundary + 1:]
    end = check_options(tool, arguments)
    return arguments[:end], arguments[end:]


def check_application(tool, application, gpu, *, local, cwd, env):
    """Refused when the profiled application is certain to fail: run_kernel.py's arguments, or a Python
    script as for kcoral_python (run by the GPU's `python` command). True when it is a run_kernel.py that takes
    the task case (check_run_kernel)."""
    if not application:
        return
    if SHELL.fullmatch(application[0]):
        return check_shell(application, gpu)
    if PYTHON.fullmatch(application[0]):
        argv = application[1:]
    elif application[0].endswith('.py') and not application[0].startswith('-'):
        argv = application  # remote_runner runs a bare script with the GPU's Python
    else:
        return
    arguments = run_kernel_arguments(['python', *argv])
    if arguments is not None:
        if tool in ('kcoral_ncu', 'kcoral_nsys') or argv[0] == RUN_KERNEL:
            return check_run_kernel(arguments, cwd, tool != 'kcoral_compute_sanitizer')
    check_python(argv, gpu, local=local, cwd=cwd, env=env, launcher=False)


def check_launch_skip(options, application):
    """Refused when ncu is told to skip the one launch of a run_kernel.py without --bench."""
    arguments = run_kernel_arguments(application)
    if arguments is None or any(argument.startswith('--b') for argument in arguments):  # --bench, also shortened
        return
    for option, value in zip(options, [*options[1:], '']):
        name, equals, attached = option.partition('=')
        if re.fullmatch(r'-s\d+', option):
            name, equals, attached = '-s', '=', option[2:]
        if name in LAUNCH_SKIP and re.fullmatch(r'0*[1-9]\d*', attached if equals else value):
            raise Refused(ONE_LAUNCH.format(given=option if equals else f'{option} {value}'), 1)


def check(tool, request, archive, *, local, cwd):
    """None, or Refused for a request certain to fail on the GPU. A request that takes the task case gets
    --task-case at the end of its command, which is its application's, and task_case. `local`: {archive name: the
    sent file's workspace path}; `cwd`: the command's directory."""
    try:
        gpu = Gpu(archive_files(archive))
        env = request.get('env') or {}
        if tool == 'kcoral_python':
            check_python(request['arguments'], gpu, local=local, cwd=cwd, env=env, launcher=True)
            return None
        split = application_of(tool, request)
        if split is None:
            return None
        options, application = split
        if options is not None and tool in OPTIONS:
            end = check_options(tool, options)
            if end != len(options):
                return None
        if check_application(tool, application, gpu, local=local, cwd=cwd, env=env):
            request['application' if 'application' in request else 'arguments'].append('--task-case')
            request['task_case'] = True
        if tool == 'kcoral_ncu':
            check_launch_skip(options, application)
    except Refused as refused:
        return refused
    except Exception:  # anything undecided (or unexpected here) goes to the GPU
        return None
    return None
