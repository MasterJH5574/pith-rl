"""Ends a Python iteration over a TIRx value, which would never end by itself.

A TIRx value has items (`regs[0]`) but no length and no iterator, so Python's `for r in regs` and `f(*regs)` ask for
item 0, 1, 2, ... without end. harness_check.py stops such a load by its memory limit and names the line; run_kernel.py
and a plain import of the kernel ran to their time limit (run 5486805.1457, episode 19: three commands of 900 s). Here the
iteration itself ends, with the text that harness_check.py gives (said).

run_kernel.py and harness_check.py's load, which the CPU gate shares, call install(). In an episode's sandbox this file is
also seeded as sitecustomize.py (run_tool.py), so every Python a command starts has it. The build of a candidate never
installs it. Only an iteration ends: an index that the source writes (`x[70000]`) is never refused, nor is an iteration that
something else stops before last_item.

Also here, because run_kernel.py on the GPU machine has this file and not harness_check.py: how large the expressions of a
kernel are, the other reason why a load does not end (checked_expression). It only says so; harness_check.py refuses.
And what a compiler's output says about errors (compiler_errors), with the generated lines that it names (generated_code),
for these two and for task_worker.py, which gets this file with the judge's common files.

And the process of its own that harness_check.py and run_kernel.py compile a kernel in (in_own_process): the compiler can
end its process instead of raising an error, and the command then still says what happened.
"""
import contextlib
import functools
import os
import sys
import time

LIMIT = 65536
PAST_EXTENT = 1024  # items past a buffer's own first extent, which no working kernel reads
MODULE = 'tvm_tirx.ir.expr'
ENDLESS = ('line {line}: `{code}`: `{name}` is a TIRx value, which Python cannot iterate over or unpack{how}: it has '
           'no length that Python can see, so the iteration never ends.')
ELEMENTS = ' An index names one element: {name}[0], {name}[1], ...'
ELEMENTS_ND = ' One index for each of its {count} dimensions names one element: {name}[{zeros}], ...'
UNNAMED = ('line {line}: `{code}`: Python iterates over a TIRx value here: it has no length that Python can see, so the '
           'iteration never ends.')


def subscript(frame):
    """Whether the frame is at an index its source writes, x[i], and not at an iteration."""
    import dis
    code, at = frame.f_code.co_code, frame.f_lasti
    while at > 0 and dis.opname[code[at]] == 'CACHE':  # Python 3.12 stops in the instruction's cache entries
        at -= 2
    return dis.opname[code[at]] in ('BINARY_SUBSCR', 'BINARY_OP')


def said(value, line, code, name, how=''):
    """ENDLESS for value, and how an element of it is named where its number of dimensions is known (not for a slice)."""
    text = ENDLESS.format(line=line, code=code, name=name, how=how)
    try:
        count = len(value.ty.shape)
    except (AttributeError, TypeError):
        return text
    if count < 2:
        return text + (ELEMENTS.format(name=name) if count else '')
    return text + ELEMENTS_ND.format(name=name, count=count, zeros=', '.join('0' * count))


def message(value, frame):
    """ENDLESS for the iteration over value that frame, or a library it called, runs."""
    import ast
    inner = frame
    while frame.f_back is not None and 'site-packages' in frame.f_code.co_filename:
        frame = frame.f_back
    if 'site-packages' in frame.f_code.co_filename:
        frame = inner
    line, text, lines = frame.f_lineno, '', []
    try:
        with open(frame.f_code.co_filename, encoding='utf-8') as file:
            source = file.read()
        lines = source.splitlines()
        text = lines[line - 1].strip()[:160]
        at = [node for node in ast.walk(ast.parse(source)) if getattr(node, 'lineno', line + 1) <= line <= node.end_lineno]
        # Then the whole statement: the script builder runs a call of several lines as if at its first.
        whole = max((node for node in at if isinstance(node, ast.stmt)), key=lambda node: (node.lineno, -node.end_lineno))
        nodes = at + [node for node in ast.walk(whole) if node not in at]
    except (OSError, ValueError, SyntaxError, IndexError):
        nodes = []
    variables = {**frame.f_globals, **frame.f_locals}
    starred = {id(node.value) for node in nodes if isinstance(node, ast.Starred)}
    named = [node for node in nodes if isinstance(node, ast.Name) and variables.get(node.id) is value]
    # `for r in acc[0:4]`: the value has no name of its own.
    uses = [node.iter for node in nodes if isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.iter, ast.Subscript)]
    uses += [node.value for node in nodes if isinstance(node, ast.Starred) and isinstance(node.value, ast.Subscript)]
    found = named[0] if named else uses[0] if frame is inner and len(uses) == 1 else None
    if found is None:
        return UNNAMED.format(line=line, code=text)
    name, line = ast.unparse(found), found.lineno
    text = lines[line - 1].strip()[:160]
    return said(value, line, text, name, f' (`*{name}`)' if id(found) in starred else '')


def last_item(value, limit=LIMIT):
    """The item at which an iteration over value ends: soon after the end of a buffer of known size, so that a loop whose
    body is slow or large ends at once too."""
    try:
        return min(limit, int(value.ty.shape[0]) + PAST_EXTENT)
    except (AttributeError, TypeError, ValueError, IndexError):  # a slice, or a size known only when the kernel runs
        return limit


def guard(kind, limit=LIMIT):
    """Give the class kind a __getitem__ that ends an iteration at last_item."""
    original, following = kind.__getitem__, {}

    def __getitem__(self, index):
        if type(index) is int:
            if index == 0:
                if len(following) >= 64:
                    following.clear()  # an iteration forgotten here only goes on as before
                following[id(self)] = 1
            elif following.get(id(self)) == index:
                following[id(self)] = index + 1
                if index >= PAST_EXTENT and index >= last_item(self, limit) and not subscript(sys._getframe(1)):
                    del following[id(self)]
                    raise TypeError(message(self, sys._getframe(1)))
        return original(self, index)
    __getitem__.__doc__, __getitem__.guarded = original.__doc__, True
    kind.__getitem__ = __getitem__


def guard_module(module):
    kind = getattr(module, 'Expr', None)
    if kind is not None and not getattr(kind.__getitem__, 'guarded', False):
        guard(kind)


class Finder:
    """Guards MODULE as it is imported, and changes no other import."""
    endless_iteration = True

    def find_spec(self, name, path=None, target=None):
        if name != MODULE:
            return None
        sys.meta_path.remove(self)
        for finder in list(sys.meta_path):
            spec = finder.find_spec(name, path, target) if hasattr(finder, 'find_spec') else None
            if spec is not None:
                break
        else:
            return None
        execute = spec.loader.exec_module

        def exec_module(module):
            execute(module)
            guard_module(module)
        spec.loader.exec_module = exec_module
        return spec


def install():
    """Guard TIRx values, now or when tvm_tirx is imported."""
    if MODULE in sys.modules:
        guard_module(sys.modules[MODULE])
    elif not any(getattr(finder, 'endless_iteration', False) for finder in sys.meta_path):
        sys.meta_path.insert(0, Finder())


# Code generation writes a shared subexpression out at every use, so an expression's size there is that
# of its tree, which can be exponential in the IR's nodes: a Python value rebuilt from itself several
# times per step (m = Select(m > x, m, x)) doubles it each step. Over 2,032 rollout kernels
# (2026-12-22, diskcheck/why) the largest tree of a kernel whose checks finished has 2,992 nodes and the
# p99 is 529; the four with a tree above EXPRESSION_NODES never finished compiling, after up to
# 70 min of checks and a build killed at 600 s of CPU time.
EXPRESSION_NODES = 2_000_000
# The walk stops here and lets the kernel through: such a kernel is large because it has many nodes,
# while the exponential ones have few (under 25,000).
EXPRESSION_SECONDS = 5
_CHILDREN = ('a', 'b', 'value', 'cond', 'condition', 'true_value', 'false_value', 'base', 'index', 'source',
             'dest', 'buffer', 'begin', 'end', 'step', 'extent', 'min')
_CHILD_LISTS = ('args', 'indices')


def _handle(value):
    try:
        return value.__chandle__()
    except AttributeError:
        return None


def largest_expression(nodes, *, limit, seconds, clock=time.monotonic, found=None):
    """The tree size of the largest expression among ``nodes`` (children before their users), or the first
    size above ``limit``; None when the walk takes more than ``seconds``. An operand under a name not
    listed in _CHILDREN counts as nothing, so a size is never overstated. ``found``, a list, receives that expression."""
    started, sizes, largest = clock(), {}, 0
    for number, node in enumerate(nodes):
        if number % 1024 == 0 and clock() - started > seconds:
            return None
        size = 1
        for name in _CHILDREN:
            child = getattr(node, name, None)
            if child is not None and not isinstance(child, (int, float, str, bool)):
                size += sizes.get(_handle(child), 0)
        for name in _CHILD_LISTS:
            children = getattr(node, name, None)
            if children is not None and not callable(children):
                size += sum(sizes.get(_handle(child), 0) for child in children)
        if size > largest and found is not None:
            found[:] = [node]
        if size > limit:
            return size
        sizes[_handle(node)] = size
        largest = max(largest, size)
    return largest


# The general cause, as the final grading gives it for a build that did not finish (kcoral_evaluator.BUILD_UNFINISHED).
REBUILT_VALUE = ('A common cause is a Python value rebuilt from itself several times per step: each use repeats the whole '
                 'earlier expression, so its size grows exponentially. A value stored in a TIR variable is not repeated.')
# The model's own check names the kernel's largest expression from this size on, as it starts and in the result of a check
# that was stopped: an MXFP8 episode spent about 70 of its 90 minutes on compiles that said only "running dump".
# Below EXPRESSION_CAUSE, the size from which no compile finishes, it states the line and the size only: something else may
# be what takes the time.
EXPRESSION_SHOWN = 10_000
EXPRESSION_CAUSE = EXPRESSION_NODES
LARGE_EXPRESSION = 'the largest expression of the kernel{where} has {size} operations once written out.'


def location_lines(location, target):
    """The lines of the file `target` in an IR location, the statement's first, then the calls that lead to it."""
    if getattr(location, 'callee', None) is not None:
        return location_lines(location.callee, target) + location_lines(location.caller, target)
    name, line = getattr(getattr(location, 'source_name', None), 'name', None), getattr(location, 'start_line', None)
    return [int(line)] if name and line and os.path.realpath(str(name)) == target else []


def said_expression(size, location, path, cause=EXPRESSION_CAUSE):
    """LARGE_EXPRESSION for the expression at location, with the general cause from the size `cause` on."""
    line = next(iter(location_lines(location, os.path.realpath(str(path)))), None)
    text = LARGE_EXPRESSION.format(where=f' ({os.path.basename(path)}:{line})' if line else '',
                                   size=f'more than {EXPRESSION_NODES:,}' if size > EXPRESSION_NODES else f'{size:,}')
    return text + (' ' + REBUILT_VALUE if size >= cause else '')


def nodes_below(root, seconds=EXPRESSION_SECONDS):
    """Every IR object below root once, children before their users: harness_check.py's post_order_nodes where there is no
    tirx_harness. Raises TimeoutError."""
    from tvm_ffi import Array, Map, Object
    fields, seen, stack, started = {}, set(), [(root, False)], time.monotonic()
    while stack:
        node, done = stack.pop()
        if done:
            yield node
            continue
        if _handle(node) in seen:
            continue
        seen.add(_handle(node))
        if len(seen) % 1024 == 0 and time.monotonic() - started > seconds:
            raise TimeoutError
        if isinstance(node, Array):
            children = list(node)
        elif isinstance(node, Map):
            children = list(node.values())
        else:
            stack.append((node, True))
            kind = type(node)
            if kind not in fields:
                infos, info = [], kind.__tvm_ffi_type_info__
                while info is not None:
                    infos.append(info)
                    info = info.parent_type_info
                fields[kind] = [field.name for info in infos for field in info.fields if field.name not in ('loc', 'ty')]
            children = [getattr(node, name, None) for name in fields[kind]]
        stack += [(child, False) for child in children if isinstance(child, Object)]


class ChildFailed(Exception):
    """An exception of build() in in_own_process: the name of its type, its text, and its traceback's."""

    def __init__(self, name, text, trace):
        super().__init__(f'{name}: {text}\n{trace}')
        self.name, self.text = name, text


class CompilerCrashed(Exception):
    """The compiler ended its process by a signal: COMPILER_CRASHED, and why where that is known."""


CRASHES = ('SIGABRT', 'SIGSEGV', 'SIGBUS', 'SIGFPE', 'SIGILL')
COMPILER_CRASHED = 'The compiler ended with {signal} instead of a message.'
CRASH_PRINTED = ' It printed: {text}'
# A crash for want of memory says nothing about the kernel.
NO_MEMORY = r'bad_alloc|memory allocation of \d+ bytes failed|out of memory|Cannot allocate memory'
# TVM's walk over the constraints of a kernel negates the condition of a value select with an operation that takes only
# booleans, and what that raises inside a noexcept function ends the process: std::terminate, without the text. A causal
# prefill episode saw only "ended with SIGABRT" from dump and run_kernel and removed one block after the other.
SELECT_CONDITION = 'A select in the kernel has a condition of type {type}{place}. The compiler takes only a bool condition.'
SELECT_USED = '; line {line} uses its value: `{code}`'  # an expression has no line of its own
SELECT_CALLED = ' (called from line {lines})'


def select_cause(func, path):
    """SELECT_CONDITION for a select of the kernel whose condition is not boolean, else None."""
    target, found, kind = os.path.realpath(str(path)), None, None
    for node in nodes_below(func.body):
        name = str(getattr(getattr(node, 'op', None), 'name', ''))
        if found is None and (type(node).__name__ == 'Select' or name == 'prim.if_then_else'):
            condition = node.condition if type(node).__name__ == 'Select' else node.args[0]
            if not str(condition.ty).startswith('bool'):
                found, kind = _handle(node), str(condition.ty)
        lines = location_lines(getattr(node, 'loc', None), target) if found is not None else []
        if lines and any(_handle(child) == found for child in nodes_below(node)):
            with open(target) as source:
                code = source.read().splitlines()[lines[0] - 1].split('#')[0].strip()[:160]
            place = SELECT_USED.format(line=lines[0], code=code)
            called = ', '.join(str(line) for line in lines[1:])
            return SELECT_CONDITION.format(type=kind, place=place + (SELECT_CALLED.format(lines=called) if called else ''))
    return SELECT_CONDITION.format(type=kind, place='') if found is not None else None


def _carried(said):
    """GENERATED as JSON holds it, for the process that waits for this one; its PTX, a compile, only if the errors name it."""
    if GENERATED is None:
        return None
    text, name, ptx = GENERATED
    try:
        return text, name, ptx() if 'ptxas' in said else ''
    except Exception:
        return text, name, ''


def in_own_process(build, func=None, path=None):
    """build()'s value, which JSON holds, from a forked child whose stderr is passed on at its end. Raises ChildFailed for an
    exception of build(), and CompilerCrashed for a signal that a crash of the compiler sends, with the cause in the kernel
    func of the file path. Any other signal (a limit, memory) ends this process as well, as if it had run build()."""
    import json
    import re
    import signal
    import tempfile
    parent = os.getpid()
    with tempfile.TemporaryFile() as answer, tempfile.TemporaryFile() as errors:
        sys.stdout.flush()
        sys.stderr.flush()
        child = os.fork()
        if child == 0:
            code = 1
            try:
                import ctypes
                ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
                os.dup2(errors.fileno(), 2)
                if os.getppid() == parent:
                    try:
                        said = {'value': build()}
                    except BaseException as error:
                        import traceback
                        said = {'failed': [type(error).__name__, str(error), traceback.format_exc()]}
                    answer.write(json.dumps({**said, 'generated': _carried(json.dumps(said))}).encode())
                    answer.flush()
                    sys.stdout.flush()
                    sys.stderr.flush()
                    code = 0
            finally:
                os._exit(code)
        try:
            _, status = os.waitpid(child, 0)
        except BaseException:  # this process was told to stop
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)
            raise
        errors.seek(0)
        printed = errors.read()
        os.write(2, printed[-65536:])
        if os.WIFSIGNALED(status):
            number, printed = os.WTERMSIG(status), printed.decode(errors='replace')
            if signal.Signals(number).name not in CRASHES or re.search(NO_MEMORY, printed, re.IGNORECASE):
                if number != signal.SIGKILL:
                    signal.signal(number, signal.SIG_DFL)
                os.kill(parent, number)
            text = COMPILER_CRASHED.format(signal=signal.Signals(number).name)
            try:
                cause = select_cause(func, path) if func is not None else None
            except Exception:
                cause = None
            if cause:
                raise CompilerCrashed(f'{text}\n{cause}')
            printed = ' '.join(printed.replace('\0', '').split())[-600:]
            raise CompilerCrashed(text + (CRASH_PRINTED.format(text=printed) if printed else ''))
        answer.seek(0)
        said = json.loads(answer.read() or b'{"failed": ["RuntimeError", "the compile gave no result", ""]}')
    global GENERATED
    kept = said.get('generated')  # compiler_errors runs here, the compile that NVRTC refused was in the child
    GENERATED = kept and (kept[0], kept[1], lambda: kept[2])
    if 'failed' in said:
        raise ChildFailed(*said['failed'])
    return said['value']


def checking_frame(frame):
    """The frame of tirx_lite's check of the finished kernel among frame and its callers, or None."""
    while frame is not None and frame.f_code.co_name != 'check_low_level_ir':
        frame = frame.f_back
    return frame


def checked_expression(frame):
    """(size, location) of the largest expression of the kernel whose load frame is in, when its body has run and the load is
    at tirx_lite's check of the finished kernel; None below EXPRESSION_SHOWN, elsewhere in the load, and on any trouble. Up to
    tirx-kernels 813beeb that check visited an expression again at every use (top_k_top_p 5486805.3178: four episodes waited
    up to 850 s for each such load); from c4e9c3b on it visits one once."""
    try:
        body, found = checking_frame(frame).f_locals['value'].body, []
        try:
            from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes as nodes
        except ImportError:
            nodes = nodes_below
        size = largest_expression(nodes(body), limit=EXPRESSION_NODES, seconds=EXPRESSION_SECONDS, found=found)
        return (size, getattr(found[0], 'loc', None)) if size is not None and size > EXPRESSION_SHOWN else None
    except Exception:
        return None


# TVM gives a compiler's refusal as one text: a line that names the compiler's failure, then the compiler's output (for nvcc
# the whole generated source comes before that line). The errors are a few lines of it, among hundreds about warnings: the
# cuts of run_kernel.py, the dump check and evaluate each lost them (nvfp4 5514192.177, episode 3).
COMPILER_FAILED = r'^(?:NVRTC compilation failed|Compilation error|nvcc -\w+ failed\b.*):[ \t\r]*$'
# The first line of a diagnostic of nvcc, NVRTC, ptxas, nvlink or the host compiler: a place or a program, the severity,
# perhaps a number, a colon. The other lines of a diagnostic (its source line, its candidates) are indented.
DIAGNOSTIC = r'(?:\S.*?\s)??(?:(?P<error>error|fatal)|(?P<note>note)|warning|remark|info)(?:\s+#?[\w-]+)?\s*:'
ERRORS_CUT = '\n... [{count} characters left out] ...\n'


# An error names a line of the code that TIRx generated, which nobody has when the compile failed: a grouped FP8 episode spent
# 37,000 tokens on tvm_kernels.cu(655). The lines around it are shown, each clipped, of at most EXCERPTS places.
EXCERPTS, EXCERPT_AROUND, EXCERPT_LINE, EXCERPT_CHARS = 2, 3, 160, 1500
EXCERPT = '\n\n{language} generated from the kernel, around line {line} (it does not record the lines of the kernel file):\n{lines}'
GENERATED = None  # of the last compile that NVRTC refused: its source text, the text's name, and a function that gives its PTX


@contextlib.contextmanager
def generated_code():
    """Keep the text that NVRTC gets from a compile in the block, if it refuses it, for compiler_errors. tvm_tirx puts lines
    of its own before the generated ones, so the numbers fit only the text that NVRTC got."""
    global GENERATED
    GENERATED = None
    try:
        from cuda.bindings import nvrtc
        create, build, good = nvrtc.nvrtcCreateProgram, nvrtc.nvrtcCompileProgram, nvrtc.nvrtcResult.NVRTC_SUCCESS
    except (ImportError, AttributeError):  # no NVRTC here
        yield
        return
    made = []

    def created(*program):
        made[:] = program
        return create(*program)

    def built(program, count, options):
        global GENERATED
        ended = build(program, count, options)
        if ended[0] != good and made:
            text, name = (part.decode(errors='replace') if isinstance(part, bytes) else str(part) for part in made[:2])
            GENERATED = text, name, functools.cache(lambda: _ptx(nvrtc, create, build, good, tuple(made), options))
        return ended
    nvrtc.nvrtcCreateProgram, nvrtc.nvrtcCompileProgram = created, built
    try:
        yield
    finally:
        nvrtc.nvrtcCreateProgram, nvrtc.nvrtcCompileProgram = create, build


def _ptx(nvrtc, create, build, good, program, options):
    """The PTX of a program that ptxas, which NVRTC runs for an sm_ architecture, refused: only a compute_ one ends before it."""
    options = [option.replace(b'=sm_', b'=compute_') if option.startswith((b'--gpu-architecture=', b'-arch=')) else option
               for option in options]
    status, made = create(*program)
    if status != good:
        return ''
    try:
        if build(made, len(options), options)[0] != good:
            return ''
        status, size = nvrtc.nvrtcGetPTXSize(made)
        text = bytearray(size)
        return text.decode(errors='replace') if status == good and nvrtc.nvrtcGetPTX(made, text)[0] == good else ''
    finally:
        nvrtc.nvrtcDestroyProgram(made)


def generated_lines(errors):
    """The lines of the generated code around those that a compiler's errors name (EXCERPT), or ''. Only for a line that the
    message itself shows to be the one meant: a CUDA line that it quotes, a PTX line that has every part of a name it quotes."""
    import re
    if GENERATED is None:
        return ''
    text, name, ptx = GENERATED
    places, code = [], {'CUDA': text.split('\n')}
    lines = errors.split('\n')
    for index, line in enumerate(lines):
        found = re.match(re.escape(name) + r'\((\d+)\): (?:catastrophic |fatal )?error\b', line)
        quoted = next((one.strip() for one in lines[index + 1:] if one.strip()), '')
        if found:
            places.append(('CUDA', int(found[1]), lambda shown, quoted=quoted: bool(quoted) and shown.strip() == quoted))
            continue
        found = re.match(r'ptxas .*?\bline (\d+); (?:error|fatal)\b[^:]*:(.*)', line)
        if found:
            # ptxas leaves parts out of the instruction that it names: cp.async.bulk.tensor.multicast::cluster::32b.
            names = [re.findall(r'\w+', one) for one in re.findall(r"'([^']+)'", found[2])]
            places.append(('PTX', int(found[1]), lambda shown, names=names: any(
                one and set(one) <= set(re.findall(r'\w+', shown)) for one in names)))
    said, seen = '', set()
    for language, number, meant in places:
        if (language, number) in seen or len(seen) == EXCERPTS:
            continue
        if language not in code:
            try:
                code[language] = ptx().split('\n')
            except Exception:
                code[language] = []
        rows = code[language]
        if not 1 <= number <= len(rows) or not meant(rows[number - 1]):
            continue
        shown = []
        for row in range(max(1, number - EXCERPT_AROUND), min(len(rows), number + EXCERPT_AROUND) + 1):
            line = rows[row - 1].rstrip()
            line = line if len(line) <= EXCERPT_LINE else line[:EXCERPT_LINE] + ' ...'
            shown.append(f'{">" if row == number else " "} {row} | {line}')
        one = EXCERPT.format(language=language, line=number, lines='\n'.join(shown))
        if len(said) + len(one) > EXCERPT_CHARS:
            break
        seen.add((language, number))
        said += one
    return said


def without_generated(text):
    """text up to the generated lines that compiler_errors put behind a compiler's errors, for a place that has only a line."""
    import re
    return re.split(r'\n\n(?:CUDA|PTX) generated from the kernel, around line \d+ ', text, maxsplit=1)[0]


def compiler_errors(text, keep, generated=True):
    """error_lines, and behind them, unless not wanted, the generated lines that they name (generated_lines), in keep characters."""
    errors = error_lines(text, keep)
    shown = generated_lines(errors) if errors and generated else ''
    if not shown or keep < 2 * len(shown):
        return errors
    return error_lines(text, keep - len(shown)) + shown


def error_lines(text, keep):
    """What a compiler's output says about errors, in its own lines and at most keep characters: each error with its place,
    message, source line and notes, and the lines that belong to no diagnostic (the number of errors). Of several errors, or
    of one that is too long, the lines that are not indented come first, so that a cut leaves out source lines before it
    leaves out errors. None for any other text, and for an output without an error."""
    import re
    head = re.search(COMPILER_FAILED, text, re.MULTILINE)
    if head is None:
        return None
    # ahead: lines that introduce the next diagnostic ("In file included from a.h:3,") and go where it goes; last: where
    # the last diagnostic went, and its notes go.
    kept, dropped, ahead, found = [], [], [], 0
    last = block = dropped
    for line in text[head.end():].replace('\0', '').split('\n'):
        if line[:1].strip():
            start = re.match(DIAGNOSTIC, line, re.IGNORECASE)
            if start and not start['note']:
                last = kept if start['error'] else dropped
                found += last is kept
            introduces = not start and last is dropped and line.rstrip()[-1] in ',:'
            block = ahead if introduces else last if start else kept
            if not introduces:
                block += ahead
                ahead.clear()
        block.append(line)
    if not found:
        return None
    details = re.sub(r'\n\s*\n', '\n\n', '\n'.join([*kept, *ahead])).strip('\n').rstrip()
    first = '\n'.join([head[0].rstrip(), *(line.rstrip() for line in kept + ahead if line[:1].strip())])
    said = f'{head[0].rstrip()}\n{details}'
    if len(said) <= keep and (found == 1 or said == first):
        return said
    said = first if details == first.split('\n', 1)[1] else f'{first}\n\n{details}'
    if len(said) <= keep:
        return said
    cut = len(ERRORS_CUT.format(count=len(said)))
    end = '' if len(first) + cut <= keep else first.rsplit('\n', 1)[1][-200:]  # the number of errors
    room = keep - len(end) - cut
    return said[:room] + ERRORS_CUT.format(count=len(said) - room - len(end)) + end


def source_loader():
    """A loader of Python files that runs their text, never __pycache__'s bytecode, as factory_contract.load_kernel does.
    Python takes the bytecode for the file's while the size and the whole second of its time match, so a kernel changed within
    a second at the same length, or restored with its old time, would run as it was before."""
    from importlib.machinery import SourceFileLoader

    class TextLoader(SourceFileLoader):
        def get_code(self, fullname):
            return self.source_to_code(self.get_data(self.path), self.path)
    return TextLoader


def load_text(name, path):
    """(spec, module) of the Python file path, not yet run: spec.loader.exec_module(module) runs its text."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path, loader=source_loader()(name, str(path)))
    return spec, importlib.util.module_from_spec(spec)


IMPORTED_AS_TEXT = set()


def import_text(directory):
    """From now on, imports of Python files in or below directory run their text (source_loader)."""
    root = os.path.join(os.path.realpath(directory), '')
    if root in IMPORTED_AS_TEXT:
        return
    from importlib.machinery import EXTENSION_SUFFIXES, SOURCE_SUFFIXES, ExtensionFileLoader, FileFinder
    finder = FileFinder.path_hook((ExtensionFileLoader, EXTENSION_SUFFIXES), (source_loader(), SOURCE_SUFFIXES))

    def below(entry):
        return os.path.join(os.path.realpath(entry), '').startswith(root)

    def hook(entry):
        if not below(entry):
            raise ImportError('another directory', path=entry)
        return finder(entry)
    sys.path_hooks.insert(0, hook)
    for entry in [entry for entry in sys.path_importer_cache if below(entry)]:
        del sys.path_importer_cache[entry]
    IMPORTED_AS_TEXT.add(root)


if __name__ == 'sitecustomize':
    try:
        install()
    except Exception:  # a command's Python starts whatever happens here
        pass
