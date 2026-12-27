"""Run a TIRx or TIRx-lite kernel on a B200 GPU, on inputs you choose, and see its outputs and timing.

Run it from any command, script or pipeline (GPU runs go one at a time):

  python /workspace/.tirx/run_kernel.py FILE [--entry NAME] [inputs] [what to show] [--bench]

The kernel is compiled for sm_100a and launched once on a B200 with the inputs you give. Nothing
is graded: this only shows what the kernel writes and, with --bench, how long it takes.

  FILE                 a Python file under /workspace with one or more kernels (@txl.kernel()), or an
                       exported Function; any entry name, parameters, shapes and launch.
                       Python files in the same directory are sent with it, for imports.
  --entry NAME         the kernel to run (required only when FILE defines several).
  Inputs (every kernel parameter gets a value; unset parameters are filled with --fill):
  --task-case          a test you can use: the inputs of the task's NumSim case (the one harness_check.py
                       numsim runs), made on the GPU machine rather than sent with the run. The kernel must have the task's
                       parameters. The outputs are compared with the case's expected values: the result
                       says MATCH, or MISMATCH with, for each output, the failed elements per axis and a
                       sample of them. Not with the other input options.
  --set NAME=EXPR      a NumPy expression for parameter NAME, e.g. --set 'X=np.arange(64).reshape(8, 8)'.
                       `np` and `ml_dtypes` are available, and so are the parameters set before it. In every
                       EXPR a Python file beside FILE is available by its name: helper.f(X) calls f of
                       helper.py.
  --inputs FILE.npz    arrays keyed by parameter name (np.savez); --set values override them. An
                       ml_dtypes bfloat16 array, which np.savez stores as raw 2-byte elements (|V2), is
                       read back as bfloat16 values.
  --fill VALUE         value that every parameter not set, inputs as well as outputs, holds before the
                       launch, integer inputs such as lengths and indices included (default 0; integer
                       parameters hold 0 for nan and inf). A hexadecimal number is a value too, not bits:
                       0x33 is 51. An element that holds it after the launch was either not written or
                       written with that value: with nan, a NaN that the kernel wrote looks like an element
                       it did not write.
  --raw NAME           pass NAME's array as raw bits (its itemsize must match the parameter's dtype)
                       instead of converting its values to the parameter's dtype.
  What to show (outputs are the parameters whose bytes differ after the launch; a kernel that writes the
  bytes that were there leaves no difference):
  --show EXPR          print an expression of the parameters after the launch and of the inputs as
                       given, e.g. --show 'Y[:4, :8]'; repeatable. Without --show or --expect, a
                       preview of every output is printed.
  --expect NAME=EXPR   compare parameter NAME after the launch with an array computed from the
                       parameters as the kernel received them, e.g. --expect 'Y=2 * X + 1'; prints the
                       largest error and the first mismatching indices. Repeatable. In EXPR every
                       parameter, also one filled with --fill, has its values before the launch,
                       converted to its declared dtype. Arithmetic on them is done in the type they
                       were given in when that is wider; codes given with --raw are read as
                       values, or as codes where EXPR reads their bits. The result of EXPR is not
                       rounded to NAME's dtype. A task's output that packs parts of other types into
                       one integer buffer is compared part by part in their types when EXPR gives
                       the buffer's own integers; its preview shows the parts too.
  --atol X --rtol Y    tolerance of --expect (default 0 and 0: exact).
  --save FILE.npz      where the parameters after the launch are saved (default /workspace/run-output.npz).
                       A run that saves to the default file first renames the earlier run's file to
                       run-output.previous.npz, also when it then fails or does not take place, for example for
                       a mistyped option. Both files stay when an argument other than --save's names a
                       file with one of these two names.
  --save-only NAME[=EXPR]
                       save only this: a parameter, e.g. --save-only Y, or under the key NAME an
                       expression as for --show, e.g. --save-only 'head=Y[:16, :8]'; repeatable.
  Timing and profiling:
  --bench              after the checked launch, time the kernel: the median time per launch over
                       repeated launches on copies of the parameters, used in turn (each keeps the
                       values its launches leave).
                       With none of --inputs, --set, --raw and --fill, a kernel that has the task's
                       parameters runs as with --task-case; so it does with --profile and as the
                       application of kcoral_ncu.py, kcoral_nsys.py or kcoral_iket.py.
  --profile            after the checked launch, profile one more launch and print its hardware
                       counters (duration, throughput, occupancy). For a full Nsight Compute or Nsight
                       Systems report, run this command as kcoral_ncu.py's or kcoral_nsys.py's
                       application (see their --help).
  --cpu                run on the CPU in NumSim instead (the simulator of harness_check.py numsim);
                       --check then also runs synccheck and racecheck, and --ctas 0,1,... simulates
                       only those CTAs.

Values: inputs are converted by value to each parameter's declared dtype (bfloat16, float8 and
the other narrow types through ml_dtypes). In the saved .npz and in --show/--expect, narrow float
types are widened to float32 (packed 4-bit types stay raw uint8 bytes). Parameters keep their
declared shapes, so an array must have exactly that shape.

Limits: each GPU run has a time limit of 90 s on the GPU and its compile has its own; the
checked launch may run for up to 10 s on the GPU, the --bench and --profile launches only to the run's
limit; an episode has a limited number of GPU runs (a --profile run counts as two), and each result says how
many remain. The files sent are
FILE, the Python files beside it and --inputs (32 MiB in all); --set expressions run on the GPU
machine, so read inputs from those files rather than from other paths. The saved .npz is kept
only when it is at most 4 MiB. A GPU run may wait while the GPU is busy. A run that hangs is
stopped at its limit. Waiting for a GPU, and the run itself, do not count toward the sandbox's
per-command time limit, but they do count toward a `timeout` you put around the command. A run stopped
while it waits is withdrawn and not counted; one already on the GPU finishes and counts, and the tool prints where its output is written.
"""
import argparse
import contextlib
import functools
import importlib.util
import os
from pathlib import Path
import re
import sys
import time
import traceback

DEFAULT_SAVE = '/workspace/run-output.npz'
# Of each parameter after the launch, whose bytes are compared with those before it.
CHANGED, SAME = 'output (its bytes changed)', 'same bytes as before the launch'
PREVIOUS = 'run-output.previous.npz'  # beside it: the file of the run before
MAX_BYTES = 512 * 1024**2
PRINT_LINES = 90  # the printed result stays well inside what a tool result shows
PREVIEW_LINES = 12
RAGGED = 32  # values printed of a tuple or list whose values have different shapes
ERROR_CHARS = 3000
MISMATCHES = 8
# Gate files in the image (checker_compat.py): the same loop rolling and lowering for the
# simulator as harness_check.py numsim uses.
sys.path.insert(0, '/opt')


class RunError(Exception):
    """A problem with the request (file, entry, inputs); reported without a traceback."""


NO_TASK_CASE = ('--task-case works only in a task\'s workspace, when run_kernel.py is run by itself or as the application of '
                'kcoral_ncu.py, kcoral_nsys.py, kcoral_compute_sanitizer.py or kcoral_iket.py')
CASE_INTEGERS = 16  # values of an integer input of the task case shown in full; of a longer one, its range
# The result of a profiler's application on the task case.
CASE_NOT_COMPARED = ('ran on the task case; the outputs were not compared with its expected values under a profiler '
                     '(run_kernel.py --task-case by itself compares them)')
# In a --check-args answer, which the controller and gpu_precheck.py read: the run they send gets --task-case.
TAKES_TASK_CASE = 'run_kernel: this run takes --task-case'


def check_task_case(options):
    """Refuse the options --task-case does not go with."""
    given = [flag for flag, value in (('--inputs', options.inputs), ('--set', options.assignments), ('--raw', options.raw),
                                      ('--fill', options.fill != '0')) if value]
    if given:
        raise RunError(f'--task-case gives every parameter its value and does not go with {", ".join(given)}')


def open_task_case(options, entry, params):
    """(the task's public case, {parameter: its value}) for a kernel with these parameters. public_case.py is
    in /opt in the sandbox, and beside this file on the GPU machine when the run asked for the case."""
    check_task_case(options)
    try:
        import public_case
    except ImportError:
        raise RunError(NO_TASK_CASE) from None
    try:
        case = public_case.registry_case(public_case.task_entry())
        return case, case.values(entry, params)
    except public_case.CaseError as error:
        raise RunError(f'--task-case: {error}') from None


def times_task_case(options, signature):
    """Whether a timed or profiled run that gives no inputs takes the task's public case: when its kernel, of this
    (entry, parameters), has the task's parameters. Filled with zeros, a kernel can run at another speed: two MXFP8
    quantization kernels timed at 10.9 and 6.9 us took 25.4 and 9.4 us in evaluate."""
    if options.task_case or not (options.bench or options.profile) or options.fill_given or \
            options.inputs or options.assignments or options.raw:
        return False
    try:
        import public_case
        public_case.check_parameters(public_case.task_entry(), *signature)
        return True
    except Exception:  # another kernel, or no task here
        return False


def fill_number(text):
    """--fill's number: decimal, or a hexadecimal integer such as 0x33."""
    try:
        return float(text)
    except ValueError:
        if not re.fullmatch(r'[+-]?0[xX][0-9a-fA-F]+', text):
            raise RunError(f'--fill takes a number, got {text!r}') from None
    number = int(text, 16)
    if abs(number) > 2**53:
        raise RunError(f'--fill is read as a 64-bit float, which does not hold {text} exactly; its limit for hexadecimal is 2**53')
    return float(number)


def filled(params, values, fill):
    """' X and Y were filled with 0.' of the parameters without a value, or ''."""
    np = _numpy()
    groups = {}
    for name, _, dtype in params:
        if name not in values:
            whole = logical_dtype(dtype) is None or logical_dtype(dtype).kind in 'iub'
            groups.setdefault('0' if whole and not np.isfinite(fill) else f'{fill:g}', []).append(name)
    return ''.join(f' {", ".join(names[:-1])}{" and " if names[1:] else ""}{names[-1]} '
                   f'{"were" if names[1:] else "was"} filled with {value}.' for value, names in groups.items())


UNIFORM = '  the kernel left the integer parameter{s} {names} unchanged; every element is {value}{given}'


def uniform_integers(params, values, bound, changed, given):
    """UNIFORM, a line for each value in the arrays the kernel ran on (bound), for the int32-like tensors that no input gave
    and the kernel left as they were, else None. Lengths filled with 1 are offsets that make every sequence empty: a GDN
    prefill episode took the 9 us of such a launch for its kernel."""
    groups = {}
    for name, shape, dtype in params:
        if shape and 0 not in shape and name not in values and name not in changed and re.fullmatch(r'u?int(16|32|64)', dtype):
            # One number that the type does not hold can become two: NumPy converts an array's tail apart from the rest.
            array = from_storage(shape, dtype, bound[name]).reshape(-1)
            found = [*array[:1], *sorted(set(array[array != array[:1]].tolist()))]
            groups.setdefault(' or '.join(map(str, map(int, found))), []).append(f'{name} ({dtype})')
    return '\n'.join(UNIFORM.format(s='s' if names[1:] else '', names=', '.join(names), value=value, given=f' (--fill {given})')
                     for value, names in groups.items()) or None


def _numpy():
    import numpy as np
    return np


def logical_dtype(name):
    """The NumPy dtype of a declared TIRx dtype for values, or None when NumPy has none."""
    np = _numpy()
    import ml_dtypes
    if hasattr(ml_dtypes, name):
        return np.dtype(getattr(ml_dtypes, name))
    try:
        return np.dtype(name)
    except TypeError:
        return None


DTYPE_BITS = {'float4_e2m1fnx2': 8, 'uint6': 8, 'float32_ftz': 32, 'tf32': 32, 'tf32_ftz': 32,
              'uint32x2': 64}


def storage_dtype(name):
    """The unsigned-integer (or native) dtype NumSim reads and writes for a declared dtype."""
    np = _numpy()
    logical = logical_dtype(name)
    if logical is not None and logical.kind in 'biuf' and logical.type.__module__ == 'numpy':
        return logical
    bits = DTYPE_BITS.get(name) or (logical.itemsize * 8 if logical is not None else None)
    if bits is None:
        match = re.search(r'(\d+)$', name)
        bits = int(match.group(1)) if match else None
    if bits not in (8, 16, 32, 64):
        raise RunError(f'Unsupported parameter dtype {name}')
    return np.dtype(f'uint{bits}')


def shared():
    """endless_iteration.py: beside this file on the GPU machine, the sandbox's sitecustomize.py; None without it."""
    for name in ('endless_iteration', 'sitecustomize'):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(module, 'checked_expression'):
            return module
    return None


def load(path, entry=None):
    """(entry name, Function) of the kernel `entry` in the Python file `path`."""
    path = Path(path)
    if not path.is_file():
        raise RunError(f'{path} is not a file')
    tools = shared()
    if tools:
        tools.install()
    import tvm_tirx  # noqa: F401  (the DSLs register their types on import)
    name = 'run_kernel_' + re.sub(r'\W', '_', path.stem)
    if tools:
        spec, module = tools.load_text(name, path)
        tools.import_text(path.resolve().parent)  # the files beside it, which it may import
    else:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.resolve().parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)

    def function(value):
        value = getattr(value, 'func', value)
        return value if hasattr(value, 'params') and hasattr(value, 'body') and hasattr(value, 'attrs') else None

    kernels = {key: function(value) for key, value in vars(module).items()
               if not key.startswith('_') and function(value) is not None}
    if entry is None:
        if len(kernels) != 1:
            raise RunError(f'{path} defines {len(kernels)} kernels ({", ".join(sorted(kernels)) or "none"}); '
                           'choose one with --entry')
        entry = next(iter(kernels))
    if entry not in kernels:
        raise RunError(f'{path} has no kernel named {entry}; kernels: {", ".join(sorted(kernels)) or "none"}')
    return entry, kernels[entry]


def syntax_place(error):
    """A SyntaxError with its source line and the caret, as Python prints them. A causal prefill episode saw only
    "invalid syntax (micro.py, line 38)", took another word of the file for the cause and lost a second run."""
    lines = ''.join(traceback.format_exception_only(type(error), error)).splitlines()
    place = [line for line in lines if line.startswith('    ')]
    return '\n'.join([str(error), *place])


def explained(error, path):
    """A load error with its line and cause as harness_check.py reports them, else the error itself."""
    if isinstance(error, SyntaxError):
        try:
            from harness_check import explain_syntax
            cause = explain_syntax(Path(path).read_text(), error)
        except Exception:  # no harness_check here (the GPU side)
            cause = None
        return syntax_place(error) + (f'\n{cause}' if cause else '')
    try:
        if type(error).__name__ == 'NumSimExecutionError':  # --cpu: as numsim says it
            from harness_check import checked_kernel, file_named, simulator_error
            kernel = checked_kernel(Path(path).read_text(), path)
            return file_named(simulator_error(str(error), error, kernel), kernel.file)
        from harness_check import explain_trace
        return explain_trace(Path(path).read_text(), error, path) or error
    except Exception:  # no harness_check here (the GPU side), or no kernel line in the traceback
        return error


def parameters(func):
    """[(name, shape or None for a scalar, declared dtype)] of a kernel's parameters."""
    found = []
    for param in func.params:
        name, dtype = str(param.name), str(param.dtype)
        shape = getattr(param, 'shape', None)
        if shape is None:
            found.append((name, None, dtype))
            continue
        try:
            found.append((name, tuple(int(x) for x in shape), dtype))
        except (TypeError, ValueError):
            raise RunError(f'Parameter {name} has a symbolic shape {tuple(str(x) for x in shape)}; '
                           'give parameters literal sizes') from None
    return found


def declared(params):
    """'X: float32[8, 4], n: int32 (a scalar)': the declarations of these parameters, as --task-case lists the task's."""
    return ', '.join(f'{name}: {dtype}{" (a scalar)" if shape is None else list(shape)}' for name, shape, dtype in params)


def require_names(entry, params, names):
    """RunError when a name is no parameter of the kernel."""
    unknown = sorted(set(names) - {name for name, _, _ in params})
    if unknown:
        raise RunError(f'{entry} has no parameter {", ".join(unknown)}; its parameters: {declared(params)}')


def require_tensor(name, params):
    """RunError when --expect names no tensor parameter of the kernel."""
    tensors = [param for param in params if param[1] is not None]
    if name not in [tensor[0] for tensor in tensors]:
        raise RunError(f'--expect {name}: not a tensor parameter; they are: {declared(tensors) or "none"}')


def valued(value):
    """A value as expressions and prints read it. np.savez keeps no ml_dtypes type, so a bfloat16 array comes
    back from a .npz as raw 2-byte elements (|V2): those are read as bfloat16; other raw bytes as uint8 rows."""
    np = _numpy()
    if getattr(value, 'dtype', None) is None or value.dtype.type is not np.void:
        return value
    if value.dtype == np.dtype('V2'):
        import ml_dtypes
        return np.asarray(value).view(ml_dtypes.bfloat16)
    array = np.ascontiguousarray(value)
    return array.view(np.uint8).reshape(array.shape + (-1,) if array.dtype.itemsize != 1 else array.shape)


def to_storage(name, shape, dtype, value, raw):
    """The array NumSim binds for one parameter, from a value given for it."""
    np = _numpy()
    storage = storage_dtype(dtype)
    array = np.asarray(value)
    if array.dtype.type is np.void and not raw:
        if array.dtype != np.dtype('V2') or dtype != 'bfloat16':
            raise RunError(f'Parameter {name} is declared {dtype}; the array given has dtype {array.dtype.str}, '
                           f'{array.dtype.itemsize}-byte elements without a value type. Only 2-byte ones are read, as '
                           'the values of a bfloat16 parameter; give other parameters numeric values, or their bits '
                           f'as an unsigned integer array with --raw {name}')
        array = valued(array)
    elif array.dtype.kind in 'SUMm':
        raise RunError(f'Parameter {name} is declared {dtype}; the array given has dtype {array.dtype.str}, which '
                       'holds no numbers')
    if shape is None:
        if array.ndim:
            raise RunError(f'Parameter {name} is declared {dtype}, a scalar; got an array of shape {array.shape}')
        logical = logical_dtype(dtype)
        return int(array.item()) if logical is not None and logical.kind in 'iub' else float(array.item())
    if array.ndim == 0:
        array = np.full(shape, array.item())
    if tuple(array.shape) != shape:
        raise RunError(f'Parameter {name} is declared {dtype}{list(shape)}; the value given has shape {tuple(array.shape)}')
    if raw:
        if array.dtype.itemsize != storage.itemsize:
            raise RunError(f'--raw {name}: the array has itemsize {array.dtype.itemsize}, '
                           f'{dtype} has {storage.itemsize}')
        return np.ascontiguousarray(array).view(storage)
    logical = logical_dtype(dtype)
    if logical is None or logical.kind not in 'biufV':
        if array.dtype.itemsize != storage.itemsize or array.dtype.kind not in 'iu':
            raise RunError(f'Parameter {name} ({dtype}) has no NumPy value type; give its raw bytes '
                           f'as {storage} and pass --raw {name}')
        return np.ascontiguousarray(array).view(storage)
    converted = np.ascontiguousarray(array.astype(logical))
    return converted if converted.dtype == storage else converted.view(storage)


def from_storage(shape, dtype, array):
    """An output in its declared dtype (raw storage for types NumPy cannot hold)."""
    np = _numpy()
    array = np.ascontiguousarray(np.asarray(array))
    logical = logical_dtype(dtype)
    if logical is not None and logical.itemsize == array.dtype.itemsize and logical != array.dtype:
        array = array.view(logical)
    return array.reshape(shape)


def widened(array):
    """Values for display and comparison: narrow floats as float32."""
    np = _numpy()
    array = valued(array)
    if array.dtype.kind == 'V' or (array.dtype.type.__module__ != 'numpy' and array.dtype.kind != 'u'):
        return array.astype(np.float32)
    return array


def bits_read(expression):
    """(the names whose bytes an expression reads: X.view(...), X.tobytes(), np.frombuffer(X); those and the names it
    uses in a bit operation or an index)."""
    import ast
    names = lambda *nodes: {n.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name)}
    read, bits = set(), set()
    try:
        tree = ast.parse(expression.strip(), mode='eval')
    except (SyntaxError, ValueError, RecursionError):
        return read, bits
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr in ('view', 'tobytes'):
                read |= names(n.func.value)
            elif n.func.attr == 'frombuffer':
                read |= names(*n.args)
        elif isinstance(n, ast.BinOp) and isinstance(n.op, (ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)):
            bits |= names(n.left, n.right)
        elif isinstance(n, ast.Subscript):
            bits |= names(n.slice)
    return read, read | bits


def before_launch(expressions, params, values, fill, raw):
    """{name: value} of the parameters these --expect expressions name, as the kernel receives them: converted to the
    declared dtype. Where that changes no value, the expression gets what was given, in the type it was given in; else
    the converted values, in a type that arithmetic neither rounds nor wraps sooner than in the given one. A parameter
    whose bytes an expression reads (X.view(ml_dtypes.float8_e4m3fn)) has the declared dtype (narrow floats float32),
    and codes given for a float parameter with --raw stay codes where an expression reads their bits (bits_read). A
    scalar given for an array stays a scalar. Computed from the given values, before the launch and off the GPU: a
    launch that changes a parameter does not change it."""
    np = _numpy()
    expressions = [text.partition('=')[2] or text for text in expressions]
    named, found = set(re.findall(r'\w+', ' '.join(expressions))), {}
    read, bits = (set().union(*sets) for sets in zip((set(), set()), *map(bits_read, expressions)))
    for name, shape, dtype in params:
        if name not in named:
            continue
        shape = None if shape is None else tuple(shape)
        logical = logical_dtype(dtype)
        integer = logical is not None and (logical.kind in 'iub' or re.fullmatch(r'u?int\d+', logical.name) is not None)
        value = values.get(name, fill)
        if name not in values and not np.isfinite(fill) and (logical is None or integer):
            value = 0  # as the launch fills it
        stored = to_storage(name, shape, dtype, value, name in raw and name in values)
        if shape is None:
            array = np.asarray(stored) if logical is None else np.asarray(stored).astype(logical)
        else:
            array = from_storage(shape, dtype, stored)
            if name in values and not np.ndim(value) and array.size:
                array = array.reshape(-1)[:1].reshape(())
        given = widened(np.asarray(value))
        converted = array.astype(np.int64) if integer and logical.kind == 'V' else widened(array)
        if not integer and name in raw and name in bits and name in values:
            array = np.asarray(value)
        elif name in read and shape is not None:
            array = array if integer else converted  # the declared dtype; a narrow float is float32 here, as always
        elif name in values and given.dtype.kind in 'biuf' and np.array_equal(converted, given, equal_nan=True):
            array = np.asarray(value, object) if isinstance(value, (int, float)) else given
        elif integer and shape is None and isinstance(value, int):
            array = np.asarray(array.item(), object)  # a Python integer stays one
        elif integer:
            array = array.astype(given.dtype if given.dtype.kind in 'iub' else logical if logical.kind == 'b' else
                                 np.uint64 if logical == np.uint64 else np.int64)
        else:
            array = converted
            if name in values and array.dtype.kind == 'f' and given.dtype.kind in 'iuf':
                array = array.astype(np.promote_types(array.dtype, given.dtype))
        if np.may_share_memory(array, np.asarray(value)):
            array = array.copy()  # NumSim writes into the arrays it is given
        found[name] = array if array.ndim else array[()]
    return found


def run_kernel(path, inputs=None, *, entry=None, fill=0.0, raw=(), ctas=None, checks=False, report=None,
               expressions=(), load=load, starting=lambda: None):
    """Simulate one kernel on the CPU. Returns {parameter name: output array} in declared dtypes.

    inputs: {parameter name: array or scalar}; unset parameters are filled with `fill`.
    raw: names whose arrays are passed as raw bits. ctas: flattened CTA ids to simulate (default all).
    checks: also run synccheck and racecheck. report: a dict that receives details of the run, among them
    `before`, before_launch of the expressions, and `bound`, the arrays the kernel ran on. starting: called once the
    inputs and the kernel are ready.
    """
    np = _numpy()
    report = {} if report is None else report
    inputs = dict(inputs or {})
    entry, func = load(path, entry)
    report['entry'] = entry
    params = parameters(func)
    names = [name for name, _, _ in params]
    require_names(entry, params, inputs)
    for name in raw:
        if name not in names:
            raise RunError(f'--raw {name}: {entry} has no such parameter')
    total = sum(storage_dtype(dtype).itemsize * int(np.prod(shape)) for _, shape, dtype in params if shape)
    if total > MAX_BYTES:
        raise RunError(f'The parameters take {total / 1024**2:.0f} MiB; the limit is {MAX_BYTES // 1024**2} MiB')
    bound = {}
    for name, shape, dtype in params:
        value = inputs.get(name, fill)
        if name not in inputs and not np.isfinite(fill) and (logical_dtype(dtype) is None
                                                             or logical_dtype(dtype).kind in 'iub'):
            value = 0  # integer parameters cannot hold nan or inf
        bound[name] = to_storage(name, shape, dtype, value, name in raw and name in inputs)
    report['parameters'] = [(name, shape, dtype, 'given' if name in inputs else f'fill {fill}')
                            for name, shape, dtype in params]
    report['before'], report['bound'] = before_launch(expressions, params, inputs, fill, raw), bound
    # NumSim may write into the bound arrays themselves; keep the initial bytes to tell outputs apart.
    initial = {name: value.tobytes() for name, value in bound.items() if isinstance(value, np.ndarray)}
    simulated = lowered(path, func, entry, names)
    from tirx_harness.numsim import Engine, transpile
    subset = None
    if ctas is not None:
        from tirx_harness.numsim.api import ExecutionSubset
        subset = ExecutionSubset(cta_ids=tuple(ctas))
    module = transpile(simulated)
    starting()
    result = Engine(max_workers=max(1, len(os.sched_getaffinity(0)))).run(module, dict(bound), subset=subset)
    shapes = {name: (shape, dtype) for name, shape, dtype in params}
    outputs = {name: from_storage(*shapes[name], value) for name, value in result.outputs.items()}
    report['changed'] = [name for name in names if name in outputs and name in initial
                         and np.ascontiguousarray(outputs[name]).tobytes() != initial[name]]
    if result.diagnostics:
        report['register_never_set'] = register_note(path, result, module)
        report['diagnostics'] = [item for item in result.diagnostics
                                 if not (report['register_never_set'] and isinstance(item, dict) and item.get('space') == 'register')]
    if checks:
        import tirx_harness
        report['checks'] = {mode: getattr(tirx_harness, mode)(simulated, dict(bound)).to_dict()
                            for mode in ('synccheck', 'racecheck')}
    return {name: outputs[name] for name in names if name in outputs}


def register_note(path, result, module):
    """check_record.register_never_set of a simulation, with the lines of the file at path."""
    from check_record import register_never_set, register_reads
    from harness_check import checked_kernel, file_named
    kernel = checked_kernel(Path(path).read_text(), path)
    return file_named(register_never_set(register_reads(result, module), kernel), kernel.file)


def lowered(path, func, entry, names):
    """The function as harness_check.py numsim simulates it (rolled loops, scalarized vector stores)."""
    from checker_compat import checked_loop_form, normalize_for_checks
    try:
        source = Path(path).read_text()
        func, _ = checked_loop_form(path, source, func, entry=entry, parameters=tuple(names))
    except Exception:
        pass
    normalized, _ = normalize_for_checks(func)
    return normalized


# ---- command line ---------------------------------------------------------------------------

# racecheck leaves unordered writes of equal bytes out of its verdict, and --check has only this run's inputs.
EQUAL_WRITES = ('  This does not settle whether the kernel has a race: unordered writes to one address stored equal values on '
                'these inputs. If the values can differ on other inputs, that is a data race. python '
                '/opt/harness_check.py racecheck checks such writes on other inputs too. The first pair:')


class Printer:
    def __init__(self, limit=PRINT_LINES):
        self.lines, self.limit, self.dropped = [], limit, 0

    def add(self, text, keep=None):
        lines = str(text).splitlines() or ['']
        if keep is not None and len(lines) > keep:
            lines = lines[:keep] + [f'  ... ({len(lines) - keep} more lines; see the saved .npz)']
        room = self.limit - len(self.lines)
        if room <= 0:
            self.dropped += len(lines)
            return
        self.lines += lines[:room]
        self.dropped += max(0, len(lines) - room)

    def text(self):
        tail = [f'... ({self.dropped} more lines not shown)'] if self.dropped else []
        return '\n'.join(self.lines + tail)


def formatted(array):
    np = _numpy()
    try:
        value = np.asarray(array)
    except ValueError:  # a tuple or list of values with different shapes is no array: its values, one after another
        if not isinstance(array, (tuple, list)):
            raise
        items = [formatted(item) for item in array[:RAGGED]] + ([f'... ({len(array) - RAGGED} more)'] if len(array) > RAGGED else [])
        opened, closed = '()' if isinstance(array, tuple) else '[]'
        return opened + ',\n'.join(items).replace('\n', '\n ') + closed
    with np.printoptions(threshold=256, edgeitems=4, linewidth=110, precision=6, suppress=True):
        return np.array2string(value, separator=' ')


def namespace(values):
    np = _numpy()
    import ml_dtypes
    return {'np': np, 'ml_dtypes': ml_dtypes, **{name: valued(value) for name, value in values.items()}}


BESIDE = None  # FILE's directory (main): its Python files can be imported while an expression runs


def helpers(expression, values):
    """The names an expression uses that are neither a value nor a builtin but a Python file beside FILE."""
    import ast
    import builtins
    try:
        used = {n.id for n in ast.walk(ast.parse(expression.strip(), mode='eval')) if isinstance(n, ast.Name)}
    except (SyntaxError, ValueError, RecursionError):
        return []
    return [name for name in sorted(used - set(values) - {'np', 'ml_dtypes'})
            if BESIDE is not None and not hasattr(builtins, name) and (BESIDE / f'{name}.py').is_file()]


def evaluate(expression, values, what):
    # The names are the expression's globals, not its locals: a lambda or comprehension in it sees
    # only globals, so `np` and the parameters would otherwise be undefined there.
    path, tools = list(sys.path), shared()
    try:
        if BESIDE is not None:
            sys.path.insert(0, str(BESIDE))
            if tools:
                tools.import_text(BESIDE)
        modules = {name: importlib.import_module(name) for name in helpers(expression, values)}
        return eval(expression, {**modules, **namespace(values), '__builtins__': __builtins__})
    except SyntaxError as error:
        raise RunError(syntax_text(expression, what, error)) from None
    except Exception as error:
        raise RunError(f'{what} {expression!r}: {type(error).__name__}: {error}') from None
    finally:
        sys.path[:] = path


def after_launch(expression, shown, what, use):
    """use() of what a --show or --save-only expression gives on the outputs of the run. An error says that they are the
    run's: the check before the run leaves to it whatever can depend on them."""
    try:
        return use(evaluate(expression, shown, what))
    except Exception as error:
        text = str(error) if isinstance(error, RunError) else f'{what} {expression!r}: {type(error).__name__}: {error}'
        raise RunError(f'after the launch, on the outputs of this run: {text}') from None


def syntax_text(expression, what, error):
    if what == '--show' and re.match(r'\s*[A-Za-z_]\w*\s*=(?!=)', expression):
        return f'--show takes EXPR, without NAME=, got {expression!r}'
    return f'{what} {expression!r}: {type(error).__name__}: {error}'


def assignment(text, flag):
    name, sep, expression = text.partition('=')
    if not sep or not name.strip().isidentifier():
        raise RunError(f'{flag} takes NAME=EXPR, got {text!r}')
    return name.strip(), expression


def save_only(text):
    """(key, expression) of a --save-only value: NAME=EXPR, or a parameter's NAME alone."""
    return (text, text) if text.isidentifier() else assignment(text, '--save-only')


# The task outputs that hold parts of other types in one integer buffer: {(its dtype, its shape): [(the part's index in
# it, its dtype, its shape)]}, as the tasks' oracles read them (test_public_case). Compared byte by byte, BF16 values that
# differ in the last place read "actual 181, expected 53", and a GDN prefill episode spent 65k tokens on such texts.
PACKED = {
    ('uint8', (19922944,)): [(slice(0, 16777216), 'bfloat16', (4096, 16, 128)),   # gdn_prefill, kda_prefill
                             (slice(16777216, 19922944), 'float32', (3, 16, 128, 128))],
    ('int32', (32768, 2, 8)): [((slice(None), 0), 'int32', (32768, 8)),           # moe_routing
                               ((slice(None), 1), 'float32', (32768, 8))],
}


def packed_parts(name, array):
    """[(the part in NumPy notation, its dtype, its values)] of a task's packed output (PACKED, also given flat), else []."""
    np = _numpy()
    array = np.asarray(array)
    for (dtype, shape), parts in PACKED.items():
        if array.dtype == dtype and array.shape in (shape, (int(np.prod(shape)),)):
            text = lambda at: ', '.join(':' if x == slice(None) else f'{x.start}:{x.stop}' if isinstance(x, slice) else str(x)
                                        for x in (at if isinstance(at, tuple) else (at,)))
            return [(f'{name}[{text(at)}]', kind, np.ascontiguousarray(array.reshape(shape)[at]).view(
                logical_dtype(kind)).reshape(size)) for at, kind, size in parts]
    return []


def previewed(name, array):
    """[(heading, text)] that show a changed output: its parts when it is a packed one."""
    return [(f'{part} as {dtype}{list(values.shape)}', formatted(widened(values))) for part, dtype, values in
            packed_parts(name, array)] or [(name, formatted(widened(array)))]


def compare(printer, name, actual, expected, atol, rtol):
    """--expect of one output, part by part when it is a packed one and the expression gave its integers."""
    np = _numpy()
    parts = packed_parts(name, actual)
    if parts:
        whole = np.asarray(expected)
        if whole.dtype.kind in 'iub' and whole.shape in ((), np.shape(actual)):
            raw = whole.astype(actual.dtype)
            if np.array_equal(raw, whole):
                wanted = packed_parts(name, np.broadcast_to(raw, np.shape(actual)))
                printer.add(f'expect {name}: the task\'s {name} holds {len(parts)} parts, each compared in its own type')
                for (part, dtype, got), (_, _, want) in zip(parts, wanted):
                    compare_values(printer, f'{part} as {dtype}{list(got.shape)}', got, widened(want), atol, rtol, part_of=name)
                return
    compare_values(printer, name, actual, expected, atol, rtol)


def compare_values(printer, name, actual, expected, atol, rtol, part_of=None):
    """part_of: the packed output that `name` describes a part of; its indices are the part's."""
    np = _numpy()
    actual = np.asarray(widened(actual), dtype=np.float64)
    try:
        expected = np.broadcast_to(np.asarray(expected, dtype=np.float64), actual.shape)
    except ValueError:
        raise RunError(f'--expect {name}: expected shape {np.shape(expected)}, output shape {actual.shape}') from None
    same_nan = np.isnan(actual) & np.isnan(expected)
    close = np.isclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True) | same_nan
    bad = np.argwhere(~close)
    with np.errstate(invalid='ignore'):  # the difference of two infinities is no number: counted below
        difference = np.abs(actual - expected)
    finite = np.isfinite(difference)
    status = 'MATCH' if not len(bad) else 'MISMATCH'
    # What the largest difference leaves out: elements whose difference is no finite number.
    same_inf = np.isinf(actual) & (actual == expected)
    other = int((~finite & ~same_nan & ~same_inf).sum())
    notes = [f'max |actual-expected| = {float(difference[finite].max()):.6g}'] if finite.any() else []
    notes += [f'{text} {count} of {actual.size} elements' for text, count in (
        ('both are NaN at', int(same_nan.sum())), ('both are the same infinity at', int(same_inf.sum())),
        ('one is NaN or infinite and the other differs at', other)) if count]
    printer.add(f'expect {name}: {status}: {len(bad)} of {actual.size} elements differ '
                + '; '.join([f'(atol={atol}, rtol={rtol})', *notes]))
    for index in bad[:MISMATCHES]:
        at = tuple(int(i) for i in index)
        printer.add(f'  {"" if part_of else name}{list(at)}: actual {actual[at]:.8g}, expected {expected[at]:.8g}')
    if len(bad) > MISMATCHES:
        printer.add(f'  ... {len(bad) - MISMATCHES} more')


def case_integers(case):
    """' (NAME = values, ...)' of the case's integer inputs, under the kernel's names; '' without any. The CPU checks may run
    on shorter lengths and print those: a time read as the time of those lengths looks far too slow."""
    np, roles, given = _numpy(), {name: role for name, _, _, role in case.buffers}, []
    for name, buffer in case.names.items():
        values = np.asarray(case.before[buffer])
        if roles[buffer] == 'output' or values.dtype.name not in ('int32', 'uint32', 'int64', 'uint64') or not values.size:
            continue
        given.append(f'{name} = {values.tolist()}' if values.size <= CASE_INTEGERS else
                     f'{name} = {values.dtype.name}{list(values.shape)} from {values.min()} to {values.max()}')
    return f' ({", ".join(given)})' if given else ''


def compare_case(printer, case, outputs):
    """Print the case's verdict on the outputs, then each output's failed elements (public_case.difference), under the
    task's names."""
    report = case.report({case.names[name]: value for name, value in outputs.items()})
    mismatches = report.pop('mismatches', [])
    ok = report.pop('ok')
    printer.add(f'task case {report.pop("case")}{case_integers(case)}: ' + ('MATCH' if ok else 'MISMATCH'))
    if ok:
        printer.add('  The task case is a test you can use; evaluate runs other cases.')
    renamed = [f'{buffer} is {name} here' for name, buffer in case.names.items() if name != buffer]
    if renamed and not ok:
        printer.add('  This comparison uses the task\'s names: ' + ', '.join(renamed))
    printer.add('  ' + ', '.join(f'{key}={value:.6g}' if isinstance(value, float) else f'{key}={value}'
                                 for key, value in report.items() if not isinstance(value, (dict, list))))
    for part in mismatches:
        printer.add(f'  {part["output"]} {part["shape"]}: {part["failed"]} of {part["checked"]} checked elements fail')
        for axis in part['axes']:
            most = ', '.join(f'{m["index"]} ({m["failed"]})' for m in axis.get('most_failures', []))
            printer.add(f'    axis {axis["axis"]}: at {axis["indices_failing"]} of {axis["of"]} indices: {axis["indices"]}'
                        + (f'; most at {most}' if most else ''))
        kept = part.get('still_initial')
        if kept:
            printer.add(f'    {kept["elements"]} of these {part["failed"]} hold the same bytes as before the launch ({kept["meaning"]})'
                        + ''.join(f'; axis {axis["axis"]}: at {axis["indices_holding"]} of {axis["of"]} indices: '
                                  f'{axis["indices"]}' for axis in kept.get('axes', [])))
        nan = part.get('written_as_nan')
        if nan:
            printer.add(f'    {nan["elements"]} of these {part["failed"]} were written as NaN'
                        + ''.join(f'; axis {axis["axis"]}: at {axis["indices_holding"]} of {axis["of"]} indices: '
                                  f'{axis["indices"]}' for axis in nan.get('axes', [])))
        for sample in part['samples']:
            printer.add(f'    {sample["index"]}: actual {sample["actual"]}, expected {sample["expected"]}')


def saved(outputs, path):
    np = _numpy()
    arrays = {name: widened(value) for name, value in outputs.items()}
    with open(path, 'wb') as handle:
        np.savez(handle, **arrays)


# ---- GPU stages: run on the GPU machine by the controller's request, never in the workspace --------

# Exit codes of the stages, which the controller reads: 0 ran, 2 a problem with the request,
# 3 the kernel did not compile, 1 anything else.
COMPILE_FAILED = 3
SAVE_LIMIT = 4 * 1024**2                # of values: a (16, 128, 512) output, float32 in the file, takes exactly this
SAVE_HEADERS = 64 * 1024                # and what the .npz itself adds
PROFILE_METRICS = {
    'gpu__time_duration.sum': 'duration',
    'sm__throughput.avg.pct_of_peak_sustained_elapsed': 'SM throughput %',
    'gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed': 'memory throughput %',
    'dram__throughput.avg.pct_of_peak_sustained_elapsed': 'DRAM throughput %',
    'sm__warps_active.avg.pct_of_peak_sustained_active': 'achieved occupancy %',
    'launch__registers_per_thread': 'registers per thread',
    'launch__shared_mem_per_block': 'shared memory per block',
    'launch__grid_size': 'grid size',
    'launch__block_size': 'block size',
}
GPU_ONLY_HERE = ('run_kernel: a GPU run goes to a B200 only as the last command of a run_command, with at most '
                 '2>&1 and | head -n N or | tail -n N after it (not piped into other commands, redirected or run '
                 'from a script). Nothing ran. Run it as:\n  {command}\nor add --cpu to run it here on the CPU '
                 'in NumSim.')


# The per-launch deadline of the GPU run's checked launch, as the evaluation's (staged_measure.py, whose
# wait_launch and _complete these are copies of; test_launch_deadline keeps them equal). remote_runner sets
# it in the run sandbox's environment for a plain GPU run only, so a launch under a profiler or the
# sanitizer (a tool's application, or --profile's child) keeps only the run's time limit. A launch the GPU
# had unfinished for that long, counted from when the GPU began it, ends the process with
# DEADLINE_EXCEEDED; one the GPU never began with DEADLINE_NOT_STARTED. The --bench timing has no deadline.
DEADLINE_ENV = 'TIRX_LAUNCH_DEADLINE_SECONDS'
DEADLINE_EXCEEDED, DEADLINE_NOT_STARTED = 86, 87
DEADLINE_LINE = 'tirx-run-launch-deadline'
POLL_FIRST, POLL_MAX = 0.0002, 0.005


class _QueryFailed(Exception):
    """An event query raised (a CUDA error); the caller's dev.sync() then raises it as before."""


def _complete(event):
    try:
        return bool(event.query())
    except Exception as exc:
        raise _QueryFailed() from exc


def wait_launch(start, end, limit, *, clock=time.monotonic, sleep=time.sleep):
    """Wait for event ``end`` (recorded after the launch; ``start`` before it). Call it once the launch
    call has returned. None when ``end`` completed or a query raised; else (outcome, seconds):
    'exceeded' when ``end`` was still incomplete ``limit`` seconds after ``start`` was first seen
    complete, 'not_started' when ``start`` was still incomplete ``limit`` seconds after the call.
    staged_measure.py and run_kernel.py hold the same copy (test_launch_deadline keeps them equal)."""
    try:
        returned, started, pause = clock(), None, POLL_FIRST
        while True:
            if _complete(end):
                return None
            if started is None and _complete(start):
                started = clock()
            now = clock()
            if started is None and now - returned > limit:
                if _complete(end):
                    return None
                if not _complete(start):
                    return 'not_started', now - returned
                started = clock()
            elif started is not None and now - started > limit:
                if _complete(end):
                    return None
                return 'exceeded', now - started
            sleep(pause)
            pause = min(pause * 2, POLL_MAX)
    except _QueryFailed:
        return None


def deadline_seconds():
    """The per-launch deadline this run was started with (DEADLINE_ENV), or None."""
    import math
    text = os.environ.get(DEADLINE_ENV)
    if not text:
        return None
    limit = float(text)
    if not (math.isfinite(limit) and limit > 0):
        raise RuntimeError(f'Invalid {DEADLINE_ENV}: {text!r}')
    return limit


def launch(executable, args, limit):
    """The checked launch under the deadline ``limit`` (seconds), on Torch's current stream as --bench's
    timing launches it (the default stream either way). Returns once the launch ended; the caller then
    syncs as before. At a breach, a line on stderr and the deadline's exit code, without cleanup: the
    process exit tears down the CUDA context and the unfinished launch with it."""
    import torch
    import tvm_ffi
    try:
        stream = torch.cuda.current_stream()
        start, end = torch.cuda.Event(), torch.cuda.Event()
    except Exception:
        executable(*args)  # no CUDA events here (Torch could not set up CUDA): the launch without a deadline
        return
    with tvm_ffi.use_torch_stream(stream):
        start.record(stream)
        executable(*args)
        end.record(stream)
    outcome = wait_launch(start, end, limit)
    if outcome is not None:
        print(f'{DEADLINE_LINE} outcome={outcome[0]} waited={outcome[1]:.3f} limit={limit:g}', file=sys.stderr,
              flush=True)
        os._exit(DEADLINE_EXCEEDED if outcome[0] == 'exceeded' else DEADLINE_NOT_STARTED)


CHANNEL_FILE_LIMIT = 32 * 1024**2
def full_arguments(argv, cwd):
    """argv as run_kernel.py's own parser (command_line) reads it: options under their full names, and FILE, --inputs
    and --save as absolute paths seen from `cwd`. The controller uses it too, so that both read a command the same way.
    What the parser refuses stays as it is."""
    import posixpath
    options = command_line()._option_string_actions
    path = lambda text: posixpath.normpath(posixpath.join(cwd, text))
    out, rest, positional, only = [], iter(argv), False, False
    for arg in rest:
        name, equals, value = arg.partition('=')
        if only or not arg.startswith('-') or arg == '-':
            out.append(arg if positional else path(arg))
            positional = True
            continue
        if arg == '--':  # left out: FILE is an absolute path now, and options may be added after it
            only = True
            continue
        if name.startswith('--') and name not in options:
            begun = [option for option in options if option.startswith(name)]
            name = begun[0] if len(begun) == 1 else name
        action = options.get(name)
        if action is None or action.nargs == 0:
            out.append(name + equals + value)
            continue
        if not equals:
            value = next(rest, None)
        if value is not None and name in ('--inputs', '--save') and (equals or not value.startswith('-')):
            value = path(value)
        out += [f'{name}={value}'] if equals else [name] if value is None else [name, value]
    return out


def channel_run(argv, options, starting=lambda: None):
    """A GPU run from inside any command, through the GPU tools' request channel (gpu_channel.py
    beside this file): FILE, the Python files beside it and --inputs go with the request. The exit
    code, or None when the channel is not there (or nobody serves it). starting: called once they are read."""
    import importlib.util
    import io
    import tarfile
    path = Path(__file__).with_name('gpu_channel.py')
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location('gpu_channel', path)
    channel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(channel)
    cwd, root = os.getcwd(), channel.WORKSPACE
    argv = full_arguments(argv, cwd)
    file = Path(os.path.normpath(os.path.join(cwd, options.file)))
    wanted = [file] + sorted(p for p in file.parent.glob('*.py') if p != file)
    if options.inputs:
        wanted.append(Path(os.path.normpath(os.path.join(cwd, options.inputs))))
    buffer, total = io.BytesIO(), 0
    with tarfile.open(fileobj=buffer, mode='w') as tar:
        for item in wanted:
            if not str(item).startswith(root + '/'):
                print(f'run_kernel: {item} is outside {root}')
                return 2
            if item.is_symlink() or not item.is_file():
                if item == file or item == wanted[-1] and options.inputs:
                    print(f'run_kernel: {item} is not a regular file in {root}')
                    return 2
                continue
            data = item.read_bytes()
            total += len(data)
            info = tarfile.TarInfo(str(item.relative_to(root)))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    if total > CHANNEL_FILE_LIMIT:
        print(f'run_kernel: the files to send exceed {CHANNEL_FILE_LIMIT // 1024**2} MiB')
        return 2
    starting()
    try:
        return channel.run({'tool': 'run_kernel', 'argv': argv, 'cwd': cwd}, buffer.getvalue())
    except channel.Unavailable:
        return None


def compile_text(text):
    """A compile error in at most about ERROR_CHARS characters: what a compiler's output says about errors
    (endless_iteration.compiler_errors), else the start, where TVM states the reason, and the end. An MXFP8 episode spent
    8 turns on "Error in codegen: cuda" and the IR below it: only the end was shown, without the reason."""
    text = text.replace('\0', '')  # NVRTC's log ends with one, and grep then takes the output for a binary file
    tools = shared()
    errors = tools.compiler_errors(text, ERROR_CHARS) if tools else None
    if errors:
        return errors
    if len(text) <= ERROR_CHARS:
        return text
    head = 2 * ERROR_CHARS // 3
    tail = ERROR_CHARS - head
    return f'{text[:head]}\n... [{len(text) - ERROR_CHARS} characters left out] ...\n{text[-tail:]}'


# A compile that its time limit stops prints nothing of its own, so the stage says on stderr what it is doing: the line a
# slow load has reached, and that the load is over. gpu_run shows the last of these lines with the stop, and no others.
STAGE_NOTE = 'run_kernel: compile: '
LOADING_SECONDS = 10


def running_line(frame, path):
    """The innermost line of the file `path` that frame runs, as name:line and its text."""
    path = Path(path)
    target = os.path.realpath(path)
    while frame is not None and os.path.realpath(frame.f_code.co_filename) != target:
        frame = frame.f_back
    if frame is None:
        return f'code outside {path.name}'
    try:
        text = path.read_text().splitlines()[frame.f_lineno - 1].strip()[:160]
    except (OSError, ValueError, IndexError):
        text = ''
    return f'{path.name}:{frame.f_lineno}' + (f' `{text}`' if text else '')


def noted_load(path, entry=None, prefix=STAGE_NOTE):
    """load(), with lines on stderr that start with prefix."""
    import signal
    import time
    started, name, large = time.monotonic(), Path(path).name, []

    def note(text):
        try:
            os.write(2, f'{prefix}{text}\n'.encode())
        except OSError:
            pass

    def poll(signum, frame):
        tools = shared()
        found = tools.checked_expression(frame) if tools and not large else None
        if found:
            large.append('; ' + tools.said_expression(*found, path).rstrip('.'))
        note(f'loading {name}, which traces its kernels, had taken {time.monotonic() - started:.0f} s and was at '
             f'{running_line(frame, path)}{"".join(large)}')
        if prefix != STAGE_NOTE:  # every line is shown, not only the last
            large[:] = [''] * len(large)

    try:
        previous = signal.signal(signal.SIGALRM, poll)
    except ValueError:  # not the main thread
        return load(path, entry)
    signal.siginterrupt(signal.SIGALRM, False)
    signal.setitimer(signal.ITIMER_REAL, LOADING_SECONDS, LOADING_SECONDS)
    try:
        loaded = load(path, entry)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    if prefix == STAGE_NOTE:
        note(f'{name} was loaded after {time.monotonic() - started:.0f} s and its kernel was being compiled')
    return loaded


TASK_CASE_VALUES = 'task-case.npz'


def keep_task_case(directory, params, values):
    """The task case's values as bits, in the parameters' order: made after the compile, before the GPU is taken, for every
    process that launches the kernel (the run, --profile's child, a profiler's application)."""
    np = _numpy()
    np.savez(Path(directory) / TASK_CASE_VALUES,
             *(values[name].view(f'uint{8 * values[name].dtype.itemsize}') for name, *_ in params))


def kept_task_case(directory, params):
    """{parameter: value} from keep_task_case's file."""
    with _numpy().load(Path(directory) / TASK_CASE_VALUES) as archive:
        return {name: from_storage(archive[f'arr_{i}'].shape, dtype, archive[f'arr_{i}'])
                for i, (name, _, dtype) in enumerate(params)}


def compile_stage(options, stdout):
    """Compile FILE's entry for sm_100a into OUT/kernel.so, with OUT/kernel.json describing it."""
    if options.task_case:
        check_task_case(options)
        if importlib.util.find_spec('public_case') is None:
            raise RunError(NO_TASK_CASE)
    import json
    import tvm_tirx as tvm
    import tvm_tirx.tirx  # noqa: F401
    entry, func = noted_load(options.file, options.entry)
    params = parameters(func)
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    out, tools = Path(options.out), shared()

    def build():
        try:
            with getattr(tools, 'generated_code', contextlib.nullcontext)():
                executable = tvm.compile(tvm.IRModule({'main': func}), target=target)
        except Exception as error:
            return f'{type(error).__name__}: {compile_text(str(error))}'
        out.mkdir(parents=True, exist_ok=True)
        executable.export_library(str(out / 'kernel.so'))
        return None

    if hasattr(tools, 'in_own_process'):  # the compiler can end its process instead of raising an error
        try:
            refused = tools.in_own_process(build, func, options.file)
        except tools.CompilerCrashed as crash:
            refused = str(crash)
    else:
        refused = build()
    if refused is not None:
        print(f'run_kernel: {entry} did not compile: {refused}', file=stdout)
        return COMPILE_FAILED
    (out / 'kernel.json').write_text(json.dumps({'entry': entry, 'parameters': params}))
    print(f'compiled {entry}', file=stdout)
    return 0


def case_stage(options):
    """The task case's values for the compiled kernel in COMPILED, kept in OUT: a process of its own, so that
    our work never counts toward the compile's limits."""
    entry, params = compiled_signature(options)
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    keep_task_case(out, params, open_task_case(options, entry, params)[1])
    return 0


def device_value(name, shape, dtype, value, raw):
    """(host array for a parameter's device buffer, or a Python scalar for a scalar parameter)."""
    np = _numpy()
    if shape is None:
        return to_storage(name, shape, dtype, value, raw)
    stored = to_storage(name, shape, dtype, value, raw)
    logical = logical_dtype(dtype)
    if logical is not None and logical.itemsize == stored.dtype.itemsize and logical != stored.dtype:
        return np.ascontiguousarray(stored).view(logical)
    return np.ascontiguousarray(stored)


def _mark(name):
    """A phase time of a GPU run, for its record only (tool_launcher.mark, beside this file on the GPU
    machine)."""
    try:
        from tool_launcher import mark
    except ImportError:
        return
    mark(name)


def compiled_signature(options):
    """(entry, parameters) of the compiled kernel (compile_stage's kernel.json)."""
    import json
    meta = json.loads((Path(options.compiled) / 'kernel.json').read_text())
    return meta['entry'], [(name, None if shape is None else tuple(shape), dtype)
                           for name, shape, dtype in meta['parameters']]


def host_values(options, entry, params, values, fill):
    """{parameter: its host array or scalar} to launch with; done before the GPU is taken."""
    np = _numpy()
    require_names(entry, params, values)
    total = sum(storage_dtype(dtype).itemsize * int(np.prod(shape)) for _, shape, dtype in params if shape)
    if total > MAX_BYTES:
        raise RunError(f'The parameters take {total / 1024**2:.0f} MiB; the limit is {MAX_BYTES // 1024**2} MiB')
    host = {}
    for name, shape, dtype in params:
        value = values.get(name, fill)
        if name not in values and not np.isfinite(fill) and (logical_dtype(dtype) is None
                                                             or logical_dtype(dtype).kind in 'iub'):
            value = 0
        host[name] = device_value(name, shape, dtype, value, name in options.raw and name in values)
    return host


def same_bytes(a, b):
    np = _numpy()
    return a.nbytes == b.nbytes and np.array_equal(*(np.ascontiguousarray(x).reshape(-1).view(np.uint8) for x in (a, b)))


@contextlib.contextmanager
def without_torch(skip=True):
    """tvm_ffi imports Torch when it can, for its Torch bridge, which this file uses only to time launches (gpu_timing)
    and for a launch with a deadline (launch).
    Under a profiler the imports run while the GPU is held (a plain run has made them before: tool_launcher.PRELOAD),
    so in here they leave Torch out. Code of the model's that imports Torch before or after gets it."""
    if not skip or 'torch' in sys.modules:
        yield
        return
    sys.modules['torch'] = None  # makes `import torch` raise ImportError, which tvm_ffi expects
    try:
        yield
    finally:
        if sys.modules.get('torch', True) is None:
            del sys.modules['torch']


def gpu_stage(options, entry, params, host, values, printer):
    """Launch the compiled kernel once on the GPU with these host values (host_values)."""
    np = _numpy()
    with without_torch(skip=not options.bench and deadline_seconds() is None):
        import tvm_ffi
        import tvm_tirx as tvm
        from tvm_tirx.codegen import Executable
    _mark('imported')
    dev = tvm.cuda(0)
    args, arrays = [], {}
    for name, shape, dtype in params:
        if shape is None:
            args.append(host[name])
            continue
        array = tvm.runtime.empty(shape, dtype, dev)
        try:
            array.copyfrom(host[name])
        except Exception:
            array.copyfrom(np.ascontiguousarray(host[name]).view(storage_dtype(dtype)))
        arrays[name] = array
        args.append(array)
    _mark('buffers_ready')
    executable = Executable(tvm_ffi.load_module(str(Path(options.compiled) / 'kernel.so')))
    _mark('loaded')
    limit = deadline_seconds()
    if limit is None:
        executable(*args)
    else:
        launch(executable, args, limit)
    dev.sync()
    _mark('launched')
    after = {}
    for name, array in arrays.items():
        shape, dtype = next((s, d) for n, s, d in params if n == name)
        try:
            data = array.numpy()
        except Exception:
            data = np.empty(shape, storage_dtype(dtype))
            array.copyto(data)
        after[name] = from_storage(shape, dtype, data)
    _mark('copied_out')
    changed = [name for name in arrays if not same_bytes(after[name], host[name])]
    printer.add(f'ran {entry} once on {dev.device_name or "the GPU"}')
    for name, shape, dtype in params:
        source = 'task case' if options.task_case else 'given' if name in values else f'fill {options.fill}'
        kind = 'scalar' if shape is None else (CHANGED if name in changed else SAME)
        printer.add(f'  {name}: {dtype}{list(shape) if shape is not None else ""} {kind}, {source}')
    uniform = None if options.task_case else uniform_integers(params, values, host, changed, options.fill)
    if uniform:
        printer.add(uniform)
    return executable, args, after, changed


SHOWN_LATER = 'shown.pickle'            # in OUT: what the compare stage needs to finish a run's text
SHOWN_LIMIT = 256 * 1024**2
SHOWING = 'tirx-showing'               # the compare stage's first line, before any of the model's code
# An expression with one of these may use the GPU's libraries, files, or this process beyond its values.
NOT_LATER = re.compile(r'torch|cuda|tvm|tirx|import|exec|eval|compile|open|load|save|file|memmap|globals|locals|vars|__|'
                       r'seterr|set_|setbuf|ctypes|testing|\blib\b|genfromtxt|fromregex|DataSource')
HELPERS_LATER_ENV = 'TIRX_HELPERS_LATER'  # remote_runner sets it for a request that asks (manifest helpers_later)
# A Python file beside FILE that such an expression uses comes along only then, and only when this process can give all of it to the next:
# it imports nothing else, prints nothing, and keeps nothing between two calls outside its module's plain values.
HELPER_IMPORTS = {'numpy', 'ml_dtypes', 'math', 'itertools', 'functools', 'struct', 'random'}
NOT_IN_HELPER = re.compile(NOT_LATER.pattern + r'|print|input|attr|\b(hash|id|set|frozenset|dir)\b')
# A parameter's default: a constant, or a name such as np.float32.
HELPER_DEFAULT = re.compile(r"-?\d[\w.+-]*|True|False|None|'[^']*'|(np|numpy|ml_dtypes)(\.\w+)+")


def helper_definitions(path):
    """(the statements of the Python file path that only import and define functions, the names bound last by them), or
    None when an expression that uses the file has to stay with the launch."""
    import ast
    try:
        tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef)) and ast.get_docstring(node, clean=False) is not None:
                node.body[0] = ast.copy_location(ast.Pass(), node.body[0])
        for node in ast.walk(tree):
            names = ([one.name for one in node.names] if isinstance(node, ast.Import) else
                     [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
            if any(name.partition('.')[0] not in HELPER_IMPORTS for name in names):
                return None
            if isinstance(node, ast.ImportFrom) and (node.level or node.names[0].name == '*'):
                return None
            if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal, ast.Set, ast.SetComp)):
                return None
            if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
                return None
            if isinstance(node, ast.FunctionDef) and node.decorator_list:
                return None
            if isinstance(node, (ast.FunctionDef, ast.Lambda)) and not all(
                    HELPER_DEFAULT.fullmatch(ast.unparse(one))
                    for one in (*node.args.defaults, *node.args.kw_defaults) if one is not None):
                return None
        if NOT_IN_HELPER.search(re.sub(r'(?m)^(\s*)(from \S+ )?import ', r'\1\2', ast.unparse(tree))):
            return None
    except (OSError, SyntaxError, ValueError, RecursionError):
        return None
    kept, bound = [], set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = {one.asname or one.name.partition('.')[0] for one in node.names}
        elif isinstance(node, ast.FunctionDef):
            names = {node.name}
        elif (isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name)):
            names = {node.targets[0].id}
        else:
            inner = list(ast.walk(node))
            if any(isinstance(one, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Delete)) for one in inner):
                return None
            bound -= {one.id for one in inner if isinstance(one, ast.Name) and not isinstance(one.ctx, ast.Load)}
            continue
        kept.append(node)
        bound |= names
    tree.body = kept
    return tree, bound


def plain_arrays(value):
    """The arrays in a value made only of numbers, strings, types, random generators and arrays; None for another value."""
    np = _numpy()
    if type(value) is np.ndarray:
        return [value]
    if type(value) in (tuple, list, dict):
        inner = [plain_arrays(one) for one in (value if type(value) is not dict else (*value, *value.values()))]
        return None if None in inner else [array for one in inner for array in one]
    plain = (value is None or type(value) in (bool, int, float, complex, str, bytes, np.random.Generator)
             or isinstance(value, (np.generic, np.dtype))
             or isinstance(value, type) and value.__module__ in ('builtins', 'numpy', 'ml_dtypes'))
    return [] if plain else None


def helper_state(names):
    """({name: the module's values} of those helper files that this process has imported, the arrays in them), or None
    when the expressions that use these files have to stay with the launch."""
    ours = {path.stem for path in Path(__file__).resolve().parent.glob('*.py')}
    taken = sys.stdlib_module_names | HELPER_IMPORTS
    if names and any(path.stem in taken for path in BESIDE.glob('*.py')):
        return None  # another import could find it
    state, arrays = {}, []
    for name in names:
        path, module = BESIDE / f'{name}.py', sys.modules.get(name)
        definitions = helper_definitions(path)
        if definitions is None or name in ours:
            return None
        if module is None:
            continue  # the compare stage imports it, as this process would now
        if Path(getattr(module, '__file__', None) or '').resolve() != path.resolve():
            return None
        state[name] = {}
        for key, value in vars(module).items():
            if key.startswith('__'):
                continue
            found = plain_arrays(value)
            if found is not None:
                state[name][key] = value
                arrays += found
            elif key not in definitions[1]:
                return None
    return state, arrays


def restore_helpers(state):
    """The helper files' modules as the launch's process left them: their functions, and its values."""
    import types
    for name, values in state.items():
        path = BESIDE / f'{name}.py'
        module = types.ModuleType(name)
        module.__file__ = str(path)
        vars(module).update(values)
        exec(compile(helper_definitions(path)[0], str(path), 'exec'), vars(module))
        vars(module).update(values)
        sys.modules[name] = module


def show_later(options, given, before, outputs, changed, printer):
    """Whether the compare stage, which has no GPU, evaluates this run's --save-only, --expect and --show: what they can
    see is then in OUT. It is this process's own (values, outputs, printed lines, random state), so nothing is evaluated
    twice and the text is the same. Not when that is uncertain: other libraries, unusual values, a Python file beside FILE that
    is more than functions of its arguments and plain values (helper_definitions)."""
    import pickle
    import random
    np = _numpy()
    expressions = [text.partition('=')[2] or text for text in (*options.assignments, *options.save_only, *options.expect)]
    expressions += options.show
    if options.bench or options.profile or not (options.save_only or options.expect or options.show):
        return False
    if any(NOT_LATER.search(text) for text in expressions):
        return False
    used = sorted({name for text in expressions for name in helpers(text, {})})
    if used and (os.environ.get(HELPERS_LATER_ENV) != '1' or any('attr' in text for text in expressions)):
        return False
    kept = helper_state(used)
    if kept is None:
        return False
    arrays = []
    for value in (*given.values(), *before.values(), *outputs.values(), *kept[1]):
        if type(value) is np.ndarray:
            if value.dtype.hasobject and value.ndim or not (value.flags.c_contiguous or value.flags.f_contiguous):
                return False
            if not any(value is other for other in arrays):
                arrays.append(value)
        elif type(value) not in (bool, int, float, complex):
            return False
    if sum(value.nbytes for value in arrays) > SHOWN_LIMIT:
        return False
    # Two names of one buffer: an expression that writes into one changes the other.
    if any(np.may_share_memory(a, b) for i, a in enumerate(arrays) for b in arrays[:i]):
        return False
    path = Path(options.out) / SHOWN_LATER
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as handle:
            pickle.dump((given, before, outputs, arrays, [value.flags.writeable for value in arrays], changed, printer.lines,
                         printer.dropped, kept[0], np.random.get_state(), random.getstate()), handle, protocol=5)
        return True
    except Exception:
        path.unlink(missing_ok=True)
        return False


def shown_later(directory, printer):
    """(given, before, outputs, changed) of show_later's file, with its printed lines and random state in place."""
    import pickle
    import random
    np = _numpy()
    import ml_dtypes  # noqa: F401 (its dtypes)
    with open(Path(directory) / SHOWN_LATER, 'rb') as handle:
        (given, before, outputs, arrays, writeable, changed, printer.lines, printer.dropped, modules, state,
         python_state) = pickle.load(handle)
    # Every array is loaded writable or already as it was. NumPy refuses to set the flag again on a large array of an
    # ml_dtypes type: its memory is the loaded bytes object, which nothing else holds.
    for array, flag in zip(arrays, writeable):
        if array.flags.writeable != flag:
            array.flags.writeable = flag
    restore_helpers(modules)
    np.random.set_state(state)
    random.setstate(python_state)
    return given, before, outputs, changed


def keep_outputs(directory, outputs, changed):
    """The changed buffers' bits, for the --task-case run's compare stage."""
    np = _numpy()
    Path(directory).mkdir(parents=True, exist_ok=True)
    np.savez(Path(directory) / 'outputs.npz',
             **{name: outputs[name].view(f'uint{8 * outputs[name].dtype.itemsize}') for name in changed})


def kept_outputs(directory, params, values):
    """({parameter: its array after the launch}, the changed ones) from keep_outputs' file."""
    np = _numpy()
    shapes = {name: (shape, dtype) for name, shape, dtype in params}
    with np.load(Path(directory) / 'outputs.npz') as archive:
        kept = {name: from_storage(*shapes[name], archive[name]) for name in archive.files}
    return {name: kept.get(name, values[name]) for name in shapes}, list(kept)


def bench(printer, executable, args, reps, note=''):
    """note: filled()'s sentences."""
    from gpu_timing import samples_ms, BACKENDS, TimingCopiesError
    np = _numpy()
    try:
        samples = samples_ms(executable, args, number=reps)
    except TimingCopiesError as error:
        printer.add(f'bench: not timed, which is no failure of the kernel: {error}')
        return
    printer.add(f'bench: {np.median(samples) * 1000:.2f} us per launch (median of {len(samples)} samples, '
                f'each the median of {reps} launches after 3 warm-up launches; timer: {", ".join(sorted(set(BACKENDS)))})'
                + (f'.{note}' if note else ''))


# Nsight Compute replays a kernel launch without CUDA 13.2's shared-memory-mode launch attribute, which
# TIRx's host code uses for more than 48 KiB of dynamic shared memory (most TMA/tcgen05 kernels), so
# every replay of such a kernel fails with LaunchFailed. Under a profiler, this preloaded library moves
# that opt-in to the function attribute that profilers carry over (the pre-13.2 way, same limit).
LAUNCH_SHIM = r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <cuda.h>
typedef CUresult (*launch_fn)(const CUlaunchConfig *, CUfunction, void **, void **);
typedef CUresult (*attribute_fn)(CUfunction, CUfunction_attribute, int);
/* The driver's own entry point: the next definition after this library, or the one in the loaded
   libcuda (a library dlopen'ed with RTLD_LOCAL is not in the global scope RTLD_NEXT searches). */
static void *driver(const char *name) {
  void *found = dlsym(RTLD_NEXT, name);
  if (!found) {
    void *library = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (library) found = dlsym(library, name);
  }
  return found;
}
static CUresult forward(launch_fn *real, const char *name, const CUlaunchConfig *config, CUfunction f,
                        void **params, void **extra) {
  if (!*real) *real = (launch_fn)driver(name);  /* resolved once; a racing second lookup finds the same */
  if (!*real) return CUDA_ERROR_NOT_FOUND;
  CUlaunchAttribute kept[32];
  CUlaunchConfig copy = *config;
  unsigned n = 0, optin = 0;
  for (unsigned i = 0; i < config->numAttrs && i < 32; ++i) {
    if (config->attrs[i].id == CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE &&
        config->attrs[i].value.sharedMemoryMode == 2) {
      optin = 1;
      continue;
    }
    kept[n++] = config->attrs[i];
  }
  if (optin && config->numAttrs <= 32) {
    static attribute_fn set;
    if (!set) set = (attribute_fn)driver("cuFuncSetAttribute");
    if (set && set(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)config->sharedMemBytes) == CUDA_SUCCESS) {
      copy.attrs = kept;
      copy.numAttrs = n;
      config = &copy;
    }
  }
  return (*real)(config, f, params, extra);
}
static launch_fn launch, launch_ptsz;
CUresult cuLaunchKernelEx(const CUlaunchConfig *c, CUfunction f, void **p, void **e) {
  return forward(&launch, "cuLaunchKernelEx", c, f, p, e);
}
CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig *c, CUfunction f, void **p, void **e) {
  return forward(&launch_ptsz, "cuLaunchKernelEx_ptsz", c, f, p, e);
}
'''


def launch_shim(directory):
    """Build LAUNCH_SHIM into `directory`; its path, or None when it does not build here."""
    import subprocess
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'launch_shim.c').write_text(LAUNCH_SHIM)
    target = directory / 'launch_shim.so'
    for compiler in ('cc', 'gcc', 'g++'):
        try:
            done = subprocess.run([compiler, '-shared', '-fPIC', '-O2', '-I/usr/local/cuda/include', '-x', 'c',
                                   str(directory / 'launch_shim.c'), '-o', str(target), '-ldl'],
                                  capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if done.returncode == 0:
            return str(target)
    return None


def profile(printer, options, note=''):
    """Profile one launch with Nsight Compute in a child process; print the main counters. note: filled()'s sentences."""
    import csv
    import shutil
    import subprocess
    tool = shutil.which('ncu') or next((str(p) for p in Path('/opt/nvidia/nsight-compute').glob('*/ncu')), None)
    if tool is None:
        printer.add('profile: unavailable (no profiler on the GPU machine)')
        return
    argv = [a for a in sys.argv[1:] if a not in ('--profile', '--bench', '--wait-go')]
    command = [tool, '--csv', '--page', 'raw', '--metrics', ','.join(PROFILE_METRICS), '--launch-count', '1',
               '--target-processes', 'all', sys.executable, sys.argv[0], *argv, '--profiled']
    env = dict(os.environ)
    env.pop(DEADLINE_ENV, None)  # the profiled launch replays under Nsight Compute: the run's limit only
    import tempfile
    shim = launch_shim(tempfile.mkdtemp(prefix='launch-shim-'))
    if shim:
        env['LD_PRELOAD'] = shim
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=45, env=env)
    except subprocess.TimeoutExpired:
        printer.add('profile: the profiled launch did not finish within 45 s')
        return
    rows = [line for line in done.stdout.splitlines() if line.startswith('"')]
    table = list(csv.reader(rows))
    measured = len(table) >= 3 and any(value.strip() not in ('', 'nan', 'n/a') for value in table[2])
    if done.returncode or not measured:
        # The profiler's own messages (==ERROR== lines first), never the empty CSV rows.
        text = [line.strip() for line in (done.stdout + '\n' + done.stderr).splitlines()
                if line.strip() and not line.startswith('"')]
        reason = [line for line in text if line.startswith('==ERROR==')] or text
        printer.add('profile: unavailable: ' + ' '.join((reason or ['no counters'])[-3:])[:400])
        return
    if note:
        printer.add(f'profile:{note}')
    header, units, values = table[0], table[1], table[2]
    for metric, label in PROFILE_METRICS.items():
        if metric in header:
            at = header.index(metric)
            printer.add(f'profile: {label}: {values[at]} {units[at]}'.rstrip())


# The GPU run's imports and compile happen before the GPU lease: remote_runner.compile_user compiles
# in a sandbox without the GPU, then starts this process in the GPU sandbox during its cpu_only run,
# and tool_launcher.wait_for_go (beside this file on the GPU machine) holds it at `ready`.


def canary_stage(stdout):
    """A tiny GPU computation with a known result: whether the GPU still works after a run that
    hung or crashed."""
    import torch
    n = 1 << 20
    x = torch.arange(n, device='cuda', dtype=torch.int64)
    total = int((x * 2).sum().item())
    torch.cuda.synchronize()
    ok = total == n * (n - 1)
    print('canary ' + ('ok' if ok else f'wrong result {total}'), file=stdout)
    return 0 if ok else 1


# ---- the check before a GPU run: in the workspace, on the CPU ---------------------------------------
#
# A GPU run whose arguments are certain to fail there (a --set, --expect or --show expression that
# raises, a parameter name or shape that does not match, an option the GPU run refuses) is answered
# here with the message the GPU run would print, and nothing goes to the GPU. The check follows the GPU
# stages' own steps in their order, on CPU arrays of the declared shapes, and refuses only at a step
# that fails whatever the kernel computes (_fails_for_any_output for --show and --save-only). At anything it cannot decide (an expression that may read
# files, the environment or the clock; a helper file or a kernel file that does not load here for a reason that may
# differ on the GPU machine, _certain_load_failure; a step whose outcome depends on the values the kernel writes) it stops, and the run goes to the GPU.

CHECKED = 'run_kernel: checked before the GPU run: nothing ran on the GPU and the run was not counted.'
CHECK_SECONDS = 20
GPU_PYTHON = (3, 12)  # the GPU machine's Python: syntax errors are certain only under the same version
# The check child's address-space limit (RLIMIT_AS). It runs inside the episode's sandbox, whose
# Slurm step memory cgroup is 32 GiB (generate.SANDBOX_MEMORY; 16 GiB when this was chosen, and a
# config may still set that) and is shared with the model's own processes, so the child gets 4 GiB. The interpreter with NumPy, tvm_tirx and a loaded kernel
# reserves about 1 GiB of it (1,025 MiB measured in the v12r image). A check that needs more is
# undecided and the run goes to the GPU, which has its own 32 GiB limit.
CHECK_MEMORY = 4 * 1024**3
CHECK_BYTES = 256 * 1024**2  # parameters larger than this go to the GPU unchecked
OUTSIDE = re.compile(r'\b(load|loadtxt|genfromtxt|fromfile|fromregex|memmap|open|import|__import__|exec|eval|'
                     r'compile|globals|locals|vars|os|sys|subprocess|shutil|pathlib|Path|glob|environ|getenv|'
                     r'input|breakpoint|time|datetime)\b')


class _Undecided(Exception):
    """The check cannot tell whether the GPU run fails here: the run goes to the GPU."""


class _Fails(Exception):
    """A step that fails on the GPU with an error other than RunError; args[0] is (text, exit code)."""


def _check_syntax(options):
    """RunError when an expression does not compile, or --set, --expect or --save-only is not NAME=EXPR."""
    for flag, texts in (('--set', options.assignments), ('--expect', options.expect), ('--save-only', options.save_only),
                        ('--show', options.show)):
        for text in texts:
            name, expression = ('', text) if flag == '--show' else save_only(text) if flag == '--save-only' else assignment(text, flag)
            what = flag if flag in ('--show', '--save-only') else f'{flag} {name}='
            try:
                compile(expression.lstrip(' \t'), '<string>', 'eval')  # as eval() compiles it (it drops leading blanks)
            except SyntaxError as error:
                if sys.version_info[:2] == GPU_PYTHON:
                    raise RunError(syntax_text(expression, what, error)) from None
            except (ValueError, MemoryError, RecursionError):
                pass


def _check_names(options, entry, params):
    """RunError when --set or --expect names no parameter that it can take."""
    require_names(entry, params, {assignment(text, '--set')[0] for text in options.assignments})
    for text in options.expect:
        require_tensor(assignment(text, '--expect')[0], params)


def _check_expression(expression, values, what):
    """evaluate(), where anything that could differ on the GPU machine is undecided rather than failed. A helper file goes
    to the GPU machine with the run: its error is certain there when it is one of its own Python (LOAD_FAILURES)."""
    try:
        compile(expression.lstrip(' \t'), '<string>', 'eval')
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        raise _Undecided('expression does not compile here') from None  # _check_syntax had its say
    if OUTSIDE.search(expression):
        raise _Undecided('expression may read files, the environment or the clock')
    if helpers(expression, values):
        import io
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return evaluate(expression, values, what)
        except RunError as error:
            if sys.version_info[:2] == GPU_PYTHON and type(error.__context__).__name__ in LOAD_FAILURES:
                raise
            raise _Undecided('a helper file fails here for a reason that may differ on the GPU machine') from None
    try:
        return eval(expression, {**namespace(values), '__builtins__': __builtins__})
    except (MemoryError, RecursionError):
        raise _Undecided('memory or recursion') from None
    except Exception as error:
        raise RunError(f'{what} {expression!r}: {type(error).__name__}: {error}') from None


# Methods of an array that can fail only through its shape or dtype, with arguments that name no parameter.
SHAPE_METHODS = {'reshape', 'transpose', 'swapaxes', 'ravel', 'flatten', 'squeeze', 'astype', 'view', 'copy'}


def _fails_for_any_output(expression, values, what, use):
    """RunError when an expression that sees the kernel's outputs fails whatever the kernel writes: a name that does not
    exist, an attribute that an array or NumPy does not have, an index or a shape that does not fit a parameter. Only parts
    that are always evaluated count, and only they are evaluated, on `values`, whose shapes are the run's. Everything
    else, a helper file's functions too, may fail on these values and not on the kernel's: the run decides."""
    import ast
    import builtins
    if OUTSIDE.search(expression):
        return
    try:
        tree = ast.parse(expression.strip(), mode='eval').body
    except (SyntaxError, ValueError, RecursionError):
        return
    if any(isinstance(node, ast.NamedExpr) for node in ast.walk(tree)):
        return  # a name may stand for something else
    known = {'np', 'ml_dtypes', *values, *helpers(expression, values)}
    libraries = lambda node: (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                              and node.value.id in ('np', 'ml_dtypes') and node.value.id not in values)

    def fixed(node):
        """Whether a node's value involves no parameter and no call."""
        return all(isinstance(n, (ast.Constant, ast.Slice, ast.Tuple, ast.List, ast.UnaryOp, ast.unaryop, ast.expr_context))
                   or libraries(n) or isinstance(n, ast.Name) and n.id in ('np', 'ml_dtypes', 'int', 'float', 'bool')
                   and n.id not in values for n in ast.walk(node))

    def shaped(node):
        """Whether only shapes and dtypes decide if a node can be evaluated."""
        if isinstance(node, ast.Name):
            return node.id in values
        if isinstance(node, ast.Subscript):
            return shaped(node.value) and fixed(node.slice)
        if isinstance(node, ast.Attribute):
            return node.attr == 'T' and shaped(node.value)
        if isinstance(node, ast.Call):
            return (isinstance(node.func, ast.Attribute) and node.func.attr in SHAPE_METHODS and shaped(node.func.value)
                    and all(map(fixed, node.args)) and all(k.arg and fixed(k.value) for k in node.keywords))
        if isinstance(node, ast.BinOp):
            return isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)) and any(map(shaped, (node.left, node.right))) \
                and all(shaped(side) or isinstance(side, ast.Constant) for side in (node.left, node.right))
        return False

    def tried(node, then=lambda value: None):
        _numpy()
        import warnings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                then(eval(compile(ast.Expression(node), '<string>', 'eval'), {**namespace(values), '__builtins__': __builtins__}))
        except (MemoryError, RecursionError):
            raise _Undecided('memory or recursion') from None
        except Exception as error:
            raise RunError(f'{what} {expression!r}: {type(error).__name__}: {error}') from None

    def visit(node):
        if isinstance(node, ast.Name):
            if node.id not in known and not hasattr(builtins, node.id):
                tried(node)
            return
        if shaped(node) or libraries(node):
            return tried(node)
        if isinstance(node, ast.Attribute) and shaped(node.value):
            return tried(node)
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return  # may never run, and has names of its own
        parts = ([node.test] if isinstance(node, ast.IfExp) else node.values[:1] if isinstance(node, ast.BoolOp)
                 else [node.left, node.comparators[0]] if isinstance(node, ast.Compare) else ast.iter_child_nodes(node))
        for part in parts:
            visit(part)
    visit(tree)
    if shaped(tree) or isinstance(tree, (ast.Tuple, ast.List)) and tree.elts and all(map(shaped, tree.elts)):
        tried(tree, use)  # a ragged tuple cannot be printed


def _check_signature(options, signature):
    """(entry, parameters) of the kernel, or `signature` when given."""
    if signature is not None:
        return signature
    try:
        entry, func = load(options.file, options.entry)
        return entry, parameters(func)
    except Exception as error:
        if isinstance(error, RunError) and Path(options.file).is_file():
            raise  # which kernel of FILE to run
        if _certain_load_failure(error, options.file):
            text = f'run_kernel: {type(error).__name__}: {explained(error, options.file)}'[:ERROR_CHARS]
            raise _Fails((text, 1)) from None
        raise _Undecided('the kernel does not load here') from None  # the GPU machine reports what is wrong
    except SystemExit:
        raise _Undecided('the kernel does not load here') from None


# 43 of 316 GPU runs of four arms waited for a slot, were counted, and then failed while the kernel was traced.
LOAD_FAILURES = {'SyntaxError', 'IndentationError', 'TabError', 'TypeError', 'ValueError', 'AttributeError', 'KeyError',
                 'IndexError', 'NameError', 'UnboundLocalError', 'AssertionError', 'LowLevelIRContractError'}


def _certain_load_failure(error, path):
    """Whether loading FILE fails on the GPU machine as it did here: an error of FILE's own Python or of the DSL
    calls it makes. A missing module or file, memory and anything else may differ there."""
    if sys.version_info[:2] != GPU_PYTHON or type(error).__name__ not in LOAD_FAILURES:
        return False
    file = os.path.realpath(path)
    if isinstance(error, SyntaxError):
        return os.path.realpath(error.filename or '') == file
    return any(os.path.realpath(frame.filename) == file for frame in traceback.extract_tb(error.__traceback__))


def _check_steps(options, signature=None):
    """The GPU run's steps in order: raises RunError or _Fails at the first certain failure; True when the run takes
    the task case (times_task_case). `signature`: (entry, parameters) instead of loading FILE (for tests and replays)."""
    np = _numpy()
    if options.check or options.ctas is not None:
        raise RunError('--check and --ctas apply to --cpu runs only')
    if not 1 <= options.reps <= 1000:
        raise RunError('--reps must be between 1 and 1000')
    _check_syntax(options)
    if options.task_case:
        check_task_case(options)
        import public_case
        signature = _check_signature(options, signature)
        try:
            public_case.check_parameters(public_case.task_entry(), *signature)
        except public_case.CaseError as error:
            raise RunError(f'--task-case: {error}') from None
        _check_names(options, *signature)
        return  # the case, and what reads it, are made on the GPU machine
    fill = fill_number(options.fill)
    if (options.bench or options.profile) and not (options.fill_given or options.inputs or options.assignments or options.raw):
        signature = _check_signature(options, signature)
        if times_task_case(options, signature):
            return True
    unloaded = None
    try:  # before the expressions: with a helper file they can take long
        signature = _check_signature(options, signature)
        _check_names(options, *signature)
    except _Undecided as undecided:
        unloaded = undecided
    values = {}
    if options.inputs:
        try:
            with np.load(options.inputs) as archive:
                values.update({key: archive[key] for key in archive.files})
        except (OSError, ValueError) as error:
            raise RunError(f'--inputs {options.inputs}: {error}') from None
    for text in options.assignments:
        name, expression = assignment(text, '--set')
        try:
            values[name] = _check_expression(expression, values, f'--set {name}=')
        except RunError as error:
            if signature is None:
                raise
            of = declared([param for param in signature[1] if param[0] == name])
            raise RunError(f'{error}. The parameter: {of}') from None
    if unloaded is not None:
        raise unloaded
    if not values and not options.expect and not options.show and not options.save_only:
        return  # every parameter filled with --fill: only loading the kernel can fail for certain
    try:
        given = {name: widened(np.asarray(v)) if hasattr(v, 'dtype') else v for name, v in values.items()}
    except (MemoryError, RecursionError):
        raise _Undecided('memory or recursion') from None
    except Exception as error:
        raise _Fails((f'run_kernel: {type(error).__name__}: {error}'[:ERROR_CHARS], 1)) from None
    entry, params = signature
    # host_values: the parameters, then each value as it is copied to the GPU.
    require_names(entry, params, values)
    total = sum(storage_dtype(dtype).itemsize * int(np.prod(shape)) for _, shape, dtype in params if shape)
    if total > MAX_BYTES:
        raise RunError(f'The parameters take {total / 1024**2:.0f} MiB; the limit is {MAX_BYTES // 1024**2} MiB')
    if total > CHECK_BYTES:
        raise _Undecided('parameters too large to check here')
    host = {}
    for name, shape, dtype in params:
        value = values.get(name, fill)
        if name not in values and not np.isfinite(fill) and (logical_dtype(dtype) is None
                                                             or logical_dtype(dtype).kind in 'iub'):
            value = 0
        try:
            host[name] = device_value(name, shape, dtype, value, name in options.raw and name in values)
        except RunError:
            raise
        except (MemoryError, RecursionError):
            raise _Undecided('memory or recursion') from None
        except Exception as error:
            raise _Fails((f'run_kernel: {type(error).__name__}: {error}'[:ERROR_CHARS], 1)) from None
    # The outputs hold what the kernel wrote only after the launch: here they stand for their shapes and dtypes.
    outputs = {name: from_storage(shape, dtype, np.ascontiguousarray(host[name]).view(storage_dtype(dtype)))
               for name, shape, dtype in params if shape is not None}
    shown = {**given, **{name: widened(value) for name, value in outputs.items()}}
    # One of these that is undecided leaves the others to be checked.
    for text in options.save_only:
        with contextlib.suppress(_Undecided):
            _fails_for_any_output(save_only(text)[1], shown, '--save-only', lambda value: widened(np.asarray(value)))
    try:
        before = {**given, **before_launch(options.expect, params, values, fill, options.raw)}
    except RunError:
        raise
    except Exception:
        raise _Undecided('the parameters before the launch') from None
    for text in options.expect:
        name, expression = assignment(text, '--expect')
        require_tensor(name, params)
        try:
            expected = _check_expression(expression, before, f'--expect {name}=')
        except _Undecided:
            continue
        try:
            compare(Printer(), name, outputs[name], expected, options.atol, options.rtol)
        except RunError:
            raise
        except (MemoryError, RecursionError):
            raise _Undecided('memory or recursion') from None
        except Exception as error:
            raise _Fails((f'run_kernel: {type(error).__name__}: {error}'[:ERROR_CHARS], 1)) from None
    for expression in options.show:
        with contextlib.suppress(_Undecided):
            _fails_for_any_output(expression, shown, '--show', formatted)


def _check_result(options, signature):
    """check_arguments' answer, computed in this process."""
    try:
        return (TAKES_TASK_CASE, 0) if _check_steps(options, signature) else None
    except RunError as error:
        return f'run_kernel: {error}', 2
    except _Fails as failed:
        return failed.args[0]
    except Exception:  # _Undecided, and anything unexpected here
        return None


def check_arguments(options, seconds=CHECK_SECONDS, signature=None):
    """None when a GPU run with these options may go ahead, (TAKES_TASK_CASE, 0) when it does so with --task-case; else
    (text, exit code) of a run certain to fail on the GPU, as the GPU run prints it. The check runs in a child process
    with the GPU run's memory limit, and one that has not answered within `seconds` is undecided: the run goes ahead."""
    import json
    import select
    import signal
    try:
        reader, writer = os.pipe()
        pid = os.fork()
    except (AttributeError, OSError):
        return None
    if pid == 0:  # the child: answer on the pipe, then leave without running anything of the parent's
        answer = None
        try:
            os.close(reader)
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (CHECK_MEMORY, CHECK_MEMORY))
            answer = _check_result(options, signature)
        except BaseException:
            answer = None
        finally:
            try:
                os.write(writer, json.dumps(answer).encode())
            finally:
                os._exit(0)
    os.close(writer)
    data, deadline = b'', time.monotonic() + seconds
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([reader], [], [], left)[0]:
                os.kill(pid, signal.SIGKILL)
                return None
            chunk = os.read(reader, 65536)
            if not chunk:
                break
            data += chunk
    finally:
        os.close(reader)
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass
    try:
        answer = json.loads(data.decode()) if data else None
    except ValueError:
        return None
    return (answer[0], answer[1]) if isinstance(answer, list) and len(answer) == 2 else None


# Two MXFP8 episodes met evaluate's import rule only at their last turns: run_kernel accepts any import, which test
# kernels may need. The first line is also in gpu_run.IMPORT_NOTE, which looks for it.
IMPORT_NOTE = 'run_kernel accepts these imports; evaluate refuses them in kernel.py:'


def import_note(path):
    """IMPORT_NOTE and evaluate's own text for each import in FILE that its source rules refuse, else ''."""
    import ast
    try:
        from exploration_contract import IMPORTS, Violation
        source = Path(path).read_text()
        tree = ast.parse(source)
        refused = [Violation('import', node) for node in ast.walk(tree)
                   if isinstance(node, (ast.Import, ast.ImportFrom))
                   and (node not in tree.body or ast.unparse(node) not in IMPORTS)]
        if not refused:
            return ''
        from harness_check import FIRST_OF, explain_violations
        text = explain_violations(source, '', (), refused)  # without its count, which is of every rule in evaluate
        return f'{IMPORT_NOTE}\n{text.replace(FIRST_OF.format(count=len(refused)), "")}'
    except Exception:  # not a file of this Python, or no source rules here
        return ''


class _Fill(argparse.Action):
    """--fill, noting that it was given: `--fill 0` asks for zeros (times_task_case)."""

    def __call__(self, parser, options, value, flag=None):
        options.fill, options.fill_given = value, True


BENCH_NUMBER = '--bench takes no number, got {given!r}'


class _Parser(argparse.ArgumentParser):
    """argparse named only the number of `--bench 25` ("unrecognized arguments: 25"), so an episode did not see which
    option it came from (mla_decode 5501454.412 episode 0)."""

    arguments = ()

    def parse_known_args(self, args=None, namespace=None):
        self.arguments = list(sys.argv[1:] if args is None else args)
        return super().parse_known_args(args, namespace)

    def error(self, message):
        given = re.search(r'(?<!\S)--bench[ =]-?\d+(\.\d+)?(?!\S)', ' '.join(self.arguments))
        super().error(message + (f'; {BENCH_NUMBER.format(given=given[0])}' if given else ''))


def command_line():
    """run_kernel.py's argument parser (the GPU stages parse their arguments with the same one)."""
    parser = _Parser(prog='run_kernel.py', description=__doc__.split('\n\n')[0],
                     formatter_class=argparse.RawDescriptionHelpFormatter,
                     epilog='\n\n'.join(__doc__.split('\n\n')[1:]), add_help=True)
    parser.add_argument('file')
    parser.add_argument('--entry')
    parser.add_argument('--set', action='append', default=[], dest='assignments')
    parser.add_argument('--inputs')
    parser.add_argument('--fill', default='0', action=_Fill)
    parser.set_defaults(fill_given=False)
    parser.add_argument('--raw', action='append', default=[])
    parser.add_argument('--show', action='append', default=[])
    parser.add_argument('--expect', action='append', default=[])
    parser.add_argument('--atol', type=float, default=0.0)
    parser.add_argument('--rtol', type=float, default=0.0)
    parser.add_argument('--save', default=DEFAULT_SAVE)
    parser.add_argument('--save-only', action='append', default=[])
    parser.add_argument('--task-case', action='store_true')
    parser.add_argument('--bench', action='store_true')
    parser.add_argument('--reps', type=int, default=50, help=argparse.SUPPRESS)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--ctas')
    # Set only by the controller's GPU request.
    parser.add_argument('--stage', choices=['compile', 'case', 'run', 'compare', 'canary'], help=argparse.SUPPRESS)
    parser.add_argument('--wait-go', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--out', help=argparse.SUPPRESS)
    parser.add_argument('--compiled', help=argparse.SUPPRESS)
    parser.add_argument('--profiled', action='store_true', help=argparse.SUPPRESS)
    # Set only by the controller: check the arguments here (check_arguments) without a GPU run.
    parser.add_argument('--check-args', action='store_true', help=argparse.SUPPRESS)
    return parser


def set_earlier_aside(arguments):
    """Rename the earlier run's file at the default --save path to PREVIOUS, so that a run that saves nothing leaves none to
    be read as its own (gqa_varlen_prefill 5498018.531 episode 5), whether it failed or did not take place (mla_decode
    5501454.412 episode 0: the GPU service was unavailable). Nothing is lost: after more such runs PREVIOUS is still the
    last output. A file under a name the model chose stays, and so do both when an argument names a file called like one,
    which this run, or its repeat without the mistake, reads. The command line may be one the parser refuses. The
    controller's own runs (--stage, --check-args) rename nothing."""
    path = Path(DEFAULT_SAVE)
    save, read, rest = str(path), [], iter(full_arguments(arguments, os.getcwd()))
    for arg in rest:
        name, equals, value = arg.partition('=')
        if name in ('--stage', '--check-args'):
            return
        if name == '--save':
            save = value if equals else next(rest, save)
        else:
            read.append(arg)
    named = re.compile(rf'(?<![\w.-])(?:{re.escape(path.name)}|{re.escape(PREVIOUS)})(?![\w.-])')
    if Path(os.path.abspath(save)) == path and not any(map(named.search, read)):
        try:
            path.replace(path.with_name(PREVIOUS))
        except OSError:  # there is none
            pass


QUICK_EXIT_ENV = 'TIRX_QUICK_EXIT'  # remote_runner sets it for a request that asks (manifest quick_exit)


def quick_exit():
    """With QUICK_EXIT_ENV set, end this process now with code 0: its output is written, and the libraries' own teardown,
    which holds the GPU for 0.6 s, is left out (the driver frees what a process had when it ends, however it ends). Returns
    without the switch, or when the output could not be written: the normal end then tells. measure_launcher.py and
    run_kernel.py hold the same copy (test_quick_exit)."""
    if os.environ.get(QUICK_EXIT_ENV) != '1':
        return
    import ctypes
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        if ctypes.CDLL(None).fflush(None):  # what C and C++ code printed
            return
    except Exception:
        return
    os._exit(0)


def finished(options):
    """The end of a run without an error. A profiler collects its report at its application's normal end."""
    if options.stage == 'run' and not options.profiled and not options.profile:
        quick_exit()
    return 0


def main(argv=None, stdout=None):
    stdout = stdout or sys.stdout
    parser = command_line()
    arguments = sys.argv[1:] if argv is None else argv
    try:
        options = parser.parse_args(argv)
    except SystemExit as error:
        if error.code == 2 and '--check-args' in arguments:  # the GPU run's parser refuses the same way
            print(CHECKED, file=sys.stderr)
        if error.code == 2:
            set_earlier_aside(arguments)
        raise
    global BESIDE
    BESIDE = Path(options.file).resolve().parent
    printer = Printer()
    report = {}
    # Once in a run: when all it reads is read, else at its end.
    starting = functools.cache(lambda: set_earlier_aside(arguments))
    try:
        if options.stage == 'compile':
            return compile_stage(options, stdout)
        if options.stage == 'case':
            return case_stage(options)
        if options.stage == 'canary':
            return canary_stage(stdout)
        if options.stage is None and not options.cpu:
            refused = check_arguments(options)
            if refused == (TAKES_TASK_CASE, 0):
                refused, arguments = None, [*arguments, '--task-case']
                if options.check_args:
                    print(TAKES_TASK_CASE, file=stdout)
            if refused is not None:
                print(refused[0] + '\n' + CHECKED, file=stdout)
                return refused[1]
            note = import_note(options.file)
            if note:
                print(note, file=stdout, flush=True)
            if options.check_args:
                return 0
            code = channel_run([arg for arg in arguments if arg != '--check-args'], options, starting)
            if code is not None:
                return code
            import shlex
            where = os.getcwd()
            command = ('' if where == '/workspace' else f'cd {shlex.quote(where)} && ') + \
                'python /workspace/.tirx/run_kernel.py ' + shlex.join(arguments)
            print(GPU_ONLY_HERE.format(command=command), file=stdout)
            return 2
        if not options.cpu and (options.check or options.ctas is not None):
            raise RunError('--check and --ctas apply to --cpu runs only')
        if options.cpu and (options.bench or options.profile):
            raise RunError('--bench and --profile need the GPU; drop --cpu')
        if not 1 <= options.reps <= 1000:
            raise RunError('--reps must be between 1 and 1000')
        if options.cpu:  # before the launch, which can take minutes; a GPU run had check_arguments
            _check_syntax(options)
        np = _numpy()
        fill = fill_number(options.fill)
        values = {}
        resumed = options.stage == 'compare' and not options.task_case  # its values are the run stage's (show_later)
        if options.inputs and not resumed:
            try:
                with np.load(options.inputs) as archive:
                    values.update({key: archive[key] for key in archive.files})
            except (OSError, ValueError) as error:
                raise RunError(f'--inputs {options.inputs}: {error}') from None
        for text in options.assignments if not resumed else ():
            name, expression = assignment(text, '--set')
            values[name] = evaluate(expression, values, f'--set {name}=')
        case = None
        if options.task_case:
            if options.stage:
                entry, params = compiled_signature(options)
            else:
                entry, func = load(options.file, options.entry)
                params = parameters(func)
            if options.stage == 'run':
                check_task_case(options)
                values = kept_task_case(options.compiled, params)
            else:
                case, values = open_task_case(options, entry, params)
        given = {name: widened(np.asarray(v)) if hasattr(v, 'dtype') else v for name, v in values.items()}
        if resumed:
            given, before, outputs, previews = shown_later(options.compiled, printer)
            print(SHOWING, file=stdout, flush=True)
            shown = {**given, **{name: widened(value) for name, value in outputs.items()}}
        elif options.stage == 'compare':
            # The rest of a --task-case run, in a sandbox without the GPU once the launch gave it up.
            before = before_launch(options.expect, params, values, fill, options.raw)
            outputs, previews = kept_outputs(options.compiled, params, values)
            shown = {**given, **{name: widened(value) for name, value in outputs.items()}}
        elif options.stage == 'run':
            entry, params = compiled_signature(options)
            # A run that leaves its outputs to the compare stage (--out) evaluates --expect there. A profiler's
            # application has no such stage: it evaluates --expect and --show itself, as with inputs of its own.
            compared_later = options.task_case and options.out
            before = ({} if options.profiled or compared_later else
                      before_launch(options.expect, params, values, fill, options.raw))
            host = host_values(options, entry, params, values, fill)
            if options.wait_go:
                from tool_launcher import PRELOAD, wait_for_go
                code = wait_for_go((*PRELOAD, 'harness_benchmark_common', 'gpu_timing'))
                if code is not None:
                    return code
            _mark('app_start')
            executable, args, outputs, changed = gpu_stage(options, entry, params, host, values, printer)
            if options.profiled:
                return 0
            if compared_later:
                keep_outputs(options.out, outputs, changed)
                if options.bench:
                    bench(printer, executable, args, options.reps)
                if options.profile:
                    profile(printer, options)
                print(printer.text(), file=stdout)
                return finished(options)
            shown = {**given, **{name: widened(value) for name, value in outputs.items()}}
            previews = changed
            if options.out and show_later(options, given, before, outputs, changed, printer):
                _mark('kept')
                return finished(options)
        else:
            ctas = None
            if options.ctas is not None:
                try:
                    ctas = sorted({int(x) for x in options.ctas.split(',') if x.strip()})
                except ValueError:
                    raise RunError(f'--ctas takes comma-separated CTA ids, got {options.ctas!r}') from None
            outputs = run_kernel(options.file, values, entry=options.entry, fill=fill,
                                 raw=tuple(options.raw), ctas=ctas, checks=options.check, report=report,
                                 expressions=options.expect, load=functools.partial(noted_load, prefix='run_kernel: '),
                                 starting=starting)
            before = report['before']
            printer.add(f'ran {report["entry"]} in NumSim on the CPU'
                        + (f' (CTAs {options.ctas} only)' if ctas is not None else ''))
            for name, shape, dtype, source in report['parameters']:
                source = 'task case' if options.task_case else source
                kind = 'scalar' if shape is None else (CHANGED if name in report['changed'] else SAME)
                printer.add(f'  {name}: {dtype}{list(shape) if shape is not None else ""} {kind}, {source}')
            uniform = None if options.task_case else uniform_integers(
                [(name, shape, dtype) for name, shape, dtype, _ in report['parameters']], values, report['bound'], report['changed'], options.fill)
            if uniform:
                printer.add(uniform)
            if report.get('register_never_set'):
                printer.add(f'  {report["register_never_set"]}')
            diagnostics = report.get('diagnostics', [])
            for item in diagnostics[:3]:
                text = item.get('message', item) if isinstance(item, dict) else item
                printer.add(f'  simulator note: {str(text)[:200]}')
            if len(diagnostics) > 3:
                printer.add(f'  ... {len(diagnostics) - 3} more simulator notes')
            shown = {**given, **{name: widened(value) for name, value in outputs.items()}}
            previews = report['changed']
        Path(options.save).parent.mkdir(parents=True, exist_ok=True)
        kept = {}
        for text in options.save_only:
            name, expression = save_only(text)
            kept[name] = after_launch(expression, shown, '--save-only', lambda value: widened(np.asarray(value)))
        saved(kept or outputs, options.save)
        size = Path(options.save).stat().st_size
        if options.stage is not None and size > SAVE_LIMIT + SAVE_HEADERS:
            Path(options.save).unlink()
            if not kept:  # never what this run already did, or cannot do
                advice = '; use --save-only, --show or --expect' + ('' if options.task_case else ', or smaller shapes')
            else:
                advice = ('; --save-only NAME=EXPR saves only what EXPR selects' if any(map(str.isidentifier, options.save_only))
                          else '')
            printer.add(f'not saved: the {"arrays" if kept else "parameters"} take {size / 1024**2:.1f} MiB, over the '
                        f'{SAVE_LIMIT // 1024**2} MiB limit{advice}')
        else:
            printer.add(f'saved to {options.save} ({", ".join(kept or outputs) or "none"}; narrow floats as float32)')
        if case is not None:
            compare_case(printer, case, outputs)
        elif options.task_case:
            printer.add(CASE_NOT_COMPARED)
        for text in options.expect:
            name, expression = assignment(text, '--expect')
            require_tensor(name, [(output, np.shape(array), array.dtype) for output, array in outputs.items()])
            compare(printer, name, outputs[name], evaluate(expression, {**given, **before}, f'--expect {name}='),
                    options.atol, options.rtol)
        for expression in options.show:
            printer.add(f'{expression} =')
            printer.add(after_launch(expression, shown, '--show', formatted), keep=PREVIEW_LINES * 2)
        if not options.show and not options.expect and case is None:
            for name in previews:
                for heading, text in previewed(name, outputs[name]):
                    printer.add(f'{heading} =')
                    printer.add(text, keep=PREVIEW_LINES)
        for mode, result in report.get('checks', {}).items():
            findings = result.get('findings') or []
            printer.add(f'{mode}: {result.get("verdict")}, {len(findings)} finding(s)')
            for finding in findings[:3]:
                printer.add(f'  {str(finding.get("message") or finding)[:400]}')
            equal = [write for write in (result.get('native') or {}).get('same_value_writes') or ()
                     if not write.get('constant')]
            if equal:
                printer.add(EQUAL_WRITES)
                printer.add(f'  {str(equal[0].get("message"))[:400]}')
        if options.stage == 'run' and options.bench:
            _mark('bench_start')
            bench(printer, executable, args, options.reps, filled(params, values, fill))
            _mark('bench_end')
        if options.stage == 'run' and options.profile:
            _mark('profile_start')
            profile(printer, options, filled(params, values, fill))
            _mark('profile_end')
        print(printer.text(), file=stdout)
        if options.stage == 'run':
            _mark('printed')
        return finished(options)
    except RunError as error:
        print(printer.text() + '\n' if printer.lines else '', end='', file=stdout)
        print(f'run_kernel: {error}', file=stdout)
        return 2
    except Exception as error:
        text = traceback.format_exc()
        print(printer.text() + '\n' if printer.lines else '', end='', file=stdout)
        # Loading the compiled kernel runs NVRTC when the compile did not, so this can be its log too.
        print(f'run_kernel: {type(error).__name__}: {compile_text(str(explained(error, options.file)))}', file=stdout)
        frames = [line for line in text.splitlines() if line.startswith('  File ') and 'run_kernel.py' not in line
                  and '"<frozen ' not in line]
        if frames:
            print('last frames:\n' + '\n'.join(frames[-4:]), file=stdout)
        return 1
    finally:
        starting()


if __name__ == '__main__':
    raise SystemExit(main())
