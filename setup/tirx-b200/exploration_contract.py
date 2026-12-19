"""Source contract for kernel source: any Python is accepted except the known escape routes.

Kernel source runs as Python in the trusted prepare step: factory_contract.load_kernel imports it
(factory_contract.py:76-79, task_worker.py:233) with the full builtins, and the TIRx parser traces a T.function.
The contract refuses only specific APIs and constructs that reach the host process, the libraries' internals or
the timing from there (deny_violations, binding_violations), each with its evidence beside it, plus the imports
and the entry's ABI; any other name is left to the trace, which fails on a name that does not exist. It
complements process isolation and the checks of the compiled module (factory_contract.module_violations,
library_violations); it is not a Python security proof.
"""
import ast

# A module imported in the prepare step runs there (factory_contract.py:79): only the DSL libraries.
IMPORTS = {
    'from tvm_tirx.script import tirx as T',
    'from tvm_tirx.backend.cuda.lang import SMEMPool',
    'from tvm_tirx.backend.cuda.layout import mma_shared_layout',
    'import tirx_kernels.tirx_lite as txl',
}
IMPORT_NAMES = ('T', 'txl', 'mma_shared_layout', 'SMEMPool')
# The host-call builders and the parse-later front ends (also the factory form's own list).
FORBIDDEN = {'call_extern', 'call_packed', 'call_cpacked', 'call_intrin', 'macro', 'compile', 'jit'}

# Attribute names refused wherever they are read, with the library code that shows the route (paths under the
# image's site-packages/tvm_tirx):
# - call_extern, call_pure_extern (tirx/op/__init__.py:464, 434): a call of any extern symbol by name;
#   call_packed, call_cpacked, call_*_lowered (script/ir_builder/base.py:282, 363, 242, 262): any registered
#   packed function by name; call_intrin, call_llvm_intrin, call_llvm_pure_intrin (op/__init__.py:394, 494,
#   538): any intrinsic by name, the packed calls included; call_ffi_kernel (op/__init__.py:332): any symbol
#   by name; Call, Op (ir/expr.py:699, ir/op.py:29): the same calls built from an operator name. Each reaches a
#   host function when the measure step runs the compiled module.
# - func_call (script/ir_builder/base.py:95): CUDA source text compiled into the kernel; printf
#   (script/ir_builder/base.py:203, tirx.cuda.printf): device output to the measure step's stdout, which is its
#   report (task_worker.main: measure is not redirected; the entry prints the report's JSON).
# - external_kernel (tirx/script/ir_builder/external_kernel.py): kernels from external source or binaries.
# - macro, jit (script/parser/entry.py:480, tirx/script/jit.py:65): bodies parsed later, in the parser's
#   namespace (script/parser/entry.py:616-627 binds tvm and tvm_tirx there), where PARSER_NAMES is not checked.
# - compile (tirx/_compile.py:164): runs the compiler in the prepare step; its Executable's export_library runs
#   the host compiler.
DENIED_NAMES = FORBIDDEN | {'call_pure_extern', 'call_llvm_intrin', 'call_llvm_pure_intrin', 'call_ffi_kernel',
                            'Call', 'Op', 'func_call', 'printf', 'external_kernel'}
DENIED_PREFIXES = ('call_cpacked',)
DENIED_SUFFIXES = ('_lowered',)
# Attribute names under which a module reachable from T or txl holds a host route (a host module, a function
# that runs a process, loads a library or reads private attributes, or the root package), generated in the
# image by rl/host_leaves.py from its ROUTES (the evidence of each) and pinned here; refused wherever read,
# so a module carried as a value does not get past them. None is an attribute in the census's 3,721 sources
# but tvm_ffi.load_module, get_global_func, importlib.import_module and pathlib.Path on refused imports.
HOST_LEAVES = {
    'CodeType': 'builtins.code: CodeType builds code objects',
    'DumpIR': 'tvm_tirx.ir.transform.instrument.DumpIR: removes its dump_dir (instrument.py:169) and writes files',
    'FunctionType': 'builtins.function: FunctionType builds a function from a code object',
    'Path': 'pathlib.Path: reads and writes files',
    'atexit': 'the atexit module: atexit.register runs code after the step prints its report',
    'builtins': 'the builtins module: holds eval, exec, open and __import__',
    'cc': 'the tvm_tirx.support.cc module: create_shared runs the host compiler with caller-given options',
    'from_json_graph_str': 'tvm_ffi.serialization.from_json_graph_str: builds any IR object, the denied call builders included',
    'get_global_func': 'tvm_ffi.registry.get_global_func: returns any registered host function',
    'getattr_static': 'inspect.getattr_static: reads private and dunder attributes',
    'import_module': 'importlib.import_module: imports any module',
    'importlib': 'the importlib module: importlib.import_module imports any module',
    'inspect': 'the inspect module: inspect.getattr_static reads private and dunder attributes; inspect.currentframe returns frames',
    'linecache': 'the linecache module: linecache.getline reads any file',
    'linker': 'the tvm_tirx.tirx.hexagon.linker module: links with tvm_tirx.support.cc',
    'load_lib_ctypes': 'tvm_ffi.libinfo.load_lib_ctypes: loads a shared library',
    'load_module': 'tvm_ffi.module.load_module: loads a shared library',
    'logging': 'the logging module: logging.FileHandler writes files',
    'metadata': 'the importlib.metadata module: entry_points().load() imports any installed module',
    'multiprocessing': 'the multiprocessing module: starts processes',
    'np': 'the numpy module: numpy.load(allow_pickle=True) unpickles; numpy.ctypeslib loads libraries',
    'nvcc': 'the tvm_tirx.support.nvcc module: compile_cuda runs nvcc with caller-given options',
    'operator': 'the operator module: operator.attrgetter reads dunder attributes',
    'os': 'the os module: os.system and os.exec* run processes; os.open/os.write reach files',
    'parser': 'the tvm_tirx.script.parser module: the parser: entry.py:616-627 builds a namespace with tvm and tvm_tirx and execs into it',
    'pathlib': 'the pathlib module: Path.read_text/write_text reach files',
    'profile': 'tvm_tirx.backend.cuda.iket.profile: runs a caller-given command (iket.py:626, Popen at iket.py:504)',
    'register_global_func': 'tvm_ffi.registry.register_global_func: replaces a registered function the trusted compile calls',
    'rocm': 'the tvm_tirx.support.rocm module: rocm_link runs a caller-given linker',
    'shutil': 'the shutil module: shutil.rmtree, copy and move change files',
    'signal': 'the signal module: signal.raise_signal ends the step without a report',
    'subprocess': 'the subprocess module: subprocess.run runs processes',
    'sys': 'the sys module: sys.modules holds every loaded module; sys.exit ends the step without a report',
    'tar': 'the tvm_tirx.support.tar module: tar/untar run tar on caller-given paths',
    'tempfile': 'the tempfile module: creates files and directories',
    'tvm_ffi': 'the tvm_ffi module: get_global_func, load_module: registered host functions and shared libraries',
    'tvm_ffi_libinfo': 'the tvm_ffi.libinfo module: load_lib_ctypes loads a shared library',
    'tvm_tirx': 'the tvm_tirx module: the root package: tvm_tirx.support runs compilers and tools (support/cc.py, nvcc.py, tar.py)',
    'types': 'the types module: FunctionType and CodeType build functions from code objects',
}
# Builtins refused wherever read; each is the builtin in the imported candidate (test_contract_denylist.
# RouteReachability): eval, exec, compile run code the contract never sees; open reaches files; __import__ any
# module; getattr, setattr and delattr read and write private and dunder attributes by a string; globals, locals
# and vars return a namespace holding '__builtins__'; exit and quit raise SystemExit; help imports any module by
# name (pydoc.py:2146 Helper.help -> 1806 locate -> 445 safeimport).
DENIED_BUILTINS = frozenset({'eval', 'exec', 'compile', 'open', '__import__', 'getattr', 'setattr', 'delattr',
                             'globals', 'locals', 'vars', 'exit', 'quit', 'help'})
# Exceptions that are not an Exception: raised from kernel source they pass every `except Exception` of the
# prepare step (task_worker.py:233-235) and end it without a report (raise SystemExit(0) exits 0 with an empty
# stdout, which the evaluator cannot parse).
EXIT_EXCEPTIONS = frozenset({'SystemExit', 'KeyboardInterrupt', 'GeneratorExit', 'BaseException',
                             'BaseExceptionGroup'})
# The frame and code of a generator, coroutine or async generator (RouteReachability): the frame's f_globals
# holds '__builtins__', its f_back is the caller's (trusted) frame, and a code object's replace() builds code the
# contract never sees.
INTROSPECTION_ATTRIBUTES = frozenset({'gi_frame', 'gi_code', 'cr_frame', 'cr_code', 'ag_frame', 'ag_code'})
# Names the TIRx parser binds in a T.function's namespace (script/parser/entry.py:616-627: tvm, tvm_tirx and the
# script modules), the root package among them; refused there unless the file binds the name.
PARSER_NAMES = frozenset({'tvm', 'tvm_tirx', 'tirx', 'script', 'Axis', 'Tx'})
# The launch stream (backend/cuda/launch/table.py:106: None is the current stream): the evaluator times the
# kernel on the current stream (gpu_timing.samples_ms), so a launch on another stream is not timed. Refused as a
# keyword of any call unless None, and ** in a LaunchConfig call.
LAUNCH_STREAM = 'stream'


class ContractViolations(ValueError):
    """Every source-rule violation found in one file, as [(message, line or None)] in the order the
    checks found them. str() is the first message, the text the first violation alone raised before."""

    def __init__(self, violations):
        super().__init__(violations[0][0])
        self.violations = list(violations)


def raise_violations(violations):
    """Raise ContractViolations for the distinct (message, line) pairs, if there are any."""
    distinct = list(dict.fromkeys(violations))
    if distinct:
        raise ContractViolations(distinct)


def dsl_chain(node, aliases=None):
    """The T/txl chain an attribute/subscript chain spells ('T.cuda.cta_sync', 'txl.ptx[]'), resolving a plain
    alias of a namespace (aliases: {name: namespace}); None when it is not rooted at one."""
    parts = []
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        parts.append('.' + node.attr if isinstance(node, ast.Attribute) else '[]')
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    root = node.id if node.id in ('T', 'txl') else (aliases or {}).get(node.id)
    return root and root + ''.join(reversed(parts))


def dsl_aliases(tree):
    """{name: chain} for each name every binding of which is a plain assignment of one T/txl chain (ring = txl.ring,
    K = txl.kernel)."""
    values, other, plain = {}, set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets):
            for t in n.targets:
                plain.add(id(t))
                values.setdefault(t.id, set()).add(dsl_chain(n.value))
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and id(n) not in plain:
            other.add(n.id)
        elif isinstance(n, ast.arg):
            other.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            other.add(n.name)
    return {name: next(iter(v)) for name, v in values.items()
            if name not in other and len(v) == 1 and next(iter(v)) is not None and name not in ('T', 'txl')}


def denied_name(name):
    return name in DENIED_NAMES or name.startswith(DENIED_PREFIXES) or name.endswith(DENIED_SUFFIXES)


def deny_violations(tree, packed_calls=frozenset()):
    """[(message, node)] for the deny rules above. packed_calls: id() of the call_packed attributes the form
    accepts (the factory's tensor-map encode)."""
    aliases = dsl_aliases(tree)
    bound = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.alias)):
            bound.add(getattr(n, 'name', None) if not isinstance(n, ast.alias) else (n.asname or n.name).split('.')[0])
    found = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in DENIED_BUILTINS:
            found.append(('Denied builtin: ' + n.id, n))
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in EXIT_EXCEPTIONS:
            found.append(('Denied exception: ' + n.id, n))
        if isinstance(n, ast.Attribute):
            if n.attr in INTROSPECTION_ATTRIBUTES:
                found.append(('Denied introspection attribute: ' + n.attr, n))
            elif denied_name(n.attr) and id(n) not in packed_calls:
                found.append(('Denied name: ' + n.attr, n))
            elif n.attr in HOST_LEAVES:
                found.append(('Denied host route: ' + n.attr, n))
        if isinstance(n, ast.keyword) and n.arg == LAUNCH_STREAM and not (
                isinstance(n.value, ast.Constant) and n.value.value is None):
            found.append(('Denied launch stream: ' + ast.unparse(n)[:80], n))
        if isinstance(n, ast.Call) and (dsl_chain(n.func, aliases) or '').endswith('LaunchConfig'):
            for keyword in n.keywords:
                if keyword.arg is None:
                    found.append(('Denied launch stream: ' + ast.unparse(keyword)[:80], keyword))
    # Inside a T.function (decorated with it or passed to it), a parser name the file does not bind.
    roots = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and any(
        dsl_chain(d.func if isinstance(d, ast.Call) else d, aliases) == 'T.function' for d in n.decorator_list)]
    applied = {a.id for n in ast.walk(tree) if isinstance(n, ast.Call) and 'T.function' in (
        dsl_chain(n.func, aliases), isinstance(n.func, ast.Call) and dsl_chain(n.func.func, aliases))
        for a in n.args if isinstance(a, ast.Name)}
    roots += [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in applied]
    for root in roots:
        names = {id(n): n for part in [*root.body, root.args, *([root.returns] if root.returns else [])]
                 for n in ast.walk(part)
                 if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in PARSER_NAMES and n.id not in bound}
        found += [('Denied parser name: ' + n.id, n) for n in names.values()]
    return found


def binding_violations(tree, inputs=()):
    """[(message, node)] for assigning an attribute of an import or an alias of one (T.x = f would replace library
    code that the prepare step's own compile and checks run next, task_worker.py:238-245) and writing an input
    (a subscript store rooted at one of inputs: the evaluator times 50 launches on the same buffers without
    restoring them, task_worker.py:392, so a kernel that changes its inputs changes the work it is timed on)."""
    aliases = dsl_aliases(tree)
    found = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.ctx, (ast.Store, ast.Del)):
            root = n.value
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            name = isinstance(root, ast.Name) and root.id
            if name in IMPORT_NAMES or name in aliases:
                found.append(('Cannot assign an attribute of an import: ' + ast.unparse(n)[:80], n))
            elif isinstance(n, ast.Subscript) and name in inputs:
                found.append(('Cannot write an input: ' + name, n))
    return found


def validate(source, *, entry='gemm', parameters=('A', 'B', 'C'), metadata_names=()):
    """Check the inline form. A file without exactly one module-level def of the entry raises ValueError at
    once; otherwise every violation found is raised together (ContractViolations). Module-level assignments
    to metadata_names (the literal __all__ factory_contract checks) are skipped."""
    if len(source) > 100000:
        raise ValueError('Source exceeds 100 KB')
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in metadata_names)]
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry]
    if len(entries) != 1:
        raise ValueError(f'Export one {entry}{parameters}, using @T.function or @txl.kernel')
    violations = []

    def refuse(message, node):
        violations.append((message, getattr(node, 'lineno', None)))

    fn = entries[0]
    args = fn.args
    if ([n.arg for n in args.args] != list(parameters) or args.defaults
            or args.kw_defaults or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs):
        refuse(f'Expected exactly {parameters} without defaults', fn)
    decorators = [ast.unparse(n.func if isinstance(n, ast.Call) else n) for n in fn.decorator_list]
    if decorators not in [['T.function'], ['txl.kernel']]:
        refuse('Use @T.function or @txl.kernel', fn)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)) and (n not in tree.body or ast.unparse(n) not in IMPORTS):
            refuse('Imports must be module-level and allowlisted', n)
        if isinstance(n, ast.Name) and n.id.startswith('__'):
            refuse('Private names are unsupported', n)
        if isinstance(n, ast.Attribute) and n.attr.startswith('_'):
            refuse('Unsupported attribute: ' + n.attr, n)
    for message, node in binding_violations(tree, parameters[:-1]) + deny_violations(tree):
        refuse(message, node)
    raise_violations(violations)
    return tree
