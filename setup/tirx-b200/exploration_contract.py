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

# A module imported in the prepare step runs there (factory_contract.py:79): only the DSL libraries, math and
# the annotations future (both used by knowledge-base kernels).
IMPORTS = {
    'from tvm_tirx.script import tirx as T',
    'from tvm_tirx.backend.cuda.lang import SMEMPool',
    'from tvm_tirx.backend.cuda.layout import mma_shared_layout',
    'import tirx_kernels.tirx_lite as txl',
    'import math',
    'from __future__ import annotations',
}
IMPORT_NAMES = ('T', 'txl', 'mma_shared_layout', 'SMEMPool', 'math')
# The host-call builders, compile and the parse-later jit (also the factory form's own list).
FORBIDDEN = {'call_extern', 'call_packed', 'call_cpacked', 'call_intrin', 'compile', 'jit'}

# Attribute names refused wherever they are read, with the library code that shows the route (paths under the
# image's site-packages/tvm_tirx):
# - call_extern, call_pure_extern (tirx/op/__init__.py:464, 434): a call of any extern symbol by name;
#   call_packed, call_cpacked, call_packed_lowered, call_cpacked_lowered (tirx/op/__init__.py:282, 363, 242,
#   262): any registered packed function by name; call_intrin, call_llvm_intrin, call_llvm_pure_intrin
#   (tirx/op/__init__.py:394, 494, 538): any intrinsic by name, the packed calls included; call_ffi_kernel
#   (tirx/op/__init__.py:332): any symbol by name; Call, Op (ir/expr.py:699, ir/op.py:29): the same calls built
#   from an operator name. Each reaches a host function when the measure step runs the compiled module.
# - func_call (backend/cuda/op.py:95): CUDA source text compiled into the kernel; printf (the tirx.cuda.printf
#   op, exposed by ir/_expose_api.py:203): device output to the measure step's stdout, which is its report
#   (task_worker.main: measure is not redirected; the entry prints the report's JSON).
# - external_kernel (tirx/script/ir_builder/external_kernel.py): kernels from external source or binaries.
# - jit (tirx/script/jit.py:65): a body parsed later, on .specialize(), in the parser's namespace
#   (script/parser/entry.py:616-627 binds tvm and tvm_tirx there), where PARSER_NAMES is not checked. T.macro
#   and T.inline (script/parser/entry.py:480) are parsed the same way and are checked like T.function instead.
# - compile (tirx/_compile.py:164): runs the compiler in the prepare step; its Executable's export_library runs
#   the host compiler.
DENIED_NAMES = FORBIDDEN | {'call_pure_extern', 'call_llvm_intrin', 'call_llvm_pure_intrin', 'call_ffi_kernel',
                            'Call', 'Op', 'func_call', 'printf', 'external_kernel'}
DENIED_PREFIXES = ('call_cpacked',)
DENIED_SUFFIXES = ('_lowered',)
# Attribute names under which a module reachable from T or txl holds a host route (a host module, a function
# that runs a process, loads a library or reads private attributes, or the root package), generated in the
# image by rl/host_leaves.py from its ROUTE_MODULES and ROUTE_OBJECTS (the evidence of each) and pinned here; refused wherever read,
# so a module carried as a value does not get past them. None is an attribute in the census's 3,721 sources
# but tvm_ffi.load_module, get_global_func, importlib.import_module and pathlib.Path on refused imports.
HOST_LEAVES = frozenset({
    'CodeType', 'DumpIR', 'FunctionType', 'Path', 'atexit', 'builtins', 'cc', 'from_json_graph_str',
    'get_global_func', 'getattr_static', 'import_module', 'importlib', 'inspect', 'linecache', 'linker',
    'load_lib_ctypes', 'load_module', 'logging', 'metadata', 'multiprocessing', 'np', 'nvcc', 'operator',
    'os', 'parser', 'pathlib', 'profile', 'register_global_func', 'rocm', 'shutil', 'signal', 'subprocess',
    'sys', 'tar', 'tempfile', 'tvm_ffi', 'tvm_ffi_libinfo', 'tvm_tirx', 'types',
})
# Single-underscore names under which a module reachable from T or txl holds a module (a module behind a private
# name was never part of the public API, so HOST_LEAVES never looked inside it), a route object (iket._run_process)
# or a loaded shared library (ctypes.CDLL), generated with HOST_LEAVES by rl/host_leaves.py (private_leaves).
# Refused even as self._x: a method's first parameter can be any object (A.m(T) hands m the T module).
PRIVATE_ROUTES = frozenset({
    '_I', '_T', '_autoload_backends', '_base', '_compile', '_constant', '_cuda_op', '_entry', '_expose_api',
    '_expr', '_ffi_api', '_ffi_instrument_api', '_ffi_transform_api', '_generated', '_impl', '_importlib',
    '_ir', '_llvm_backend', '_math', '_metal_op', '_native', '_nvcc', '_op', '_prim_expr_overload',
    '_prim_ffi', '_prim_ffi_api', '_python', '_re', '_rocm', '_run_process', '_shared_ffi_api',
    '_shared_frame', '_struct', '_sys', '_tar', '_tensor', '_tensor_expr_overload', '_tensor_view', '_tir',
    '_tir_op', '_trn_op', '_tvm_ffi', '_tvm_ffi_api', '_tvm_ffi_orcjit', '_utils', '_version',
})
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
# Names the TIRx parser binds in the namespace of a T.function, T.macro or T.inline (script/parser/entry.py:616-627: tvm, tvm_tirx and the
# script modules), the root package among them; refused there unless the file binds the name.
PARSER_NAMES = frozenset({'tvm', 'tvm_tirx', 'tirx', 'script', 'Axis', 'Tx'})
# The decorators whose function body the parser parses in that namespace.
PARSED = frozenset({'T.function', 'T.macro', 'T.inline', 'txl.macro'})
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


def ptx_modifier(node, aliases):
    """Whether an attribute is a modifier past the family of a txl.ptx / T.ptx instruction chain
    (txl.ptx.fence.sc.sys: .sys is the PTX system scope). No instruction family is a module (each is an
    instruction proxy), so no host route lies past one."""
    chain = dsl_chain(node, aliases) or ''
    return chain.startswith(('txl.ptx.', 'T.ptx.')) and chain.count('.') >= 3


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
            elif n.attr in HOST_LEAVES and not ptx_modifier(n, aliases):
                found.append(('Denied host route: ' + n.attr, n))
        # case C(name=x) reads the attribute name, which is a string in the tree that no rule above sees.
        if isinstance(n, ast.MatchClass):
            found.append(('Denied class pattern: ' + ast.unparse(n)[:80], n))
        if isinstance(n, ast.keyword) and n.arg == LAUNCH_STREAM and not (
                isinstance(n.value, ast.Constant) and n.value.value is None):
            found.append(('Denied launch stream: ' + ast.unparse(n)[:80], n))
        if isinstance(n, ast.Call) and (dsl_chain(n.func, aliases) or '').endswith('LaunchConfig'):
            for keyword in n.keywords:
                if keyword.arg is None:
                    found.append(('Denied launch stream: ' + ast.unparse(keyword)[:80], keyword))
    # Inside a function the parser parses in its namespace (decorated with T.function, T.macro or T.inline, or
    # passed to one), a parser name the file does not bind.
    roots = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and any(
        dsl_chain(d.func if isinstance(d, ast.Call) else d, aliases) in PARSED for d in n.decorator_list)]
    applied = {a.id for n in ast.walk(tree) if isinstance(n, ast.Call) and (
        dsl_chain(n.func, aliases) in PARSED or isinstance(n.func, ast.Call) and dsl_chain(n.func.func, aliases) in PARSED)
        for a in n.args if isinstance(a, ast.Name)}
    roots += [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in applied]
    for root in roots:
        names = {id(n): n for part in [*root.body, root.args, *([root.returns] if root.returns else [])]
                 for n in ast.walk(part)
                 if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in PARSER_NAMES and n.id not in bound}
        found += [('Denied parser name: ' + n.id, n) for n in names.values()]
    return found


def own_private_attributes(tree):
    """id() of the attribute nodes self._x (one leading underscore, not one of PRIVATE_ROUTES) whose root is the first
    parameter of a method of a class defined in the file: the model's own objects' private attributes."""
    own = set()
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        for method in cls.body:
            if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and (method.args.posonlyargs or method.args.args):
                first = (method.args.posonlyargs or method.args.args)[0].arg
                own |= {id(n) for n in ast.walk(method) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                        and n.value.id == first and n.attr.startswith('_') and not n.attr.startswith('__')
                        and n.attr not in PRIVATE_ROUTES}
    return own


def entry_input_writes(fn, inputs):
    """[(message, node)] for subscript stores rooted at one of the entry's inputs inside the entry fn itself, not in
    a nested function or class that binds the same name."""
    found = []

    def visit(node, shadowed):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                args = child.args
                names = {a.arg for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg] if a}
                visit(child, shadowed | names)
                continue
            if isinstance(child, ast.Subscript) and isinstance(child.ctx, (ast.Store, ast.Del)):
                root = child.value
                while isinstance(root, (ast.Attribute, ast.Subscript)):
                    root = root.value
                if isinstance(root, ast.Name) and root.id in inputs and root.id not in shadowed:
                    found.append(('Cannot write an input: ' + root.id, child))
            visit(child, shadowed)
    visit(fn, set())
    return found


def binding_violations(tree, inputs=(), entry=None):
    """[(message, node)] for assigning an attribute of an import or an alias of one (T.x = f would replace library
    code that the prepare step's own compile and checks run next, task_worker.py:238-245) and writing an input
    (a subscript store rooted at one of inputs: the evaluator times 50 launches on the same buffers without
    restoring them, task_worker.py:392, so a kernel that changes its inputs changes the work it is timed on). An
    import reached any other way (a list, an argument) is refused when the source runs: factory_contract.replaced_code."""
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
    if entry is not None:
        found += entry_input_writes(entry, set(inputs))
    return found


def entry_parameters(fn, parameters):
    """The entry's own parameter names, or None when they do not fit the task's parameters: another count, a
    default, *args, a keyword- or positional-only parameter, or a task name in another position (K, Q, V, O for
    Q, K, V, O, almost surely a mistake). Any other names fit: the evaluator passes the buffers by position."""
    args = fn.args
    names = [n.arg for n in args.args]
    if (len(names) != len(parameters) or args.defaults or args.kw_defaults or args.vararg or args.kwarg
            or args.kwonlyargs or args.posonlyargs
            or any(name != own and name in parameters for name, own in zip(names, parameters))):
        return None
    return names


def validate(source, *, entry='gemm', parameters=('A', 'B', 'C'), metadata_names=()):
    """Check the inline form. A file without exactly one module-level def of the entry raises ValueError at
    once; otherwise every violation found is raised together (ContractViolations). Module-level assignments
    to metadata_names (the literal __all__ factory_contract checks) are skipped. parameters None (only
    harness_check.py --entry, a test kernel) skips the parameter rule and, as no input is known, the input
    writes; every other rule applies."""
    if len(source) > 100000:
        raise ValueError('Source exceeds 100 KB')
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in metadata_names)]
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry]
    if len(entries) != 1:
        raise ValueError(f'Export one {entry}{parameters or "(...)"}, using @T.function or @txl.kernel')
    violations = []

    def refuse(message, node):
        violations.append((message, getattr(node, 'lineno', None)))

    fn = entries[0]
    names = () if parameters is None else entry_parameters(fn, parameters)
    if names is None:
        refuse(f'Expected exactly {len(parameters)} parameters in the order {parameters} without defaults', fn)
        names = parameters
    decorators = [ast.unparse(n.func if isinstance(n, ast.Call) else n) for n in fn.decorator_list]
    if decorators not in [['T.function'], ['txl.kernel']]:
        refuse('Use @T.function or @txl.kernel', fn)
    own = own_private_attributes(tree)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)) and (n not in tree.body or ast.unparse(n) not in IMPORTS):
            refuse('Imports must be module-level and allowlisted', n)
        if isinstance(n, ast.Name) and n.id.startswith('__'):
            refuse('Private names are unsupported', n)
        if isinstance(n, ast.Attribute) and n.attr.startswith('_') and id(n) not in own:
            refuse('Unsupported attribute: ' + n.attr, n)
    for message, node in binding_violations(tree, names[:-1], entry=fn) + deny_violations(tree):
        refuse(message, node)
    raise_violations(violations)
    return tree
