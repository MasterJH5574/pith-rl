"""Declarative authoring boundary, without a prescribed GEMM implementation.

This complements disposable process isolation; it is not a Python security proof.
Unlike the guided contract, it does not prescribe identifiers, loops, launch
geometry, barriers, or a change relative to the trusted timing reference.
"""
import ast

IMPORTS = {
    'from tvm_tirx.script import tirx as T',
    'from tvm_tirx.backend.cuda.lang import SMEMPool',
    'from tvm_tirx.backend.cuda.layout import mma_shared_layout',
    'import tirx_kernels.tirx_lite as txl',
}
FORBIDDEN = {'call_extern', 'call_packed', 'call_cpacked', 'call_intrin',
             'llvm_intrin', 'extern', 'evaluate', 'macro', 'compile', 'jit'}
# The methods a kernel may call, in both submission forms: the tensor, pool, descriptor and barrier
# methods the TIRx-lite README documents (.offset_of, .permute, .rearrange and .scope among them),
# and the warp-role, pipeline-state and scheduler methods (txl.specialize roles, txl.RingState,
# txl.PipelineState, the txl schedulers) that the factory form has always accepted.
METHODS = {'ptr_to', 'alloc', 'move_base_to', 'commit', 'mma_desc', 'encode',
           'init', 'slice', 'view', 'reinterpret', 'reshape', 'wait', 'arrive',
           'offset_of', 'permute', 'rearrange', 'scope',
           'role', 'register_scope', 'worker', 'remote_view', 'emit', 'advance', 'run_scheduler',
           'advance_coords', 'consume', 'consume_wg', 'mark_done_if_drained', 'valid', 'reset'}
# Enum classes whose members a module-level constant may name (the README spells swizzles as
# txl.SwizzleMode.SWIZZLE_128B_ATOM).
CONSTANT_ENUMS = {'txl.SwizzleMode'}
CONSTANT_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
                      ast.LShift, ast.RShift, ast.BitOr, ast.BitXor, ast.BitAnd,
                      ast.UAdd, ast.USub, ast.Invert, ast.Not)


# Deny rules for the known routes from kernel source (Python run in the trusted prepare step) to the host
# process, the libraries' Python modules or the timing. Each blocks one route; see deny_violations.
# Attribute names refused anywhere: host-call builders and extern calls (T.Call, T.Op, the call_* builders and
# their lowered forms, CUDA func_call and printf), and external kernels (their module reaches libinfo, os, sys).
DENIED_NAMES = FORBIDDEN | {'call_pure_extern', 'call_llvm_intrin', 'call_llvm_pure_intrin', 'call_ffi_kernel',
                            'Call', 'Op', 'func_call', 'printf', 'external_kernel', 'libinfo'}
DENIED_PREFIXES = ('call_cpacked',)
DENIED_SUFFIXES = ('_lowered',)
# T/txl chains whose value is a Python module of the libraries (enumerated in the image), from which the
# module's imports (sys, inspect, tvm_ffi, ...) are reachable; txl forwards other names to T.
MODULE_CHAINS = frozenset({
    *(f'{root}.{name}' for root in ('T', 'txl') for name in (
        'ir', 'ir_builder', 'op', 'parser_protocol', 'frame', 'utils', 'tile', 'opencl', 'cuda.layout')),
    'txl.entry', 'txl.ring', 'txl.scheduler', 'txl.idioms.T', 'txl.smem.T', 'txl.smem.warnings'})
# Namespaces usable through their names or a plain alias (I = T); as a value they would carry a module past
# the chain checks.
NAMESPACES = frozenset({'T', 'txl', 'T.cuda', 'txl.cuda', 'txl.smem', 'txl.idioms'})
# Builtins refused wherever read (also as an annotation, which the parser calls): dynamic code, files,
# reflection, and process exit, the debugger and the site printers. (input is left out: kernels name
# parameters input.)
DENIED_BUILTINS = frozenset({'eval', 'exec', 'compile', 'open', '__import__', 'getattr', 'setattr',
                             'delattr', 'globals', 'locals', 'vars', 'exit', 'quit', 'breakpoint', 'help', 'credits',
                             'copyright', 'license'})
# Frame, code and function internals (and any co_*): they reach other code's globals and builtins.
INTROSPECTION_ATTRIBUTES = frozenset({
    'gi_frame', 'gi_code', 'f_globals', 'f_locals', 'f_builtins', 'f_back', 'f_code', 'cr_frame', 'ag_frame',
    'tb_frame', 'func_globals', 'func_code', 'func_closure'})
# Names the TIRx parser adds to a T.function's namespace: library modules, unless the file binds the name.
PARSER_NAMES = frozenset({'tvm', 'tvm_tirx', 'tirx', 'script', 'Axis', 'Tx'})
KERNEL_CONSTRUCTORS = ('T.function', 'txl.kernel')
# The LaunchConfig fields kernel source may set; the others (stream, cooperative, priority,
# access_policy_window, the launch events, ...) change where or how the timed launch runs.
LAUNCH_CONFIG_FIELDS = frozenset({'grid', 'block', 'cluster', 'preferred_cluster', 'dynamic_smem_bytes',
                                  'programmatic_stream_serialization'})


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


def constant_value(node, constants):
    """Whether a module-level value is a constant: a literal; a tuple, list, set or dict of
    constants; arithmetic or bitwise operators on constants; an earlier module-level constant by
    name; or a member of a CONSTANT_ENUMS class."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(constant_value(e, constants) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is not None and constant_value(k, constants) for k in node.keys) and all(
            constant_value(v, constants) for v in node.values)
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, CONSTANT_OPERATORS) and constant_value(node.operand, constants)
    if isinstance(node, ast.BinOp):
        return (isinstance(node.op, CONSTANT_OPERATORS) and constant_value(node.left, constants)
                and constant_value(node.right, constants))
    if isinstance(node, ast.Name):
        return node.id in constants
    if isinstance(node, ast.Attribute):
        return ast.unparse(node.value) in CONSTANT_ENUMS and not node.attr.startswith('_')
    return False


def dsl_name(func):
    """Whether a call's callee names the DSL itself: an attribute or subscript chain rooted at T or txl
    with no call inside it (txl.ptx.ld.global_.f32, txl.ptx["and.b32"], T.cuda.cta_sync). A method of a
    value the DSL returned (txl.smem_pool().offset_of, txl.thread_id().astype) is a method call, which
    only the METHODS list allows, as it would be on a named variable. Calling a DSL call's result directly
    is a DSL call only for the kernel constructors (txl.kernel(...)(device)): T.meta_var(f)(...) or
    T.constexpr(f)(...) would call f."""
    if isinstance(func, ast.Call):
        return dsl_chain(func.func) in KERNEL_CONSTRUCTORS
    node = func
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node is not func and isinstance(node, ast.Name) and node.id in ('T', 'txl')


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
    """{name: namespace} for each name every binding of which is a plain assignment of one NAMESPACES chain."""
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
            if name not in other and len(v) == 1 and next(iter(v)) in NAMESPACES}


def let_type(node, aliases, strings=frozenset()):
    """Whether T.let[...] holds a type the parser may call: a T/txl name (bare or called), a dtype string, a
    module-level string constant, or the .dtype of a value."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        return node.id in strings
    if isinstance(node, ast.Attribute) and node.attr == 'dtype':
        return True
    return dsl_chain(node.func if isinstance(node, ast.Call) else node, aliases) is not None


def denied_name(name):
    return name in DENIED_NAMES or name.startswith(DENIED_PREFIXES) or name.endswith(DENIED_SUFFIXES)


def deny_violations(tree, packed_calls=frozenset()):
    """[(message, node)] for the deny rules above. packed_calls: id() of the call_packed attributes the form
    accepts (the factory's tensor-map encode)."""
    aliases = dsl_aliases(tree)
    parent = {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    bound = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.alias)):
            bound.add(getattr(n, 'name', None) if not isinstance(n, ast.alias) else (n.asname or n.name).split('.')[0])
    # Module-level string constants (DT = "float32"), every binding of which is that assignment.
    stores = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))]
    constants = {t.id: id(t) for n in getattr(tree, 'body', ()) if isinstance(n, ast.Assign)
                 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str) for t in n.targets
                 if isinstance(t, ast.Name)}
    strings = {name for name, site in constants.items() if all(id(n) == site for n in stores if n.id == name)
               and name not in bound - {n.id for n in stores}}
    found = []
    for n in ast.walk(tree):
        up = parent.get(id(n))
        if isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await)):
            found.append(('Denied Python syntax: ' + type(n).__name__, n))
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in DENIED_BUILTINS:
            found.append(('Denied builtin: ' + n.id, n))
        if isinstance(n, ast.Attribute):
            if n.attr in INTROSPECTION_ATTRIBUTES or n.attr.startswith('co_'):
                found.append(('Denied introspection attribute: ' + n.attr, n))
            elif denied_name(n.attr) and id(n) not in packed_calls:
                found.append(('Denied name: ' + n.attr, n))
        # The outermost node of a T/txl chain: a library module, or a namespace used as a value.
        if isinstance(n, (ast.Attribute, ast.Subscript, ast.Name)) and not (
                isinstance(up, (ast.Attribute, ast.Subscript)) and up.value is n) and not (
                isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)):
            chain = dsl_chain(n, aliases)
            module = chain and next((m for m in MODULE_CHAINS if chain == m or chain.startswith((m + '.', m + '['))), None)
            if module:
                found.append(('Denied library module: ' + module, n))
            elif chain in NAMESPACES and not (isinstance(up, ast.Assign) and up.value is n and all(
                    isinstance(t, ast.Name) and t.id in aliases for t in up.targets)):
                found.append((f'Denied use of {chain} as a value', n))
        if isinstance(n, ast.Subscript) and dsl_chain(n.value, aliases) == 'T.let' and not let_type(n.slice, aliases, strings):
            found.append(('Denied T.let type: ' + ast.unparse(n.slice)[:80], n))
        if isinstance(n, ast.Call):
            callee = dsl_chain(n.func, aliases)
            if callee in KERNEL_CONSTRUCTORS:
                for keyword in n.keywords:
                    # ** would hide the option's name from this check.
                    if keyword.arg is None or keyword.arg == 'allowed_func_calls' or keyword.arg == 'check_ir' and not (
                            isinstance(keyword.value, ast.Constant) and keyword.value.value is True):
                        found.append((f'Denied {callee} option: ' + ast.unparse(keyword)[:80], keyword))
            if callee in ('T.cuda.LaunchConfig', 'txl.cuda.LaunchConfig'):
                for argument in [*n.args, *(k for k in n.keywords if k.arg not in LAUNCH_CONFIG_FIELDS)]:
                    found.append(('Denied LaunchConfig argument: ' + ast.unparse(argument)[:80], argument))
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


def validate(source, *, entry='gemm', parameters=('A', 'B', 'C'), metadata_names=()):
    """Check the inline form. A file without exactly one module-level def of the entry raises
    ValueError at once; otherwise every violation found is raised together (ContractViolations).
    Module-level assignments to metadata_names (the literal __all__ factory_contract checks) are
    skipped."""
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
    helpers = sorted((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n is not fn),
                     key=lambda n: (n.lineno, n.col_offset))
    helper_names = {n.name for n in helpers}
    reserved = {'T', 'txl', entry, 'mma_shared_layout', 'SMEMPool', *parameters}
    named = set()
    for n in helpers:
        if n.name in reserved or n.name in named:
            refuse('DSL helpers must have distinct, non-reserved names', n)
        named.add(n.name)
    for n in helpers:
        if n.decorator_list:
            refuse('Only the gemm entry may be decorated', n.decorator_list[0])
    args = fn.args
    if ([n.arg for n in args.args] != list(parameters) or args.defaults
            or args.kw_defaults or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs):
        refuse(f'Expected exactly {parameters} without defaults', fn)
    decorators = [ast.unparse(n.func if isinstance(n, ast.Call) else n) for n in fn.decorator_list]
    if decorators not in [['T.function'], ['txl.kernel']]:
        refuse('Use @T.function or @txl.kernel', fn)
    constants = set()
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            continue
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            continue
        if isinstance(n, (ast.Import, ast.ImportFrom)) and ast.unparse(n) in IMPORTS:
            continue
        if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets):
            if not constant_value(n.value, constants):
                refuse('Unsupported module-level constant: ' + ', '.join(t.id for t in n.targets), n)
            constants.update(t.id for t in n.targets)
            continue
        refuse('Only documented imports, literal constants, gemm and DSL helpers are allowed', n)
    protected = reserved | helper_names
    descriptor_offsets = set()
    for node in ast.walk(fn):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Tuple) and len(node.targets[0].elts) == 2
                and isinstance(node.targets[0].elts[1], ast.Name)
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == 'encode'):
            descriptor_offsets.add(node.targets[0].elts[1].id)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)) and n not in tree.body:
            refuse('Imports must be module-level and allowlisted', n)
        if isinstance(n, (ast.Lambda, ast.ClassDef, ast.Try, ast.Raise, ast.Delete,
                          ast.Global, ast.Nonlocal, ast.While, ast.AsyncFunctionDef,
                          ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            refuse('Unsupported Python syntax: ' + type(n).__name__, n)
        if isinstance(n, ast.arg) and n.arg in protected - set(parameters):
            refuse('Cannot shadow an import, entry or helper with an argument', n)
        if isinstance(n, (ast.For, ast.comprehension)) and any(isinstance(t, ast.Name) and t.id in protected for t in ast.walk(n.target)):
            refuse('Cannot rebind a protected name in a loop', n if isinstance(n, ast.For) else n.target)
        if isinstance(n, ast.comprehension) and n.is_async:
            refuse('Async comprehensions are unsupported', n.target)
        if isinstance(n, ast.Name) and n.id.startswith('__'):
            refuse('Private names are unsupported', n)
        if isinstance(n, ast.Attribute) and (n.attr.startswith('_') or n.attr in FORBIDDEN):
            refuse('Unsupported attribute: ' + n.attr, n)
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func)
            allowed = name in {'mma_shared_layout', 'SMEMPool', 'range', 'min', 'max', 'int', 'float', 'len'} | helper_names
            allowed |= name in descriptor_offsets
            allowed |= dsl_name(n.func)
            allowed |= isinstance(n.func, ast.Attribute) and n.func.attr in METHODS
            if not allowed:
                refuse('Unsupported authoring call: ' + name, n)
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for target in targets:
                if isinstance(target, (ast.Tuple, ast.List)) and all(
                        isinstance(t, ast.Name) and t.id not in protected for t in target.elts):
                    continue
                if isinstance(target, ast.Name) and target.id not in protected:
                    continue
                if isinstance(target, ast.Subscript):
                    root = target.value
                    while isinstance(root, ast.Subscript):
                        root = root.value
                    if isinstance(root, ast.Name) and root.id not in {*parameters[:-1], 'T', 'txl'}:
                        continue
                refuse('Cannot rebind imports, mutate inputs or assign attributes', n)
    for message, node in deny_violations(tree):
        refuse(message, node)
    raise_violations(violations)
    return tree
