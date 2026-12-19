"""Source contract for kernel source: any Python is accepted except the known escape routes.

Kernel source runs as Python in the trusted prepare step (the TIRx parser traces a T.function, txl.kernel
calls its function). The contract refuses only routes from it to the host process, the libraries' Python
modules or the timing (deny_violations), plus the imports, the entry's ABI, rebinding an import, writing
an input and assigning an attribute of an import; any other name is left to the trace, which fails on a
name that does not exist. It complements process isolation and the checks of the compiled module
(factory_contract.module_violations, library_violations); it is not a Python security proof.
"""
import ast

IMPORTS = {
    'from tvm_tirx.script import tirx as T',
    'from tvm_tirx.backend.cuda.lang import SMEMPool',
    'from tvm_tirx.backend.cuda.layout import mma_shared_layout',
    'import tirx_kernels.tirx_lite as txl',
}
IMPORT_NAMES = ('T', 'txl', 'mma_shared_layout', 'SMEMPool')
# Host calls and host-side compilation: the call/extern builders, the macro front end and compilation.
FORBIDDEN = {'call_extern', 'call_packed', 'call_cpacked', 'call_intrin',
             'llvm_intrin', 'extern', 'macro', 'compile', 'jit'}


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
# Exceptions that are not an Exception: raised from kernel source they pass every `except Exception` of the
# prepare step and end it without a report (raise SystemExit(0) exits 0 with an empty stdout).
EXIT_EXCEPTIONS = frozenset({'SystemExit', 'KeyboardInterrupt', 'GeneratorExit', 'BaseException',
                             'BaseExceptionGroup'})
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
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in EXIT_EXCEPTIONS:
            found.append(('Denied exception: ' + n.id, n))
        if isinstance(n, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith)) or (
                isinstance(n, ast.comprehension) and n.is_async):
            found.append(('Denied Python syntax: ' + ('async comprehension' if isinstance(n, ast.comprehension)
                                                      else type(n).__name__), n))
        # Calling the result of a T/txl call: only the kernel constructors return a function to call
        # (T.meta_var(f)(...) and T.constexpr(f)(...) would call f).
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Call) and dsl_chain(n.func.func, aliases)
                and dsl_chain(n.func.func, aliases) not in KERNEL_CONSTRUCTORS):
            found.append(('Denied call of a T/txl call result: ' + ast.unparse(n.func)[:80], n))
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


def binding_violations(tree, inputs=()):
    """[(message, node)] for rebinding an import (any binding of T, txl, mma_shared_layout or SMEMPool other
    than its allowed import: the chain checks rely on those names), writing an input (a subscript store rooted
    at one of inputs) and assigning an attribute of an import or an alias of one (T.x = f would replace
    library code in the trusted prepare step)."""
    aliases = dsl_aliases(tree)
    found = []
    imports = {id(alias) for n in getattr(tree, 'body', ()) if isinstance(n, (ast.Import, ast.ImportFrom))
               for alias in n.names}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and n.id in IMPORT_NAMES:
            found.append(('Cannot rebind an import: ' + n.id, n))
        elif isinstance(n, ast.arg) and n.arg in IMPORT_NAMES:
            found.append(('Cannot rebind an import: ' + n.arg, n))
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name in IMPORT_NAMES:
            found.append(('Cannot rebind an import: ' + n.name, n))
        elif isinstance(n, ast.alias) and id(n) not in imports and (n.asname or n.name).split('.')[0] in IMPORT_NAMES:
            found.append(('Cannot rebind an import: ' + (n.asname or n.name), n))
        elif isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.ctx, (ast.Store, ast.Del)):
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
