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
    (a decorator factory, txl.kernel(...)(device)) stays a DSL call."""
    if isinstance(func, ast.Call):
        return dsl_name(func.func)
    node = func
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node is not func and isinstance(node, ast.Name) and node.id in ('T', 'txl')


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
    raise_violations(violations)
    return tree
