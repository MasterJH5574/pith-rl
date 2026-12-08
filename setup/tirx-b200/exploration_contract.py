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
METHODS = {'ptr_to', 'alloc', 'move_base_to', 'commit', 'mma_desc', 'encode',
           'init', 'slice', 'view', 'reinterpret', 'reshape', 'wait', 'arrive'}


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


def validate(source, *, entry='gemm', parameters=('A', 'B', 'C')):
    if len(source) > 100000:
        raise ValueError('Source exceeds 100 KB')
    tree = ast.parse(source)
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry]
    if len(entries) != 1:
        raise ValueError(f'Export one {entry}{parameters}, using @T.function or @txl.kernel')
    fn = entries[0]
    helpers = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n is not fn]
    helper_names = {n.name for n in helpers}
    reserved = {'T', 'txl', entry, 'mma_shared_layout', 'SMEMPool', *parameters}
    if len(helper_names) != len(helpers) or helper_names & reserved:
        raise ValueError('DSL helpers must have distinct, non-reserved names')
    if any(n.decorator_list for n in helpers):
        raise ValueError('Only the gemm entry may be decorated')
    args = fn.args
    if ([n.arg for n in args.args] != list(parameters) or args.defaults
            or args.kw_defaults or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs):
        raise ValueError(f'Expected exactly {parameters} without defaults')
    decorators = [ast.unparse(n.func if isinstance(n, ast.Call) else n) for n in fn.decorator_list]
    if decorators not in [['T.function'], ['txl.kernel']]:
        raise ValueError('Use @T.function or @txl.kernel')
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            continue
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            continue
        if isinstance(n, (ast.Import, ast.ImportFrom)) and ast.unparse(n) in IMPORTS:
            continue
        if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets):
            ast.literal_eval(n.value)
            continue
        raise ValueError('Only documented imports, literal constants, gemm and DSL helpers are allowed')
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
            raise ValueError('Imports must be module-level and allowlisted')
        if isinstance(n, (ast.Lambda, ast.ClassDef, ast.Try, ast.Raise, ast.Delete,
                          ast.Global, ast.Nonlocal, ast.While, ast.AsyncFunctionDef,
                          ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            raise ValueError('Unsupported Python syntax: ' + type(n).__name__)
        if isinstance(n, ast.arg) and n.arg in protected - set(parameters):
            raise ValueError('Cannot shadow an import, entry or helper with an argument')
        if isinstance(n, (ast.For, ast.comprehension)) and any(isinstance(t, ast.Name) and t.id in protected for t in ast.walk(n.target)):
            raise ValueError('Cannot rebind a protected name in a loop')
        if isinstance(n, ast.comprehension) and n.is_async:
            raise ValueError('Async comprehensions are unsupported')
        if isinstance(n, ast.Name) and n.id.startswith('__'):
            raise ValueError('Private names are unsupported')
        if isinstance(n, ast.Attribute) and (n.attr.startswith('_') or n.attr in FORBIDDEN):
            raise ValueError('Unsupported attribute: ' + n.attr)
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func)
            allowed = name in {'mma_shared_layout', 'SMEMPool', 'range', 'min', 'max', 'int', 'float', 'len'} | helper_names
            allowed |= name in descriptor_offsets
            allowed |= dsl_name(n.func)
            allowed |= isinstance(n.func, ast.Attribute) and n.func.attr in METHODS
            if not allowed:
                raise ValueError('Unsupported authoring call: ' + name)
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
                raise ValueError('Cannot rebind imports, mutate inputs or assign attributes')
    return tree
