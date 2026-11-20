"""Pinned public-factory ABI, including its native tensor-map host prelude.

Public factory imports and byte-for-byte source copies are equivalent. Custom
inline kernels use the existing declarative contract. This does not authorize
arbitrary Python host callbacks inside the trusted numerical judge.
"""
import ast
import sys
import hashlib
import importlib.util
from pathlib import Path

REFERENCE_SHA256 = '09817ba518aae8294684dfaa3b0cbfe42c3b18e639fdb85a1d3f8ac5da0c9c14'
FACTORY_IMPORT = 'from tirx_kernels.gemm.fp16_bf16_gemm import make_kernel'
TASK_IDS = {128: 'gemm_bf16_b200_open_nt_128_stable_v7', 1024: 'gemm_bf16_b200_open_nt_1024_stable_v7'}


def factory_shape(source):
    """Return requested square size for a verified public-factory submission."""
    lines = source.splitlines(keepends=True)
    copied_reference = False
    # A complete public source copy may precede one appended export assignment.
    for end in range(max(0, len(lines) - 12), len(lines)):
        if hashlib.sha256(''.join(lines[:end]).encode()).hexdigest() == REFERENCE_SHA256:
            source = ''.join(lines[end:])
            copied_reference = True
            break
    # Resolve the documented import semantically. Export metadata, aliases and
    # literal shape constants do not change the native kernel.
    functions = {'make_kernel'} if copied_reference else set()
    constants = {}
    export = None
    for node in ast.parse(source).body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, ast.ImportFrom) and node.module == 'tirx_kernels.gemm.fp16_bf16_gemm' and node.level == 0 and len(node.names) == 1 and node.names[0].name == 'make_kernel':
            functions.add(node.names[0].asname or 'make_kernel')
            continue
        if isinstance(node, ast.Import) and len(node.names) == 1 and node.names[0].name == 'tirx_kernels.gemm.fp16_bf16_gemm':
            functions.add((node.names[0].asname or node.names[0].name) + '.make_kernel')
            continue
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            return None
        name = node.targets[0].id
        if name == 'gemm':
            if export is not None:
                return None
            export = node.value
            export_constants = dict(constants)
            if not isinstance(export, ast.Call) or ast.unparse(export.func) not in functions:
                return None
        else:
            if name in constants or name in {f.split('.')[0] for f in functions} or name.startswith('__') and name != '__all__':
                return None
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                return None
            if name == '__all__' and not (isinstance(value, (list, tuple)) and all(isinstance(x, str) for x in value)):
                return None
            constants[name] = value
    if not isinstance(export, ast.Call) or ast.unparse(export.func) not in functions:
        return None
    names = ('dtype', 'M', 'N', 'Kdim')
    if len(export.args) > 4:
        return None
    arguments = dict(zip(names, export.args))
    for kw in export.keywords:
        if kw.arg == 'backend_config':
            if ast.literal_eval(kw.value) != {'cuda': {'arch': 'sm_100a'}}:
                raise ValueError('Public factory backend_config must target sm_100a')
            continue
        if kw.arg not in names or kw.arg in arguments:
            return None
        arguments[kw.arg] = kw.value
    if set(arguments) != set(names):
        return None
    args = [export_constants[node.id] if isinstance(node, ast.Name) and node.id in export_constants else ast.literal_eval(node)
            for node in (arguments[name] for name in names)]
    if args[0] != 'bf16' or any(type(a) is not int for a in args[1:]) or args[1:] not in ([128]*3, [1024]*3):
        raise ValueError('Factory requires bf16 and the task dimensions (128 or 1024)')
    return args[1]


def validate(source, *, entry='gemm', parameters=('A', 'B', 'C')):
    if len(source) > 100000:
        raise ValueError('Source exceeds 100 KB')
    if entry == 'gemm' and factory_shape(source) is not None:
        return
    tree = ast.parse(source)
    # __all__ changes Python star imports, not the explicitly loaded gemm entry.
    metadata = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == '__all__']
    for node in metadata:
        value = ast.literal_eval(node.value)
        if not isinstance(value, (list, tuple)) or not all(isinstance(x, str) for x in value):
            raise ValueError('__all__ must be a literal sequence of names')
    tree.body = [n for n in tree.body if n not in metadata]
    if any(isinstance(n, ast.FunctionDef) and n.name == entry for n in tree.body):
        from exploration_contract import validate as validate_inline
        validate_inline(ast.unparse(tree), entry=entry, parameters=parameters)
        return
    # Native factories may create helpers, trace decorated kernels, attach
    # pointer annotations and encode tensor maps. They return IR, not a Python
    # callback invoked with the judge's arrays. No compilation or allocation
    # through host libraries is allowed in candidate Python.
    from exploration_contract import IMPORTS, FORBIDDEN, METHODS
    functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if not functions or functions & {'T', 'txl', 'mma_shared_layout', 'SMEMPool'}:
        raise ValueError('Factory requires native DSL functions')
    exports = [n for n in tree.body if isinstance(n, ast.Assign) and
               len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == entry]
    if len(exports) != 1 or not isinstance(exports[0].value, ast.Call) or not isinstance(exports[0].value.func, ast.Name) or exports[0].value.func.id not in functions:
        raise ValueError(f'Export {entry} = native_factory(...)')
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.Assign, ast.AnnAssign)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)) and ast.unparse(node) in IMPORTS:
            continue
        raise ValueError('Factory permits documented DSL imports, functions and constants only')
    safe_names = functions | {'SMEMPool', 'mma_shared_layout', 'range', 'min', 'max', 'int', 'float', 'len', 'tuple', 'list', 'str', 'bool'}
    offsets = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and
                isinstance(node.targets[0], ast.Tuple) and len(node.targets[0].elts) == 2 and
                isinstance(node.targets[0].elts[1], ast.Name) and isinstance(node.value, ast.Call) and
                isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'encode'):
            offsets.add(node.targets[0].elts[1].id)
    packed_calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)
                    and ast.unparse(n.func) in {'T.call_packed', 'txl.call_packed'}}
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.Lambda, ast.Try, ast.Raise, ast.Delete,
                             ast.Global, ast.Nonlocal, ast.While, ast.AsyncFunctionDef,
                             ast.GeneratorExp, ast.SetComp, ast.DictComp)):
            raise ValueError('Unsupported factory syntax: ' + type(node).__name__)
        if isinstance(node, (ast.Import, ast.ImportFrom)) and node not in tree.body:
            raise ValueError('Factory imports must be module-level')
        if isinstance(node, ast.Name) and node.id.startswith('__'):
            raise ValueError('Private names are unsupported')
        if isinstance(node, ast.arg) and node.arg in {'T', 'txl', 'mma_shared_layout', 'SMEMPool'}:
            raise ValueError('Cannot shadow DSL imports')
        if isinstance(node, ast.Attribute):
            if node.attr == 'call_packed' and id(node) not in packed_calls:
                raise ValueError('Tensor-map host encoding must be a direct, literal call')
            annotation = node.attr == '__annotations__' and isinstance(node.value, ast.Name) and node.value.id in functions
            if not annotation and (node.attr.startswith('_') or node.attr in FORBIDDEN - {'call_packed'}):
                raise ValueError('Unsupported factory attribute: ' + node.attr)
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name in {'T.call_packed', 'txl.call_packed'}:
                if not node.args or not isinstance(node.args[0], ast.Constant) or node.args[0].value != 'runtime.cuTensorMapEncodeTiled':
                    raise ValueError('Only native tensor-map host encoding is allowed')
            elif not (name in safe_names | offsets or name.startswith(('T.', 'T.ptx[', 'txl.', 'txl.ptx[')) or
                      isinstance(node.func, ast.Attribute) and node.func.attr in METHODS | {'role', 'register_scope', 'worker', 'remote_view', 'emit', 'advance', 'run_scheduler', 'advance_coords', 'consume', 'consume_wg', 'init', 'mark_done_if_drained', 'valid', 'reset'}):
                raise ValueError('Unsupported factory call: ' + name)
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.comprehension)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Attribute):
                    if not (target.attr == '__annotations__' and isinstance(target.value, ast.Name) and target.value.id in functions):
                        raise ValueError('Only function pointer annotations may be assigned')
                else:
                    for part in ast.walk(target):
                        if isinstance(part, ast.Name) and part.id in {'T', 'txl', 'mma_shared_layout', 'SMEMPool'}:
                            raise ValueError('Cannot mutate or rebind DSL imports')
    return tree


def load_kernel(path, *, entry='gemm', parameters=('A', 'B', 'C')):
    source = Path(path).read_text()
    validate(source, entry=entry, parameters=parameters)
    size = factory_shape(source) if entry == 'gemm' else None
    if size is not None:
        # Use the identical pinned file in CPU and GPU sandboxes. Do not depend
        # on whichever public package version happens to be on the GPU service.
        path = Path(__file__).with_name('zoo_reference.py')
        if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA256:
            raise RuntimeError('Public reference source identity mismatch')
    spec = importlib.util.spec_from_file_location('candidate', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    func = module.make_kernel('bf16', size, size, size, backend_config={'cuda': {'arch': 'sm_100a'}}) if size is not None else getattr(module, entry)
    return getattr(func, 'func', func)
