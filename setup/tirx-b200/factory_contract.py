"""Native-factory ABI, including its native tensor-map host prelude.

A submission is an inline kernel under the existing declarative contract, or a
native factory whose module-level export builds one native kernel. No public
module is accepted by import or by source identity. This does not authorize
arbitrary Python host callbacks inside the trusted numerical judge.
"""
import ast
import sys
import importlib.util
from pathlib import Path


def validate(source, *, entry='gemm', parameters=('A', 'B', 'C')):
    if len(source) > 100000:
        raise ValueError('Source exceeds 100 KB')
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
        # The original text, so that each violation keeps its line; __all__ was checked above.
        validate_inline(source, entry=entry, parameters=parameters, metadata_names=('__all__',) if metadata else ())
        return
    # Native factories may create helpers, trace decorated kernels, attach
    # pointer annotations and encode tensor maps. They return IR, not a Python
    # callback invoked with the judge's arrays. No compilation or allocation
    # through host libraries is allowed in candidate Python.
    from exploration_contract import IMPORTS, FORBIDDEN, METHODS, dsl_name, dsl_violations, raise_violations
    functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if not functions or functions & {'T', 'txl', 'mma_shared_layout', 'SMEMPool'}:
        raise ValueError('Factory requires native DSL functions')
    exports = [n for n in tree.body if isinstance(n, ast.Assign) and
               len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == entry]
    if len(exports) != 1 or not isinstance(exports[0].value, ast.Call) or not isinstance(exports[0].value.func, ast.Name) or exports[0].value.func.id not in functions:
        raise ValueError(f'Export {entry} = native_factory(...)')
    # Every violation below is collected and raised together (exploration_contract.ContractViolations).
    violations = []

    def refuse(message, node):
        violations.append((message, getattr(node, 'lineno', None)))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.Assign, ast.AnnAssign)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)) and ast.unparse(node) in IMPORTS:
            continue
        refuse('Factory permits documented DSL imports, functions and constants only', node)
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
            refuse('Unsupported factory syntax: ' + type(node).__name__, node)
        if isinstance(node, (ast.Import, ast.ImportFrom)) and node not in tree.body:
            refuse('Factory imports must be module-level', node)
        if isinstance(node, ast.Name) and node.id.startswith('__'):
            refuse('Private names are unsupported', node)
        if isinstance(node, ast.arg) and node.arg in {'T', 'txl', 'mma_shared_layout', 'SMEMPool'}:
            refuse('Cannot shadow DSL imports', node)
        if isinstance(node, ast.Attribute):
            if node.attr == 'call_packed' and id(node) not in packed_calls:
                refuse('Tensor-map host encoding must be a direct, literal call', node)
            annotation = node.attr == '__annotations__' and isinstance(node.value, ast.Name) and node.value.id in functions
            if not annotation and (node.attr.startswith('_') or node.attr in FORBIDDEN - {'call_packed'}):
                refuse('Unsupported factory attribute: ' + node.attr, node)
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name in {'T.call_packed', 'txl.call_packed'}:
                if not node.args or not isinstance(node.args[0], ast.Constant) or node.args[0].value != 'runtime.cuTensorMapEncodeTiled':
                    refuse('Only native tensor-map host encoding is allowed', node)
            elif not (name in safe_names | offsets or dsl_name(node.func) or
                      isinstance(node.func, ast.Attribute) and node.func.attr in METHODS):
                refuse('Unsupported factory call: ' + name, node)
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.comprehension)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Attribute):
                    if not (target.attr == '__annotations__' and isinstance(target.value, ast.Name) and target.value.id in functions):
                        refuse('Only function pointer annotations may be assigned', target)
                else:
                    for part in ast.walk(target):
                        if isinstance(part, ast.Name) and part.id in {'T', 'txl', 'mma_shared_layout', 'SMEMPool'}:
                            refuse('Cannot mutate or rebind DSL imports', target)
    # The tensor-map encode's call_packed, checked above, is the one DSL name only this form accepts.
    for message, node in dsl_violations(tree, accepted={'T.call_packed', 'txl.call_packed'}):
        refuse(message, node)
    raise_violations(violations)
    return tree


def load_kernel(path, *, entry='gemm', parameters=('A', 'B', 'C')):
    source = Path(path).read_text()
    validate(source, entry=entry, parameters=parameters)
    spec = importlib.util.spec_from_file_location('candidate', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    func = getattr(module, entry)
    return getattr(func, 'func', func)

