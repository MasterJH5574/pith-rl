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
    from exploration_contract import (DATA_ATTRIBUTES, FACTORY_CALLS, FORBIDDEN, IMPORTS, METHODS, AnnotationTypes,
                                      Bindings, binding_violations, dsl_aliases, dsl_chain, dsl_name, dsl_violations,
                                      host_value_violations, named_call, offset_sites, raise_violations)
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
    bindings = Bindings(tree)
    aliases = dsl_aliases(tree, bindings)
    offsets = offset_sites(tree)
    # A function's annotations are set by assigning a dict to its __annotations__ (f.__annotations__ = {...});
    # txl.kernel reads them as its parameters' annotations, which the parser calls, so each value is checked
    # as an annotation (exploration_contract.AnnotationTypes) and __annotations__ is accepted nowhere else.
    annotation_assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Attribute) and t.attr == '__annotations__' for t in n.targets)]
    annotation_targets = {id(t) for n in annotation_assigns for t in n.targets if isinstance(t, ast.Attribute)
                          and isinstance(t.value, ast.Name) and bindings.functions(t.value.id, t.value)}
    is_type = AnnotationTypes(tree, bindings, aliases)
    for node in annotation_assigns:
        values = node.value.values if isinstance(node.value, ast.Dict) and None not in node.value.keys else [node.value]
        for value in values:
            if value is node.value or not is_type(value):
                refuse('Unsupported annotation: ' + ast.unparse(value)[:80], value)
    # A called attribute is left to the call rule (METHODS); every other one read is checked against the list.
    callees = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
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
            annotation = id(node) in annotation_targets
            if not annotation and (node.attr.startswith('_') or node.attr in FORBIDDEN - {'call_packed'} or (
                    node.attr not in METHODS | DATA_ATTRIBUTES and dsl_chain(node, aliases) is None
                    and id(node) not in callees)):
                refuse('Unsupported factory attribute: ' + node.attr, node)
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name in {'T.call_packed', 'txl.call_packed'}:
                if not node.args or not isinstance(node.args[0], ast.Constant) or node.args[0].value != 'runtime.cuTensorMapEncodeTiled':
                    refuse('Only native tensor-map host encoding is allowed', node)
            elif not (isinstance(node.func, ast.Name) and named_call(node, bindings, offsets, FACTORY_CALLS)
                      or dsl_name(node.func) or isinstance(node.func, ast.Attribute) and node.func.attr in METHODS):
                refuse('Unsupported factory call: ' + name, node)
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.comprehension)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Attribute):
                    if id(target) not in annotation_targets:
                        refuse('Only function pointer annotations may be assigned', target)
                else:
                    for part in ast.walk(target):
                        if isinstance(part, ast.Name) and part.id in {'T', 'txl', 'mma_shared_layout', 'SMEMPool'}:
                            refuse('Cannot mutate or rebind DSL imports', target)
    # The tensor-map encode's call_packed, checked above, is the one DSL name only this form accepts.
    for message, node in dsl_violations(tree, accepted={'T.call_packed', 'txl.call_packed'}):
        refuse(message, node)
    for message, node in host_value_violations(tree, bindings, aliases) + binding_violations(tree, bindings, aliases):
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


# The compiled candidate, checked in the trusted prepare step after tvm.compile (module_violations) and
# export_library (library_violations): the measure step trusts the output of the process that loads candidate.so, so
# its host code may call only the TVM FFI runtime and its own kernels.
# The dynamic symbols candidate.so may import: the TVM FFI error and reference-count entry points and
# the toolchain's weak startup symbols. Every recorded correct candidate imports exactly these.
HOST_SYMBOLS = frozenset({
    'TVMFFIErrorMoveFromRaised', 'TVMFFIErrorSetRaised', 'TVMFFIErrorSetRaisedFromCStrParts',
    'TVMFFIObjectDecRef', '_ITM_deregisterTMCloneTable', '_ITM_registerTMCloneTable',
    '__cxa_finalize', '__gmon_start__'})
# The functions host code may look up by name, besides the kernels of its own CUDA module: the
# tensor-map encode.
HOST_FUNCTIONS = frozenset({'runtime.cuTensorMapEncodeTiled'})


class UnreadableLibrary(ValueError):
    """A library undefined_symbols cannot parse as a 64-bit little-endian ELF file."""


def undefined_symbols(path):
    """The names of the undefined dynamic symbols (.dynsym) of a 64-bit little-endian ELF library.
    Raises UnreadableLibrary when the file is not one, or a header, section or name lies outside it."""
    import struct
    data = Path(path).read_bytes()

    def unpack(layout, at):
        if at < 0 or at + struct.calcsize(layout) > len(data):
            raise UnreadableLibrary(f'{path}: a structure at byte {at} lies outside the file')
        return struct.unpack_from(layout, data, at)

    if len(data) < 64 or data[:4] != b'\x7fELF' or data[4] != 2 or data[5] != 1:
        raise UnreadableLibrary(f'{path} is not a 64-bit little-endian ELF file')
    shoff, = unpack('<Q', 0x28)
    shentsize, shnum = unpack('<HH', 0x3A)
    if shentsize < 64:
        raise UnreadableLibrary(f'{path}: section headers of {shentsize} bytes')
    sections = [unpack('<IIQQQQIIQQ', shoff + i * shentsize) for i in range(shnum)]
    names = set()
    for _, kind, _, _, offset, size, link, _, _, entsize in sections:
        if kind != 11:  # SHT_DYNSYM
            continue
        if entsize < 24 or link >= len(sections):
            raise UnreadableLibrary(f'{path}: a malformed dynamic symbol table')
        strtab, strsize = sections[link][4], sections[link][5]
        for at in range(offset, offset + size, entsize):
            name, _, _, shndx = unpack('<IBBH', at)
            if name and shndx == 0:  # SHN_UNDEF
                start = strtab + name
                end = data.find(b'\0', start, strtab + strsize)
                if name >= strsize or end < 0:
                    raise UnreadableLibrary(f'{path}: a symbol name outside its string table')
                try:
                    names.add(data[start:end].decode())
                except UnicodeDecodeError:
                    raise UnreadableLibrary(f'{path}: a symbol name that is not text') from None
    return names


def module_violations(executable):
    """[message] for a compiled candidate (tvm.compile's result), before its CUDA source is compiled: a
    CUDA module whose resolved backend_config passes the compilers other arguments than the target's
    default (the load-time CUDA compile runs NVRTC or nvcc with them; arch, target_format and the choice
    of compiler may differ), and a host lookup of a function by name other than HOST_FUNCTIONS and its
    own kernels.

    tvm.compile resolves the backend_config but leaves the CUDA source uncompiled (the loader compiles it:
    task_worker.compile_device_source in prepare, the library load in the measure), so the workers call
    this right after tvm.compile, before any CUDA compiler runs."""
    import json
    import re
    from tvm_tirx.backend.cuda.backend_config import resolve_backend_config
    found = []
    default = resolve_backend_config(None, {'kind': 'cuda', 'arch': 'sm_100a'})
    cuda = [m for m in executable.mod.imports if m.kind == 'cuda']
    for module in cuda:
        config = json.loads(module.inspect_source('backend_config') or '{}').get('cuda', {})
        changed = sorted(key for key in set(config) | set(default) if key not in ('arch', 'target_format', 'compiler')
                         and config.get(key) != default.get(key))
        if changed:
            found.append('Unsupported CUDA backend_config: ' + ', '.join(
                f'{key}={json.dumps(config.get(key))}' for key in changed))
    # The host code caches each function it looks up by name in a global .tvm_func.<name>. Its own kernels
    # are the function table of each CUDA module: the names __tvm_cuda_binary returns with the code, the
    # ones the module registers when it is loaded (compile_device_source reads the same accessor). A
    # module's function lookup itself needs the CUDA runtime, which this CPU sandbox does not have.
    looked_up = set(re.findall(r'^@"?\.tvm_func\.([^"\s]+)"? = ', executable.mod.inspect_source('ll'), re.M))
    kernels = {str(name) for m in cuda for name in m.get_function('__tvm_cuda_binary')()[2]}
    calls = sorted(looked_up - HOST_FUNCTIONS - kernels)
    if calls:
        found.append('Unsupported host function call in the compiled kernel: ' + ', '.join(calls))
    return found


def library_violations(library):
    """[message] for the library export_library wrote: undefined dynamic symbols outside HOST_SYMBOLS,
    or a library whose symbols cannot be read."""
    try:
        symbols = sorted(undefined_symbols(library) - HOST_SYMBOLS)
    except (UnreadableLibrary, OSError):
        return ['The compiled kernel library could not be read to check its host calls']
    return ['Unsupported host call in the compiled kernel: ' + ', '.join(symbols)] if symbols else []
