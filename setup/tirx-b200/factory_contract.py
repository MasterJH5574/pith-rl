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
from types import ModuleType

CODE = (ModuleType, classmethod, staticmethod, property)


def validate(source, *, entry='gemm', parameters=('A', 'B', 'C')):
    """Check either form. The evaluator passes the buffers by position, so a kernel's own parameter names may
    differ from parameters; None skips the parameter rule (exploration_contract.validate)."""
    from exploration_contract import (IMPORTS, IMPORT_NAMES, ContractViolations, Violation, binding_violations,
                                      deny_violations, own_private_attributes, raise_violations)
    from exploration_contract import validate as validate_inline
    if len(source) > 100000:
        raise ContractViolations([Violation('source_size')])
    tree = ast.parse(source)
    # __all__ changes Python star imports, not the explicitly loaded gemm entry.
    metadata = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == '__all__']
    for node in metadata:
        value = ast.literal_eval(node.value)
        if not isinstance(value, (list, tuple)) or not all(isinstance(x, str) for x in value):
            raise ContractViolations([Violation('all_names')])
    tree.body = [n for n in tree.body if n not in metadata]
    if any(isinstance(n, ast.FunctionDef) and n.name == entry for n in tree.body):
        # The original text, so that each violation keeps its line; __all__ was checked above.
        validate_inline(source, entry=entry, parameters=parameters, metadata_names=('__all__',) if metadata else ())
        return
    # Native factories may create helpers, trace decorated kernels, attach pointer annotations and encode
    # tensor maps. Any Python is accepted except the routes the inline form denies too, and here: the one
    # host call is the literal tensor-map encode, and the one attribute assignment besides other values'
    # is a function's __annotations__, whole or by entry.
    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if not functions:
        raise ContractViolations([Violation('no_function')])
    for name, node in functions.items():
        if name in IMPORT_NAMES:
            raise ContractViolations([Violation('import_name', node, name=name)])
    exports = [n for n in tree.body if isinstance(n, ast.Assign) and
               len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == entry]
    if len(exports) != 1 or not isinstance(exports[0].value, ast.Call) or not isinstance(exports[0].value.func, ast.Name) or exports[0].value.func.id not in functions:
        assigned = [n for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign)) and any(
            isinstance(t, ast.Name) and t.id == entry for t in getattr(n, 'targets', None) or [n.target])]
        if len(assigned) > 1:
            raise ContractViolations([Violation('export_twice', assigned[-1], entry=entry)])
        raise ContractViolations([Violation('export_value' if assigned else 'no_export', *assigned, entry=entry)])
    # Every violation below is collected and raised together (exploration_contract.ContractViolations).
    violations = []
    packed_calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)
                    and ast.unparse(n.func) in {'T.call_packed', 'txl.call_packed'}}
    # f.__annotations__ = {...}, or one entry of it: f.__annotations__["A"] = ...
    targets = [t.value if isinstance(t, ast.Subscript) else t
               for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets]
    annotations = {id(t) for t in targets
                   if isinstance(t, ast.Attribute) and t.attr == '__annotations__' and isinstance(t.value, ast.Name)
                   and t.value.id in functions}
    own = own_private_attributes(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and (node not in tree.body or ast.unparse(node) not in IMPORTS):
            violations.append(Violation('factory_import', node))
        if isinstance(node, ast.Name) and node.id.startswith('__'):
            violations.append(Violation('private_name', node, name=node.id))
        if isinstance(node, ast.Attribute):
            if node.attr == 'call_packed' and id(node) not in packed_calls:
                violations.append(Violation('tensor_map_call', node))
            if node.attr.startswith('_') and id(node) not in annotations and id(node) not in own:
                violations.append(Violation('factory_private_attribute', node, name=node.attr))
        if isinstance(node, ast.Call) and ast.unparse(node.func) in {'T.call_packed', 'txl.call_packed'}:
            if not node.args or not isinstance(node.args[0], ast.Constant) or node.args[0].value != 'runtime.cuTensorMapEncodeTiled':
                violations.append(Violation('tensor_map_only', node))
    # The tensor-map encode's call_packed, checked above, is the one denied name only this form accepts.
    raise_violations(violations + binding_violations(tree) + deny_violations(tree, packed_calls=packed_calls))
    return tree

def library_state():
    """[(owner, copy of its namespace)] for every loaded module and every class one holds, but the candidate's."""
    owners = {}
    for name, module in list(sys.modules.items()):
        if name != 'candidate' and isinstance(module, ModuleType):
            owners[id(module)] = module
            # type(v), not isinstance: that also reads v.__class__, and torch.distributed.reduce_op warns on any read.
            owners.update((id(v), v) for v in list(vars(module).values()) if issubclass(type(v), type))
    return [(owner, dict(vars(owner))) for owner in owners.values()]


def replaced_code(state):
    """The names of the functions, classes and modules in a library_state that are no longer the same object."""
    return [f'{owner.__name__}.{name}' for owner, before in state for name, value in before.items()
            if vars(owner).get(name) is not value and (callable(value) or isinstance(value, CODE))]


def load_kernel(path, *, entry='gemm', parameters=('A', 'B', 'C')):
    source = Path(path).read_text()
    validate(source, entry=entry, parameters=parameters)
    spec = importlib.util.spec_from_file_location('candidate', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # The prepare step's own compile and checks run library code next, so a kernel must leave it as it was. The
    # source rules refuse the direct ways to assign into a library; this covers any other (a list, an argument).
    # The source's imports (allowlisted above) run first: a library may patch others when it is first imported
    # (tvm_tirx sets sys.excepthook, typing_extensions typing's functions), which is not the kernel's doing.
    for node in ast.parse(source).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            exec(compile(ast.Module([node], []), str(path), 'exec'), {})
    state, replaced = library_state(), replaced_code
    # Run the source validated above. exec_module may run __pycache__'s bytecode instead: Python takes it for the
    # file's while the size and the mtime's whole second match, so a file rewritten within a second at the same
    # length (one digit changed) was validated as the new kernel and checked as the old one.
    exec(compile(source, spec.origin, 'exec', dont_inherit=True), module.__dict__)
    changed = replaced(state)
    if changed:
        raise ValueError('The kernel source replaced library code: ' + ', '.join(changed[:5]) + '; define your own '
                         'function or class instead')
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
