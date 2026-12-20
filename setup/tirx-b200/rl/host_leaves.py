"""The attribute names under which the libraries hand kernel source a host route (exploration_contract.HOST_LEAVES).

Run in the sandbox image: it walks every module reachable by attribute chains from T and txl (a module's names,
and the names of every other module, since txl forwards names to T) and prints, as a Python literal, each public
attribute name that resolves to one of the routes below, with its evidence. The contract pins the names; test_contract_denylist checks
it against this output in the image. A name is denied wherever it is read, so a module carried as a value does not
get past it; each name is one specific API, and none is used by an ordinary kernel (the contract-allowlist census
of 3,721 candidate sources uses none of them as an attribute).

usage: python host_leaves.py            (in the image)
       python host_leaves.py graph.json (a graph saved by --graph, offline)
"""
import json
import sys

DSL = ('tvm_tirx', 'tirx_kernels')
# The routes, by the module that defines them (a module) or by (module, qualname) (a function or class), with
# the evidence of what each reaches from the trusted prepare step.
ROUTE_MODULES = {
    'os': 'os.system and os.exec* run processes; os.open/os.write reach files',
    'sys': 'sys.modules holds every loaded module; sys.exit ends the step without a report',
    'subprocess': 'subprocess.run runs processes',
    'importlib': 'importlib.import_module imports any module',
    'importlib.metadata': 'entry_points().load() imports any installed module',
    'inspect': 'inspect.getattr_static reads private and dunder attributes; inspect.currentframe returns frames',
    'shutil': 'shutil.rmtree, copy and move change files',
    'tempfile': 'creates files and directories',
    'multiprocessing': 'starts processes',
    'signal': 'signal.raise_signal ends the step without a report',
    'atexit': 'atexit.register runs code after the step prints its report',
    'builtins': 'holds eval, exec, open and __import__',
    'tvm_ffi': 'get_global_func, load_module: registered host functions and shared libraries',
    'tvm_ffi.libinfo': 'load_lib_ctypes loads a shared library',
    'pathlib': 'Path.read_text/write_text reach files',
    'numpy': 'numpy.load(allow_pickle=True) unpickles; numpy.ctypeslib loads libraries',
    'logging': 'logging.FileHandler writes files',
    'types': 'FunctionType and CodeType build functions from code objects',
    'operator': 'operator.attrgetter reads dunder attributes',
    'linecache': 'linecache.getline reads any file',
    'tvm_tirx': 'the root package: tvm_tirx.support runs compilers and tools (support/cc.py, nvcc.py, tar.py)',
    'tvm_tirx.support.cc': 'create_shared runs the host compiler with caller-given options',
    'tvm_tirx.support.nvcc': 'compile_cuda runs nvcc with caller-given options',
    'tvm_tirx.support.tar': 'tar/untar run tar on caller-given paths',
    'tvm_tirx.support.rocm': 'rocm_link runs a caller-given linker',
    'tvm_tirx.tirx.hexagon.linker': 'links with tvm_tirx.support.cc',
    'tvm_tirx.script.parser': 'the parser: entry.py:616-627 builds a namespace with tvm and tvm_tirx and execs into it',
}
ROUTE_OBJECTS = {
    ('tvm_ffi.registry', 'get_global_func'): 'returns any registered host function',
    ('tvm_ffi.registry', 'register_global_func'): 'replaces a registered function the trusted compile calls',
    ('tvm_ffi.module', 'load_module'): 'loads a shared library',
    ('tvm_ffi.libinfo', 'load_lib_ctypes'): 'loads a shared library',
    ('tvm_ffi.serialization', 'from_json_graph_str'): 'builds any IR object, the denied call builders included',
    ('importlib', 'import_module'): 'imports any module',
    ('inspect', 'getattr_static'): 'reads private and dunder attributes',
    ('pathlib', 'Path'): 'reads and writes files',
    ('builtins', 'function'): 'FunctionType builds a function from a code object',
    ('builtins', 'code'): 'CodeType builds code objects',
    ('tvm_tirx.backend.cuda.iket', 'profile'): 'runs a caller-given command (iket.py:626, Popen at iket.py:504)',
    # Wrapped by a generic class: matched by its name.
    ('tvm_tirx.ir.transform.instrument', 'DumpIR'): 'removes its dump_dir (instrument.py:169) and writes files',
    ('tvm_tirx.backend.cuda.iket', '_run_process'): 'runs a caller-given command (subprocess.Popen, iket.py:504)',
}
# Private values that are routes by their type: a loaded shared library calls any of its C symbols.
ROUTE_TYPES = {('ctypes', 'CDLL'): 'a loaded shared library (any of its C functions)'}


def graph():
    """{module name: {attribute: [kind, module, qualname]}} of the modules reachable from T and txl."""
    import inspect
    import types
    import warnings
    warnings.simplefilter('ignore')
    from tvm_tirx.script import tirx as T
    import tirx_kernels.tirx_lite as txl
    seen, vocab = {}, set()

    def add(module):
        if module.__name__ not in seen:
            seen[module.__name__] = module
            vocab.update(n for n in dir(module) if not n.startswith('_'))
            return True
        return False
    add(T)
    add(txl)
    # To a fixed point: every name any reached module has, tried on every reached module (txl's __getattr__
    # forwards T's names).
    changed = True
    while changed:
        changed = False
        for module in list(seen.values()):
            for n in sorted(vocab):
                v = _get(module, n)
                if isinstance(v, types.ModuleType) and v.__name__.startswith(DSL) and add(v):
                    changed = True
    out, private = {}, {}
    hidden = {n for module in seen.values() for n in dir(module) if n.startswith('_') and not n.startswith('__')}
    for name, module in seen.items():
        attrs = {}
        for n in sorted(hidden):
            v = _get(module, n)
            if isinstance(v, types.ModuleType):
                attrs[n] = ['module', v.__name__, '']
            elif v is not None and (callable(v) or inspect.isclass(v)) and isinstance(getattr(v, '__module__', None), str):
                attrs[n] = ['class' if inspect.isclass(v) else 'callable', v.__module__, getattr(v, '__qualname__', '')]
            elif v is not None:
                attrs[n] = ['value', type(v).__module__, type(v).__qualname__]
        private[name] = attrs
    for name, module in seen.items():
        attrs = {}
        for n in sorted(vocab | {n for n in dir(module) if not n.startswith('_')}):
            v = _get(module, n)
            if isinstance(v, types.ModuleType):
                attrs[n] = ['module', v.__name__, '']
            elif v is not None and (callable(v) or inspect.isclass(v)) and isinstance(getattr(v, '__module__', None), str):
                attrs[n] = ['class' if inspect.isclass(v) else 'callable', v.__module__, getattr(v, '__qualname__', '')]
        out[name] = attrs
    return {'roots': {'T': T.__name__, 'txl': txl.__name__}, 'modules': out, 'private': private}


def _get(obj, name):
    try:
        return getattr(obj, name)
    except Exception:
        return None


def leaves(g):
    """{attribute name: evidence} for every attribute of a reachable module that resolves to a route."""
    found = {}
    for attrs in g['modules'].values():
        for name, entry in attrs.items():
            kind, module, qualname = (entry + ['', ''])[:3]
            if kind == 'module' and module in ROUTE_MODULES:
                found[name] = f'the {module} module: ' + ROUTE_MODULES[module]
            elif kind != 'module' and ((module, qualname) in ROUTE_OBJECTS or (module, name) in ROUTE_OBJECTS):
                key = (module, qualname) if (module, qualname) in ROUTE_OBJECTS else (module, name)
                found[name] = f'{module}.{key[1].split(".")[-1]}: ' + ROUTE_OBJECTS[key]
    return dict(sorted(found.items()))



def private_leaves(g):
    """{name: evidence} for every single-underscore attribute of a reachable module that resolves to a module (a module
    behind a private name was never part of the public API, so HOST_LEAVES never looked inside it), a route object
    or a route type. The contract refuses these even as self._x (exploration_contract.PRIVATE_ROUTES): a method's
    first parameter can be any object, a library module among them."""
    found = {}
    for attrs in g.get('private', {}).values():
        for name, entry in attrs.items():
            kind, module, qualname = (entry + ['', ''])[:3]
            if kind == 'module':
                found[name] = f'the {module} module'
            elif kind == 'value' and (module, qualname) in ROUTE_TYPES:
                found[name] = ROUTE_TYPES[(module, qualname)]
            elif kind in ('callable', 'class') and ((module, qualname) in ROUTE_OBJECTS or (module, name) in ROUTE_OBJECTS):
                key = (module, qualname) if (module, qualname) in ROUTE_OBJECTS else (module, name)
                found[name] = f'{module}.{key[1].split(".")[-1]}: ' + ROUTE_OBJECTS[key]
    return dict(sorted(found.items()))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--graph':
        print(json.dumps(graph()))
    else:
        g = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else graph()
        for name, evidence in leaves(g).items():
            print(f'{name}: {evidence}')
        for name, evidence in private_leaves(g).items():
            print(f'private {name}: {evidence}')
