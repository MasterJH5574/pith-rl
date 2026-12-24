"""Compiles prepared before the GPU lease for a kcoral_python request (remote_runner.prepare_python, RL config
"precompile_python"; off by default). One trusted file, run in two sandboxes of the same request:

- ``prepare`` (this file as a program, cpu_only step, a sandbox without a GPU device): loads the request's
  Python files that define kernels, compiles each kernel for sm_100a and, when asked, then runs the request's own script until it needs the GPU. What each compile made is
  written to a directory. The files' own output and effects are discarded with the sandbox.
- ``install`` (tool_launcher, in the sandbox that runs the script): the library's compile functions look
  there first. The files are read only here, in the script's own sandbox.

What is stored and how it is found:

- X.compile, one tvm_tirx.tirx.compile call. The key is every input of the call: the module's whole IR (its
  JSON), the resolved target with its host, the pipeline, the compiler versions and the environment variables
  compilers read. It holds the lowered host module and the device module with its CUDA source, from which
  the library's own functions build the same Executable, so every use of it (calls, .mod, .imports,
  inspect_source, export_library, jit) is the library's.
- X.nvrtc, one NVRTC compile: the key is the exact source, options and version NVRTC gets; it holds NVRTC's
  log and output. It serves the device module above, and also a compile whose IR differs but whose CUDA
  source does not (another module name, for example).

A lookup that finds nothing, is not certain, or fails, leaves the compile exactly as it was. No function is
wrapped in Python: compile's own code gets a first statement that asks here, and NVRTC reports errors by return
code, so a script's tracebacks have the same frames, lines and text.

Nothing here calls CUDA. The prepare step passes the architecture explicitly, never "cuda" alone, whose
architecture the library would ask a device for.
"""
import hashlib
import json
import os
import re
import sys
import time

ARCH = 'sm_100a'
FORMAT = 1
MAX_FILES = 8                       # sent files loaded, and kernels compiled, by one prepare step
MAX_KERNELS = 8
# The events of the script's compiles (hits, misses and times), for the request's record only.
EVENTS = '/work/.kcoral/tirx-compiles'
EVENTS_LIMIT = 200
COMPILER_ENV = ('TVM', 'TIRX', 'NVRTC', 'NVCC', 'NVSHMEM', 'CUDA_PATH', 'CUDA_HOME')
# A sent file that can define a kernel; the others are not run in the prepare step.
KERNEL_FILE = re.compile(rb'tirx_lite|txl\b|tvm_tirx|device_entry')


def _digest(*parts):
    digest = hashlib.sha256()
    for part in parts:
        part = part if isinstance(part, bytes) else str(part).encode('utf-8', 'surrogatepass')
        digest.update(b'%d:' % len(part))
        digest.update(part)
    return digest.hexdigest()


def _write(directory, name, header, blobs):
    """`header` (JSON) and the byte strings `blobs` as one file, complete or absent."""
    header = json.dumps({**header, 'format': FORMAT, 'sizes': [len(b) for b in blobs]}).encode()
    temporary = os.path.join(directory, '.' + name)
    with open(temporary, 'wb') as handle:
        handle.write(b'%d\n' % len(header) + header)
        for blob in blobs:
            handle.write(blob)
    os.replace(temporary, os.path.join(directory, name))


def _read(directory, name):
    """(header, blobs) of a _write file, or None when there is none."""
    try:
        with open(os.path.join(directory, name), 'rb') as handle:
            data = handle.read()
    except FileNotFoundError:
        return None
    size, _, rest = data.partition(b'\n')
    header, rest = json.loads(rest[:int(size)]), memoryview(rest)[int(size):]
    if header['format'] != FORMAT or sum(header['sizes']) != len(rest):
        raise ValueError('incomplete file')
    blobs, at = [], 0
    for size in header['sizes']:
        blobs.append(bytes(rest[at:at + size]))
        at += size
    return header, blobs


# ---- NVRTC ----------------------------------------------------------------------------------------------

class _Program:
    def __init__(self, source, name, headers):
        self.source, self.name, self.headers = source, name, headers
        self.compile = None         # (count, options) once compiled
        self.result = None          # the stored result that stands in for NVRTC's
        self.changed = False        # got something the key does not have (a name expression, a callback)


def nvrtc_reason(program, count, options):
    """Why this compile is never looked up or stored (its inputs are not all in the key), or None."""
    if program.changed or program.headers not in (0, None) or not isinstance(program.source, bytes):
        return 'program setup'
    if count != len(options) or not all(isinstance(option, bytes) for option in options):
        return 'option types'
    for option in options:
        if option.startswith(b'-I'):
            directory = option[2:].decode('utf-8', 'surrogateescape')
            if not os.path.isabs(directory) or os.path.realpath(directory).startswith(('/work', '/tmp', '/proc', '/dev')):
                return 'include directory'
        elif b'/' in option or b'pch' in option or b'include' in option or option.startswith(b'@'):
            return 'option naming a file'
    if re.search(rb'#\s*include\s*[^<\s]', program.source):
        return 'include by quotes'
    return None


class Nvrtc:
    """Stands in for the functions of cuda.bindings.nvrtc that a compile uses."""

    def __init__(self, module, store):
        self.module, self.store, self.programs = module, store, {}
        store.served = 0.0          # NVRTC seconds that stored results have stood in for
        self.ok = module.nvrtcResult.NVRTC_SUCCESS
        self.real = {name: value for name, value in vars(module).items()
                     if name.startswith('nvrtc') and callable(value) and not isinstance(value, type)}
        self.version = tuple(int(x) for x in self.real['nvrtcVersion']()[1:])

    def program(self, prog):
        try:
            return self.programs.get(int(prog))
        except (TypeError, ValueError):
            return None

    def install(self):
        import functools
        served = {'nvrtcCreateProgram': self.create, 'nvrtcCompileProgram': self.compile,
                  'nvrtcDestroyProgram': self.destroy}
        for what in ('ProgramLog', 'CUBIN', 'PTX'):
            served[f'nvrtcGet{what}Size'] = functools.partial(self.size, what)
            served[f'nvrtcGet{what}'] = functools.partial(self.get, what)
        for name in ('nvrtcAddNameExpression', 'nvrtcSetFlowCallback'):
            if name in self.real:
                served[name] = functools.partial(self.change, name)
        for name in ('nvrtcGetLoweredName', 'nvrtcGetLTOIR', 'nvrtcGetLTOIRSize', 'nvrtcGetOptiXIR', 'nvrtcGetOptiXIRSize',
                     'nvrtcGetTileIR', 'nvrtcGetTileIRSize', 'nvrtcGetPCHCreateStatus', 'nvrtcGetPCHHeapSizeRequired'):
            if name in self.real:
                served[name] = functools.partial(self.other, name)
        for name, function in served.items():
            def call(*args, _function=function, **kwargs):
                return _function(*args, **kwargs)
            functools.update_wrapper(call, self.real[name])
            setattr(self.module, name, call)

    def create(self, *args, **kwargs):
        found = self.real['nvrtcCreateProgram'](*args, **kwargs)
        if found[0] == self.ok and len(args) == 5 and not kwargs:
            self.programs[int(found[1])] = _Program(args[0], args[1], args[2])
        return found

    def key(self, program, count, options):
        return _digest('nvrtc', FORMAT, self.version, program.source, program.name, count, *options, self.store.environment())

    def compile(self, *args, **kwargs):
        program = self.program(args[0]) if len(args) == 3 and not kwargs else None
        real = self.real['nvrtcCompileProgram']
        if program is None:
            return real(*args, **kwargs)
        started = time.monotonic()
        prog, count, options = args
        key = reason = found = None
        try:
            options = list(options)
            reason = nvrtc_reason(program, count, options)
            if reason is None:
                key = self.key(program, count, options)
                found = _read(self.store.directory, key + '.nvrtc')
                if found is None:
                    reason = self.store.why('nvrtc', source=_digest(program.source), options=_digest(*options))
        except Exception as error:
            reason, found = f'error {type(error).__name__}', None
        program.compile, program.result = (count, options), found
        if found is not None:
            self.store.served += found[0]['seconds']
            self.store.event('nvrtc', hit=key[:16], load=time.monotonic() - started,
                             avoided=found[0].get('seconds'))
            return (self.ok,)
        lookup, started = time.monotonic() - started, time.monotonic()
        result = real(*args)
        seconds = time.monotonic() - started
        self.store.event('nvrtc', miss=reason, lookup=lookup, compile=seconds, ok=result[0] == self.ok)
        if self.store.record and key is not None and result[0] == self.ok:
            self.save(prog, key, program, options, seconds)
        return result

    def save(self, prog, key, program, options, seconds):
        kinds, blobs = [], []
        for what in ('ProgramLog', 'CUBIN', 'PTX'):
            status, size = self.real[f'nvrtcGet{what}Size'](prog)
            if status != self.ok:
                continue
            data = bytearray(size)
            if size and self.real[f'nvrtcGet{what}'](prog, data)[0] != self.ok:
                continue
            kinds.append(what)
            blobs.append(bytes(data))
        _write(self.store.directory, key + '.nvrtc', {'kinds': kinds, 'seconds': round(seconds, 4),
               'source': _digest(program.source), 'options': _digest(*options)}, blobs)
        self.store.event('nvrtc', prepared=key[:16], compile=seconds)

    def really(self, prog):
        """Let NVRTC itself compile a program that was served a stored result, for a use that has none."""
        program = self.program(prog)
        if program is not None and program.result is not None:
            program.result = None
            self.real['nvrtcCompileProgram'](prog, *program.compile)

    def stored(self, what, prog):
        program = self.program(prog)
        if program is None or program.result is None:
            return None
        header, blobs = program.result
        if what in header['kinds']:
            return blobs[header['kinds'].index(what)]
        self.really(prog)
        return None

    def size(self, what, prog):
        data = self.stored(what, prog)
        return self.real[f'nvrtcGet{what}Size'](prog) if data is None else (self.ok, len(data))

    def get(self, what, prog, out):
        data = self.stored(what, prog)
        if data is not None:
            if isinstance(out, bytearray) and len(out) >= len(data):
                out[:len(data)] = data
                return (self.ok,)
            self.really(prog)
        return self.real[f'nvrtcGet{what}'](prog, out)

    def change(self, name, prog, *args, **kwargs):
        program = self.program(prog)
        if program is not None:
            self.really(prog)
            program.changed = True
        return self.real[name](prog, *args, **kwargs)

    def other(self, name, prog, *args, **kwargs):
        self.really(prog)
        return self.real[name](prog, *args, **kwargs)

    def destroy(self, prog):
        if self.program(prog) is not None:
            del self.programs[int(prog)]
        return self.real['nvrtcDestroyProgram'](prog)


# ---- tvm_tirx.tirx.compile ------------------------------------------------------------------------------

def hooked(function, before, after):
    """``function``'s code with ``before(its parameters)`` as its first statement, returning what that returns
    unless None, and ``after()`` before its last return. Every other instruction keeps its line and columns,
    so tracebacks through it read the same."""
    import ast
    import inspect
    lines, first = inspect.getsourcelines(function)
    tree = ast.parse(''.join(lines))
    ast.increment_lineno(tree, first - 1)
    body = tree.body[0].body
    parameters = list(inspect.signature(function).parameters)
    start = 1 if ast.get_docstring(tree.body[0]) is not None else 0
    if not isinstance(body[-1], ast.Return):
        raise ValueError('compile does not end with a return')
    opening = ast.parse(f'_tirx_found = {before}({", ".join(parameters)})\nif _tirx_found is not None:\n    return _tirx_found').body
    closing = ast.parse(f'_tirx_found = 0\n{after}()\nreturn _tirx_found').body
    closing[0].value = body[-1].value
    for node in opening:
        for child in ast.walk(node):
            ast.copy_location(child, body[start])
    for node in closing:
        for child in ast.walk(node) if node is not closing[0] else (node, *node.targets):
            ast.copy_location(child, body[-1])
    body[start:start] = opening
    body[-1:] = closing
    code = compile(tree, function.__code__.co_filename, 'exec', dont_inherit=True)
    return next(c for c in code.co_consts if getattr(c, 'co_name', None) == function.__name__)


CREATE_DEVICE = 'ffi.Module.create.cuda'      # the code generator's last step: (source, 'cuda', functions, settings)


class Compiles:
    """Looks up (and in the prepare step records) whole tvm_tirx.tirx.compile calls."""

    def __init__(self, store):
        import tvm_tirx
        import tvm_tirx.tirx  # noqa: F401
        from tvm_tirx.tirx import _compile
        self.tvm, self.library, self.store = tvm_tirx, _compile, store
        self.inside = False         # a compile the prepare step runs itself
        self.started = None
        self.context = tvm_tirx.transform.PassContext.current()
        self.state = None           # the library as installed, before any of the request's code

    def install(self):
        library = self.library
        code = hooked(library.compile, '__tirx_before_compile__', '__tirx_after_compile__')
        library.__tirx_before_compile__, library.__tirx_after_compile__ = self.before, self.after
        library.compile.__code__ = code
        if not self.store.record:
            self.state = self.library_state()

    def library_state(self):
        """The compiler's Python functions and pipeline tables: a script that changed any of them gets its own
        compile. (The compiler under them is C++.)"""
        import types
        found = {}
        for name, module in list(sys.modules.items()):
            if not name.startswith(('tvm_tirx.tirx', 'tvm_tirx.backend', 'tvm_tirx.codegen', 'tvm_tirx.ir', 'tvm_tirx.target')):
                continue
            for key, value in list(vars(module).items()) if isinstance(module, types.ModuleType) else ():
                if isinstance(value, types.FunctionType):
                    found[name, key] = value, value.__code__
                elif isinstance(value, type) and value.__module__ == name:
                    for part, function in list(vars(value).items()):
                        if isinstance(function, types.FunctionType):
                            found[name, key, part] = function, function.__code__
        from tvm_tirx.tirx import compilation_pipeline as pipelines
        tables = (dict(pipelines.PIPELINE_MAP), list(pipelines._DEFAULT_PIPELINE_SELECTORS),
                  list(pipelines._LEGACY_TARGET_PREPARERS))
        return found, tables

    def changed(self):
        """Why the state a compile reads outside its arguments is not the usual one, or None."""
        import tvm_ffi
        context = self.tvm.transform.PassContext.current()
        if not context.same_as(self.context) or len(context.instruments) or len(context.config):
            return 'pass context'
        if tvm_ffi.get_global_func('tvm_callback_cuda_postproc', allow_missing=True) is not None:
            return 'source callback'
        if self.state is None:
            return None
        (functions, tables), (now, tables_now) = self.state, self.library_state()
        for key, (function, code) in functions.items():
            current = now.get(key)
            if current is None or current[0] is not function or current[1] is not code:
                return 'changed library'
        return None if tables == tables_now else 'changed library'

    def resolve(self, mod, target):
        """(module, target with its host) as compile resolves its arguments (its steps 0 to 2)."""
        from tvm_tirx.backend.config import prepare_target
        if isinstance(mod, self.library.Function):
            mod = self.tvm.IRModule.from_expr(mod)
        target = self.tvm.target.Target(prepare_target(target, mod))
        if self.store.record and target.kind.name == 'cuda' and 'arch' not in target.attrs:
            # Without a device the library cannot name the judge's architecture; the script's own compile will.
            target = self.tvm.target.Target({**dict(target.export()), 'arch': ARCH})
        host = target.host if target.host is not None else self.tvm.target.Target(
            'llvm' if self.tvm.runtime.enabled('llvm') else 'c')
        return mod, target.with_host(host)

    @staticmethod
    def stages(pipeline):
        """The name of the stages a pipeline argument selects. The library's "default" is its "tirx" pipeline
        (default_tir_pipeline) unless a dialect registered a selector; changed() tells a replaced one."""
        from tvm_tirx.tirx import compilation_pipeline as pipelines
        pipeline = pipeline or 'default'
        if pipeline == 'default' and pipelines._DEFAULT_PIPELINE_SELECTORS:
            return 'selected'
        return 'tirx' if pipeline == 'default' else pipeline

    def before(self, mod, target, pipeline):
        """compile's first statement: the stored Executable, or None to compile."""
        if self.inside:
            return None
        self.started = time.monotonic()
        key = reason = None
        try:
            if target is None or not (pipeline is None or type(pipeline) is str):
                reason = 'compile arguments'
            elif not self.store.record and not self.store.names('.compile'):
                reason = 'nothing prepared'
            else:
                module, resolved = self.resolve(mod, target)
                if resolved.kind.name != 'cuda' or module.get_attr('external_mods'):
                    reason = 'compile arguments'
                else:
                    reason = self.changed()
            if reason is None:
                content = self.tvm.ir.save_json(module)
                parts = {'ir': _digest(content), 'target': json.dumps(_plain(resolved.export()), sort_keys=True),
                         'pipeline': self.stages(pipeline)}
                key = _digest('compile', FORMAT, self.store.versions, self.store.environment(), *parts.values())
                found = _read(self.store.directory, key + '.compile')
                if found is not None:
                    executable = self.build(*found)
                    self.store.event('compile', hit=key[:16], load=time.monotonic() - self.started,
                                     avoided=found[0].get('seconds'))
                    self.started = None
                    return executable
                reason = self.store.why('compile', **parts)
        except Exception as error:
            key, reason = None, f'error {type(error).__name__}: {error}'[:200]
        if self.store.record:
            return self.record(mod, target, pipeline, key, None if key is None else (module, resolved, parts))
        self.store.event('compile', miss=reason, lookup=time.monotonic() - self.started)
        return None

    def after(self):
        if not self.inside and self.started is not None:
            self.store.event('compile', done=time.monotonic() - self.started)
            self.started = None

    def build(self, header, blobs):
        """The Executable of a stored compile, made by the library's own last steps."""
        import tvm_ffi
        create = tvm_ffi.get_global_func(CREATE_DEVICE)
        # As the code generator: this compiles the CUDA source, which finds the stored NVRTC result.
        devices = [create(source, 'cuda', self.tvm.ir.load_json(functions.decode()), settings) for source, functions, settings
                   in zip(blobs[1::2], blobs[2::2], header['settings'])]
        host = self.library._codegen_host_and_device(self.tvm.ir.load_json(blobs[0].decode()), {},
                                                     self.tvm.target.Target(header['target_host']))
        for device in devices:
            host.import_module(device)
        return self.library.Executable(host)

    def record(self, mod, target, pipeline, key, inputs):
        """The prepare step's compile: the library's own, stored under ``key`` when what it made can be built again
        from the stored parts."""
        import tvm_ffi
        captured, created = [], []
        last, create = self.library._codegen_host_and_device, tvm_ffi.get_global_func(CREATE_DEVICE)

        def capture(host_mod, devices, target_host):
            captured.append((host_mod, target_host))
            return last(host_mod, devices, target_host)

        def capture_device(source, kind, functions, settings):
            created.append((bytes(source), kind, functions, settings))
            return create(source, kind, functions, settings)

        tvm_ffi.register_global_func(CREATE_DEVICE, capture_device, override=True)
        self.inside, self.library._codegen_host_and_device = True, capture
        started, served = time.monotonic(), self.store.served
        try:
            with _Output() as output:
                if inputs is None:
                    return self.library.compile(mod, target, pipeline)
                executable = self.library.compile(inputs[0], inputs[1], pipeline)
        finally:
            self.inside, self.library._codegen_host_and_device = False, last
            tvm_ffi.register_global_func(CREATE_DEVICE, create, override=True)
        seconds = time.monotonic() - started
        alone = seconds + self.store.served - served    # what the compile takes with nothing stored
        try:
            if output.printed:
                raise ValueError('the compile printed something')
            (host_mod, target_host), = captured
            if len(created) != len(executable.mod.imports) or any(kind != 'cuda' for _, kind, _, _ in created):
                raise ValueError('device modules made another way')
            header = {**inputs[2], 'seconds': round(alone, 4), 'target_host': _plain(target_host.export()),
                      'settings': [_plain(settings) for _, _, _, settings in created]}
            blobs = [self.tvm.ir.save_json(host_mod).encode()]
            for source, _, functions, _ in created:
                blobs += [source, self.tvm.ir.save_json(functions).encode()]
            again = self.build(header, blobs).mod
            if _described(again) != _described(executable.mod):
                raise ValueError('the stored compile builds something else')
            _write(self.store.directory, key + '.compile', header, blobs)
            self.store.event('compile', prepared=key[:16], compile=seconds, checked=time.monotonic() - started - seconds)
        except Exception as error:
            self.store.event('compile', unprepared=f'{type(error).__name__}: {error}'[:200], compile=seconds)
        return executable


def _described(module):
    """All of a compiled module: the host code, each device module's source, and the serialized device modules
    (binary, kernel signatures, settings)."""
    import tvm_ffi
    packed = tvm_ffi.get_global_func('runtime.ModulePackImportsToTensor')(module)
    return (module.kind, module.inspect_source('ll'), packed.numpy().tobytes(),
            [(m.kind, m.inspect_source('cuda'), m.inspect_source('backend_config')) for m in module.imports])


def _plain(value):
    """Python data of a target's exported configuration."""
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if hasattr(value, 'items'):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, str):
        return str(value)
    return [_plain(v) for v in value]


class _Output:
    """Whether the body wrote to stdout or stderr (by any means) or warned. A compile that does is not stored:
    a stored result would not print it again."""

    def __enter__(self):
        import tempfile
        import warnings
        self.printed = False
        self.file = tempfile.TemporaryFile()
        sys.stdout.flush(), sys.stderr.flush()
        self.saved = os.dup(1), os.dup(2)
        os.dup2(self.file.fileno(), 1), os.dup2(self.file.fileno(), 2)
        self.warnings = warnings.catch_warnings(record=True)
        self.caught = self.warnings.__enter__()
        warnings.simplefilter('always')
        return self

    def __exit__(self, *error):
        self.warnings.__exit__(*error)
        sys.stdout.flush(), sys.stderr.flush()
        for number, fd in zip((1, 2), self.saved):
            os.dup2(fd, number)
            os.close(fd)
        self.printed = bool(self.caught) or os.fstat(self.file.fileno()).st_size > 0
        self.file.close()
        return False


class Store:
    """The directory of prepared results, and the record of what the compiles did with it."""

    def __init__(self, directory, events, record=False):
        self.directory, self.events, self.record, self.count = directory, events, record, 0
        self.versions = ''

    def environment(self):
        return json.dumps(sorted((k, v) for k, v in os.environ.items() if k.startswith(COMPILER_ENV)))

    def names(self, suffix):
        return [name for name in os.listdir(self.directory) if name.endswith(suffix) and not name.startswith('.')]

    def why(self, kind, **parts):
        """The part of its key in which a compile differs from the prepared ones: 'nothing prepared', or
        'other PART...' against the prepared one that shares the most parts."""
        best = None
        for name in self.names('.' + kind):
            header = _read(self.directory, name)[0]
            other = [part for part in parts if header.get(part) != parts[part]]
            if best is None or len(other) < len(best):
                best = other
        return 'nothing prepared' if best is None else 'other ' + ' '.join(best or ['environment'])

    def event(self, step, **fields):
        self.count += 1
        if self.count > EVENTS_LIMIT:
            return
        fields = {k: round(v, 4) if isinstance(v, float) else v for k, v in fields.items() if v is not None}
        try:
            fd = os.open(self.events, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            with os.fdopen(fd, 'w') as handle:
                handle.write(json.dumps({'at': round(time.monotonic(), 4), 'step': step, **fields}) + '\n')
        except Exception:  # a record is never the script's failure
            pass


def install(directory, events=EVENTS, record=False):
    """Make this process's compiles look in ``directory`` first (and, in the prepare step, store there)."""
    import tvm_tirx
    from cuda.bindings import __version__ as bindings
    from cuda.bindings import nvrtc
    store = Store(directory, events, record)
    compiler = Nvrtc(nvrtc, store)
    store.versions = json.dumps([tvm_tirx.__version__, bindings, compiler.version])
    compiles = Compiles(store)
    compiles.install()
    compiler.install()
    return compiles


# ---- the prepare step -----------------------------------------------------------------------------------

def kernel_files(root, script):
    """The sent Python files that can define a kernel, those the script names first."""
    found = []
    try:
        with open(script, 'rb') as handle:
            text = handle.read()
    except (OSError, TypeError):
        text = b''
    for directory, folders, names in os.walk(root):
        folders[:] = sorted(f for f in folders if not f.startswith('.'))
        for name in sorted(names):
            path = os.path.join(directory, name)
            if not name.endswith('.py') or (script and os.path.exists(script) and os.path.samefile(path, script)):
                continue
            with open(path, 'rb') as handle:
                if KERNEL_FILE.search(handle.read()):
                    found.append((name[:-3].encode() not in text, path))
    return [path for _, path in sorted(found)][:MAX_FILES]


TOOLS = None                        # endless_iteration.py, beside the launcher (main)


def load(path):
    """The module of a sent file, under its own name so that the files' imports of each other share it."""
    import importlib.util
    name = os.path.basename(path)[:-3]
    known = sys.modules.get(name)
    if known is not None:
        if getattr(known, '__file__', None) == path:
            return known
        name = '_tirx_sent_' + name
    if TOOLS is not None:  # the file's text, not its cached bytecode, as run_kernel.load
        spec, module = TOOLS.load_text(name, path)
        TOOLS.import_text(os.path.dirname(path))
    else:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, os.path.dirname(path))
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def kernels(module):
    """The kernels a module defines or imports (run_kernel.load's rule), each once."""
    found = []
    for name, value in list(vars(module).items()):
        value = getattr(value, 'func', value)
        if not name.startswith('_') and all(hasattr(value, a) for a in ('params', 'body', 'attrs')) \
                and not any(value is other for other in found):
            found.append(value)
    return found


def targets(tvm, script):
    """The targets to compile for: the plain one, and, for a script that uses tirx_kernels.runner's compile_kernel
    or cuda_target, the one those make, whose settings are spelled out (first, and alone unless the script
    also compiles another way). The second target's compile finds the first's NVRTC result."""
    plain = tvm.target.Target({'kind': 'cuda', 'arch': ARCH})
    try:
        with open(script, encoding='utf-8', errors='replace') as handle:
            text = handle.read()
        if not re.search(r'\bcompile_kernel\b|\bcuda_target\b', text):
            return [plain]
        from tirx_kernels.runner import cuda_target
        explicit = cuda_target(backend_config={'cuda': {'arch': ARCH}})  # the architecture given: no device is asked
        return [explicit, plain] if re.search(r'\.compile\(', text) else [explicit]
    except Exception:
        return [plain]


def prepare_files(compiles, root, script, deadline):
    tvm = compiles.tvm
    wanted = targets(tvm, script)
    seen = []
    for path in kernel_files(root, script):
        if time.monotonic() > deadline or len(seen) >= MAX_KERNELS:
            break
        started = time.monotonic()
        try:
            found = kernels(load(path))
        except BaseException as error:  # the file's own failure, SystemExit included: the script will meet it
            compiles.store.event('load', file=os.path.basename(path)[:80], error=type(error).__name__,
                                 seconds=time.monotonic() - started)
            continue
        compiles.store.event('load', file=os.path.basename(path)[:80], kernels=len(found), seconds=time.monotonic() - started)
        for function in found:
            if any(function is other for other in seen) or len(seen) >= MAX_KERNELS:
                continue
            if time.monotonic() > deadline:
                break
            seen.append(function)
            for target in wanted:
                try:
                    compiles.library.compile(tvm.IRModule({'main': function}), target=target)
                except Exception as error:
                    compiles.store.event('compile', failed=type(error).__name__)
                    break
                if time.monotonic() > deadline:
                    break


def main(argv):
    """precompile.py OUT SECONDS files|script LAUNCHER PYTHON_ARGS...: the prepare step, in its own sandbox."""
    import importlib
    import importlib.util
    out, seconds, mode, launcher, *arguments = argv
    deadline = time.monotonic() + float(seconds)
    if any(name.startswith('nvidia') for name in os.listdir('/dev')):
        sys.exit('precompile: this sandbox has a GPU device')  # nothing of the request runs beside a lease
    os.makedirs(out, exist_ok=True)
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):  # the sent files' output is nobody's
        os.dup2(null, fd)
    spec = importlib.util.spec_from_file_location('tool_launcher', launcher)
    tool_launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool_launcher)
    global TOOLS
    shared = os.path.join(os.path.dirname(launcher), 'endless_iteration.py')
    if os.path.isfile(shared):
        spec = importlib.util.spec_from_file_location('endless_iteration', shared)
        TOOLS = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(TOOLS)
    # As the launcher before go: tvm_ffi's Torch bridge would call cuInit.
    os.environ[tool_launcher.DEFER_BRIDGE] = '1'
    for name in tool_launcher.PRELOAD:
        try:
            importlib.import_module(name)
        except Exception:
            pass
    del os.environ[tool_launcher.DEFER_BRIDGE]
    compiles = install(out, os.path.join(out, 'events'), record=True)
    compiles.store.event('ready')
    chosen = tool_launcher.target(arguments)
    script = os.path.abspath(chosen[1]) if chosen is not None and chosen[0] == 'script' else None
    prepare_files(compiles, os.getcwd(), script, deadline)
    if mode == 'script' and chosen is not None and time.monotonic() < deadline:
        started = time.monotonic()
        compiles.store.event('script')
        try:
            tool_launcher.run(arguments)
            ended = 'finished'
        except BaseException as error:
            ended = type(error).__name__
        compiles.store.event('script', ended=ended, seconds=time.monotonic() - started)
    compiles.store.event('end', gpu=repr(tool_launcher.gpu_touched()))  # '{}': no CUDA context, no device file
    os._exit(0)  # nothing the sent files left behind (threads, exit handlers) runs on


if __name__ == '__main__':
    main(sys.argv[1:])
