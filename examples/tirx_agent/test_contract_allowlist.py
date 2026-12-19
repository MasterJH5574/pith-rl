"""The source contract's DSL-name allowlist (exploration_contract.DSL_NAMES) and the compiled-library
symbol reader (factory_contract.undefined_symbols). Pure ast and ELF parsing: no TVM."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'

HEADER = 'from tvm_tirx.script import tirx as T\nimport tirx_kernels.tirx_lite as txl\n\n'
KERNEL = HEADER + '''@txl.kernel()
def gemm(A: txl.Tensor((32,), "float32"), B: txl.Tensor((32,), "float32"), C: txl.Tensor((32,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32){config})
    t = txl.thread_id()
{body}    txl.cuda.cta_sync()
'''


class ContractAllowlist(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        for name in ('factory_contract', 'exploration_contract'):
            spec = importlib.util.spec_from_file_location(name, BASE / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            self.addCleanup(sys.modules.pop, name, None)
        self.contract = sys.modules['exploration_contract']
        self.validate = sys.modules['factory_contract'].validate

    def violations(self, body='', config=''):
        source = KERNEL.format(body=body, config=config)
        try:
            self.validate(source, entry='gemm', parameters=('A', 'B', 'C'))
        except ValueError as exc:
            return [message for message, _ in getattr(exc, 'violations', [(str(exc), None)])]
        return []

    def test_kernel_language_is_accepted(self):
        body = ('    v = txl.local_scalar("float32", T.exp2(T.float32(0)))\n'
                '    txl.ptx.ld.global_.f32(v, A.ptr_to([t]))\n'
                '    txl.ptx["fence.proxy.async.shared::cta"]()\n'
                '    with txl.if_(t < 1), txl.then_():\n'
                '        txl.assign(v, txl.max(v, txl.cast(t, "float32")))\n'
                '    w = txl.SwizzleMode.SWIZZLE_128B_ATOM.value + txl.idioms.FULL_MASK\n'
                '    I = T\n')
        self.assertEqual(self.violations(body), [])
        self.assertEqual(self.violations('    w = txl.SwizzleMode(3)\n'), [])

    def test_host_and_python_escapes_are_refused(self):
        refused = {
            'T.call_pure_extern("write", 1, 0, 0, ty="int64")': 'T.call_pure_extern',
            'txl.call_cpacked_lowered("kill", 0, 0, 0, 0, 1)': 'txl.call_cpacked_lowered',
            'T.call_packed_lowered("ffi.String", 0, 0, 0, 0, 1)': 'T.call_packed_lowered',
            'T.call_llvm_intrin("llvm.trap", ty="void")': 'T.call_llvm_intrin',
            'T.call_llvm_pure_intrin("llvm.readcyclecounter", ty="int64")': 'T.call_llvm_pure_intrin',
            'T.call_ffi_kernel("write", 1, launch=1)': 'T.call_ffi_kernel',
            'txl.Call("tirx.call_extern", ["getpid"], ty="int32")': 'txl.Call',
            'T.external_kernel.libinfo.os.getpid()': 'T.external_kernel.libinfo.os.getpid',
            'txl.entry.tvm_tirx.base.os.getpid()': 'txl.entry.tvm_tirx.base.os.getpid',
            'txl.cuda.printf("x")': 'txl.cuda.printf',
            'T.cuda.func_call("f", "source")': 'T.cuda.func_call',
            'T.pyfunc(t)': 'T.pyfunc',
            'T.setattr_(t, "x", 1)': 'T.setattr_',
        }
        for call, name in refused.items():
            with self.subTest(call=call):
                self.assertIn('Unsupported DSL name: ' + name, self.violations(f'    {call}\n'))
        # An alias is checked as T itself; T or txl as a value is refused.
        self.assertIn('Unsupported DSL name: I.call_pure_extern',
                      self.violations('    I = T\n    I.call_pure_extern("getpid", ty="int32")\n'))
        self.assertIn('Unsupported use of txl: only txl.<name> is accepted', self.violations('    w = [txl]\n'))
        self.assertIn('Unsupported Python syntax: keyword unpacking (**)',
                      self.violations('    txl.cuda.cta_sync(**{})\n'))

    def test_backend_config_is_left_to_the_prepare_check(self):
        # The resolved configuration is checked after tvm.compile (factory_contract.module_violations); a
        # source may spell out the defaults.
        config = ('{"cuda": {"compiler": "nvrtc", "nvcc": ["--use_fast_math"], "nvrtc": ["--use_fast_math"], '
                  '"arch": "sm_100a"}}')
        self.assertEqual(self.violations(config=', backend_config=' + config), [])

    def test_factory_form_keeps_the_tensor_map_encode(self):
        source = HEADER + '''def make():
    @txl.kernel()
    def inner(A: txl.Tensor((32,), "float32"), B: txl.Tensor((32,), "float32"), C: txl.Tensor((32,), "float32")):
        txl.call_packed("runtime.cuTensorMapEncodeTiled", 0)
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    return inner


gemm = make()
'''
        self.validate(source)
        with self.assertRaisesRegex(ValueError, 'Unsupported DSL name: txl.call_pure_extern'):
            self.validate(source.replace('txl.call_packed("runtime.cuTensorMapEncodeTiled", 0)',
                                         'txl.call_pure_extern("getpid", ty="int32")'))

    def test_documented_layout_and_reexport_names_are_accepted(self):
        # Names the knowledge base documents (the API index, the reference kernels) that are kernel DSL: the
        # layout constructors, handle_add_byte_offset, and txl.smem's and txl.idioms' re-exports of names
        # already accepted.
        body = '''    lay = T.TileLayout.from_iters(shard=[T.Iter(32, 1, "m")], replica=[])
    spec = T.TileLayout(T.S[32:1])
    swz = txl.smem.ComposeLayout(1, 3, 4, txl.smem.TileLayout(txl.smem.S[8:1]))
    p = txl.handle_add_byte_offset(A.data, 16)
    mode = txl.smem.SwizzleMode.SWIZZLE_128B_ATOM
    view = txl.idioms.KTileView
'''
        self.assertEqual(self.violations(body), [])

    def test_namespaces_of_reexports_stay_closed(self):
        # Accepting txl.smem.<name> accepts that exact chain only: the module itself, its other attributes
        # (its T, its imported modules) and a class's other members stay refused.
        for chain in ('txl.smem', 'txl.smem.T.call_extern', 'txl.smem.warnings.warn', 'txl.idioms.T',
                      'txl.smem.SMEMPool.alloc', 'T.TileLayout.check_well_formed', 'T.smem', 'txl.smem.Iter',
                      'T.S', 'T.Axis', 'txl.TileLayout', 'T.meta_var', 'T.let', 'T.constexpr', 'txl.constexpr'):
            with self.subTest(chain=chain):
                found = self.violations(f'    x = {chain}\n')
                self.assertTrue(found and found[0].startswith(('Unsupported DSL name: ', 'Unsupported attribute: ')),
                                found)

    def test_host_value_passthroughs_stay_refused(self):
        # meta_var returns its argument, T.let[f] calls f while tracing, and the parser strips constexpr
        # from T.constexpr(f)(...): each would hand kernel source a host callable (T.meta_var(open)(...)).
        for source in ('    f = T.meta_var(print)(1)\n', '    x: T.let[exit] = 0\n', '    T.constexpr(print)(1)\n'):
            with self.subTest(source=source):
                self.assertTrue(self.violations(source), source)

    def factory_violations(self, source):
        try:
            self.validate(HEADER + source)
        except ValueError as exc:
            return [message for message, _ in getattr(exc, 'violations', [(str(exc), None)])]
        return []

    def test_annotations_name_dsl_types(self):
        # The parser calls a callable annotation (a parameter's, a return's, an annotated assignment's) while
        # tracing, so an annotation is checked as a DSL type, not left to the call rule.
        accepted = ('    x: T.int32 = 0\n',
                    '    x: txl.float32\n',
                    '    x: "int32" = 0\n',
                    '    q_t = txl.Tensor((32,), "float32")\n    def h(v: q_t, n: int, s: str) -> None:\n        pass\n',
                    '    ts = [T.Tensor((32,), "float32")]\n    def h(v: ts[0]) -> int:\n        return 0\n')
        for body in accepted:
            with self.subTest(body=body):
                self.assertEqual(self.violations(body), [])
        refused = {
            '    x: exit = 0\n': 'exit',
            '    x: T.cuda.cta_sync = 0\n': 'T.cuda.cta_sync',
            '    x: [T.int32] = 0\n': '[T.int32]',
            '    x: (T.int32, T.int32) = 0\n': '(T.int32, T.int32)',
            '    f = T.cuda.cta_sync\n    x: f = 0\n': 'f',
            '    for f in [T.int32]:\n        x: f = 0\n': 'f',
            '    def h(*v: A) -> None:\n        pass\n': 'A',
            '    def h(v) -> t:\n        pass\n': 't',
        }
        for body, annotation in refused.items():
            with self.subTest(body=body):
                self.assertIn('Unsupported annotation: ' + annotation, self.violations(body))
        signature = KERNEL.format(body='', config='')
        for old, new in (('C: txl.Tensor((32,), "float32")', 'C: exit'),
                         ('"float32")):', '"float32")) -> exit:')):
            with self.subTest(new=new):
                try:
                    self.validate(signature.replace(old, new))
                    found = []
                except ValueError as exc:
                    found = [m for m, _ in exc.violations]
                self.assertIn('Unsupported annotation: exit', found)

    def test_builtins_outside_the_list_are_refused(self):
        # x: exit = 0 called exit() while tracing. Every builtin outside BUILTIN_NAMES is refused wherever it
        # is read, in an annotation or as a value.
        for name in ('exit', 'quit', 'breakpoint', 'help', 'credits', 'copyright', 'license', 'print'):
            with self.subTest(name=name):
                found = self.violations(f'    x: {name} = 0\n')
                self.assertIn('Unsupported annotation: ' + name, found)
                self.assertIn('Unsupported builtin name: ' + name, found)
                self.assertIn('Unsupported builtin name: ' + name, self.violations(f'    w = [{name}]\n'))
        self.assertIn('Unsupported builtin name: exit',
                      self.violations('    x: T.Tensor((32,), "float32", exit) = 0\n'))
        self.assertEqual(self.violations('    w = [range, min, max, int, float, len, tuple, list, str, bool]\n'), [])

    def test_factory_annotations_and_decorators(self):
        source = '''def make():
    q_t = txl.Tensor((32,), "float32")
    types = [q_t, txl.Tensor((32,), "float32")]

    def gemm(A, B, C):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    gemm.__annotations__ = {"A": q_t, "B": types[1], "C": txl.Tensor((32,), "float32")}
    return txl.kernel()(gemm)


gemm = make()
'''
        self.assertEqual(self.factory_violations(source), [])
        self.assertIn('Unsupported annotation: exit',
                      self.factory_violations(source.replace('"A": q_t', '"A": exit')))
        self.assertIn('Unsupported annotation: annotations',
                      self.factory_violations(source.replace('    gemm.__annotations__ = {',
                                                             '    annotations = {"A": q_t}\n'
                                                             '    gemm.__annotations__ = annotations\n    x = {')))
        self.assertIn('Unsupported factory attribute: __annotations__',
                      self.factory_violations(source.replace('gemm.__annotations__ = {', 'gemm.__annotations__["A"] = {')))
        self.assertIn('Unsupported factory attribute: __annotations__',
                      self.factory_violations(source.replace('gemm.__annotations__ = {', 'gemm.__annotations__ |= {')))
        decorated = source.replace('    def gemm(A, B, C):', '    @txl.kernel()\n    def inner(A, B, C):')
        self.assertEqual(self.factory_violations(decorated.replace('    @txl.kernel()\n', '    @T.function\n')
                                                 .replace('def inner(A, B, C)', 'def inner()')
                                                 .replace('gemm.__annotations__', 'inner.__annotations__')
                                                 .replace('return txl.kernel()(gemm)', 'return inner')), [])
        for decorator in ('print', 'exit', 'T.cuda.cta_sync', 'txl.kernel().__call__'):
            with self.subTest(decorator=decorator):
                found = self.factory_violations(decorated.replace('@txl.kernel()', '@' + decorator))
                self.assertIn('Unsupported decorator: ' + decorator, found)

    @unittest.skipUnless(hasattr(__import__('ast'), 'TypeVar'), 'type parameters need Python 3.12')
    def test_type_parameter_syntax_is_refused(self):
        self.assertIn('Unsupported Python syntax: TryStar',
                      self.violations('    try:\n        pass\n    except* T.int32:\n        pass\n'))
        self.assertIn('Unsupported Python syntax: TypeVar',
                      self.violations('    def h[X: T.int32](v: T.int32) -> None:\n        pass\n'))
        self.assertIn('Unsupported Python syntax: TypeAlias', self.violations('    type X = T.int32\n'))

    def test_names_resolve_to_file_bindings(self):
        # Each case is a shape an independent review found accepted; validate() only, nothing runs.
        entry = '@T.function\ndef gemm(A: T.handle, B: T.handle, C: T.handle):\n'
        helper = 'def h(a):\n    return a\n\n'
        cases = {
            # Free names in a T.function body resolve in the parser's namespace.
            entry + '    m = tvm_tirx.libinfo\n': 'Unsupported name: tvm_tirx',
            entry + '    m = script.parser\n': 'Unsupported name: script',
            # Rebinding an accepted call name, an import, a builtin or a helper, by any binding form.
            entry + '    len = A.same_as\n    len(B)\n': 'Unsupported authoring call: len',
            entry + '    int = A.same_as\n    x: int = 0\n': 'Cannot rebind a protected name: int',
            entry + '    (T := A)\n': 'Cannot rebind a protected name: T',
            helper + entry + '    (h := A.same_as)\n    h(B)\n': 'Unsupported authoring call: h',
            helper + entry + '    with A as h:\n        h(B)\n': 'Unsupported authoring call: h',
            helper + entry + '    h, w = A, B\n    h(B)\n': 'Unsupported authoring call: h',
            entry + '    d, off = A.encode(1)\n    off = A.same_as\n    off(B)\n': 'Unsupported authoring call: off',
            # An alias of T, or a list of types, that is rebound or stored into is neither.
            entry + '    I = T\n    I = A\n    x: I.int32 = 0\n': 'Cannot rebind an alias of T or txl: I',
            entry + '    ts = [T.int32]\n    ts[0] = A.same_as\n    x: ts[0] = 0\n': 'Unsupported annotation: ts[0]',
            entry + '    ts = [T.int32]\n    us = ts\n    x: ts[0] = 0\n': 'Unsupported annotation: ts[0]',
            # A helper call as an annotation: its result is called, so its body must return a type.
            'def h(a):\n    return a.same_as\n\n' + entry + '    x: h(A) = 0\n': 'Unsupported annotation: h(A)',
            entry + '    x: "__import__(\'os\')" = 0\n': 'Unsupported annotation: "__import__(\'os\')"',
            # Match captures and except* bind names.
            entry + '    t = T.int32\n    match A:\n        case t:\n            pass\n':
                'Unsupported Python syntax: Match',
        }
        for body, message in cases.items():
            with self.subTest(body=body):
                try:
                    self.contract.validate(HEADER + body)
                    found = []
                except ValueError as exc:
                    found = [m for m, _ in getattr(exc, 'violations', [(str(exc), None)])]
                self.assertIn(message, found)
        accepted = ('def h(n):\n    return T.Tensor((n,), "float32")\n\n' + entry + '    x: h(4) = 0\n',
                    entry + '    d, off = A.encode(1)\n    d, off = B.encode(1)\n    w = off(1)\n',
                    entry + '    I = T\n    x: I.int32 = 0\n')
        for body in accepted:
            with self.subTest(body=body):
                self.contract.validate(HEADER + body)

    def test_scopes_follow_the_parser_and_python(self):
        # Shapes a second review found accepted; validate() only. The parser runs each if/else body of a
        # T.function in its own nested def, and a comprehension has its own scope, so a name bound there is
        # not bound after it.
        entry = '@T.function\ndef gemm(A: T.handle, B: T.handle, C: T.handle):\n'
        kernel = '@txl.kernel()\ndef gemm(A: T.handle, B: T.handle, C: T.handle):\n'
        generator = 'def g():\n    yield 0\n\n'
        cases = {
            entry + '    if A == B:\n        w = A\n    m = w\n': 'Unsupported name: w',
            entry + '    if A == B:\n        tvm_tirx = 0\n    m = tvm_tirx\n': 'Cannot rebind a protected name: tvm_tirx',
            entry + '    if A == B:\n        open = 0\n    o = open\n': 'Cannot rebind a protected name: open',
            entry + '    if A == B:\n        d, abs = A.encode(1)\n    abs(0)\n': 'Unsupported authoring call: abs',
            entry + '    if A == B:\n        def abs(x):\n            return x\n    abs(0)\n':
                'Cannot rebind a protected name: abs',
            entry + '    if A == B:\n        pass\n    else:\n        def h(x):\n            return x\n    h(0)\n':
                'Unsupported authoring call: h',
            entry + '    xs = [w for w in range(1)]\n    m = w\n': 'Unsupported name: w',
            kernel + '    xs = [open for open in range(1)]\n    o = open\n': 'Cannot rebind a protected name: open',
            kernel + '    xs = [w for w in range(1)]\n    o = [w]\n': '',
            # A generator's frame reaches its globals and builtins; frame attributes are not on the list.
            generator + kernel + '    it = g()\n': 'Unsupported Python syntax: Yield',
            kernel + '    fr = A.gi_frame\n': 'Unsupported attribute: gi_frame',
            kernel + '    gl = A.f_globals\n': 'Unsupported attribute: f_globals',
            kernel + '    w = A.ptr_to([0]).func_globals\n': 'Unsupported attribute: func_globals',
            # Parser names and every builtin are protected, in every binding form.
            kernel + '    ir = 0\n': 'Cannot rebind a protected name: ir',
            kernel + '    for sum in range(2):\n        pass\n': 'Cannot rebind a protected name: sum',
        }
        for body, message in cases.items():
            with self.subTest(body=body):
                try:
                    self.contract.validate(HEADER + body)
                    found = []
                except ValueError as exc:
                    found = [m for m, _ in getattr(exc, 'violations', [(str(exc), None)])]
                if message:
                    self.assertIn(message, found)
                else:
                    self.assertEqual(found, [])
        # A name bound in a branch is still read inside it, and txl.kernel bodies are plain Python.
        self.contract.validate(HEADER + entry + '    if A == B:\n        w = A\n        m = w\n')
        self.contract.validate(HEADER + kernel + '    if A == B:\n        w = A\n    m = w\n')
        self.assertIn('Unsupported factory attribute: gi_frame', self.factory_violations(
            'def make(o):\n    w = o.gi_frame\n    @txl.kernel()\n    def k(A: T.handle):\n        pass\n'
            '    return k\n\n\ngemm = make(0)\n'))

    def test_kernel_constructors_take_functions_of_the_file(self):
        source = """def make(o):
    def k(A, B, C):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    k.__annotations__ = {"A": txl.Tensor((32,), "float32"), "B": txl.Tensor((32,), "float32"),
                         "C": txl.Tensor((32,), "float32")}
    return txl.kernel()(k)


gemm = make(0)
"""
        self.assertEqual(self.factory_violations(source), [])
        self.assertEqual(self.factory_violations(source.replace('txl.kernel()', 'txl.kernel(check_ir=True)')), [])
        refused = {
            'txl.kernel()(o.same_as)': 'Unsupported txl.kernel argument: o.same_as',
            'txl.kernel(check_ir=False)(k)': 'Unsupported txl.kernel option: check_ir=False',
            'txl.kernel(allowed_func_calls=("f",))(k)': "Unsupported txl.kernel option: allowed_func_calls=('f',)",
            'T.function(o)': 'Unsupported T.function argument: o',
        }
        for call, message in refused.items():
            with self.subTest(call=call):
                self.assertIn(message, self.factory_violations(source.replace('txl.kernel()(k)', call)))
        self.assertIn('Cannot rebind a function name: k',
                      self.factory_violations(source.replace('    return txl.kernel()(k)',
                                                             '    k = txl.kernel()(k)\n    return k')))
        self.assertIn('Cannot rebind an alias of T or txl: I',
                      self.factory_violations(source.replace('    return txl.kernel()(k)',
                                                             '    I = txl\n    I = o\n    return I.kernel()(k)')))

    def test_allowlist_has_no_escape(self):
        names = self.contract.DSL_NAMES
        for root in ('T', 'txl'):
            for name in ('call_extern', 'call_pure_extern', 'call_packed', 'call_cpacked', 'call_packed_lowered',
                         'call_cpacked_lowered', 'call_intrin', 'call_llvm_intrin', 'call_llvm_pure_intrin',
                         'call_ffi_kernel', 'call_kernel', 'Call', 'Op', 'make_node', 'pyfunc', 'setattr_',
                         'func_attr', 'evaluate', 'macro', 'jit', 'ir', 'external_kernel', 'entry', 'IRBuilder',
                         'cuda.printf', 'cuda.func_call', 'cuda.timer_init', 'cuda.iket_mark', 'cuda.layout'):
                self.assertNotIn(f'{root}.{name}', names)
        self.assertTrue(all(name.startswith(('T.', 'txl.')) and '_' != name.split('.')[1][:1] for name in names))


class LibrarySymbols(unittest.TestCase):
    def test_undefined_symbols_of_an_extension_module(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        import _ctypes
        spec = importlib.util.spec_from_file_location('factory_contract_symbols', BASE / 'factory_contract.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not str(getattr(_ctypes, '__file__', '')).endswith('.so'):
            self.skipTest('_ctypes is built in')
        symbols = module.undefined_symbols(_ctypes.__file__)
        self.assertIn('ffi_call', symbols)
        self.assertFalse(symbols & {'PyInit__ctypes'})  # defined, not imported
        with self.assertRaises(module.UnreadableLibrary):
            module.undefined_symbols(__file__)
        # A truncated or corrupted library is refused, never a parse crash in the trusted prepare step.
        library = Path(_ctypes.__file__).read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'candidate.so'
            for cut in (0, 16, 64, 1024, len(library) // 2, len(library) - 1):
                with self.subTest(cut=cut):
                    path.write_bytes(library[:cut])
                    try:
                        found = module.library_violations(path)
                    except Exception as exc:  # pragma: no cover - the failure being tested
                        self.fail(f'library_violations raised {exc!r}')
                    self.assertTrue(found == [] or found[0].startswith(('The compiled kernel library could not be read',
                                                                         'Unsupported host call')), found)
            # Section headers pointing past the end of the file.
            corrupt = bytearray(library)
            corrupt[0x28:0x30] = (len(library) + 4096).to_bytes(8, 'little')
            path.write_bytes(bytes(corrupt))
            self.assertEqual(module.library_violations(path),
                             ['The compiled kernel library could not be read to check its host calls'])
            self.assertEqual(module.library_violations(Path(directory) / 'missing.so'),
                             ['The compiled kernel library could not be read to check its host calls'])



class CompiledModuleChecks(unittest.TestCase):
    """factory_contract.module_violations on a stand-in of tvm.compile's result."""
    DEFAULT = {'arch': 'sm_100a', 'compiler': 'nvrtc', 'nvcc': ['--use_fast_math'], 'nvrtc': ['--use_fast_math'],
               'ptxas': ['-v']}

    def setUp(self):
        import json
        import types
        from unittest import mock
        backend = types.ModuleType('tvm_tirx.backend.cuda.backend_config')
        backend.resolve_backend_config = lambda config, target: dict(self.DEFAULT)
        stubs = {name: types.ModuleType(name) for name in ('tvm_tirx', 'tvm_tirx.backend', 'tvm_tirx.backend.cuda')}
        stubs['tvm_tirx.backend.cuda.backend_config'] = backend
        patcher = mock.patch.dict(sys.modules, stubs)
        patcher.start()
        self.addCleanup(patcher.stop)
        spec = importlib.util.spec_from_file_location('factory_contract_modules', BASE / 'factory_contract.py')
        self.contract = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.contract)
        self.json = json

    def executable(self, lookups, kernels, source, config=None):
        import types
        cuda = types.SimpleNamespace(
            kind='cuda', get_function=lambda name: lambda: (b'', 'cuda', kernels),
            inspect_source=lambda fmt='': self.json.dumps({'cuda': config or self.DEFAULT}) if fmt == 'backend_config' else source)
        ll = ''.join(f'@.tvm_func.{name} = internal global ptr null\n' for name in lookups)
        host = types.SimpleNamespace(inspect_source=lambda fmt: ll, imports=[cuda])
        return types.SimpleNamespace(mod=host)

    def test_own_kernels_come_from_the_module_function_table(self):
        source = '// __global__ void write(int x)\nextern "C" __global__ void __maxnreg__(255) k_kernel(float* A) {}'
        ok = self.executable(['k_kernel', 'runtime.cuTensorMapEncodeTiled'], ('k_kernel',), source)
        self.assertEqual(self.contract.module_violations(ok), [])
        # A name the CUDA text mentions but the module does not implement is not one of its kernels.
        refused = self.executable(['write'], ('k_kernel',), source)
        self.assertEqual(self.contract.module_violations(refused),
                         ['Unsupported host function call in the compiled kernel: write'])

    def test_compiler_arguments_must_be_the_defaults(self):
        self.assertEqual(self.contract.module_violations(self.executable(
            [], (), '', {**self.DEFAULT, 'compiler': 'nvcc', 'arch': 'sm_100f'})), [])
        self.assertEqual(self.contract.module_violations(self.executable(
            [], (), '', {**self.DEFAULT, 'nvcc': ['-Xcompiler', '-x']})),
            ['Unsupported CUDA backend_config: nvcc=["-Xcompiler", "-x"]'])


if __name__ == '__main__':
    unittest.main()
