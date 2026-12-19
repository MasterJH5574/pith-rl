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
                self.assertTrue(found and found[0].startswith(('Unsupported DSL name: ', 'Unsupported attribute: ',
                                                               'Unsupported use of ')),
                                found)

    def test_host_value_passthroughs_stay_refused(self):
        # meta_var returns its argument, T.let[f] calls f while tracing, and the parser strips constexpr
        # from T.constexpr(f)(...): each would hand kernel source a host callable (T.meta_var(open)(...)).
        for source in ('    f = T.meta_var(print)(1)\n', '    x: T.let[exit] = 0\n', '    T.constexpr(print)(1)\n'):
            with self.subTest(source=source):
                self.assertTrue(self.violations(source), source)

    def found(self, source, validate=None):
        try:
            (validate or self.validate)(HEADER + source)
        except ValueError as exc:
            return [message for message, _ in getattr(exc, 'violations', [(str(exc), None)])]
        return []

    def test_host_values_are_refused_by_narrow_deny_rules(self):
        # validate() only; nothing runs. The parser calls a callable annotation (x: exit = 0 called exit()),
        # Python calls a decorator, and a generator's frame reaches its globals.
        entry = '@T.function\ndef gemm(A: T.handle, B: T.handle, C: T.handle):\n'
        kernel = '@txl.kernel()\ndef gemm(A: T.handle, B: T.handle, C: T.handle):\n'
        refused = {
            kernel + '    x: exit = 0\n': 'Unsupported annotation: exit',
            kernel + '    x: print = 0\n': 'Unsupported annotation: print',
            kernel + '    def h(v) -> quit:\n        pass\n': 'Unsupported annotation: quit',
            kernel + '    def h(v: help):\n        pass\n': 'Unsupported annotation: help',
            kernel + '    x: A.same_as(B) = 0\n': 'Unsupported annotation: A.same_as(B)',
            kernel + '    w = [breakpoint]\n': 'Unsupported builtin name: breakpoint',
            kernel + '    f = getattr\n': 'Unsupported builtin name: getattr',
            kernel + '    t = type\n': 'Unsupported builtin name: type',
            'def g():\n    yield 0\n\n' + kernel + '    pass\n': 'Unsupported Python syntax: Yield',
            kernel + '    w = A.gi_frame\n': 'Unsupported introspection attribute: gi_frame',
            kernel + '    w = A.f_globals\n': 'Unsupported introspection attribute: f_globals',
            kernel + '    w = A.co_consts\n': 'Unsupported introspection attribute: co_consts',
            entry + '    m = tvm_tirx.libinfo\n': 'Unsupported name: tvm_tirx',
            entry + '    if A == B:\n        tirx = 0\n    m = script\n': 'Unsupported name: script',
            '@txl.kernel(check_ir=False)\ndef gemm(A: T.handle, B: T.handle, C: T.handle):\n    pass\n':
                'Unsupported txl.kernel option: check_ir=False',
            '@txl.kernel(allowed_func_calls=("f",))\ndef gemm(A: T.handle, B: T.handle, C: T.handle):\n    pass\n':
                "Unsupported txl.kernel option: allowed_func_calls=('f',)",
        }
        for body, message in refused.items():
            with self.subTest(body=body):
                self.assertIn(message, self.found(body, self.contract.validate))
        accepted = (kernel + '    x: T.int32 = 0\n    y: int = 0\n    s: "int32" = 0\n',
                    kernel + '    sum = 0\n    id = sum + 1\n    w = [abs(id), sorted]\n',
                    entry + '    tvm_tirx = 0\n    m = tvm_tirx\n',
                    '@txl.kernel(check_ir=True)\ndef gemm(A: T.handle, B: T.handle, C: T.handle):\n    pass\n',
                    'def h(n):\n    return T.Tensor((n,), "float32")\n\n' + kernel + '    x: h(4) = 0\n')
        for body in accepted:
            with self.subTest(body=body):
                found = self.found(body, self.contract.validate)
                self.assertFalse([m for m in found if m.startswith(('Unsupported annotation', 'Unsupported builtin',
                                                                   'Unsupported name', 'Unsupported txl'))], found)
        factory = """def make(o):
    def k(A, B, C):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    k.__annotations__ = {"A": txl.Tensor((32,), "float32"), "B": txl.Tensor((32,), "float32"),
                         "C": txl.Tensor((32,), "float32")}
    return txl.kernel()(k)


gemm = make(0)
"""
        self.assertEqual(self.found(factory), [])
        self.assertIn('Unsupported annotation: exit', self.found(factory.replace('"A": txl.Tensor((32,), "float32")',
                                                                                 '"A": exit')))
        decorated = factory.replace('    def k(A, B, C):', '    @print\n    def k(A, B, C):')
        self.assertIn('Unsupported decorator: print', self.found(decorated))
        self.assertIn('Unsupported decorator: o.same_as()', self.found(decorated.replace('@print', '@o.same_as()')))

    def test_audited_names_and_narrowed_forms(self):
        # Names recorded episodes used that gate3 refused, now accepted; and the forms accepted only narrowed.
        entry = '@T.function\ndef gemm(A: T.handle, B: T.handle, C: T.handle):\n'
        kernel = '@txl.kernel()\ndef gemm(A: T.handle, B: T.handle, C: T.handle):\n'
        accepted = (
            kernel + '    w = A.astype("int32")\n    e = A.equal(B)\n    s = A.same_as(B)\n',
            kernel + '    xs = [A]\n    xs.append(B)\n    ys = [i for i in range(2)]\n    ys.extend(xs)\n',
            kernel + '    for i, (a, b) in enumerate(zip([A], [B])):\n        w = abs(sum([1, 2])) + round(1.5)\n'
                     '    q, r = divmod(7, 2)\n    w = any([A]) or all([B])\n    w = list(reversed([A]))\n'.replace(
                         'list(reversed', '(reversed'),
            kernel + '    txl.cuda.iket.mark(0)\n    T.cuda.iket.range_push(0)\n    w = T.cuda.ThreadScope\n',
            kernel + '    w = T.gpu_dp4a(A, B, C)\n    T.evaluate(0)\n    w = T.meta_var(A)\n',
            kernel + '    w = T.constexpr(4)\n    T.gpu_storage_sync("shared")\n    x: T.let[T.int32] = 0\n    y: T.let = 0\n',
            'def h(n: T.constexpr):\n    return n\n\n' + kernel + '    pass\n',
            # Rebinding the parser's names stays accepted (only their unbound reads in a T.function are refused).
            kernel + '    ir = 1\n    Tx = ir + 1\n',
            entry + '    Tx = 128\n    w = Tx\n',
        )
        for body in accepted:
            with self.subTest(body=body):
                self.assertEqual(self.found(body, self.contract.validate), [])
        refused = {
            kernel + '    ys = (A,)\n    ys.append(B)\n': 'Unsupported authoring call: ys.append',
            kernel + '    xs = [A]\n    xs = A\n    xs.append(B)\n': 'Unsupported authoring call: xs.append',
            kernel + '    w = T.meta_var(A)(B)\n': 'Unsupported use of T.meta_var: only T.meta_var(x), not called',
            kernel + '    w = T.meta_var\n': 'Unsupported use of T.meta_var: only T.meta_var(x), not called',
            kernel + '    w = T.meta_var(A, B)\n': 'Unsupported use of T.meta_var: only T.meta_var(x), not called',
            kernel + '    w = T.constexpr(A)(B)\n':
                'Unsupported use of T.constexpr: only T.constexpr(x), not called, or a parameter annotation',
            kernel + '    w = txl.constexpr\n':
                'Unsupported use of txl.constexpr: only txl.constexpr(x), not called, or a parameter annotation',
            kernel + '    x: T.let[A.same_as] = 0\n': 'Unsupported use of T.let: only as an annotation, T.let or T.let[<DSL type>]',
            kernel + '    w = T.let\n': 'Unsupported use of T.let: only as an annotation, T.let or T.let[<DSL type>]',
            kernel + '    T.gpu_storage_sync(A)\n':
                'Unsupported use of T.gpu_storage_sync: only T.gpu_storage_sync("shared") or T.gpu_storage_sync("warp")',
            kernel + '    w = T.cuda.iket.official_event\n': 'Unsupported DSL name: T.cuda.iket.official_event',
            kernel + '    w = T.cuda.cta_sync()(A)\n': 'Unsupported authoring call: T.cuda.cta_sync()',
        }
        for body, message in refused.items():
            with self.subTest(body=body):
                self.assertIn(message, self.found(body, self.contract.validate))

    def test_launch_config_takes_the_listed_fields_only(self):
        launch = ('grid=1, block=32, cluster=(1, 1, 1), preferred_cluster=(1, 1, 1), dynamic_smem_bytes=0, '
                  'programmatic_stream_serialization=False')
        source = KERNEL.format(body='', config='').replace('grid=1, block=32', launch)
        self.assertEqual(self.found(source[len(HEADER):]), [])
        for extra in ('stream=0', 'cooperative=True', 'priority=1', 'access_policy_window=None'):
            with self.subTest(extra=extra):
                self.assertIn('Unsupported LaunchConfig argument: ' + extra,
                              self.found(source[len(HEADER):].replace(launch, launch + ', ' + extra)))
        self.assertIn('Unsupported LaunchConfig argument: 1',
                      self.found(source[len(HEADER):].replace('LaunchConfig(grid', 'LaunchConfig(1, grid')))

    def test_allowlist_has_no_escape(self):
        names = self.contract.DSL_NAMES
        for root in ('T', 'txl'):
            for name in ('call_extern', 'call_pure_extern', 'call_packed', 'call_cpacked', 'call_packed_lowered',
                         'call_cpacked_lowered', 'call_intrin', 'call_llvm_intrin', 'call_llvm_pure_intrin',
                         'call_ffi_kernel', 'call_kernel', 'Call', 'Op', 'make_node', 'pyfunc', 'setattr_',
                         'func_attr', 'macro', 'jit', 'ir', 'external_kernel', 'entry', 'IRBuilder',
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
