"""The source contract's DSL-name allowlist (exploration_contract.DSL_NAMES) and the compiled-library
symbol reader (factory_contract.undefined_symbols). Pure ast and ELF parsing: no TVM."""
import importlib.util
from pathlib import Path
import sys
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
        with self.assertRaises(RuntimeError):
            module.undefined_symbols(__file__)


if __name__ == '__main__':
    unittest.main()
