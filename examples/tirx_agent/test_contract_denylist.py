"""The source contract's deny rules (exploration_contract.deny_violations), the evidence that each plain-Python
route is reachable from a candidate imported as the prepare step imports it (RouteReachability: it resolves names,
it uses nothing it reaches), the pinned host leaves (HOST_LEAVES, checked against the libraries where they are
installed), and the compiled-library checks (factory_contract.undefined_symbols, module_violations,
library_violations)."""
import importlib.util
from pathlib import Path
import math
import os
import py_compile
import sys
import tempfile
import types
import unittest
import warnings
from unittest import mock

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'

HEADER = 'from tvm_tirx.script import tirx as T\nimport tirx_kernels.tirx_lite as txl\n\n'
KERNEL = HEADER + '''@txl.kernel()
def gemm(A: txl.Tensor((32,), "float32"), B: txl.Tensor((32,), "float32"), C: txl.Tensor((32,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32{config}))
    t = txl.thread_id()
{body}    txl.cuda.cta_sync()
'''
FUNCTION = HEADER + '''@T.function
def gemm(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32"), C: T.Tensor((32,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
{body}    T.cuda.cta_sync()
'''
FACTORY = HEADER + '''def make():
    def k(A, B, C):
        txl.call_packed("runtime.cuTensorMapEncodeTiled", 0)
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
{body}    k.__annotations__ = {{"A": txl.Tensor((32,), "float32"), "B": txl.Tensor((32,), "float32"),
                         "C": txl.Tensor((32,), "float32")}}
    return txl.kernel()(k)


gemm = make()
'''


class DenyRules(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        for name in ('factory_contract', 'exploration_contract'):
            spec = importlib.util.spec_from_file_location(name, BASE / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            self.addCleanup(sys.modules.pop, name, None)
        self.validate = sys.modules['factory_contract'].validate

    def found(self, source):
        try:
            self.validate(source, entry='gemm', parameters=('A', 'B', 'C'))
        except ValueError as exc:
            return [message for message, _ in getattr(exc, 'violations', [(str(exc), None)])]
        return []

    def test_annotations_are_set_whole_or_by_entry(self):
        def factory(lines):
            return FACTORY.format(body='').replace('    return txl.kernel()(k)', lines + '    return txl.kernel()(k)')
        self.assertEqual(self.found(factory('    k.__annotations__["A"] = txl.Tensor((32,), "float32")\n')), [])
        self.assertEqual(self.found(factory('    for name in ("A", "B"):\n'
                                            '        k.__annotations__[name] = txl.Tensor((32,), "float32")\n')), [])
        for line in ('x = k.__annotations__', 'x = k.__annotations__["A"]', 'k.__annotations__["A"][0] = 1',
                     'k.__annotations__.update({})', 'del k.__annotations__["A"]', 'k.__annotations__["A"] += 1',
                     'v = []\n    v.__annotations__["A"] = 1',  # not a function the source defines
                     'txl.__annotations__["A"] = 1', 'k.__globals__["A"] = 1', 'k.__dict__["A"] = 1',
                     'k.__annotations__[k.__globals__] = 1', 'k.__annotations__["A"] = k.__globals__'):
            with self.subTest(line=line):
                self.assertTrue(self.found(factory(f'    {line}\n')))

    def test_ordinary_kernels_pass(self):
        body = ('    v = txl.local_scalar("float32", T.exp2(T.float32(0)))\n'
                '    txl.ptx.ld.global_.f32(v, A.ptr_to([t]))\n'
                '    I = T\n    w = I.float32\n    cuda = txl.cuda\n')
        self.assertEqual(self.found(KERNEL.format(body=body, config='')), [])
        self.assertEqual(self.found(KERNEL.format(body='', config=', cluster=(1, 1, 1), dynamic_smem_bytes=0')), [])
        self.assertEqual(self.found(FUNCTION.format(body='    tvm_tirx = 0\n    w = tvm_tirx\n')), [])
        self.assertEqual(self.found(FACTORY.format(body='')), [])
        # Ordinary Python the earlier allowlists refused: any call or method, a local alias of an instruction,
        # lambda, class, while, try, del, set/dict comprehensions, generator expressions, module-level code.
        body = ('    aft = []\n    aft.append(t)\n    ld = txl.ptx.ldmatrix\n    f = lambda x: x + 1\n'
                '    class Box:\n        pass\n    while False:\n        pass\n    try:\n        pass\n'
                '    except Exception:\n        pass\n    s = {i for i in range(2)}\n    d = {i: i for i in range(2)}\n'
                '    g = sum(i for i in range(2))\n    del s\n    w = t.astype("int32")\n    C[0] = t\n')
        self.assertEqual(self.found(KERNEL.replace('\n\n@txl', '\nX = float(2)\nif X > 1:\n    X = 1\n\n@txl', 1)
                                    .format(body=body, config='')), [])
        # A local or parameter named like a builtin (input), T.let types, library modules by their paths or as
        # values, generators and coroutines, rebinding an import, calling a DSL call's result, kernel options and
        # launch fields: ordinary Python or DSL that reaches no route.
        let = ('    x: T.let[DT] = 0\n    y: T.let[A.dtype] = 0\n    z: T.let[T.int32] = 0\n    w: T.let["int32"] = 0\n')
        ordinary = ('    def h(input):\n        return input\n' + let
                    + '    st = txl.ring.RingState\n    sc = txl.scheduler.ClusterPersistentScheduler2D\n'
                    '    ad = T.op.address_of\n    m = [T, txl.smem]\n    g = (i for i in range(2))\n'
                    '    w = T.meta_var(t)\n    stream = None\n    w = T.macro\n'
                    '    txl.ptx.atom.sys.global_.add.u32(C, t)\n    txl.ptx.fence.sc.sys()\n    w = math.pi\n')
        head = ('from __future__ import annotations\nimport math\n' + KERNEL).replace(
            '\n\n@txl', '\nDT = "float32"\n\n\nasync def co():\n    return 0\n\n\ndef gen():\n    yield 0\n\n\n'
            'class Box:\n    def __init__(self, n):\n        self._n = n\n        self._buf = [n]\n\n\ndef fill(A, v):\n    A[0] = v\n\n@txl', 1)
        source = head.replace('@txl.kernel()', '@txl.kernel(check_ir=False)').format(body=ordinary, config=', cooperative=True')
        self.assertEqual(self.found(source), [])

    def test_parameters_go_by_position(self):
        """The evaluator zips the buffers with the parameters, so other names pass in both forms; another count, a
        default, a star or keyword-only parameter, and a task name in another position do not."""
        head = 'def gemm(A: txl.Tensor((32,), "float32"), B: txl.Tensor((32,), "float32"), C: txl.Tensor((32,), "float32")):'

        def names(*new):
            signature = ', '.join(f'{name}: txl.Tensor((32,), "float32")' for name in new)
            return KERNEL.format(body='', config='').replace(head, f'def gemm({signature}):')
        for new in ('abc', ('x', 'y', 'out'), ('A', 'weights', 'C')):
            self.assertEqual(self.found(names(*new)), [], new)
        refusal = "Expected exactly 3 parameters in the order ('A', 'B', 'C') without defaults"
        for new in ('BAC', ('x', 'A', 'C'), ('C', 'y', 'z')):
            self.assertEqual(self.found(names(*new)), [refusal], new)
        for signature in ('a, b', 'a, b, c, d', 'a, b, c=1', '*a', 'a, b, *c', 'a, b, *, c', 'a, b, c, **d', 'a, b, c, /'):
            with self.subTest(signature=signature):
                self.assertEqual(self.found(KERNEL.format(body='', config='').replace(head, f'def gemm({signature}):')),
                                 [refusal])
        self.assertEqual(self.found(FACTORY.format(body='').replace('def k(A, B, C)', 'def k(a, b, c)')
                                    .replace('{"A"', '{"a"').replace('"B"', '"b"').replace('"C"', '"c"')), [])

    def test_the_input_write_rule_uses_the_kernels_own_names(self):
        source = KERNEL.format(body='    x[0] = t\n    y[0] = t\n    out[0] = t\n', config='')
        for old, new in (('A: txl', 'x: txl'), ('B: txl', 'y: txl'), ('C: txl', 'out: txl')):
            source = source.replace(old, new)
        self.assertEqual(self.found(source), ['Cannot write an input: x', 'Cannot write an input: y'])
        # A local that has a task's name is not an input.
        self.assertEqual(self.found(source.replace('x[0] = t', 'A = [0]\n    A[0] = t').replace('    y[0] = t\n', '')), [])

    def test_a_test_kernel_skips_only_the_entry_and_parameter_rules(self):
        """parameters None (harness_check.py --entry)."""
        def found(source, entry='probe'):
            try:
                self.validate(source, entry=entry, parameters=None)
            except ValueError as exc:
                return [message for message, _ in getattr(exc, 'violations', [(str(exc), None)])]
            return []
        probe = lambda body, config='': HEADER + (  # noqa: E731
            '@txl.kernel()\ndef probe(x: txl.Tensor((32,), "float32"), o: txl.Tensor((32,), "float32")):\n'
            f'    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32{config}))\n{body}')
        self.assertEqual(found(probe('')), [])
        self.assertEqual(found(probe('    x[0] = 1\n')), [])  # which parameter is an input is not known
        self.assertEqual(found(FACTORY.format(body='').replace('gemm = make', 'probe = make')), [])
        for source, message in ((probe('    w = eval\n'), 'Denied builtin: eval'),
                                (probe('    w = T.Call\n'), 'Denied name: Call'),
                                (probe('    w = txl.entry.sys\n'), 'Denied host route: sys'),
                                (probe('    w = x._data\n'), 'Unsupported attribute: _data'),
                                (probe('    txl.max = 0\n'), 'Cannot assign an attribute of an import: txl.max'),
                                (probe('', ', stream=0'), 'Denied launch stream: stream=0'),
                                (probe('').replace('@txl.kernel()\n', ''), 'Use @T.function or @txl.kernel'),
                                ('import os\n' + probe(''), 'Imports must be module-level and allowlisted')):
            with self.subTest(message=message):
                self.assertEqual(found(source), [message])
        self.assertEqual(found(probe(''), entry='other'), ['Export other = native_factory(...)'])

    def test_each_route_is_refused(self):
        kernel = lambda body: KERNEL.format(body=body, config='')
        cases = {
            # host calls, extern calls and host channels
            kernel('    T.call_pure_extern("int32", "getpid")\n'): 'Denied name: call_pure_extern',
            kernel('    w = txl.call_cpacked_lowered\n'): 'Denied name: call_cpacked_lowered',
            kernel('    w = T.call_packed_lowered\n'): 'Denied name: call_packed_lowered',
            kernel('    w = T.Call\n'): 'Denied name: Call',
            kernel('    w = T.Op\n'): 'Denied name: Op',
            kernel('    w = txl.cuda.func_call\n'): 'Denied name: func_call',
            kernel('    w = txl.cuda.printf\n'): 'Denied name: printf',
            kernel('    w = T.external_kernel\n'): 'Denied name: external_kernel',
            kernel('    @T.macro\n    def m():\n        return tvm\n'): 'Denied parser name: tvm',
            kernel('    w = txl.ptx.sys\n'): 'Denied host route: sys',
            kernel('    w = A._data\n'): 'Unsupported attribute: _data',
            'class Box:\n    def get(self, other):\n        return other._x\n\n' + kernel(''): 'Unsupported attribute: _x',
            'class A:\n    def m(self):\n        return self._sys\n\n' + kernel('    w = A.m(T)\n'): 'Unsupported attribute: _sys',
            'class A:\n    @staticmethod\n    def f(x):\n        return x._importlib\n\n' + kernel(''): 'Unsupported attribute: _importlib',
            # host routes the libraries hold, through any path or a module carried as a value
            kernel('    w = txl.entry.sys\n'): 'Denied host route: sys',
            kernel('    m = [T.ir]\n    w = m[0].tvm_tirx\n'): 'Denied host route: tvm_tirx',
            kernel('    w = T.op.os\n'): 'Denied host route: os',
            kernel('    w = A.get_global_func\n'): 'Denied host route: get_global_func',
            FUNCTION.format(body='    m = tvm_tirx.ir\n'): 'Denied parser name: tvm_tirx',
            # builtins, frames and code
            kernel('    x: exit = 0\n'): 'Denied builtin: exit',
            kernel('    w = [getattr, open]\n'): 'Denied builtin: getattr',
            kernel('    w = help\n'): 'Denied builtin: help',
            kernel('    w = (i for i in range(2)).gi_frame\n'): 'Denied introspection attribute: gi_frame',
            kernel('    w = A.cr_code\n'): 'Denied introspection attribute: cr_code',
            # exceptions that escape the prepare step's `except Exception`
            kernel('    raise SystemExit(0)\n'): 'Denied exception: SystemExit',
            kernel('    class E(BaseException):\n        pass\n'): 'Denied exception: BaseException',
            # monkeypatching a library, writing an input
            kernel('    txl.cuda.cta_sync = t\n'): 'Cannot assign an attribute of an import: txl.cuda.cta_sync',
            kernel('    r = txl.ring\n    r.RingState = t\n'): 'Cannot assign an attribute of an import: r.RingState',
            kernel('    A[0] = t\n'): 'Cannot write an input: A',
            # an attribute read that is not an ast.Attribute; the first parameter before a /
            kernel('    match t:\n        case int(real=w):\n            pass\n'): 'Denied class pattern: int(real=w)',
            'class Box:\n    def get(self, /, other):\n        return other._x\n\n' + kernel(''): 'Unsupported attribute: _x',
            # the launch stream
            KERNEL.format(body='', config=', stream=0'): 'Denied launch stream: stream=0',
            KERNEL.format(body='', config=', **{"stream": 0}'): "Denied launch stream: **{'stream': 0}",
        }
        for source, message in cases.items():
            with self.subTest(message=message):
                self.assertIn(message, self.found(source))
        # The factory's literal tensor-map encode stays the one accepted call_packed.
        self.assertIn('Only native tensor-map host encoding is allowed',
                      self.found(FACTORY.format(body='').replace('"runtime.cuTensorMapEncodeTiled"', '"getpid"')))


class LibraryCodeUnchanged(unittest.TestCase):
    """load_kernel refuses a source that replaces library code (factory_contract.replaced_code), and nothing else."""

    HEAD = 'import math\n\n\ndef make():\n    def k(A, B, C):\n        pass\n    return k\n\n\n'
    CLASS = ('class Box:\n    count = 0\n\n    def __init__(self, n):\n        self.n, self._m = n, 0\n\n'
             '    def add(self, by):\n        self.n += by\n        for self.last in range(3):\n            pass\n'
             '        return self\n\n\n')

    setUp = DenyRules.setUp

    def load(self, body):
        contract = sys.modules['factory_contract']
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'kernel.py'
            path.write_text(self.HEAD + self.CLASS + body + '\ngemm = make()\n')
            self.addCleanup(sys.modules.pop, 'candidate', None)
            contract.load_kernel(str(path))
            return sys.modules['candidate']

    def test_own_objects_are_assigned_as_in_plain_python(self):
        module = self.load('box = Box(2).add(3)\nother = Box(1)\nother.n = box.n + 1\nother.tag = "x"\nBox.count += 1\n'
                           'make.note = 1\nholder = [Box(0)]\nholder[0].n -= 4\ndel other.tag\n')
        self.assertEqual((module.box.n, module.box.last, module.other.n, module.Box.count, module.make.note,
                          module.holder[0].n, hasattr(module.other, 'tag')), (5, 2, 6, 1, 1, -4, False))

    def test_a_rewritten_kernel_does_not_run_its_old_bytecode(self):
        """Python takes cached bytecode for a source of the same size and whole-second mtime."""
        contract = sys.modules['factory_contract']
        self.addCleanup(sys.modules.pop, 'candidate', None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'kernel.py'
            for column in (2, 8):
                path.write_text(self.HEAD + f'COLUMN = {column}\ngemm = make()\n')
                os.utime(path, (1_000_000_000, 1_000_000_000))
                if column == 2:
                    py_compile.compile(str(path), doraise=True)
                contract.load_kernel(str(path))
                self.assertEqual(sys.modules['candidate'].COLUMN, column)
                self.assertEqual(sys.modules['candidate'].make.__code__.co_filename, str(path))

    def test_what_a_library_patches_when_first_imported_is_not_the_kernels(self):
        """tvm_tirx sets sys.excepthook on import, and the CPU checks load the kernel before anything imports it."""
        stub = 'import sys\nbefore = sys.excepthook\nsys.excepthook = lambda *error: before(*error)\n'
        source = 'import tirx_kernels.tirx_lite as txl\n' + self.HEAD + 'gemm = make()\n'
        with (tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules),
              mock.patch('sys.excepthook', sys.excepthook), mock.patch.object(sys, 'path', [tmp, *sys.path])):
            for name in [n for n in sys.modules if n.split('.')[0] == 'tirx_kernels']:
                del sys.modules[name]
            package = Path(tmp) / 'tirx_kernels'
            package.mkdir()
            (package / '__init__.py').write_text('')
            (package / 'tirx_lite.py').write_text(stub)
            path = Path(tmp) / 'kernel.py'
            path.write_text(source)
            self.assertEqual(sys.modules['factory_contract'].load_kernel(str(path)).__name__, 'k')
            path.write_text(source + 'holder = [txl]\nholder[0].before = make\n')
            with self.assertRaisesRegex(ValueError, 'replaced library code: tirx_kernels.tirx_lite.before'):
                sys.modules['factory_contract'].load_kernel(str(path))

    def test_reading_the_libraries_prints_no_library_warning(self):
        """torch.distributed.reduce_op warns on any attribute read, __class__ included; on the checks' stderr, that
        breaks a reader of their JSON under 2>&1."""
        class Deprecated:
            def __getattribute__(self, name):
                warnings.warn('deprecated', FutureWarning)
                return object.__getattribute__(self, name)
        library = types.ModuleType('library')
        library.reduce_op = Deprecated()
        with mock.patch.dict(sys.modules, library=library), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.load('')
        self.assertEqual([str(w.message) for w in caught], [])

    def test_replaced_code_is_refused_however_it_is_reached(self):
        library = types.ModuleType('library')
        exec('class Buffer:\n    def size(self):\n        return 1\n    @property\n    def shape(self):\n        return 2\n'
             '    @classmethod\n    def make(cls):\n        return cls()\n    @staticmethod\n    def unit():\n        return 1\n\n\n'
             'def check():\n    return 1\n\n\nready = False\nbuffer = Buffer()\n', library.__dict__)
        library.part = types.ModuleType('part')
        original = [(owner, dict(vars(owner))) for owner in (library, library.Buffer)]
        # math.held stands for any library object that leads to another module.
        with mock.patch.dict(sys.modules, library=library), mock.patch.object(math, 'held', [library], create=True):
            for body in ('m = math.held[0]\nm.check = make\n', 'def f(m):\n    m.check = make\n\n\nf(math.held[0])\n',
                         'm = math.held[0]\ndel m.check\n', 'm = math.held[0]\nm.Buffer = Box\n',
                         'for m in math.held:\n    m.Buffer.size = make\n', 'm = math.held[0]\nm.Buffer.shape = 1\n',
                         'm = math.held[0]\nm.Buffer.make = 1\n', 'm = math.held[0]\nm.Buffer.unit = 1\n',
                         'm = math.held[0]\nm.part = 1\n'):
                with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'replaced library code: library|Buffer'):
                    self.load(body)
                for owner, before in original:
                    for name, value in before.items():
                        if vars(owner).get(name) is not value:
                            setattr(owner, name, value)
            # Not code: a field of a library object the kernel uses, and a value (TIRx sets its own _initialized
            # flag while it loads a kernel).
            self.load('m = math.held[0]\nm.buffer.leader = True\nm.ready = True\n')


class RouteReachability(unittest.TestCase):
    """Evidence for the deny rules that are plain Python: a module loaded as factory_contract.load_kernel loads
    the candidate (spec_from_file_location + exec_module, factory_contract.py:76-79, in the prepare step,
    task_worker.py:233) resolves each denied name or attribute to what the rule names. Reachability only:
    nothing here uses what it reaches."""

    SOURCE = '''import builtins
NAMES = {}
for _name in ("eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr", "globals",
              "locals", "vars", "exit", "quit", "help"):
    NAMES[_name] = builtins.__dict__.get(_name)
RESOLVED = dict(eval=eval, exec=exec, compile=compile, open=open, getattr=getattr, setattr=setattr,
                delattr=delattr, globals=globals, locals=locals, vars=vars, exit=exit, quit=quit, help=help)
RESOLVED["__import__"] = __import__
MODULE_LOCALS = locals()


def helper():
    return 0


GEN = (i for i in ())


async def coroutine():
    return 0


async def agen():
    yield 0
'''

    def load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'candidate.py'
            path.write_text(self.SOURCE)
            spec = importlib.util.spec_from_file_location('candidate_reachability', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

    def test_denied_builtins_are_the_builtins_in_the_loaded_candidate(self):
        module = self.load()
        for name, value in module.RESOLVED.items():
            with self.subTest(name=name):
                self.assertIsNotNone(module.NAMES[name], f'{name} is not a builtin here')
                self.assertIs(value, module.NAMES[name])
        # globals/locals/vars hand back a namespace holding the full builtins under '__builtins__'.
        self.assertIn('__builtins__', module.MODULE_LOCALS)
        self.assertIn('__builtins__', vars(module))

    def test_dunder_attributes_reach_the_globals(self):
        module = self.load()
        self.assertIs(module.helper.__globals__, vars(module))
        self.assertIn('__builtins__', module.helper.__globals__)

    def test_generator_and_coroutine_internals_reach_frames_and_code(self):
        module = self.load()
        coroutine, agen = module.coroutine(), module.agen()
        try:
            for obj, frame, code in ((module.GEN, 'gi_frame', 'gi_code'), (coroutine, 'cr_frame', 'cr_code'),
                                     (agen, 'ag_frame', 'ag_code')):
                with self.subTest(attribute=frame):
                    self.assertIs(getattr(obj, frame).f_globals, vars(module))
                    self.assertTrue(hasattr(getattr(obj, code), 'replace'))
        finally:
            coroutine.close()

    def test_exit_exceptions_pass_an_except_exception(self):
        import builtins
        for name in ('SystemExit', 'KeyboardInterrupt', 'GeneratorExit', 'BaseException', 'BaseExceptionGroup'):
            with self.subTest(name=name):
                self.assertFalse(issubclass(getattr(builtins, name), Exception))


class PinnedHostLeaves(unittest.TestCase):
    def test_host_leaves_are_the_generated_ones(self):
        """exploration_contract.HOST_LEAVES is what rl/host_leaves.py finds in the installed libraries."""
        try:
            import tvm_tirx  # noqa: F401
            import tirx_kernels  # noqa: F401
        except ImportError:
            self.skipTest('the DSL libraries are not installed here (the image runs this)')
        sys.path.insert(0, str(BASE))
        sys.path.insert(0, str(BASE / 'rl'))
        self.addCleanup(sys.path.remove, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE / 'rl'))
        import exploration_contract
        import host_leaves
        graph = host_leaves.graph()
        self.assertEqual(set(host_leaves.leaves(graph)), set(exploration_contract.HOST_LEAVES))
        self.assertEqual(set(host_leaves.private_leaves(graph)), set(exploration_contract.PRIVATE_ROUTES))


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
