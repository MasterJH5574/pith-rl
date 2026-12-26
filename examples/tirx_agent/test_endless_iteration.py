"""endless_iteration.py: an iteration over a TIRx value ends with harness_check.py's text, in run_kernel.py and in a plain import."""
import importlib
import json
import operator
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from . import enroot_worker, gpu_run, run_tool, test_harness_messages as harness_messages

BASE = run_tool.BASE
# A stand-in for tvm_tirx: a value has items, but no length and no iterator.
EXPR = '''class Expr:
    """A value."""
    def __getitem__(self, index):
        if isinstance(index, slice):
            return Expr()
        return index


class Tuple(Expr):
    def __getitem__(self, index):
        if index >= 3:
            raise IndexError
        return index

    def __len__(self):
        return 3
'''
SAID = ('is a TIRx value, which Python cannot iterate over or unpack{how}: it has no length that Python can see, so the iteration '
        'never ends.')


class EndlessIterationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ('tvm_tirx', 'tvm_tirx/ir'):
            (self.root / name).mkdir()
            (self.root / name / '__init__.py').write_text('')
        (self.root / 'tvm_tirx/ir/expr.py').write_text(EXPR)
        (self.root / 'site').mkdir()
        (self.root / 'site/sitecustomize.py').write_bytes(run_tool.tool_files()['python/sitecustomize.py'].read_bytes())

    def python(self, code, *args, guarded=True):
        (self.root / 'probe.py').write_text('from tvm_tirx.ir.expr import Expr, Tuple\n' + code)
        path = f'{self.root}{os.pathsep}{self.root / "site"}' if guarded else str(self.root)
        return subprocess.run([sys.executable, *(args or ('-c', 'import probe'))], cwd=self.root, capture_output=True, text=True,
                              timeout=60, env={**os.environ, 'PYTHONPATH': path})

    def ends(self, code, line, text, name, how='', elements=''):
        done = self.python(code)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertEqual(done.stderr.splitlines()[-1],
                         f'TypeError: line {line}: `{text}`: `{name}` ' + SAID.format(name=name, how=how) + elements)

    def test_a_plain_import_ends_at_the_iteration_and_names_it(self):
        self.ends('regs = Expr()\nfor r in regs:\n    pass\n', 3, 'for r in regs:', 'regs')
        self.ends('regs = Expr()\nprint(*regs)\n', 3, 'print(*regs)', 'regs', ' (`*regs`)')
        self.ends('def k(regs):\n    return [r for r in regs]\nk(Expr())\n', 3, 'return [r for r in regs]', 'regs')
        self.ends('regs = Expr()\nx = list(regs)\n', 3, 'x = list(regs)', 'regs')
        self.ends('regs = Expr()\nprint(\n    1,\n    *regs)\n', 5, '*regs)', 'regs', ' (`*regs`)')
        self.ends('acc = Expr()\nfor r in acc[0:4]:\n    pass\n', 3, 'for r in acc[0:4]:', 'acc[0:4]')

    def test_a_buffer_of_known_size_ends_soon_after_its_last_item(self):
        head = 'import types\nregs = Expr()\nregs.ty = types.SimpleNamespace(shape=[8])\nread = 0\n'
        done = self.python(head + 'try:\n    for r in regs:\n        read += 1\nexcept TypeError:\n    print(read)\n')
        self.assertEqual(done.stdout, f'{8 + self.module().PAST_EXTENT}\n', done.stderr)
        # What ends by itself is unchanged: zip that reads one item past the end, and an index the source writes.
        done = self.python(head + 'assert len(list(zip(regs, range(8)))) == 8\nfor i in range(5000):\n    regs[i]\nprint("ok")\n')
        self.assertEqual(done.stdout, 'ok\n', done.stderr)

    def test_an_element_is_named_with_an_index_for_each_dimension(self):
        for shape, text in ('[4]', ' An index names one element: regs[0], regs[1], ...'), (
                '[4, 2]', ' One index for each of its 2 dimensions names one element: regs[0, 0], ...'), (
                '[4, 2, 8]', ' One index for each of its 3 dimensions names one element: regs[0, 0, 0], ...'):
            self.ends(f'import types\nregs = Expr()\nregs.ty = types.SimpleNamespace(shape={shape})\nprint(*regs)\n', 5,
                      'print(*regs)', 'regs', ' (`*regs`)', text)

    def test_harness_check_gives_the_same_text(self):
        source = (BASE / 'harness_check.py').read_text()
        self.assertIn('endless_iteration.said(', source)
        self.assertNotIn('the iteration never ends', source)

    def test_everything_that_ends_is_unchanged(self):
        code = ('a, b = Expr(), Expr()\n'
                'assert len(list(zip(range(9), a, b))) == 9\n'
                'for i in range(70000):\n    assert a[i] == i\n'          # an index the source writes
                'for r in a:\n    if r == 60000:\n        break\n'
                'assert list(Tuple()) == [0, 1, 2] and a[70000] == 70000 and a[-1] == -1\n'
                'try:\n    x, y = a\nexcept ValueError as error:\n    assert "too many values" in str(error)\n'
                'assert Expr.__getitem__.__doc__ is None\nprint("done")\n')
        for guarded in (True, False):
            done = self.python(code, guarded=guarded)
            self.assertEqual((done.returncode, done.stdout), (0, 'done\n'), done.stderr)

    def module(self):
        spec = importlib.util.spec_from_file_location('endless_iteration', BASE / 'endless_iteration.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_other_imports_and_the_value_are_left_alone(self):
        done = self.python('import sys, json\nassert not any(getattr(f, "endless_iteration", 0) for f in sys.meta_path)\n'
                           'assert not hasattr(Expr, "__iter__") and not hasattr(Expr, "__len__")\nprint("ok")\n')
        self.assertEqual(done.stdout, 'ok\n', done.stderr)
        done = self.python('', '-c', 'import json, sys; print(sum(getattr(f, "endless_iteration", 0) for f in sys.meta_path))')
        self.assertEqual(done.stdout, '1\n', done.stderr)
        guard = self.module()
        kind = type('Value', (), {'__getitem__': lambda self, index: index})
        guard.guard(kind, limit=100)
        self.assertEqual(operator.getitem(kind(), 5000), 5000)
        with self.assertRaises(TypeError):
            list(kind())

    def test_run_kernel_and_every_command_have_it(self):
        text = (BASE / 'run_kernel.py').read_text()
        self.assertIn('tools.install()', text[text.index('def load(path'):text.index('def syntax_place')])
        self.assertEqual(gpu_run.TRUSTED['endless_iteration.py'], BASE / 'endless_iteration.py')
        remote = (BASE / 'remote_runner.py').read_text()
        self.assertIn("'endless_iteration.py'", remote[remote.index('\nTRUSTED = '):remote.index('\nTASK_CASE = ')])
        self.assertEqual(enroot_worker.COMMAND_PYTHON, f'{run_tool.DIRECTORY}/python')
        # The model's own checks and the CPU gate install it in the load itself.
        check = (BASE / 'harness_check.py').read_text()
        self.assertIn('endless_iteration.install()', check[check.index('def bounded_load('):check.index('def poll(')])
        # The CPU gate, the source read and the snapshot keep their environment, which NumSim's build depends on.
        self.assertFalse(any('PYTHONPATH' in entry for entry in enroot_worker.sandbox_environment('gemm', 2)))

    def test_the_gpu_machines_load_ends_too(self):
        (self.root / 'k.py').write_text('from tvm_tirx.ir.expr import Expr\nregs = Expr()\nprint(*regs)\n')
        done = self.python('', '-c', f'import sys; sys.path.insert(0, {str(BASE)!r}); import run_kernel; run_kernel.load("k.py")',
                           guarded=False)
        self.assertIn('TypeError: line 3: `print(*regs)`: `regs` is a TIRx value', done.stderr)


# nvcc's, NVRTC's and ptxas's formats, from the commands of the arms of 2026-12-25, and the host compiler's and linkers'.
WARNING = """tvm_kernels.cu(84): warning #177-D: function "hatan" was declared but never referenced
  static inline nv_bfloat16 hatan(nv_bfloat16 x) { int error: 1; }
                            ^

Remark: The warnings can be suppressed with "-diag-suppress <warning-number>"

"""
ERROR = """tvm_kernels.cu(469): error: identifier "v_ptr_8" is undefined
    f(v_ptr_7[0], v_ptr_8[0]);
                  ^
"""
COUNT = '1 error detected in the compilation of "tvm_kernels.cu".'
PTXAS = """ptxas application ptx input, line 24521; error   : Feature '.pzo' not supported on .target 'sm_100a'
ptxas fatal   : Ptx assembly aborted due to errors"""
TEMPLATE = """a.cu(9): error: no instance of overloaded function "f" matches the argument list
            argument types are: (int)
    f(1);
    ^
a.cu(3): note #3322-D: number of parameters of function template "f" does not match the call
  void f();
       ^
          detected during instantiation of "void g<T>() [with T=int]" at line 12
"""


class CompilerErrorTests(unittest.TestCase):
    """compiler_errors: a compiler's output, cut to what it says about errors."""

    def setUp(self):
        self.errors = harness_messages.load(BASE / 'endless_iteration.py', 'endless_iteration_under_test').compiler_errors

    def test_the_errors_of_each_compiler_are_kept_in_its_own_lines(self):
        nvrtc, nvcc = 'NVRTC compilation failed:\n', 'Compilation error:\n'
        source = '#include <cuda/barrier>\nint error;\nvoid f() {\n  x: error: 1;\n}\n' * 50
        for name, text, said in (
                ('nvrtc', f'{nvrtc}{WARNING}{ERROR}\n{WARNING}{COUNT}\n\0', f'{nvrtc}{ERROR}\n{COUNT}'),
                ('nvcc after its source', f'{source}\n{nvcc}{WARNING * 300}{ERROR}\n{WARNING * 300}{COUNT}\n', f'{nvcc}{ERROR}\n{COUNT}'),
                ('dump_module', f'nvcc -ptx failed (arch=sm_100a):\n{WARNING}{ERROR}', f'nvcc -ptx failed (arch=sm_100a):\n{ERROR}'),
                ('ptxas', f'{nvrtc}{WARNING}{PTXAS}\n', nvrtc + PTXAS),
                ('ptxas without its name', f"{nvrtc}{WARNING}error   : Feature 'x' not supported\n", f"{nvrtc}error   : Feature 'x' not supported"),
                ('notes', f'{nvcc}{TEMPLATE}\n{WARNING}a.cu(3): note #1-D: of the warning\n  int b;\n', nvcc + TEMPLATE),
                ('fatal', f'{nvcc}{WARNING}a.cu:1:10: fatal error: x.h: No such file or directory\n    1 | #include "x.h"\n'
                          '      |          ^~~~~\ncompilation terminated.\n',
                 f'{nvcc}a.cu:1:10: fatal error: x.h: No such file or directory\n    1 | #include "x.h"\n'
                 '      |          ^~~~~\ncompilation terminated.'),
                ('introduced', f"{nvcc}In file included from b.h:3,\n                 from b.cu:1:\nb.h:2:2: warning: old\n"
                               "b.cu: In function 'void f()':\nb.cu:7:3: error: 'x' was not declared\n    7 |   x = 1;\n",
                 f"{nvcc}b.cu: In function 'void f()':\nb.cu:7:3: error: 'x' was not declared\n    7 |   x = 1;"),
                ('linkers', f"{nvcc}{WARNING}/usr/bin/ld: b.o: in function `main':\nb.cu:(.text+0x3): undefined reference to `g'\n"
                            "collect2: error: ld returned 1 exit status\nnvlink error   : Undefined reference to 'g' in 'a.o'\n",
                 f"{nvcc}/usr/bin/ld: b.o: in function `main':\nb.cu:(.text+0x3): undefined reference to `g'\n"
                 "collect2: error: ld returned 1 exit status\nnvlink error   : Undefined reference to 'g' in 'a.o'"),
                ('line ends and odd characters', f'{nvrtc}a.cu(1): error: \ufffd \u2028 \x85 bad\r\n  \ufffd\r\n{COUNT}\r\n',
                 f'{nvrtc}a.cu(1): error: \ufffd \u2028 \x85 bad\r\n  \ufffd\r\n{COUNT}')):
            with self.subTest(name):
                self.assertEqual(self.errors(text, 4000), said.rstrip())

    def test_a_text_without_a_compilers_error_is_not_one(self):
        for text in ('', 'short: error: x', 'Check failed: x\n\nError in codegen: cuda\nv = 1', ERROR,
                     'NVRTC compilation failed: NVRTC_ERROR_OUT_OF_MEMORY', 'NVRTC compilation failed:\n',
                     f'Compilation error:\n{WARNING}', 'Compilation error:\nx.cu(1): warning #1-D: this is an error: no\n  error: 1;\n'):
            with self.subTest(text[:60]):
                self.assertIsNone(self.errors(text, 4000))

    def test_the_lines_of_several_errors_come_before_their_source_lines(self):
        source = '    f(' + 'a' * 330 + ');\n' + ' ' * 215 + '^\n'
        lines = [f'k.cu({n}): error: identifier "v{n}" is undefined' for n in range(8)]
        count = '8 errors detected in the compilation of "k.cu".'
        text = 'NVRTC compilation failed:\n' + WARNING + '\n'.join(f'{line}\n{source}' for line in lines) + '\n' + count + '\n'
        first = '\n'.join(['NVRTC compilation failed:', *lines, count])
        whole = self.errors(text, 100_000)
        self.assertEqual(whole, first + '\n\n' + '\n'.join(f'{line}\n{source}' for line in lines) + '\n' + count)
        said = self.errors(text, 1500)
        self.assertLessEqual(len(said), 1500)
        self.assertTrue(said.startswith(first + '\n\n' + lines[0] + '\n    f(aaa'), said[:900])
        shown, left_out = re.fullmatch(r'(.*)\n\.\.\. \[(\d+) characters left out\] \.\.\.\n', said, re.S).groups()
        self.assertTrue(whole.startswith(shown))
        self.assertEqual(int(left_out), len(whole) - len(shown))

    CODE = [f'  int v{line} = {line};' for line in range(1, 21)]
    PTX = [f'mov.u32 %r{line}, {line};' for line in range(1, 21)]

    def compiled(self, log, keep=4000, apart=False, **options):
        """compiler_errors of a log that NVRTC, a stand-in, gave for CODE, whose PTX is PTX."""
        made, tool = [], harness_messages.load(BASE / 'endless_iteration.py', 'endless_iteration_under_test')
        ptx = ''.join(line + '\n' for line in self.PTX).encode()

        def get(program, text):
            text[:] = ptx
            return (0,)
        create, build = lambda *a: made.append(a) or (0, a), lambda p, n, options: (0 if b'-arch=compute_100a' in options else 6,)
        nvrtc = types.SimpleNamespace(
            nvrtcResult=types.SimpleNamespace(NVRTC_SUCCESS=0), nvrtcCreateProgram=create, nvrtcCompileProgram=build,
            nvrtcGetPTXSize=lambda p: (0, len(ptx)), nvrtcGetPTX=get, nvrtcDestroyProgram=lambda p: (0,))
        with mock.patch.dict(sys.modules, {'cuda': types.ModuleType('cuda'),
                                           'cuda.bindings': types.SimpleNamespace(nvrtc=nvrtc)}):
            def compile():
                with tool.generated_code():
                    _, program = nvrtc.nvrtcCreateProgram('\n'.join(self.CODE).encode(), b'tvm_kernels.cu', 0, None, None)
                    nvrtc.nvrtcCompileProgram(program, 1, [b'-arch=sm_100a'])
                if apart:
                    raise RuntimeError(log)
            if apart:
                with self.assertRaises(tool.ChildFailed):
                    tool.in_own_process(compile)
            else:
                compile()
            self.assertEqual((nvrtc.nvrtcCreateProgram, nvrtc.nvrtcCompileProgram), (create, build))
            return tool.compiler_errors('NVRTC compilation failed:\n' + log, keep, **options), made

    def cuda_error(self, line, quoted=None):
        return f'tvm_kernels.cu({line}): error: bad argument\n  {quoted or self.CODE[line - 1].strip()}\n      ^\n\n'

    def test_an_error_shows_the_generated_lines_around_the_one_it_names(self):
        said, made = self.compiled(self.cuda_error(9))
        self.assertEqual(said, 'NVRTC compilation failed:\ntvm_kernels.cu(9): error: bad argument\n  int v9 = 9;\n      ^\n\n'
                         'CUDA generated from the kernel, around line 9 (it does not record the lines of the kernel file):\n'
                         '  6 |   int v6 = 6;\n  7 |   int v7 = 7;\n  8 |   int v8 = 8;\n> 9 |   int v9 = 9;\n'
                         '  10 |   int v10 = 10;\n  11 |   int v11 = 11;\n  12 |   int v12 = 12;')
        self.assertEqual(len(made), 1)
        alone = self.compiled(self.cuda_error(9), generated=False)[0]
        self.assertEqual(alone, said.split('\n\n')[0])
        tool = harness_messages.load(BASE / 'endless_iteration.py', 'endless_iteration_under_test')
        self.assertEqual((tool.without_generated(said), tool.without_generated(alone)), (alone, alone))

    def test_a_compile_in_a_process_of_its_own_shows_the_same_generated_lines(self):
        for log in (self.cuda_error(9), "ptxas application ptx input, line 9; error   : Arguments mismatch for instruction 'mov'\n"):
            said, made = self.compiled(log)
            self.assertIn(' generated from the kernel, around line 9 ', said)
            apart, here = self.compiled(log, apart=True)
            self.assertEqual((apart, here), (said, []))

    def test_only_two_places_and_only_a_line_that_the_message_shows(self):
        said, _ = self.compiled(''.join(self.cuda_error(line) for line in (2, 2, 9, 16)))
        self.assertEqual(re.findall('around line (\\d+)', said), ['2', '9'])
        for log in (self.cuda_error(9, 'int other;'), self.cuda_error(9).replace('tvm_kernels.cu', 'cuda/header.h'),
                    'tvm_kernels.cu(99): error: bad\n  int v9 = 9;\n'):
            self.assertNotIn('generated from', self.compiled(log)[0])

    def test_a_ptx_error_shows_the_ptx_if_the_line_has_the_name_it_quotes(self):
        log = "ptxas application ptx input, line 5; error   : Feature '{}' not supported on .target 'sm_100a'\n"
        said, made = self.compiled(log.format('mov.r5'))
        self.assertIn('\n\nPTX generated from the kernel, around line 5 (', said)
        self.assertIn('\n> 5 | mov.u32 %r5, 5;\n', said)
        self.assertEqual(len(made), 2)
        self.assertNotIn('generated from', self.compiled(log.format('mov.u32::cluster'))[0])

    def test_the_generated_lines_stay_within_the_limits(self):
        with mock.patch.object(type(self), 'CODE', ['x' * 5000] * 20):
            log = ''.join(self.cuda_error(line) for line in (9, 16))
            said, _ = self.compiled(log, keep=20_000)
            self.assertLess(len(said.split('CUDA generated', 1)[1]), 1600)
            self.assertLessEqual(len(self.compiled(log, keep=3000)[0]), 3000)
        many = ''.join(self.cuda_error(line) for line in range(1, 21))
        self.assertLessEqual(len(self.compiled(many, keep=1000)[0]), 1000)

    def test_the_evaluators_sandbox_gets_the_module(self):
        self.assertIn('endless_iteration.py', json.loads((BASE / 'tasks/index.json').read_text())['common_trusted_files'])

    def test_many_or_long_errors_keep_the_first_and_the_number(self):
        many = ''.join(ERROR.replace('469', str(line)) + '\n' for line in range(400)) + '400 errors detected in the compilation of "k.cu".\n'
        long = 'k.cu(1): error: ' + 'a ' * 50_000 + '\n  ' + 'b' * 100_000 + '\n1 error detected in the compilation of "k.cu".\n'
        for text, first in ((many, 'tvm_kernels.cu(0): error'), (long, 'k.cu(1): error: a a')):
            said = self.errors('NVRTC compilation failed:\n' + WARNING + text, 3000)
            self.assertLessEqual(len(said), 3000)
            self.assertGreater(len(said), 2990)
            self.assertTrue(said.startswith('NVRTC compilation failed:\n' + first), said[:80])
            self.assertTrue(said.endswith(' characters left out] ...\n' + text.splitlines()[-1]), said[-120:])


class CompilerCrashTests(unittest.TestCase):
    """run_kernel.py's compile of a kernel on which the compiler ends its process instead of raising an error."""

    def compile(self, compiled):
        """(exit code, what is printed) of the compile stage; compiled: the body of tvm.compile."""
        with tempfile.TemporaryDirectory() as directory:
            root, out = Path(directory), Path(directory) / 'out'
            (root / 'tvm_tirx').mkdir()
            (root / 'tvm_tirx/__init__.py').write_text(
                'import os, types\ntarget = types.SimpleNamespace(Target=dict)\nIRModule = dict\n'
                'class Built:\n    def export_library(self, path): open(path, "w").write("so")\n'
                f'def compile(module, target):\n    {compiled}\n')
            (root / 'tvm_tirx/tirx.py').write_text('')
            code = ('import resource, sys, types; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); '
                    f'sys.path[:0] = [{str(BASE)!r}, {directory!r}]\n'
                    'import run_kernel as r\nr.noted_load = lambda path, entry: ("k", None)\nr.parameters = lambda func: []\n'
                    f'sys.exit(r.compile_stage(types.SimpleNamespace(task_case=False, file="k.py", entry=None, out={str(out)!r}), sys.stdout))')
            done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
            return done, sorted(path.name for path in out.glob('*'))

    def test_the_command_says_what_ended_the_compiler(self):
        done, files = self.compile('os.write(2, b"terminate called\\n"); os.abort()')
        self.assertEqual((done.returncode, done.stdout, files), (3, 'run_kernel: k did not compile: The compiler ended with SIGABRT '
                         'instead of a message. It printed: terminate called\n', []), done.stderr)
        done, files = self.compile('raise ValueError("no code for it")')
        self.assertEqual((done.returncode, done.stdout, files),
                         (3, 'run_kernel: k did not compile: ValueError: no code for it\n', []), done.stderr)
        done, files = self.compile('return Built()')
        self.assertEqual((done.returncode, done.stdout, files), (0, 'compiled k\n', ['kernel.json', 'kernel.so']), done.stderr)

    def test_a_select_on_an_integer_is_named_with_its_line(self):
        tools = harness_messages.load(BASE / 'endless_iteration.py', 'tools_under_test')

        def make(kind, handle, line=None, **fields):
            node = type(kind, (), {'__chandle__': lambda self: handle})()
            node.loc = types.SimpleNamespace(source_name=types.SimpleNamespace(name=path), start_line=line) if line else None
            node.__dict__.update(fields)
            return node
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'k.py')
            Path(path).write_text('a = 1\nr = txl.if_then_else(s, a, b)  # pick\nc = 2\n')
            for ty, op in (('int32', 'prim.if_then_else'), ('bool', 'prim.if_then_else'), ('int32', 'prim.exp')):
                select = make('Call', 1, op=types.SimpleNamespace(name=op), args=[types.SimpleNamespace(ty=ty)])
                other, statement = make('Bind', 2, line=3), make('Bind', 3, line=2)
                below = {id(other): [other], id(statement): [select, statement]}
                body = object()
                below[id(body)] = [select, other, statement]
                with self.subTest(ty=ty, op=op), mock.patch.object(tools, 'nodes_below', lambda root: iter(below[id(root)])):
                    said = tools.select_cause(types.SimpleNamespace(body=body), path)
                    self.assertEqual(said, 'A select in the kernel has a condition of type int32; line 2 uses its value: '
                                     '`r = txl.if_then_else(s, a, b)`. The compiler takes only a bool condition.'
                                     if (ty, op) == ('int32', 'prim.if_then_else') else None)


if __name__ == '__main__':
    unittest.main()
