"""endless_iteration.py: an iteration over a TIRx value ends with harness_check.py's text, in run_kernel.py and in a plain import."""
import importlib
import operator
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from . import enroot_worker, gpu_run, run_tool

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
        self.assertIn('endless_iteration.install()', text[text.index('def load(path'):text.index('def syntax_place')])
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


if __name__ == '__main__':
    unittest.main()
