"""A run's --save-only, --expect and --show evaluated after the GPU lease (run_kernel.show_later, remote_runner._show_later):
what the model reads is what the run itself would have printed."""
import asyncio
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None

SETUP = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'


def module(name):
    spec = importlib.util.spec_from_file_location(name + '_later_test', SETUP / f'{name}.py')
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


PARAMS = [('X', (8, 16), 'float32'), ('N', (8,), 'int32'), ('H', (4, 4), 'bfloat16'), ('Q', (32,), 'float8_e4m3fn'),
          ('Y', (8, 16), 'float32'), ('n', None, 'int32')]
SETS = ['--set', 'X=np.random.default_rng(0).normal(size=(8, 16)).astype(np.float32)', '--set', 'N=np.arange(8)',
        '--set', 'n=3']
LATER = [  # evaluated after the lease
    ['--expect', 'Y=X * 2'], ['--expect', 'Y=X * 2 + (X > 0.5)', '--atol', '0.01'], ['--expect', 'Y=X*2', '--show', 'Y[0]', '--show', 'N'],
    ['--show', 'np.abs(Y - 2 * X).max()'], ['--show', 'H', '--show', 'Q', '--raw', 'Q', '--set', 'Q=np.arange(32, dtype=np.uint8)'],
    ['--save-only', 'Y', '--save-only', 'half=Y / 2', '--show', 'Y.sum()'], ['--save-only', 'Y'],
    ['--show', 'np.random.rand(3)', '--set', 'H=np.random.rand(4, 4)'], ['--expect', 'N=N + 1'], ['--expect', 'N=N'],
    ['--show', 'Y[99]'], ['--show', 'nothing + 1'], ['--expect', 'Z=1'], ['--expect', 'Y'], ['--expect', 'Y=X[:3]'],
    ['--show', '1 +'], ['--show', 'Y', '--expect', 'Y=X/0'], ['--show', 'print("said") or Y.shape'],
    ['--fill', '1.5', '--expect', 'Y=X*2', '--show', 'H'], ['--fill', 'nan', '--show', 'H', '--show', 'Y'],
    ['--show', 'X.sort() or X[0]', '--show', 'X[0, :3]'], ['--show', '(lambda: n + Y.size)()'],
    ['--show', 'H.view(np.uint32)'], ['--expect', 'Y=np.where(X.view(np.uint32) >> 31, X * 2, X + X)'],
    ['--show', 'np.arange(4000).reshape(-1, 2)'] * 5, ['--show', '[str(i) for i in range(99)]'] * 30,
    ['--set', 'H=np.arange(16).reshape(4, 4).T', '--show', 'H.flags.f_contiguous', '--show', 'np.ravel(H, "K")'],
    ['--show', 'np.zeros((1 << 62,))'],
    ['--expect', 'Y=ref.double(X)'], ['--set', 'H=ref.double(np.ones((4, 4)))', '--show', 'H'],
]
# (a Python file beside FILE, the arguments, whether the expressions that use it are evaluated after the lease)
HELPERS = [
    # What the file's module computed or changed before the launch is there after it, and is not computed again.
    ('import numpy as np\nrng = np.random.default_rng(3)\ndef draw():\n    return rng.normal(size=(4, 4))\n',
     ['--set', 'H=ref.draw()', '--show', 'H', '--show', 'ref.draw()'], True),
    ('import numpy as np\nA = np.random.default_rng().normal(size=9)\nseen = []\ndef keep():\n    seen.append(A[0])\n    return 0\n',
     ['--set', 'n=ref.keep()', '--show', 'ref.seen[0] == ref.A[0]'], True),
    ('import numpy as np\nnp.random.seed(1)\nseen = []\ndef f(x):\n    seen.append(len(seen))\n    return x\n',
     ['--set', 'H=ref.f(np.random.rand(4, 4))', '--show', 'ref.f(1)', '--show', 'ref.seen', '--show', 'np.random.rand(2)'], True),
    ('import numpy as np\nnp.random.seed(1)\ndef f():\n    return np.random.rand(2)\n',
     ['--show', 'np.random.rand(2)', '--show', 'ref.f()', '--show', 'ref.f()'], True),
    ('"""Loads a file: open, torch."""\nimport ml_dtypes, math\nfrom math import sqrt as root\nT = {"a": [1, ml_dtypes.bfloat16]}\n'
     'half = lambda x, by=2: x / by\ndef f(x, n=-1, *, kind=ml_dtypes.bfloat16):\n    """Opens."""\n    import numpy as np\n'
     '    return np.asarray(half(x)).astype(T["a"][1]) * root(4)  # torch\n',
     ['--set', 'H=ref.f(np.arange(16).reshape(4, 4))', '--expect', 'H=ref.f(np.arange(16).reshape(4, 4))', '--show', 'ref.T'], True),
    ('def f(x):\n    return x[99]\n', ['--show', 'ref.f(Y)'], True),
    ('def f(x):\n    return missing\n', ['--expect', 'Y=ref.f(X)'], True),
    ('import numpy as np\nZ = np.zeros((2, 3))\nassert Z.size\nfor i in range(2):\n    Z[i] = i\nZ.sort()\n',
     ['--set', 'H=ref.Z[1, 1]', '--show', 'ref.Z', '--save-only', 'z=ref.Z'], True),
    ('f = 1\ndef f(x):\n    return x\nf(2)\n', ['--set', 'H=ref.f(1)', '--show', 'ref.f(Y)[0]'], True),
    ('def f(x):\n    return x\nf = 3\n', ['--set', 'H=ref.f', '--show', 'ref.f'], True),
    # Under the lease: it could do more than that, or its state cannot be kept.
    ('import torch\ndef f(x):\n    return x\n', ['--show', '1 if Y.size else ref.f(Y)'], False),
    ('def f(x):\n    import os\n    return x\n', ['--show', 'ref.f(Y)'], False),
    ('def f(x):\n    print("said")\n    return x\n', ['--expect', 'Y=ref.f(X)'], False),
    ('def f(x):\n    return hash(str(x)) * 0\n', ['--show', 'ref.f(1)'], False),
    ('def f(x, seen=[]):\n    seen.append(x)\n    return len(seen)\n', ['--set', 'H=ref.f(1)', '--show', 'ref.f(1)'], False),
    ('def f(x):\n    f.n = 1\n    return x\n', ['--set', 'H=ref.f(1)', '--show', 'ref.f(1)'], False),
    ('n = 0\ndef f():\n    global n\n    n += 1\n    return n\n', ['--set', 'H=ref.f()', '--show', 'ref.f()'], False),
    ('from functools import lru_cache\n@lru_cache\ndef f():\n    return [1]\n', ['--set', 'H=ref.f()[0]', '--show', 'ref.f()'], False),
    ('def make():\n    n = [0]\n    def f():\n        n.append(1)\n        return len(n)\n    return f\nf = make()\n',
     ['--set', 'H=ref.f()', '--show', 'ref.f()'], False),
    ('import numpy as np\ndraw = np.random.default_rng(0).normal\n', ['--set', 'H=ref.draw()', '--show', 'ref.draw()'], False),
    ('class C:\n    n = 1\n', ['--show', 'ref.C.n'], False),
    ('import numpy as np\nif np.pi > 3:\n    def f():\n        return 1\n', ['--show', 'ref.f()'], False),
    ('import numpy as np\nA = np.ones((4, 4))\nB = A[:2]\n', ['--set', 'H=ref.A', '--show', 'ref.B'], False),
    ('from kernel import *\n', ['--show', '1 if Y.size else ref'], False),
    ('def f(:\n', ['--show', '1 if Y.size else 2'], True),
]
NOW = [  # under the lease, as before
    [], ['--bench', '--expect', 'Y=X*2'], ['--profile', '--show', 'Y'], ['--show', '__import__("math").pi'],
    ['--set', 'H=np.broadcast_to(np.arange(4), (4, 4))', '--show', 'H'], ['--show', 'np.load("/nothing.npy")'],
]


@unittest.skipIf(ml_dtypes is None, 'ml_dtypes is not installed')
class SameTextTests(unittest.TestCase):
    env = {'TIRX_HELPERS_LATER': '1'}

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / 'kernel.py').write_text('')
        (self.root / 'ref.py').write_text('def double(x):\n    return x * 2\n')
        (self.root / 'compiled').mkdir()
        (self.root / 'compiled/kernel.json').write_text(json.dumps({'entry': 'k', 'parameters': PARAMS}))
        self.tool = module('run_kernel')
        self.addCleanup(sys.modules.pop, 'ref', None)

    def run_stage(self, args, out):
        """(printed, stderr, code) of the run stage with a launch that doubles X into Y and adds 1 to N."""
        tool = self.tool

        def gpu_stage(options, entry, params, host, values, printer):
            after = {name: tool.from_storage(shape, dtype, np.array(host[name])) for name, shape, dtype in params if shape}
            after['Y'] = after['X'] * 2
            after['N'] = after['N'] + 1
            printer.add('ran k once on a stub')
            for name, *_ in params:
                printer.add(f'  {name}')
            return None, [], after, ['Y', 'N']
        printed, said = io.StringIO(), io.StringIO()
        sys.modules.pop('ref', None)
        np.random.seed(5)
        with mock.patch.object(tool, 'gpu_stage', gpu_stage), mock.patch.dict(os.environ, self.env), contextlib.redirect_stdout(printed), \
                contextlib.redirect_stderr(said), mock.patch.object(tool, 'bench', lambda printer, *_: printer.add('bench')), \
                mock.patch.object(tool, 'profile', lambda printer, *_: printer.add('profile')):
            code = tool.main([str(self.root / 'kernel.py'), '--stage', 'run', '--compiled', str(self.root / 'compiled'),
                              *(['--out', str(out)] if out else []), *args, '--save', str(self.root / 'out.npz')])
        return printed.getvalue(), said.getvalue(), code

    def arrays(self):
        path = self.root / 'out.npz'
        if not path.exists():
            return None
        with np.load(path) as archive:
            found = {name: (archive[name].dtype.str, archive[name].shape, archive[name].tobytes()) for name in archive.files}
        path.unlink()
        return found

    def both(self, args):
        now = self.run_stage(args, None), self.arrays()
        out = self.root / 'kept'
        printed, said, code = self.run_stage(args, out)
        state = out / self.tool.SHOWN_LATER
        if not state.exists():
            return now, ((printed, said, code), self.arrays()), False
        self.assertEqual((printed, code, self.arrays()), ('', 0, None))
        # A new process with FILE's directory, as in the second sandbox.
        ended = subprocess.run([sys.executable, str(SETUP / 'run_kernel.py'), '--stage', 'compare', '--compiled', str(out),
                                str(self.root / 'kernel.py'), *args, '--save', str(self.root / 'out.npz')],
                               capture_output=True, text=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        state.unlink()
        first, _, printed = ended.stdout.partition('\n')
        self.assertEqual(first, self.tool.SHOWING)
        return now, ((printed, said + ended.stderr, ended.returncode), self.arrays()), True

    def test_the_text_code_and_arrays_are_those_of_the_run_itself(self):
        for later, cases in ((True, LATER), (False, NOW)):
            for args in cases:
                with self.subTest(args=args[:6]):
                    (now, saved), (split, saved_later), was_later = self.both([*SETS, *args])
                    self.assertEqual(was_later, later)
                    self.assertEqual((split[0], split[2], saved_later), (now[0], now[2], saved))
                    self.assertTrue(now[0])

    def test_expressions_that_use_a_file_beside_the_kernel(self):
        for text, args, later in HELPERS:
            (self.root / 'ref.py').write_text(text)
            with self.subTest(text=text, args=args):
                (now, saved), (split, saved_later), was_later = self.both([*SETS, *args])
                self.assertEqual(was_later, later)
                self.assertEqual((split[0], split[2], saved_later), (now[0], now[2], saved))
                self.assertIn('ran k once on a stub', now[0])

    def test_without_the_switch_only_runs_without_such_a_file_are_shown_later(self):
        self.env = {'TIRX_HELPERS_LATER': '0'}
        for args, later in ((['--expect', 'Y=ref.double(X)'], False), (['--set', 'H=ref.double(np.ones((4, 4)))', '--show', 'H'], False),
                            (['--expect', 'Y=X * 2'], True)):
            with self.subTest(args=args):
                now, split, was_later = self.both([*SETS, *args])
                self.assertEqual((was_later, split[1]), (later, now[1]))

    def test_a_file_that_another_import_could_find_stays(self):
        for name in ('copy', 'gpu_check', 'run_kernel'):  # one of Python's, two of ours
            (self.root / f'{name}.py').write_text('def f():\n    return 1\n')
            args = ['--show', 'ref.double(1)' if name == 'copy' else f'{name}.f()']
            with self.subTest(name=name), mock.patch.dict(sys.modules):
                sys.modules.pop(name, None)
                self.assertFalse(self.both([*SETS, *args])[2])
            (self.root / f'{name}.py').unlink()

    def test_a_large_low_precision_tensor(self):
        # Over 1,000 bytes NumPy loads an ml_dtypes array around the pickle's own bytes (mla_decode, 5498018.522).
        params = [('X', (64, 32), 'bfloat16'), ('Q', (64, 32), 'float8_e4m3fn'), ('N', (8,), 'int32'), ('Y', (64, 32), 'bfloat16')]
        (self.root / 'compiled/kernel.json').write_text(json.dumps({'entry': 'k', 'parameters': params}))
        sets = ['--set', 'X=np.random.default_rng(0).normal(size=(64, 32))', '--set', 'Q=X * 3', '--set', 'N=np.arange(8)']
        for args in (['--expect', 'Y=X * 2'], ['--expect', 'Y=X * 3', '--atol', '0.5'], ['--show', 'Y[:2]', '--show', 'Q'],
                     ['--save-only', 'Y', '--save-only', 'half=Y / 2'], ['--save-only', 'Q', '--show', 'X.sum()', '--expect', 'Y=X + X'],
                     ['--raw', 'Q', '--set', 'Q=np.arange(2048, dtype=np.uint8).reshape(64, 32)', '--show', 'Q', '--expect', 'N=N + 1'],
                     ['--set', 'X=np.asfortranarray(np.random.default_rng(0).normal(size=(64, 32)))', '--show', 'np.ravel(X, "K")[:9]']):
            with self.subTest(args=args):
                (now, saved), (split, saved_later), was_later = self.both([*sets, *args])
                self.assertTrue(was_later)
                self.assertEqual((split, saved_later), (now, saved))
                self.assertIn('ran k once on a stub', now[0])

    def test_save_only_of_a_bfloat16_parameter(self):
        """On every route of a GPU run: after the lease, in the run itself, and after a --task-case run. The file holds
        the values as float32, bit for bit."""
        bits = np.array([[0x3F80, 0xBF80, 0x3DCD, 0x7F80], [0xFF80, 0x0001, 0x8000, 0x4049],
                         [0x7F7F, 0x0080, 0x42F7, 0xC2F7], [0, 1, 2, 3]], np.uint16)
        H = bits.view(ml_dtypes.bfloat16)
        exact = (bits.astype(np.uint32) << 16).view(np.float32)
        expected = {'H': exact, 'part': exact[1:3, ::2], 'twice': (H * 2).astype(np.float32), 'one': exact[0, 2]}
        saves = ['--save-only', 'H', '--save-only', 'part=H[1:3, ::2]', '--save-only', 'twice=H * 2', '--save-only', 'one=H[0, 2]']
        given = ['--set', f'H=np.array({bits.tolist()}, np.uint16).view(ml_dtypes.bfloat16)']
        saved = {}

        def keep(name):
            with np.load(self.root / 'out.npz') as archive:
                saved[name] = {key: archive[key] for key in archive.files}
            (self.root / 'out.npz').unlink()
        code = self.run_stage([*given, *saves], None)[2]  # a run with a helper file or --bench evaluates them itself
        self.assertEqual(code, 0)
        keep('in the run')
        out = self.root / 'kept'
        self.assertEqual(self.run_stage([*given, *saves], out)[2], 0)
        self.assertTrue((out / self.tool.SHOWN_LATER).exists())
        tool, printed = module('run_kernel'), io.StringIO()
        compare = ['kernel.py', '--stage', 'compare', '--compiled', str(out), *saves, '--save', str(self.root / 'out.npz')]
        self.assertEqual(tool.main([*compare, *given], stdout=printed), 0, printed.getvalue())
        keep('after the lease')
        # A --task-case run keeps the changed buffers' bits, and the case gives the others.
        zeros = np.zeros((4, 4), ml_dtypes.bfloat16)
        values = {'H': zeros, 'Y': np.zeros((8, 16), np.float32)}
        params = [one for one in PARAMS if one[0] in values]
        tool.keep_outputs(out, {'H': H}, ['H'])
        with mock.patch.object(tool, 'open_task_case', lambda *_: (mock.Mock(), values)), \
                mock.patch.object(tool, 'compiled_signature', lambda options: ('k', params)), \
                mock.patch.object(tool, 'compare_case'):
            self.assertEqual(tool.main([*compare, '--task-case'], stdout=printed), 0, printed.getvalue())
        keep('after a --task-case run')
        self.assertEqual(len(saved), 3)
        for route, arrays in saved.items():
            with self.subTest(route):
                self.assertEqual({key: (value.dtype, value.shape, value.tobytes()) for key, value in arrays.items()},
                                 {key: (np.dtype(np.float32), np.shape(value), np.asarray(value).tobytes())
                                  for key, value in expected.items()})

    def test_an_output_of_exactly_the_limit_is_saved(self):
        # mla_decode's O: 4 MiB as float32, and the file's own headers (5498018.522).
        params = [('X', (64,), 'float32'), ('N', (8,), 'int32'), ('Y', (16, 128, 512), 'float32')]
        (self.root / 'compiled/kernel.json').write_text(json.dumps({'entry': 'k', 'parameters': params}))
        tool, advice = self.tool, {}
        self.assertEqual(module('remote_runner').ARRAY_LIMIT, tool.SAVE_LIMIT + tool.SAVE_HEADERS)

        def gpu_stage(options, entry, params, host, values, printer):
            return None, [], {'X': np.ones(64, 'f'), 'N': np.ones(8, 'i'), 'Y': np.ones((16, 128, 512), 'f')}, ['Y']
        for args in ([], ['Y'], ['Y', 'X'], ['y=Y[:2]'], ['a=Y', 'b=Y'], ['Y', 'b=Y']):
            printed = io.StringIO()
            with mock.patch.object(tool, 'gpu_stage', gpu_stage), contextlib.redirect_stdout(printed):
                tool.main([str(self.root / 'kernel.py'), '--stage', 'run', '--compiled', str(self.root / 'compiled'), '--save',
                           str(self.root / 'out.npz'), *(part for only in args for part in ('--save-only', only))])
            line = next(line for line in printed.getvalue().splitlines() if 'saved' in line)
            self.assertEqual(line.startswith('not saved'), self.arrays() is None)
            advice[' '.join(args)] = line.partition(' limit')[2] if line.startswith('not saved') else 'saved'
        self.assertEqual(advice, {'': 'saved', 'Y': 'saved', 'Y X': 'saved', 'y=Y[:2]': 'saved', 'a=Y b=Y': '',
                                  'Y b=Y': '; --save-only NAME=EXPR saves only what EXPR selects'})

    def test_the_arrays_come_back_as_they_were(self):
        small = [getattr(ml_dtypes, name) for name in ml_dtypes.__all__ if isinstance(getattr(ml_dtypes, name), type)
                 and issubclass(getattr(ml_dtypes, name), np.generic)]
        self.assertIn(ml_dtypes.bfloat16, small)
        self.assertIn(ml_dtypes.int4, small)
        types = [*small, *'?bBhHiIqQefdFD', 'V2', 'S3', [('a', '<f4'), ('b', 'u1')], '>f4']
        order = lambda a: (a.flags.c_contiguous, a.flags.f_contiguous, a.strides if a.size else None)
        for kind in types:
            size = np.dtype(kind).itemsize
            for shape in ((), (0,), (3, 0), (4, 5), (1000 // size,), (1000 // size + 1,), (64, 48)):
                for layout in 'CF':
                    for writeable in (True, False):
                        with self.subTest(kind=str(np.dtype(kind)), shape=shape, layout=layout, writeable=writeable):
                            count = int(np.prod(shape)) * size
                            data = np.random.default_rng(1).integers(0, 2, count, np.uint8).tobytes()
                            array = np.frombuffer(bytearray(data) or bytearray(size), kind)[:count // size].reshape(shape, order=layout)
                            array.flags.writeable = writeable
                            options = self.tool.command_line().parse_args(['k.py', '--show', 'X', '--out', str(self.root / 'o')])
                            other = np.array(array, order='K')
                            self.assertTrue(self.tool.show_later(options, {'X': array, 'n': 3}, {'X': array}, {'X': array, 'Y': other},
                                                                 ['Y'], self.tool.Printer()))
                            given, before, outputs, changed = self.tool.shown_later(self.root / 'o', self.tool.Printer())
                            found = given['X']
                            self.assertTrue(found is before['X'] and found is outputs['X'] and outputs['Y'] is not found)
                            self.assertEqual((given['n'], changed), (3, ['Y']))
                            self.assertEqual((found.dtype, found.shape, order(found), found.tobytes('A'), found.flags.writeable,
                                              found.flags.aligned), (array.dtype, array.shape, order(array), array.tobytes('A'),
                                                                     writeable, array.flags.aligned))
                            self.assertTrue(outputs['Y'].flags.writeable)
                            if writeable and count:  # an expression may write into it, and only into it
                                found.view(np.ndarray)[...] = np.zeros((), kind)
                                self.assertEqual(found.tobytes(), np.zeros(shape, kind).tobytes())
                                self.assertEqual(outputs['Y'].tobytes('A'), other.tobytes('A'))

    def test_what_cannot_be_kept_exactly_stays(self):
        keep = lambda given, outputs=None: self.tool.show_later(
            self.tool.command_line().parse_args(['k.py', '--show', 'X', '--out', str(self.root / 'o')]), given, {}, outputs or {},
            [], self.tool.Printer())
        x = np.zeros((4, 4))
        self.assertTrue(keep({'X': x}))
        self.assertTrue(keep({'X': x}, {'X': x}))  # one buffer under one object
        for given in ({'X': x, 'Y': x[:2]}, {'X': x[:, 1:]}, {'X': [1]}, {'X': np.array([None])}, {'X': np.ma.masked_array(x)}):
            self.assertFalse(keep(given))
        with mock.patch.object(self.tool, 'SHOWN_LIMIT', 8):
            self.assertFalse(keep({'X': x}))
        with mock.patch('pickle.dump', side_effect=OSError('disk full')):
            self.assertFalse(keep({'X': x}))
        self.assertFalse((self.root / 'o' / self.tool.SHOWN_LATER).exists())


class SecondSandboxTests(unittest.TestCase):
    def setUp(self):
        self.runner = module('remote_runner')

    def compared(self, end, left=50.0, arrays=None):
        prepared = self.runner._Prepared()
        prepared.later = (b'state', left, 'printed before\n', 'warned\n')
        prepared.beside = {'kernel.py': b'', 'ref.py': b'def'}
        with tempfile.TemporaryDirectory() as directory:
            box = mock.Mock(workspace=Path(directory))
            if arrays:
                (box.workspace / self.runner.ARRAYS).parent.mkdir(parents=True, exist_ok=True)
                (box.workspace / self.runner.ARRAYS).write_bytes(arrays)
            launch = mock.Mock(side_effect=end) if isinstance(end, Exception) else mock.Mock(return_value=(end, box))
            with mock.patch.object(self.runner, '_launch', launch):
                found = self.runner.compare_case({}, prepared, ['kernel.py', '--show', 'X'])
        found.pop('case_marks')
        self.assertIsNone(prepared.later)
        self.assertFalse(launch.call_args.kwargs['gpu'])
        return found, launch

    def test_one_outcome_from_both_parts(self):
        end = {'exit_code': 2, 'timed_out': False, 'stdout': 'tirx-showing\ntext\n', 'stderr': 'more\n'}
        found, launch = self.compared(end, arrays=b'npz')
        self.assertEqual(found, {'shown': True, 'exit_code': 2, 'timed_out': False, 'stdout': 'printed before\ntext\n',
                                 'stderr': 'warned\nmore\n', 'arrays': 'bnB6'})
        self.assertEqual(launch.call_args.kwargs['timeout'], 50 + self.runner.SHOW_START_SECONDS)
        self.assertEqual(launch.call_args.args[1], {'kernel.py': b'', 'ref.py': b'def',
                                                    '.case/' + module('run_kernel').SHOWN_LATER: b'state'})
        self.assertEqual(self.runner.SHOWING, module('run_kernel').SHOWING)
        long = {**end, 'stdout': 'tirx-showing\n' + 'x' * 30000}  # the first line is read before the text is cut
        self.assertEqual(self.compared(long)[0]['stdout'], 'x' * self.runner.TEXT_LIMIT)

    def test_the_run_hands_over_only_what_a_finished_launch_kept(self):
        for code, state, later in ((0, b'state', True), (0, None, False), (1, b'state', False), (139, b'state', False)):
            prepared = self.runner._Prepared()
            prepared.compile = {'exit_code': 0}
            prepared.proc = mock.Mock(returncode=code, communicate=lambda timeout=None: (b'said\n', b'warned\n'))
            with self.subTest(code=code, state=state), tempfile.TemporaryDirectory() as directory, \
                    mock.patch.object(tempfile, 'gettempdir', return_value=directory), \
                    mock.patch.object(self.runner, '_device_uuid', return_value='u'), \
                    mock.patch.object(self.runner, '_canary', return_value={'ok': True}):
                case = Path(directory, self.runner.CASE)
                case.mkdir()
                if state:
                    (case / self.runner.SHOWN_LATER).write_bytes(state)
                prepared.box = mock.Mock(workspace=Path(directory))
                result = self.runner.run_user(prepared, {}, {'files': {}, 'shown_later': True}, [])
                self.assertEqual((result.get('shown_later', False), prepared.later is not None), (later, later))
                if later:
                    self.assertEqual((prepared.later[0], *prepared.later[2:]), (b'state', 'said\n', 'warned\n'))
                    self.assertAlmostEqual(prepared.later[1], self.runner.RUN_SECONDS, delta=2)
                else:
                    self.assertEqual(self.runner.compare_case({}, prepared, []), {})

    def test_the_second_sandbox_gets_the_files_only_with_the_switch(self):
        runner, seen = self.runner, []
        self.assertEqual(runner.HELPERS_LATER_ENV, module('run_kernel').HELPERS_LATER_ENV)
        for manifest in ({'shown_later': True}, {'shown_later': True, 'helpers_later': True}):
            with tempfile.TemporaryDirectory() as directory:
                Path(directory, 'kernel.so').write_bytes(b'x')

                def command(*args, **kwargs):
                    seen.append((kwargs['env_extra'], dict(prepared.beside)))
                    raise InterruptedError
                prepared = runner._Prepared()
                with mock.patch.object(runner, '_user_files', return_value={'k.py': b'k', 'ref.py': b'r', 'in.npz': b'n'}), \
                        mock.patch.object(runner, '_tirx_files', return_value=({}, None)), \
                        mock.patch.object(runner, '_launch', return_value=({'exit_code': 0}, mock.Mock())), \
                        mock.patch.object(runner, '_keep_compiled', return_value=Path(directory)), \
                        mock.patch.object(runner, '_Prepared', return_value=prepared), \
                        mock.patch.object(runner, '_command', command), self.assertRaises(InterruptedError):
                    runner.compile_user({}, manifest, ['k.py', '--show', 'Y'])
        self.assertEqual(seen, [(None, {}), ({runner.HELPERS_LATER_ENV: '1'}, {'k.py': b'k', 'ref.py': b'r'})])

    def test_a_failure_of_ours_is_not_shown(self):
        end = {'exit_code': 1, 'timed_out': False, 'stdout': '', 'stderr': 'bwrap: no space'}
        for found, _ in (self.compared(end), self.compared({**end, 'stdout': 'x\ntirx-showing\n'}), self.compared(RuntimeError('no sandbox'))):
            self.assertEqual(list(found), ['case_error'])
        said = 'x' * 900 + 'run_kernel: ValueError: cannot set\n'  # run_kernel's own errors are on stdout
        error = self.compared({**end, 'stdout': said})[0]['case_error']
        self.assertTrue(error.startswith('exit 1: bwrap: no space\nstdout: x') and error.endswith('ValueError: cannot set\n'), error)

    def test_the_model_reads_the_same_text(self):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:
            self.skipTest(str(error))
        runner = gpu_run.GpuRunner.__new__(gpu_run.GpuRunner)
        runner.limit = 5
        read = lambda envelope: runner.describe(envelope, {'status': 'COMPLETED'}, 1)
        run = {'step': 'run', 'exit_code': 0, 'timed_out': False, 'stdout': '', 'stderr': '', 'shown_later': True}
        for end in ({'exit_code': 0, 'timed_out': False}, {'exit_code': 2, 'timed_out': False}, {'exit_code': 1, 'timed_out': False},
                    {'exit_code': None, 'timed_out': True}, {'exit_code': -24, 'timed_out': False}, {'exit_code': 137, 'timed_out': False},
                    {'exit_code': 139, 'timed_out': False}):
            part = {**end, 'stdout': 'text\n', 'stderr': 'said\n'}
            merged = gpu_run.rendered_outcome({'run': run, 'rendered': {'shown': True, **part}}, {'status': 'COMPLETED'})
            now, code = read({'step': 'run', **part})
            # Only a stop differs: the launch had finished.
            now = now.replace('run_kernel: the GPU launch was stopped at its time limit; the kernel may not terminate.',
                              gpu_run.EXPRESSIONS_STOPPED).replace('the GPU launch process ended', 'the expression process ended')
            self.assertEqual(read(merged), (now, code))
            self.assertEqual(gpu_run.EXPRESSIONS_STOPPED in now, end['exit_code'] in (None, -24, 137))
        for rendered in ({'case_error': 'x'}, None):
            text, code = read(gpu_run.rendered_outcome({'run': run, 'rendered': rendered}, {'status': 'COMPLETED'}))
            self.assertEqual((text.splitlines()[1:], code), ([gpu_run.NOT_SHOWN], 0))
        # Lost results are ours: the run is not counted, nor its time.
        for service, rendered, used in (('COMPLETED', {'case_error': 'exit 1: '}, 0), ('COMPLETED', None, 0),
                                        ('COMPLETED', {'shown': True, 'exit_code': 1, 'stdout': 'an error', 'stderr': ''}, 1),
                                        ('FAILED', {'case_error': 'x'}, 1)):
            with self.subTest(service=service, rendered=rendered), tempfile.TemporaryDirectory() as directory:
                runner = gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=5)
                outcome = gpu_run.rendered_outcome({'run': run, 'rendered': rendered}, {'status': service})
                clock = mock.Mock()
                token = gpu_run.episode_clock.CLOCK.set(clock)
                try:
                    with mock.patch.object(runner, 'request', return_value=(outcome, {'status': service})):
                        result, _ = asyncio.run(runner._run(['/workspace/k.py', '--show', 'Y'], {'/workspace/k.py': b''},
                                                            '/workspace/k.py', None, '/workspace/o.npz'))
                finally:
                    gpu_run.episode_clock.CLOCK.reset(token)
                self.assertEqual((runner.used, clock.exclude_since.called), (used, not used))
                self.assertTrue(result['output'].startswith(f'[GPU runs used: {used} of 5; {5 - used} left]'), result['output'])
                self.assertEqual('the run was not counted' in result['output'], not used)
        for args, later in ((['k.py', '--expect', 'Y=X'], True), (['k.py', '--show=Y'], True), (['k.py', '--save-only', 'Y'], True),
                            (['k.py', '--save', 'o.npz'], False), (['k.py', '--show', 'Y', '--bench'], False),
                            (['k.py', '--task-case', '--show', 'Y'], False), (['k.py'], False)):
            self.assertEqual(gpu_run.shown_later(args), later, args)


if __name__ == '__main__':
    unittest.main()
