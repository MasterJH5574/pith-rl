"""A run's --save-only, --expect and --show evaluated after the GPU lease (run_kernel.show_later, remote_runner._show_later):
what the model reads is what the run itself would have printed."""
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
]
NOW = [  # under the lease, as before
    [], ['--bench', '--expect', 'Y=X*2'], ['--profile', '--show', 'Y'], ['--expect', 'Y=ref.double(X)'],
    ['--set', 'H=ref.double(np.ones((4, 4)))', '--show', 'H'], ['--show', '__import__("math").pi'],
    ['--set', 'H=np.broadcast_to(np.arange(4), (4, 4))', '--show', 'H'], ['--show', 'np.load("/nothing.npy")'],
]


@unittest.skipIf(ml_dtypes is None, 'ml_dtypes is not installed')
class SameTextTests(unittest.TestCase):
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
        with mock.patch.object(tool, 'gpu_stage', gpu_stage), contextlib.redirect_stdout(printed), \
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
        # A new process without FILE, as in the second sandbox.
        ended = subprocess.run([sys.executable, str(SETUP / 'run_kernel.py'), '--stage', 'compare', '--compiled', str(out),
                                str(self.root / 'gone/kernel.py'), *args, '--save', str(self.root / 'out.npz')],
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
        self.assertEqual(list(launch.call_args.args[1]), ['.case/' + module('run_kernel').SHOWN_LATER])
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

    def test_a_failure_of_ours_is_not_shown(self):
        end = {'exit_code': 1, 'timed_out': False, 'stdout': '', 'stderr': 'bwrap: no space'}
        for found, _ in (self.compared(end), self.compared({**end, 'stdout': 'x\ntirx-showing\n'}), self.compared(RuntimeError('no sandbox'))):
            self.assertEqual(list(found), ['case_error'])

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
        for args, later in ((['k.py', '--expect', 'Y=X'], True), (['k.py', '--show=Y'], True), (['k.py', '--save-only', 'Y'], True),
                            (['k.py', '--save', 'o.npz'], False), (['k.py', '--show', 'Y', '--bench'], False),
                            (['k.py', '--task-case', '--show', 'Y'], False), (['k.py'], False)):
            self.assertEqual(gpu_run.shown_later(args), later, args)


if __name__ == '__main__':
    unittest.main()
