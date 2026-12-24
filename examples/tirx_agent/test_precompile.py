"""Compiles prepared before the GPU lease (setup/tirx-b200/precompile.py; RL config "precompile_python").

python3 -m unittest examples.tirx_agent.test_precompile -v

The classes ending in InImage need TIRx and NVRTC (the sandbox image) and are skipped elsewhere. No test
uses a GPU: there, the judge's device is stood in for by naming its architecture for target "cuda".
"""
import enum
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import traceback
import types
import unittest
from pathlib import Path
from unittest import mock

SETUP = Path(os.environ.get('TIRX_SETUP') or Path(__file__).resolve().parents[2] / 'setup/tirx-b200')
IN_IMAGE = importlib.util.find_spec('tvm_tirx') is not None


def _module(name):
    spec = importlib.util.spec_from_file_location(name, SETUP / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Program:
    def __init__(self, number):
        self.number = number

    def __int__(self):
        return self.number


def fake_nvrtc():
    """A stand-in for cuda.bindings.nvrtc whose "binary" is a function of the source and options."""
    module = types.ModuleType('nvrtc')

    class nvrtcResult(enum.IntEnum):
        NVRTC_SUCCESS = 0
        NVRTC_ERROR_COMPILATION = 6

    ok, programs, module.compiles = nvrtcResult.NVRTC_SUCCESS, {}, 0

    def create(code, name, count, headers, names):
        programs[len(programs) + 1] = {'code': code}
        return ok, Program(len(programs))

    def compile_(prog, count, options):
        module.compiles += 1
        entry = programs[int(prog)]
        if b'bad' in entry['code']:
            entry['ProgramLog'] = b'error\0'
            return (nvrtcResult.NVRTC_ERROR_COMPILATION,)
        entry.update(ProgramLog=b'log\0', CUBIN=b'cubin' + entry['code'] + b''.join(options), PTX=b'ptx')
        return (ok,)

    module.nvrtcResult, module.nvrtcVersion = nvrtcResult, lambda: (ok, 13, 4)
    module.nvrtcCreateProgram, module.nvrtcCompileProgram = create, compile_
    module.nvrtcDestroyProgram = lambda prog: (ok,)
    module.nvrtcAddNameExpression = lambda prog, name: (ok,)
    module.nvrtcGetLoweredName = lambda prog, name: (ok, programs[int(prog)]['CUBIN'][:3])
    for what in ('ProgramLog', 'CUBIN', 'PTX'):
        def get(prog, out, what=what):
            out[:] = programs[int(prog)][what]
            return (ok,)
        setattr(module, f'nvrtcGet{what}Size', lambda prog, what=what: (ok, len(programs[int(prog)][what])))
        setattr(module, f'nvrtcGet{what}', get)
    return module


class NvrtcTest(unittest.TestCase):
    OPTIONS = [b'--gpu-architecture=sm_100a', b'-I/usr/include', b'--ptxas-options=-v']

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.precompile = _module('precompile')

    def nvrtc(self, record=False):
        module = fake_nvrtc()
        store = self.precompile.Store(str(self.directory), str(self.directory / 'events'), record)
        self.precompile.Nvrtc(module, store).install()
        return module

    def compile(self, nvrtc, code=b'#include <a>\nx', options=None, before=None):
        _, prog = nvrtc.nvrtcCreateProgram(code, b'k.cu', 0, None, None)
        if before:
            before(prog)
        options = self.OPTIONS if options is None else options
        status, = nvrtc.nvrtcCompileProgram(prog, len(options), options)
        out = {}
        for what in ('ProgramLog', 'CUBIN', 'PTX'):
            if status == 0:
                data = bytearray(getattr(nvrtc, f'nvrtcGet{what}Size')(prog)[1])
                self.assertEqual(getattr(nvrtc, f'nvrtcGet{what}')(prog, data)[0], 0)
                out[what] = bytes(data)
        return status, out, prog

    def last(self):
        return json.loads((self.directory / 'events').read_text().splitlines()[-1])

    def test_the_same_input_is_served_and_any_other_is_compiled(self):
        self.assertEqual(self.compile(self.nvrtc())[0], 0)
        self.assertEqual(self.last()['miss'], 'nothing prepared')
        _, prepared, _ = self.compile(self.nvrtc(record=True))
        nvrtc = self.nvrtc()
        _, served, prog = self.compile(nvrtc)
        self.assertEqual((served, nvrtc.compiles, 'hit' in self.last()), (prepared, 0, True))
        # A use the stored result has nothing for compiles after all.
        self.assertEqual(nvrtc.nvrtcGetLoweredName(prog, b'x')[1], b'cub')
        self.assertEqual(nvrtc.compiles, 1)
        self.compile(nvrtc, code=b'#include <a>\ny')
        self.assertEqual(self.last()['miss'], 'other source')
        self.compile(nvrtc, options=self.OPTIONS[:2])
        self.assertEqual(self.last()['miss'], 'other options')
        with mock.patch.dict(os.environ, NVRTC_APPEND_FLAGS='-G'):
            self.compile(nvrtc)
            self.assertEqual(self.last()['miss'], 'other environment')
        self.assertEqual(nvrtc.compiles, 4)

    def test_inputs_the_key_does_not_hold_are_never_stored_or_served(self):
        for record in (True, False):
            nvrtc = self.nvrtc(record)
            for reason, how in {
                    'include by quotes': {'code': b'# include "x.h"\n'},
                    'include directory': {'options': [b'-I/work/include']},
                    'option naming a file': {'options': [b'--pre-include=/work/x.h']},
                    'program setup': {'before': lambda prog: nvrtc.nvrtcAddNameExpression(prog, b'k')}}.items():
                with self.subTest(reason=reason, record=record):
                    count = nvrtc.compiles
                    self.compile(nvrtc, **how)
                    self.assertEqual((self.last()['miss'], nvrtc.compiles), (reason, count + 1))
        self.assertEqual(list(self.directory.glob('*.nvrtc')), [])

    def test_a_failed_compile_is_not_stored_and_a_damaged_file_is_a_miss(self):
        nvrtc = self.nvrtc(record=True)
        self.assertEqual(self.compile(nvrtc, code=b'bad')[0], 6)
        self.assertEqual(list(self.directory.glob('*.nvrtc')), [])
        self.compile(nvrtc)
        path, = self.directory.glob('*.nvrtc')
        for data in (b'', b'junk', path.read_bytes()[:-1]):
            path.write_bytes(data)
            nvrtc = self.nvrtc()
            self.assertEqual((self.compile(nvrtc)[1]['PTX'], nvrtc.compiles), (b'ptx', 1))
            self.assertIn('error', self.last()['miss'])


def sample(first, second=2, *, third=3):
    """The documentation stays."""
    if first == 'raise':
        raise ValueError(second)
    return dict(
        value=int(first) + second,
        third=third)


class HookTest(unittest.TestCase):
    def test_a_hooked_function_reads_the_same_in_a_traceback(self):
        precompile = _module('precompile')

        def trace(value):
            try:
                sample(value)
            except Exception:
                return traceback.format_exc()

        before = trace('raise'), trace('x')
        calls, answers = [], []
        globals()['_before'] = lambda *args: calls.append(args) or (answers.pop() if answers else None)
        globals()['_after'] = lambda: calls.append('after')
        code = sample.__code__
        try:
            sample.__code__ = precompile.hooked(sample, '_before', '_after')
            self.assertEqual((trace('raise'), trace('x')), before)
            calls.clear()
            self.assertEqual(sample(1), {'value': 3, 'third': 3})
            self.assertEqual(calls, [(1, 2, 3), 'after'])
            answers.append('stored')
            self.assertEqual(sample(1, third=4), 'stored')
            self.assertEqual(calls[2:], [(1, 2, 4)])
        finally:
            sample.__code__ = code


class RunnerTest(unittest.TestCase):
    """remote_runner's side: what is started, what is taken from the prepare sandbox, and what a failure does."""

    def prepare(self, precompile, launch=None):
        runner = _module('remote_runner')
        commands, launches = [], []
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        box = types.SimpleNamespace(workspace=Path(directory.name) / 'work', close=lambda: None)
        box.workspace.mkdir()

        def command(trusted, files, args, **options):
            commands.append(options)
            return box, [sys.executable, '-c', 'print("tirx-ready {}", flush=True); input(); print("ran")'], dict(os.environ)

        def launched(trusted, files, args, **options):
            launches.append(options)
            return launch(box, options)

        with mock.patch.object(runner, '_command', command), mock.patch.object(runner, '_launch', launched), \
                mock.patch.object(runner, '_archive_files', return_value={'k.py': b'k'}):
            prepared = runner.prepare_python({}, b'', ['a.py'], {'X': '1'}, *([precompile] if precompile else []))
        self.addCleanup(prepared.close)
        with mock.patch.object(runner, '_check_gpu', return_value=None), \
                mock.patch.object(runner, 'device_failure', side_effect=lambda code, out: (None, out)), \
                mock.patch.object(runner, '_device_uuid', return_value='u'):
            artifacts = prepared.artifacts
            names = sorted(p.name for p in artifacts.iterdir()) if artifacts else None
            result = runner.run_python(prepared, {})
        self.assertFalse(artifacts and artifacts.exists())
        self.assertEqual((result['stdout'], result['returncode']), ('ran\n', 0))
        return commands, launches, names, result['marks']

    def test_off_starts_what_it_always_did(self):
        commands, launches, names, marks = self.prepare(None)
        self.assertEqual((launches, names), ([], None))
        self.assertIsNone(commands[0].pop('artifacts'))
        self.assertEqual(commands, [{'gpu': True, 'program': (sys.executable, '/opt/trusted/tool_launcher.py', 'a.py'),
                                     'env_extra': {'X': '1', 'KCORAL_DIR': '/work', 'PYTHONUNBUFFERED': '1'}}])
        self.assertNotIn('precompile', marks)

    def test_only_named_regular_files_are_taken_from_the_prepare_sandbox(self):
        good, link, pipe = ('%064x.compile' % 1, '%064x.nvrtc' % 2, '%064x.nvrtc' % 3)

        def launch(box, options):
            self.assertIs(options['gpu'], False)
            root = box.workspace / '.prepared'
            root.mkdir()
            (root / good).write_bytes(b'data')
            (root / link).symlink_to('/etc/passwd')
            os.mkfifo(root / pipe)
            for name in ('x.compile', 'precompile.py', '%064x.py' % 4):
                (root / name).write_bytes(b'no')
            # The last two (a lone surrogate, NaN) would fail the server's encoding of the whole response.
            (root / 'events').write_text('{"step": "end"}\nnot json\n[1]\n{"step": {"a": 1}}\n'
                                         '{"step": "\\ud800"}\n{"step": NaN}\n')
            return {'exit_code': 0, 'timed_out': False}, box

        _, launches, names, marks = self.prepare({'source': 'pass', 'seconds': 40, 'mode': 'files'}, launch)
        self.assertEqual(names, [good, 'precompile.py'] if good < 'precompile.py' else ['precompile.py', good])
        record = marks['precompile']['prepare']
        self.assertEqual((record['files'], record['events'], record.get('error')), (1, [{'step': 'end'}], None))
        self.assertEqual(launches[0]['timeout'], 60)
        self.assertEqual(launches[0]['program'][1:], ('/opt/artifacts/precompile.py', '/work/.prepared', '40', 'files',
                                                      '/opt/trusted/tool_launcher.py', 'a.py'))

    def test_a_failed_or_timed_out_prepare_step_changes_nothing_for_the_script(self):
        def fails(box, options):
            raise OSError('no space')

        def nothing(box, options):
            return {'exit_code': None, 'timed_out': True}, box

        def linked(box, options):
            (box.workspace / '.prepared').symlink_to('/etc')
            return {'exit_code': 0, 'timed_out': False}, box

        for launch in (fails, nothing, linked):
            with self.subTest(launch.__name__):
                _, _, names, marks = self.prepare({'source': 'pass', 'seconds': 40, 'mode': 'files'}, launch)
                self.assertEqual(names, ['precompile.py'])
                self.assertEqual(marks['precompile']['prepare']['files'], 0)


class RequestTest(unittest.TestCase):
    def program(self, **options):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:  # the controller environment (kcoral) is not installed here
            self.skipTest(str(error))
        with tempfile.TemporaryDirectory() as directory:
            runner = gpu_run.GpuRunner('http://127.0.0.1:1', directory, **options)
            found = []
            with mock.patch.object(runner, 'execute', lambda p, *args: found.append((p, args))):
                for request in ({'tool': 'kcoral_python', 'arguments': ['a.py']},
                                {'tool': 'kcoral_compute_sanitizer', 'arguments': ['python', 'a.py'], 'fetch': []}):
                    runner.tool_request(request, b'tar')
                runner.request({'k.py': b'k'}, ['k.py'], None)
        return gpu_run, found

    @staticmethod
    def shape(program):
        return repr([(type(i).__name__, vars(i) if hasattr(i, '__dict__') else str(i)) for i in program.instructions])

    def test_off_sends_the_same_program_and_on_changes_kcoral_python_only(self):
        gpu_run, off = self.program()
        _, default = self.program(precompile=False)
        _, on = self.program(precompile='files')
        marker = 'Compiles prepared before the GPU lease for a kcoral_python request'
        self.assertEqual([self.shape(p) for p, _ in off], [self.shape(p) for p, _ in default])
        self.assertFalse(any(marker in self.shape(p) for p, _ in off))
        self.assertEqual([marker in self.shape(p) for p, _ in on], [True, False, False])
        self.assertEqual([args for _, args in off][1:], [args for _, args in on][1:])
        self.assertGreater(on[0][1][0], off[0][1][0])


# ---- in the image ---------------------------------------------------------------------------------------

TWO = (Path(__file__).with_name('testdata') / 'run_kernel/two.py')

# What the judge's device does for target "cuda", which here has no device to ask.
DEVICE = """
from tvm_tirx.target import Target
def _named(init):
    def target(self, target, host=None):
        init(self, {'kind': 'cuda', 'arch': 'sm_100a'} if isinstance(target, str) and target == 'cuda' else target, host)
    return target
Target.__init__ = _named(Target.__init__)
"""
# Everything a script can get from an Executable, short of launching it: printed, for the runs to be compared.
SHOW = """
import hashlib, sys, tempfile, traceback
import tvm_ffi, tvm_tirx as tvm
sys.path.insert(0, '')
TARGET = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
def show(name, e):
    m, path = e.mod, tempfile.mkdtemp() + '/a.so'
    e.export_library(path)
    lib = tvm_ffi.load_module(path)
    said = []
    for call in (e, e['first' if 'second' not in name else 'second'], lib.main):
        try: call(1)
        except Exception as error: said.append(repr(error))
    packed = tvm_ffi.get_global_func('runtime.ModulePackImportsToTensor')
    print(name, type(e), m.kind, [i.kind for i in m.imports], lib.kind, e.jit() is m, said, sorted(vars(e)))
    for part in (m.inspect_source('ll').encode(), packed(m).numpy().tobytes(), m.imports[0].inspect_source('cuda').encode(),
                 m.imports[0].inspect_source('backend_config').encode()):
        print(len(part), hashlib.sha256(part).hexdigest())
"""


@unittest.skipUnless(IN_IMAGE, 'needs TIRx (the sandbox image)')
class InImage(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.work = self.root / 'work'
        self.work.mkdir()
        self.write('kernel.py', TWO.read_text())

    def write(self, name, text):
        (self.work / name).write_text(text)

    def events(self, path):
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def prepare(self, seconds=100, mode='files', script='s.py'):
        done = subprocess.run([sys.executable, '-B', str(SETUP / 'precompile.py'), str(self.root / 'out'), str(seconds), mode,
                               str(SETUP / 'tool_launcher.py'), script], cwd=self.work, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, '', ''))
        return self.events(self.root / 'out/events')

    def stored(self, suffix='compile'):
        return len(list((self.root / 'out').glob('*.' + suffix)))

    def run_script(self, prepared, before=''):
        """(exit code, stdout, stderr, compile events) of s.py as the launcher runs it after go."""
        events = self.root / 'script-events'
        events.unlink(missing_ok=True)
        code = textwrap.dedent(f"""
            import importlib, os, sys
            sys.path.insert(0, {str(SETUP)!r})
            import tool_launcher
            for name in tool_launcher.PRELOAD: importlib.import_module(name)
        """) + DEVICE + before
        if prepared:
            code += f"\nimport precompile\nprecompile.install({str(self.root / 'out')!r}, {str(events)!r})\n"
        code += "\ntool_launcher.run(['s.py'])\n"
        launcher = self.root / 'launch.py'
        launcher.write_text(code)
        done = subprocess.run([sys.executable, '-B', str(launcher)], cwd=self.work, capture_output=True, text=True)
        text = lambda t: re.sub(r'\[\d\d:\d\d:\d\d\] ', '', t)  # the compiler's log times
        clean = lambda t: re.sub(r'(launch.py", line )\d+', r'\1N', re.sub(r'0x[0-9a-f]+', '0x', text(t)))
        return done.returncode, clean(done.stdout), clean(done.stderr), [e for e in self.events(events)
                                                                          if e['step'] == 'compile' and 'done' not in e]

    def both(self, script):
        """The script's compile events, after checking that its output is the same with and without them."""
        self.write('s.py', script)
        plain, prepared = self.run_script(False), self.run_script(True)
        self.assertEqual(plain[:3], prepared[:3])
        return prepared

    def test_two_kernels_both_styles_and_everything_the_result_is_used_for(self):
        self.write('s.py', SHOW + """
from kernel import first, second
show('first', first.compile())
show('second', second.compile())
show('first again', first.compile(TARGET))
show('first by tvm.compile', tvm.compile(tvm.IRModule({'main': first.func}), target=TARGET))
show('second by name', tvm.compile(tvm.IRModule({'main': second.func}), target='cuda'))
print(len(first.source()))
""")
        events = self.prepare()
        self.assertEqual([e['kernels'] for e in events if e['step'] == 'load'], [2])
        self.assertEqual((self.stored(), self.stored('nvrtc')), (2, 2))
        self.assertFalse([e for e in events if 'unprepared' in e])
        code, _, _, compiles = self.both((self.work / 's.py').read_text())
        self.assertEqual((code, len(compiles), all('hit' in e for e in compiles)), (0, 6, True), compiles)

    def test_the_kernels_runner_style(self):
        script = SHOW + """
from tirx_kernels import runner
from kernel import first
try: runner.compile_kernel(first.func)
except Exception as error: print(type(error))  # no device to ask here
show('first', runner.compile_kernel(first.func, backend_config={'cuda': {'arch': 'sm_100a'}}))
"""
        self.write('s.py', script)
        self.prepare()
        self.assertEqual((self.stored(), self.stored('nvrtc')), (2, 2))
        _, _, _, compiles = self.both(script)
        self.assertIn('hit', compiles[-1])

    def test_each_kind_of_miss_compiles_as_before(self):
        self.write('s.py', '')
        self.prepare()
        load = SHOW + 'from kernel import first, second\n'
        for script, reason in (
                # The same kernel in a module of another name: another IR, but the same CUDA source.
                ("show('first', tvm.compile(tvm.IRModule({'other': first.func}), target=TARGET))", 'other ir'),
                ("t = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a', 'backend_config': {'cuda': {'ptxas': []}}})\n"
                 "show('first', first.compile(t))", 'other target'),
                ("t = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_90a'})\nshow('first', first.compile(t))", 'other target'),
                ("with tvm.transform.PassContext(opt_level=0): show('first', first.compile())", 'pass context'),
                ("import tvm_tirx.tirx.compilation_pipeline as p\nold = p.finalize_host_passes\n"
                 "p.finalize_host_passes = lambda: old()\nshow('first', first.compile())", 'changed library'),
                ("import tvm_tirx.backend.cuda.ptx.render as r\nold = r.render_variant\n"
                 "def new(*a, **k):\n    print('called'); return old(*a, **k)\n"
                 "import tvm_tirx.backend.cuda.ptx.engine as n\nn.render_variant = new\nshow('first', first.compile())",
                 'changed library'),
                ("import os\nos.environ['TVM_TIRX_PRINT_AFTER_DISPATCH_OPS'] = '1'\nshow('first', first.compile())",
                 'other environment'),
                ("tvm_ffi.register_global_func('tvm_callback_cuda_postproc', lambda code, target: code + '// mine')\n"
                 "show('first', first.compile())", 'source callback'),
                ("import tirx_kernels.tirx_lite as txl\n@txl.kernel()\ndef first(Y: txl.Tensor((32,), 'float32')):\n"
                 "    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))\n"
                 "    txl.ptx.st.global_.f32(Y.ptr_to([txl.thread_id()]), txl.float32(3.0))\n"
                 "show('first', first.compile())", 'other ir')):
            with self.subTest(script=script):
                code, _, stderr, compiles = self.both(load + script)
                self.assertEqual(code, 0, stderr)
                self.assertEqual([e.get('miss') for e in compiles], [reason])

    def test_compile_errors_read_the_same(self):
        self.write('s.py', '')
        self.prepare()
        for script in ("first.compile('no such target')", "tvm.compile(1, target=TARGET)",
                       "tvm.tirx.compile(first.mod, target=TARGET, pipeline='none')",
                       "tvm.tirx.compile(first.mod, target=TARGET, nothing=1)",
                       "first.compile({'kind': 'cuda', 'arch': 'sm_100a', 'backend_config': {'cuda': {'nvrtc': ['--bad']}}})"):
            with self.subTest(script=script):
                code, _, stderr, _ = self.both(SHOW + 'from kernel import first, second\n' + script)
                self.assertEqual(code, 1)
                self.assertIn('Traceback', stderr)

    def test_files_that_raise_print_exit_or_use_the_gpu(self):
        self.write('a_raises.py', 'import tirx_kernels.tirx_lite as txl\nraise RuntimeError("no")')
        self.write('b_exits.py', 'import tirx_kernels.tirx_lite as txl, sys\nsys.exit(3)')
        self.write('c_cuda.py', 'import tirx_kernels.tirx_lite as txl, torch\nx = torch.zeros(1, device="cuda")')
        self.write('d_prints.py', TWO.read_text().replace('1.0', '5.0').replace('2.0', '6.0')
                   + '\nprint("loud"); import sys, os; print("loud", file=sys.stderr); os.write(1, b"loud")\n')
        self.write('s.py', 'import d_prints')
        events = self.prepare()
        loaded = {e['file']: e.get('error', e.get('kernels')) for e in events if e['step'] == 'load'}
        self.assertEqual({k: v for k, v in loaded.items() if k != 'c_cuda.py'},
                         {'a_raises.py': 'RuntimeError', 'b_exits.py': 'SystemExit', 'd_prints.py': 2, 'kernel.py': 2})
        self.assertIsInstance(loaded['c_cuda.py'], str)  # Torch refuses: there is no device
        self.assertEqual(next(e['file'] for e in events if e['step'] == 'load'), 'd_prints.py')  # the script's own first
        self.assertEqual(self.stored(), 4)
        self.assertEqual((events[-1]['step'], events[-1]['gpu']), ('end', '{}'))

    def test_a_file_whose_kernel_cannot_be_traced_prepares_nothing(self):
        self.write('kernel.py', TWO.read_text().replace('txl.ptx.st.global_.f32(Y.ptr_to([txl.thread_id()]), txl.float32(2.0))',
                                                         'raise ValueError("untraceable")'))
        self.write('s.py', '')
        events = self.prepare()
        self.assertEqual([e.get('error') for e in events if e['step'] == 'load'], ['ValueError'])
        self.assertEqual(self.stored(), 0)
        _, _, _, compiles = self.both('import tvm_tirx\ntry:\n    import kernel\nexcept ValueError as e: print(e)')
        self.assertEqual(compiles, [])

    def test_no_compile_starts_past_the_deadline(self):
        self.write('s.py', '')
        self.prepare(seconds=0)
        self.assertEqual(self.stored(), 0)
        _, _, _, compiles = self.both(SHOW + "from kernel import first\nshow('first', first.compile())")
        self.assertEqual([e['miss'] for e in compiles], ['nothing prepared'])

    def test_the_script_mode_finds_kernels_made_in_the_script(self):
        script = SHOW + """
from kernel import first
import tirx_kernels.tirx_lite as txl
def make(value):
    @txl.kernel()
    def first(Y: txl.Tensor((32,), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        txl.ptx.st.global_.f32(Y.ptr_to([txl.thread_id()]), txl.float32(value))
    return first
show('first', make(7.0).compile())
show('first', tvm.tirx.compile(first.func, target='cuda'))
"""
        self.write('s.py', script)
        self.prepare(mode='script')
        _, _, _, compiles = self.both(script)
        self.assertEqual(['hit' in e for e in compiles], [True, True], compiles)


if __name__ == '__main__':
    unittest.main()
