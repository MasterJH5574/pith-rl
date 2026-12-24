"""The ld.local/st.local fix of the installed TIRx (tvm_tirx_patch.py): one copy for the image and the GPU machine."""
import asyncio
import dataclasses
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from .gpu_run import GpuRunner, TRUSTED
from .kcoral_evaluator import EvaluationInfrastructureError
from .performance_reward import COMPILER
from .test_b200 import DIGESTS, evaluate, judge_hashes, make_evaluator

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
# The fix's commit in the TVM fork; the test that reads it runs where TIRX_TVM_FORK is a clone that has it.
FORK_COMMIT = 'd27846f487789f906f7bd91b1dbd138aeefdc136'
FORK = os.environ.get('TIRX_TVM_FORK')


def module(name):
    spec = importlib.util.spec_from_file_location(f'{name}_under_test', BASE / f'{name}.py')
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


PATCH = module('tvm_tirx_patch')


def installed():
    """The installed tvm_tirx when it is one the patch knows, else None."""
    spec = importlib.util.find_spec('tvm_tirx')
    package = Path(spec.origin).parent if spec is not None and spec.origin else None
    if package is None:
        return None
    try:
        PATCH.patched_files(package)
    except PATCH.UnknownTirx:
        return None
    return package


def original(directory):
    """The pinned files under ``directory``: the installed ones, with the patch undone when it is in."""
    package = installed()
    for file in PATCH.SOURCE_SHA256:
        text = (package / file).read_text()
        for name, old, new in reversed(PATCH.PATCHES):
            if name == file and PATCH._sha256({file: text.encode()})[file] != PATCH.SOURCE_SHA256[file]:
                text = text.replace(new, old)
        (directory / file).parent.mkdir(parents=True, exist_ok=True)
        (directory / file).write_text(text)
    return directory


@unittest.skipIf(installed() is None, 'the pinned tvm_tirx is not installed')
class PatchTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.package = original(self.directory / 'tvm_tirx')

    def files(self):
        return {file: (self.package / file).read_bytes() for file in PATCH.SOURCE_SHA256}

    def test_the_image_step_writes_the_files_that_the_gpu_machine_mounts(self):
        mounted = PATCH.patched_files(self.package)
        record = self.directory / 'record.json'
        subprocess.run([sys.executable, BASE / 'tvm_tirx_patch.py', self.package, record], check=True, capture_output=True)
        self.assertEqual(self.files(), mounted)
        self.assertEqual(json.loads(record.read_text())['sha256'], PATCH.PATCHED_SHA256)
        self.assertEqual(PATCH.patched_files(self.package), {})  # a second time there is nothing to do
        subprocess.run([sys.executable, BASE / 'tvm_tirx_patch.py', self.package, record], check=True, capture_output=True)
        self.assertEqual(self.files(), mounted)

    @unittest.skipUnless(FORK, 'no clone of the TVM fork')
    def test_the_patched_files_are_those_of_the_fork_commit(self):
        for file, data in PATCH.patched_files(self.package).items():
            shown = subprocess.run(['git', '-C', FORK, 'show', f'{FORK_COMMIT}:python/tvm_tirx/{file}'], check=True,
                                   capture_output=True)
            self.assertEqual(shown.stdout, data)

    def test_the_release_pins_the_patched_files(self):
        """One commit moves the TIRx patch and the harness that knows its operation (check_numsim_frontend.py)."""
        release = json.loads((BASE / 'rl/release.json').read_text())
        self.assertEqual(release['tvm_tirx']['patched_sha256'], PATCH.PATCHED_SHA256)

    def test_another_tirx_with_the_fix_is_left_alone(self):
        engine = self.package / 'backend/cuda/ptx/engine.py'
        engine.write_text(PATCH.patched_files(self.package)['backend/cuda/ptx/engine.py'].decode() + '# newer\n')
        before = self.files()
        PATCH.main(self.package, self.directory / 'record.json')
        self.assertEqual(self.files(), before)

    def test_another_tirx_without_the_fix_stops_the_image_build(self):
        engine = self.package / 'backend/cuda/ptx/engine.py'
        engine.write_text(engine.read_text() + '# newer\n')
        before = self.files()
        done = subprocess.run([sys.executable, BASE / 'tvm_tirx_patch.py', self.package, self.directory / 'record.json'],
                              capture_output=True, text=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('lacks the ld.local/st.local fix', done.stderr)
        self.assertEqual(self.files(), before)
        self.assertFalse((self.directory / 'record.json').exists())
        shutil.rmtree(self.package)
        with self.assertRaises(PATCH.UnknownTirx):
            PATCH.patched_files(self.package)


@unittest.skipIf(installed() is None, 'the pinned tvm_tirx is not installed')
class GpuMachineTests(unittest.TestCase):
    """remote_runner: the same files in every sandbox of the model's runs, and a service failure without them."""

    def setUp(self):
        self.runner = module('remote_runner')
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.package = original(self.root / 'site/tvm_tirx')
        (self.package / '__init__.py').write_text('')
        self.trusted = {**dict.fromkeys(self.runner.TRUSTED, ''),
                        'tvm_tirx_patch.py': (BASE / 'tvm_tirx_patch.py').read_text()}
        root = self.root

        class Sandbox:
            def __init__(self, readonly):
                self.root = Path(tempfile.mkdtemp(dir=root))
                self.workspace = self.root / 'work'
                self.workspace.mkdir()

            def command(self, gpu, program):
                return ['bwrap', '--remount-ro', '/', '--', *program]

            def close(self):
                shutil.rmtree(self.root, ignore_errors=True)

        base = types.SimpleNamespace(_LOADED_LIBS={'tvm_tirx_compiler': types.SimpleNamespace(_name=str(root / 'x.so'))})
        tvm = types.SimpleNamespace(__file__=str(self.package / '__init__.py'), base=base)
        self.enterContext(mock.patch.dict(sys.modules, {
            'tvm_tirx': tvm, 'tvm_tirx.base': base, 'kcoral': types.ModuleType('kcoral'),
            'kcoral.support': types.ModuleType('kcoral.support'),
            'kcoral.support.sandbox': types.SimpleNamespace(Sandbox=Sandbox)}))

    def unknown(self):
        engine = self.package / 'backend/cuda/ptx/engine.py'
        engine.write_text(engine.read_text() + '# newer\n')

    def mounts(self):
        """{installed file: (what the sandbox sees there, how it is bound)}"""
        box, cmd, _ = self.runner._command(self.trusted, {}, ['--stage', 'compile'], gpu=False)
        self.addCleanup(box.close)
        self.assertLess(max(i for i, a in enumerate(cmd) if a == '--ro-bind'), cmd.index('--remount-ro'))
        return {cmd[i + 2]: (Path(cmd[i + 1]).read_bytes(), cmd[i]) for i, a in enumerate(cmd)
                if a in ('--ro-bind', '--bind') and cmd[i + 2].startswith(str(self.package))}

    def test_every_sandbox_sees_the_fixed_files_read_only(self):
        fixed = PATCH.patched_files(self.package)
        self.assertEqual(self.mounts(), {str(self.package / f): (data, '--ro-bind') for f, data in fixed.items()})
        # The machine's own files stay as they are.
        self.assertEqual(PATCH.patched_files(self.package), fixed)

    def test_a_tirx_with_the_fix_is_used_as_it_is(self):
        PATCH.main(self.package, self.root / 'record.json')
        self.assertEqual(self.mounts(), {})
        self.assertIsNone(self.runner._tirx_files(self.trusted)[1])

    def test_an_unknown_tirx_is_the_services_failure(self):
        self.unknown()
        prepared = self.runner.compile_user(self.trusted, {'files': {}}, ['k.py'])
        self.assertEqual(prepared.result['step'], 'unavailable')
        self.assertRegex(prepared.result['error'], "^this machine's TIRx cannot be used: .* lacks the ld.local/st.local fix")
        with mock.patch.object(self.runner, '_unhealthy_path', return_value=self.root / 'none'):
            self.assertEqual(self.runner.run_user(prepared, self.trusted, {'files': {}}, ['k.py'])['step'], 'unavailable')
            self.assertEqual(self.runner._check_gpu(self.trusted, {})['step'], 'unavailable')
        application = self.runner._run_kernel_application(self.trusted, {'k.py': b''}, ['python', 'run_kernel.py', 'k.py'])
        self.assertEqual(application[2]['step'], 'unavailable')
        self.assertEqual(self.mounts(), {})  # the GPU check itself still runs

    def test_a_missing_tirx_is_the_services_failure(self):
        """Not installed, or with a library that does not load (tvm_ffi raises a RuntimeError or an OSError)."""
        def broken(error):
            class Finder:
                @staticmethod
                def find_spec(name, path=None, target=None):
                    if name == 'tvm_tirx':
                        raise error
            return Finder
        for error in (ImportError('none'), RuntimeError('cannot find the library'), OSError('undefined symbol')):
            with self.subTest(error=error), mock.patch.dict(sys.modules), \
                    mock.patch.object(sys, 'meta_path', [broken(error), *sys.meta_path]), \
                    mock.patch.object(self.runner, '_unhealthy_path', return_value=self.root / 'none'):
                del sys.modules['tvm_tirx']
                prepared = self.runner.compile_user(self.trusted, {'files': {}}, ['k.py'])
                self.assertEqual(self.runner._check_gpu(self.trusted, {})['step'], 'unavailable')
                result = self.runner.run_user(prepared, self.trusted, {'files': {}}, ['k.py'])
            self.assertEqual((result['step'], result['tirx_sha256']), ('unavailable', None))
            self.assertTrue(result['error'].startswith("this machine's TIRx cannot be used: it cannot be imported"))

    def test_every_gpu_result_names_the_tirx_files_in_use(self):
        unavailable = {'step': 'unavailable'}
        calls = {'run_user': (None, self.trusted, {}, []), 'run_python': (None, self.trusted),
                 'ncu': (self.trusted, b'', [], [], {}, {}), 'nsys': (self.trusted, b'', [], [], {}, {}),
                 'compute_sanitizer': (self.trusted, b'', [], {}, {}), 'iket': (self.trusted, b'', {}, {})}
        for name, args in calls.items():
            entry = self.runner._names_tirx(mock.create_autospec(getattr(self.runner, name).__wrapped__,
                                                                 return_value=unavailable))
            self.assertEqual(entry(*args), {**unavailable, 'tirx_sha256': PATCH.PATCHED_SHA256})
        PATCH.main(self.package, self.root / 'record.json')  # a TIRx that has the fix itself
        self.assertEqual(self.runner._tirx_sha256(self.trusted), PATCH.PATCHED_SHA256)
        self.unknown()
        self.assertNotEqual(self.runner._tirx_sha256(self.trusted), PATCH.PATCHED_SHA256)

    def test_the_client_sends_the_patch(self):
        self.assertEqual(set(TRUSTED), set(self.runner.TRUSTED))
        self.assertEqual(TRUSTED['tvm_tirx_patch.py'], BASE / 'tvm_tirx_patch.py')


class NeverTheKernelsTests(unittest.TestCase):
    """With no TIRx, or an unknown one, on the GPU machine a kernel gets no verdict, so never -1."""

    def test_the_models_run_is_not_counted(self):
        envelope = {'step': 'unavailable', 'error': 'x is not the pinned TIRx and lacks the ld.local/st.local fix'}
        with tempfile.TemporaryDirectory() as directory:
            runner = GpuRunner('http://judge', directory)
            with mock.patch.object(runner, 'request', return_value=(envelope, {'status': 'COMPLETED'})):
                result, writes = asyncio.run(runner._run(['/workspace/k.py'], {'/workspace/k.py': b''}, '/workspace/k.py',
                                                         None, '/workspace/run-output.npz'))
        self.assertEqual((runner.used, writes), (0, []))
        self.assertIn('nothing ran and the run was not counted', result['output'])

    def test_an_evaluation_ends_without_a_report(self):
        missing = "ModuleNotFoundError: No module named 'tvm_tirx'"
        failed = {'status': 'FAILED', 'error': missing}

        def exited(evaluator):
            return {'status': 'COMPLETED', 'results': {'evaluation': {
                'exit_code': 1, 'stdout': '', 'stderr': missing, 'source_hashes': judge_hashes(evaluator, 'source'),
                'device_uuid': evaluator.expected_device_uuid, 'isolation': 'test', 'artifact_sha256': DIGESTS}}}
        for versions, outcome in (({}, None), ({'tvm_tirx': 'another'}, None), ({'tvm_tirx': COMPILER}, lambda e: failed),
                                  ({'tvm_tirx': COMPILER}, exited)):
            with self.subTest(versions=versions, outcome=outcome), tempfile.TemporaryDirectory() as directory:
                evaluator = make_evaluator(directory)
                client = mock.MagicMock()
                client.__enter__.return_value = client
                client.health.return_value = {'versions': versions, 'target': {'arch': 'sm_100a'}, 'instance_id': 'test'}
                if outcome is not None:
                    client.execute.return_value = Result(**outcome(evaluator))
                with mock.patch.dict(os.environ, {'TIRX_RL_RUNTIME': directory}), \
                        mock.patch('examples.tirx_agent.kcoral_evaluator.Client', return_value=client), \
                        self.assertRaises(EvaluationInfrastructureError):
                    evaluate(evaluator, 'source', Path(directory) / 'evaluation')
                self.assertEqual(client.execute.called, outcome is not None)
                self.assertFalse((Path(directory) / 'evaluation.json').exists())  # nothing that could be scored


@dataclasses.dataclass
class Result:
    status: str
    results: dict = None
    error: str = None
    request_id: str = 'r'


PROBE = '''
import sys
import tvm_tirx
from tvm_tirx.script import tirx as T

@T.function
def kernel(out: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    shared = T.alloc_tensor(ty_args=[T.Tensor((32,), "uint32", scope="shared")])
    array = T.alloc_local((8,), "uint32")
    LOCAL
    T.ptx.st.shared.u32(shared.ptr_to([lane]), array[0])
    T.ptx.st.global_.u32(out.ptr_to([lane]), array[1])

target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a"})
print(tvm_tirx.compile(tvm_tirx.IRModule({"main": kernel}), target=target).mod.imports[0].inspect_source("cuda"))
'''


@unittest.skipIf(installed() is None, 'the pinned tvm_tirx is not installed')
class CompileTests(unittest.TestCase):
    """What the two versions print. Start and library kernels were compared by hand with the whole package."""

    def test_only_a_local_access_by_pointer_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            sources = {}
            for side in ('pinned', 'fixed'):
                shutil.copytree(installed(), site / side / 'tvm_tirx', symlinks=True)
                original(site / side / 'tvm_tirx')
            PATCH.main(site / 'fixed/tvm_tirx', site / 'record.json')
            for name, line in (('plain', 'array[0] = T.uint32(1)'),
                               ('local', 'T.ptx.st.local.u32(array.ptr_to([lane % 8]), T.uint32(1))')):
                (site / f'{name}.py').write_text(PROBE.replace('LOCAL', line))
                for side in ('pinned', 'fixed'):
                    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(site / side), *sys.path])}
                    sources[name, side] = subprocess.run([sys.executable, site / f'{name}.py'], env=env,
                                                         capture_output=True, text=True)
                    self.assertEqual(sources[name, side].returncode, 0, sources[name, side].stderr)
                    sources[name, side] = sources[name, side].stdout
        self.assertEqual(sources['plain', 'pinned'], sources['plain', 'fixed'])
        self.assertNotIn('cvta.to.local', sources['local', 'pinned'])
        self.assertIn('cvta.to.local.u64 %0, %1;', sources['local', 'fixed'])


if __name__ == '__main__':
    unittest.main()
