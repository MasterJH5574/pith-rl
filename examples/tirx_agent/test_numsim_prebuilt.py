"""Image-baked NumSim build cache: export, fail-closed seeding, miss detection, unchanged reports."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from . import enroot_worker as worker
from .checked_evaluator import CheckedEvaluator, split_gate_timing
from .enroot_environment import EnrootEnvironment, numsim_layer
from .environment import SandboxInfrastructureError


def fake_build(root):
    """A gate build cache shaped like the harness's: two dependency builds plus per-kernel state."""
    build = Path(root) / 'build'
    for key, payload in (('a' * 64, b'engine analysis-core'), ('b' * 64, b'engine analysis')):
        deps = build / 'cargo-target' / key / 'release' / 'deps'
        deps.mkdir(parents=True)
        (deps / 'libnumsim_engine-1.rlib').write_bytes(payload * 1000)
        (deps / 'libpyo3-2.rlib').write_bytes(b'pyo3')
        os.symlink('deps/libpyo3-2.rlib', deps.parent / 'libpyo3.rlib')
        (build / 'dependencies' / key).mkdir(parents=True)
        (build / 'dependencies' / key / 'manifest.json').write_text(json.dumps({'cache_key': key}))
    (build / 'artifacts' / 'kernel').mkdir(parents=True)
    (build / 'artifacts' / 'kernel' / 'module.so').write_bytes(b'reference kernel artifact')
    (build / 'locks').mkdir()
    os.utime(build / 'cargo-target' / ('a' * 64) / 'release' / 'deps' / 'libpyo3-2.rlib', ns=(10**18, 10**18))
    return build


class RootfsListingTests(unittest.TestCase):
    """The check that a prebuild changed nothing in a rootfs on which other containers start meanwhile."""

    def setUp(self):
        path = Path(__file__).parents[2] / 'setup/tirx-b200/rl/prebuild_numsim_cache.py'
        spec = importlib.util.spec_from_file_location('prebuild_numsim_cache', path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def changed(self, *names, gone=()):
        with tempfile.TemporaryDirectory() as directory:
            (etc := Path(directory, 'etc')).mkdir()
            before, lstat = self.module.listing(directory), os.lstat
            for name in names:
                (etc / name).touch()

            def listed(path):
                if os.path.basename(path) in gone:  # its container has finished starting since the directory was read
                    raise FileNotFoundError(path)
                return lstat(path)
            with patch.object(self.module.os, 'lstat', listed):
                return self.module.changes(before, self.module.listing(directory))

    def test_the_start_of_another_container_is_no_change(self):
        copies = ('.passwd.S7Oq9F', '.group.xY4KYW', '.group.xY4KYW-', '.passwd.S7Oq9F.lock')
        self.assertEqual(self.changed(*copies), [])
        self.assertEqual(self.changed(*copies, gone=copies), [])

    def test_every_other_file_is_one(self):
        names = ('.group.xY4KYWz', '.passwd.', '.shadow.S7Oq9F', 'passwd.S7Oq9F', 'shadow')
        self.assertEqual(self.changed(*names), sorted(f'etc/{name}' for name in names))


class PrebuiltSeedTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.build = fake_build(self.root)
        self.exported = worker.export_build_cache(self.build, self.root / 'seed')
        self.workspace = self.root / 'workspace'
        self.workspace.mkdir()

    def tearDown(self):
        for path in self.root.rglob('*'):
            if not path.is_symlink():
                path.chmod(0o700)
        self.directory.cleanup()

    def test_export_then_seed_reproduces_dependency_build_only(self):
        self.assertEqual(self.exported['dependency_keys'], ['a' * 64, 'b' * 64])
        self.assertEqual(self.exported['manifest_sha256'],
                         hashlib.sha256((self.root / 'seed/manifest.json').read_bytes()).hexdigest())
        seed = worker.seed_build_cache(self.root / 'seed', self.exported['manifest_sha256'], self.workspace)
        self.assertTrue(seed['seeded'], seed)
        seeded = self.workspace / worker.BUILD_CACHE
        for part in worker.SEED_PARTS:
            for path in (self.build / part).rglob('*'):
                copy = seeded / path.relative_to(self.build)
                if path.is_symlink():
                    self.assertEqual(os.readlink(copy), os.readlink(path))
                elif path.is_file():
                    self.assertEqual(copy.read_bytes(), path.read_bytes())
                    self.assertEqual(copy.stat().st_mtime_ns, path.stat().st_mtime_ns)
        self.assertFalse((seeded / 'artifacts').exists())
        self.assertFalse((seeded / 'locks').exists())
        # The harness requires an owner-only, writable cache root.
        for directory in (seeded.parent, seeded):
            self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
        probe = seeded / 'cargo-target' / ('a' * 64) / 'release' / 'deps' / 'libpyo3-2.rlib'
        self.assertTrue(os.access(probe, os.W_OK))

    def test_layer_seed_is_pinned_by_its_manifest_hash(self):
        seed = worker.seed_from_layer(self.root / 'seed', self.exported['manifest_sha256'], self.workspace)
        self.assertTrue(seed['seeded'], seed)
        self.assertEqual(seed['layer'], str(self.root / 'seed'))

    def test_layer_without_pin_or_with_another_pin_fails_closed(self):
        self.assertCold(worker.seed_from_layer(self.root / 'seed', None, self.workspace))
        self.assertCold(worker.seed_from_layer(self.root / 'seed', '0' * 64, self.workspace))

    def assertCold(self, seed):
        self.assertFalse(seed['seeded'])
        self.assertFalse((self.workspace / '.cache').exists())

    def test_manifest_hash_mismatch_fails_closed(self):
        self.assertCold(worker.seed_build_cache(self.root / 'seed', '0' * 64, self.workspace))
        self.assertCold(worker.seed_build_cache(self.root / 'seed', '', self.workspace))

    def test_tampered_file_fails_closed_after_partial_copy(self):
        rlib = self.root / 'seed' / 'cargo-target' / ('b' * 64) / 'release' / 'deps' / 'libnumsim_engine-1.rlib'
        rlib.chmod(0o600)
        rlib.write_bytes(b'tampered')
        seed = worker.seed_build_cache(self.root / 'seed', self.exported['manifest_sha256'], self.workspace)
        self.assertCold(seed)
        self.assertIn('hash mismatch', seed['reason'])

    def test_rewritten_manifest_with_escaping_path_fails_closed(self):
        manifest_path = self.root / 'seed/manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['entries'].append({'path': 'dependencies/../../../escape', 'type': 'dir', 'mode': 0o755,
                                    'mtime_ns': 0})
        manifest_path.chmod(0o600)
        encoded = json.dumps(manifest).encode()
        manifest_path.write_bytes(encoded)
        self.assertCold(worker.seed_build_cache(self.root / 'seed', hashlib.sha256(encoded).hexdigest(),
                                               self.workspace))
        self.assertFalse((self.root / 'escape').exists())

    def test_other_cpu_or_used_workspace_fails_closed(self):
        with patch.object(worker, 'cpu_flags', return_value=worker.cpu_flags() + ['avx10_2']):
            self.assertCold(worker.seed_build_cache(self.root / 'seed', self.exported['manifest_sha256'],
                                                   self.workspace))
        (self.workspace / '.cache').mkdir()
        seed = worker.seed_build_cache(self.root / 'seed', self.exported['manifest_sha256'], self.workspace)
        self.assertFalse(seed['seeded'])
        self.assertIn('not fresh', seed['reason'])

    def image(self, pin=True, digest=None):
        rootfs = self.root / 'rootfs'
        (rootfs / 'opt').mkdir(parents=True, exist_ok=True)
        if not (rootfs / worker.PREBUILT).exists():
            __import__('shutil').copytree(self.root / 'seed', rootfs / worker.PREBUILT, symlinks=True)
        provenance = {'/opt/other': 'x'}
        if pin:
            provenance['/opt/tirx-numsim-build/manifest.json'] = digest or self.exported['manifest_sha256']
        (rootfs / 'opt/task-provenance.json').write_text(json.dumps(provenance))
        return rootfs

    def test_image_seed_is_pinned_by_task_provenance(self):
        self.assertTrue(worker.seed_from_image(self.image(), self.workspace)['seeded'])
        __import__('shutil').rmtree(self.workspace / '.cache')
        self.assertCold(worker.seed_from_image(self.image(pin=False), self.workspace))
        self.assertCold(worker.seed_from_image(self.image(digest='0' * 64), self.workspace))
        empty = self.root / 'empty-rootfs'
        (empty / 'opt').mkdir(parents=True)
        seed = worker.seed_from_image(empty, self.workspace)
        self.assertCold(seed)
        self.assertIn('no prebuilt', seed['reason'])

    def test_manifest_records_cpu_model(self):
        manifest = json.loads((self.root / 'seed/manifest.json').read_text())
        self.assertEqual(manifest['cpu_model'], worker.cpu_model())
        self.assertEqual(self.exported['cpu_model'], worker.cpu_model())
        with patch.object(worker, 'cpu_flags', return_value=[]):
            seed = worker.seed_build_cache(self.root / 'seed', self.exported['manifest_sha256'], self.workspace)
        self.assertIn('different CPU', seed['reason'])

    def test_mitigation_flags_do_not_change_the_instruction_set(self):
        flags = worker.cpu_flags()
        toggled = [f for f in flags if f != 'flush_l1d'] + ([] if 'flush_l1d' in flags else ['flush_l1d'])
        with patch.object(worker, 'cpu_flags', return_value=toggled + ['md_clear']):
            self.assertNotEqual(worker.cpu_identity(), self.exported['cpu'])
            self.assertTrue(worker.seed_build_cache(self.root / 'seed', self.exported['manifest_sha256'],
                                                    self.workspace)['seeded'])

    def test_miss_detection(self):
        seed = worker.seed_build_cache(self.root / 'seed', self.exported['manifest_sha256'], self.workspace)
        before = worker.dependency_builds(self.workspace)
        self.assertEqual(sorted(before), ['a' * 64, 'b' * 64])
        self.assertEqual(worker.cache_outcome(seed, before, worker.dependency_builds(self.workspace)),
                         {'seeded': True, 'cache_hit': True, 'dependency_builds': []})
        dependencies = self.workspace / worker.BUILD_CACHE / 'dependencies'
        # The harness replaces a rejected entry's directory (os.replace) when it rebuilds it.
        rebuilt = dependencies.parent / 'tmp-rebuild'
        rebuilt.mkdir()
        (rebuilt / 'manifest.json').write_text(json.dumps({'cache_key': 'b' * 64}))
        __import__('shutil').rmtree(dependencies / ('b' * 64))
        os.replace(rebuilt, dependencies / ('b' * 64))
        (dependencies / ('c' * 64)).mkdir()
        (dependencies / ('c' * 64) / 'manifest.json').write_text('{}')
        outcome = worker.cache_outcome(seed, before, worker.dependency_builds(self.workspace))
        self.assertEqual(outcome, {'seeded': True, 'cache_hit': False, 'dependency_builds': ['b' * 64, 'c' * 64]})
        cold = worker.cache_outcome(None, {}, before)
        self.assertEqual(cold, {'seeded': False, 'cache_hit': False, 'dependency_builds': ['a' * 64, 'b' * 64]})


class GateCommandTests(unittest.TestCase):
    def test_gate_command_keeps_stdout_and_exit_code_and_marks_only_stderr(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / 'opt/cargo/registry').mkdir(parents=True)
            (root / 'opt/cargo/registry/crate').write_text('x')
            (root / 'workspace').mkdir()
            program = root / 'gate.py'
            program.write_text('import sys\nprint(\'{"synccheck": {}}\')\nprint("checker warning", file=sys.stderr)\n'
                               'print("tirx-gate-timing python_done 1.0", file=sys.stderr)\nsys.exit(3)\n')
            command = (worker.GATE_COMMAND.replace('/opt/cargo/registry', str(root / 'opt/cargo/registry'))
                       .replace('/workspace', str(root / 'workspace'))
                       .replace('python /opt/cpu_gate.py', f'python3 {program}'))
            self.assertEqual(command.count(str(program)), 1)
            done = subprocess.run(['/bin/sh', '-c', command], capture_output=True, text=True)
            self.assertEqual(done.returncode, 3)
            self.assertEqual(done.stdout, '{"synccheck": {}}\n')
            self.assertTrue((root / 'workspace/cargo/registry/crate').is_file())
            stderr, marks = split_gate_timing(done.stderr)
            # The checked program's own stderr, including a look-alike line, is untouched.
            self.assertEqual(stderr, 'checker warning\ntirx-gate-timing python_done 1.0\n')
            self.assertEqual(list(marks), ['registry_copy_start', 'registry_copy_done', 'python_start',
                                           'python_done'])
            self.assertLessEqual(marks['registry_copy_start'], marks['python_done'])
            self.assertGreater(marks['python_done'], 1.0)

    def test_failed_registry_copy_skips_checks_and_keeps_its_exit_code(self):
        with tempfile.TemporaryDirectory() as root:
            command = (worker.GATE_COMMAND.replace('/opt/cargo/registry', f'{root}/missing')
                       .replace('/workspace', root).replace('python /opt/cpu_gate.py', 'echo ran'))
            done = subprocess.run(['/bin/sh', '-c', command], capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertEqual(done.stdout, '')
            self.assertEqual(list(split_gate_timing(done.stderr)[1]), ['registry_copy_start'])

    def test_split_without_marks_is_identity(self):
        for text in ('', 'Traceback\nboom\n', 'no newline'):
            self.assertEqual(split_gate_timing(text), (text, {}))


class GateEnvironmentTests(unittest.IsolatedAsyncioTestCase):
    async def argv(self, **extra):
        with tempfile.TemporaryDirectory() as directory:
            runtime = {'validated': True, 'runtime_id': 'test', 'python': 'python', 'state_directory': directory,
                       'task_files': {'gemm': {'/opt/a': {}}},
                       'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/rootfs'}}, **extra}
            env = EnrootEnvironment('img', task='gemm', runtime=runtime)
            with patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), \
                    patch('asyncio.create_subprocess_exec', new=AsyncMock(side_effect=RuntimeError('stop'))) as spawn:
                with self.assertRaises(RuntimeError):
                    await env.__aenter__()
            self.assertIn('sandbox_enter_start', env.timing)
            return list(spawn.call_args.args)

    async def test_prebuilt_cache_is_the_default_and_only_validation_turns_it_off(self):
        self.assertNotIn('--cold-numsim', await self.argv())
        self.assertNotIn('--cold-numsim', await self.argv(numsim_prebuilt=True))
        self.assertEqual((await self.argv(numsim_prebuilt=False))[-1], '--cold-numsim')

    async def test_numsim_layer_replaces_the_image_seed_for_its_image_only(self):
        with tempfile.TemporaryDirectory() as directory:
            layer = Path(directory) / 'layer.json'
            layer.write_text(json.dumps({'format': 1, 'image_sha256': 'img', 'cache': 'cache',
                                         'manifest_sha256': 'f' * 64}))
            argv = await self.argv(numsim_layer=str(layer))
            self.assertEqual(argv[-4:], ['--numsim-layer', f'{directory}/cache', '--numsim-layer-sha256', 'f' * 64])
            with patch.dict(os.environ, {'TIRX_NUMSIM_LAYER': str(layer)}):
                self.assertEqual((await self.argv())[-4:], argv[-4:])
                # Validation's cold variant stays cold.
                self.assertEqual((await self.argv(numsim_prebuilt=False))[-1], '--cold-numsim')
            layer.write_text(json.dumps({'format': 1, 'image_sha256': 'other', 'cache': 'cache',
                                         'manifest_sha256': 'f' * 64}))
            with self.assertRaisesRegex(SandboxInfrastructureError, 'not for image img'):
                numsim_layer({'numsim_layer': str(layer), 'tasks': {'gemm': {'source_image': 'img'}}}, 'gemm')
            self.assertIsNone(numsim_layer({'tasks': {}}, 'gemm'))

    def test_sandbox_environment_is_the_documented_one(self):
        environment = dict(item.split('=', 1) for item in worker.sandbox_environment('silu_and_mul', 4))
        self.assertEqual(environment['HOME'], '/workspace')
        self.assertEqual(environment['CARGO_HOME'], '/workspace/cargo')
        self.assertEqual(environment['RUSTUP_HOME'], '/opt/rustup')
        self.assertEqual(environment['PATH'], '/opt/venv/bin:/opt/cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin')
        self.assertEqual((environment['TIRX_TASK'], environment['OMP_NUM_THREADS']), ('silu_and_mul', '4'))
        self.assertNotIn('NUMSIM_PROFILE', environment)
        # Tool commands load the CUDA stubs from the worker's private loader directory.
        self.assertEqual(environment['LD_LIBRARY_PATH'], '/run/tirx-loader')
        source = Path(worker.__file__).read_text()
        self.assertIn("'/usr/bin/env', '-i', *sandbox_environment(args.task, args.cpus),", source)


class FakeGateEnvironment:
    def __init__(self, stdout, stderr, exit_code=0, numsim_cache=None):
        self.result = {'exit_code': exit_code, 'timed_out': False, 'truncated': False,
                       'stdout': stdout.encode(), 'stderr': stderr}
        if numsim_cache is not None:
            self.result['numsim_cache'] = numsim_cache
        self.timing = {'sandbox_enter_start': 100.0, 'worker_started': 130.0, 'ready': 131.0}
        self.ready = {'ready': True, 'started': 130.0}
        if numsim_cache is not None:
            self.ready['numsim_prebuilt'] = {'seeded': True}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def request(self, method, **kwargs):
        assert method == 'cpu_gate'
        self.timing['request_sent'] = 131.5
        self.timing['result_received'] = 140.0
        return dict(self.result)


class GateReportTests(unittest.IsolatedAsyncioTestCase):
    async def gate(self, source, stdout, stderr, *, exit_code=0, seeded):
        runtime = {'backend': 'enroot'}
        marks = ('tirx-gate-timing registry_copy_start 132.0\ntirx-gate-timing registry_copy_done 133.0\n'
                 'tirx-gate-timing python_start 133.0\n')
        env = FakeGateEnvironment(stdout, marks + stderr + 'tirx-gate-timing python_done 139.0\n' if seeded else stderr,
                                  exit_code, {'seeded': True, 'cache_hit': True, 'dependency_builds': []}
                                  if seeded else None)
        with tempfile.TemporaryDirectory() as directory:
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused', execution_runtime=runtime)
            evaluator.gpu = AsyncMock(return_value={'correct': True})
            with patch('examples.tirx_agent.checked_evaluator.make_environment', return_value=env) as make, \
                    patch('sys.stdout') as stdout_stream:
                report = await evaluator(source, {})
            self.assertNotIn('gate_cache', make.call_args.kwargs)
            stdout_stream.write.assert_not_called()
            timing = json.loads((Path(directory) / 'preflight-001.timing.json').read_text())
            saved = (Path(directory) / 'preflight-001.stderr').read_text()
            return report, timing, saved

    async def test_report_is_identical_with_and_without_seed(self):
        source = 'kernel'
        digest = hashlib.sha256(source.encode()).hexdigest()
        clean = json.dumps({name: {'source_sha256': digest, 'tool': name, 'report': {'verdict': 'clean'}}
                            for name in ('synccheck', 'racecheck')})
        blocked = json.dumps({name: {'source_sha256': digest, 'tool': name, 'failure_kind': 'checker_findings',
                                     'report': {'verdict': 'error'}} for name in ('synccheck', 'racecheck')})
        for stdout, stderr, code in ((clean, '', 0), (blocked, 'warning\n', 0), ('', 'Traceback: crash\n', 1)):
            with self.subTest(code=code, stdout=stdout[:20]):
                cold, cold_timing, _ = await self.gate(source, stdout, stderr, exit_code=code, seeded=False)
                warm, warm_timing, saved = await self.gate(source, stdout, stderr, exit_code=code, seeded=True)
                # The reported CPU-check time (cpu_gate_time) is a measurement, not part of the verdict.
                untimed = lambda report: {k: v for k, v in report.items() if k != 'cpu_gate_time'}  # noqa: E731
                self.assertEqual(untimed(cold), untimed(warm))
                self.assertNotIn('numsim', json.dumps(warm))
                self.assertIn('tirx-gate-timing python_done', saved)
                self.assertEqual(warm_timing['numsim_cache'], {'seeded': True, 'cache_hit': True,
                                                             'dependency_builds': []})
                self.assertEqual(warm_timing['durations']['slurm_step_wait'], 30.0)
                self.assertEqual(warm_timing['durations']['checks'], 6.0)
                self.assertEqual(warm_timing['durations']['registry_copy'], 1.0)
                self.assertNotIn('checks', cold_timing['durations'])
                for key in ('call_start', 'sandbox_enter_start', 'worker_started', 'ready', 'request_sent',
                            'result_received', 'exit_done'):
                    self.assertIn(key, warm_timing)


if __name__ == '__main__':
    unittest.main()
