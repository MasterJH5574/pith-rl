import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from localize_rootfs import check_image, require_prebuilt

HERE = Path(__file__).resolve().parent
IMAGE = 'sha256:' + '1' * 64


class CheckImageTests(unittest.TestCase):
    def check(self, tasks, promoted='0.1.1', pinned='0.1.1'):
        with tempfile.TemporaryDirectory() as root:
            manifest, release = Path(root, 'runtime.json'), Path(root, 'release.json')
            manifest.write_text(json.dumps({'images': {'gemm': IMAGE}, 'compiler': promoted}))
            release.write_text(json.dumps({'compiler': pinned}))
            check_image({'tasks': tasks}, manifest, release)

    def test_only_the_checkouts_own_image(self):
        self.check({'gemm': {'source_image': IMAGE}, 'silu': {'source_image': IMAGE}})
        for other in ({'gemm': {'source_image': 'sha256:' + '0' * 64}},
                      {'gemm': {'source_image': IMAGE}, 'silu': {'source_image': 'sha256:' + '0' * 64}}, {}):
            with self.subTest(other), self.assertRaisesRegex(RuntimeError, 'belongs to'):
                self.check(other)

    def test_no_run_between_a_new_tirx_pin_and_its_image(self):
        with self.assertRaisesRegex(RuntimeError, r'pins TIRx 0\.1\.2 .* image has TIRx 0\.1\.1 '):
            self.check({'gemm': {'source_image': IMAGE}}, pinned='0.1.2')

    def test_the_launchers_check_before_they_extract(self):
        for name in ('cluster_rollout_bench.sh', 'cluster_one_step_pithtrain.sh'):
            text = (HERE / name).read_text()
            with self.subTest(name):
                self.assertLess(0, text.find('\ncheck_image(runtime)\n'))
                self.assertLess(text.find('\ncheck_image(runtime)\n'), text.find('localize(runtime)'))


class RequirePrebuiltTests(unittest.TestCase):
    """A run whose sandboxes would get no prebuilt simulator cache gives no grade, so it does not start."""

    def setUp(self):
        sys.path.insert(0, str(HERE.parents[2]))
        self.addCleanup(sys.path.remove, str(HERE.parents[2]))
        from examples.tirx_agent import enroot_worker
        self.worker = enroot_worker
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        build = self.root / 'build'
        for name in ('cargo-target/k/release', 'dependencies/k'):
            (build / name).mkdir(parents=True)
            (build / name / 'manifest.json').write_text('{}')
        (self.root / 'layer').mkdir()
        self.pin = enroot_worker.export_build_cache(build, self.root / 'layer/cache')['manifest_sha256']
        self.rootfs = self.root / 'rootfs'
        shutil.copytree(self.root / 'layer/cache', self.rootfs / enroot_worker.PREBUILT)
        self.provenance('/' + str(enroot_worker.PREBUILT / 'manifest.json'))
        (self.root / 'layer/layer.json').write_text(json.dumps(
            {'format': 1, 'image_sha256': IMAGE, 'cache': 'cache', 'manifest_sha256': self.pin}))
        self.runtime = {'tasks': {'gemm': {'source_image': IMAGE, 'rootfs': str(self.rootfs)}}}
        self.scratch = self.root / 'scratch'
        self.scratch.mkdir()
        for patch in (mock.patch.dict(os.environ), mock.patch.object(tempfile, 'tempdir', str(self.scratch))):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop('TIRX_NUMSIM_LAYER', None)

    def provenance(self, path):
        (self.rootfs / 'opt/task-provenance.json').write_text(json.dumps({path: self.pin}))

    def test_a_node_that_the_cache_fits_starts(self):
        self.assertTrue(require_prebuilt(self.runtime)['seeded'])
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_any_other_node_or_image_is_refused_with_one_clear_sentence(self):
        flags = self.worker.cpu_flags() + ['another']
        with mock.patch.object(self.worker, 'cpu_flags', return_value=flags):
            with self.assertRaisesRegex(RuntimeError, r'^Run not started: no sandbox on \S+ would get the prebuilt simulator '
                                                      r'cache \(the image cache: .*different CPU.*no kernel is graded\. Build a layer'):
                require_prebuilt(self.runtime)
        self.provenance('/another')
        with self.assertRaisesRegex(RuntimeError, 'not in task provenance'):
            require_prebuilt(self.runtime)
        shutil.rmtree(self.rootfs / self.worker.PREBUILT)
        with self.assertRaisesRegex(RuntimeError, 'has no prebuilt NumSim cache'):
            require_prebuilt(self.runtime)
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertIsNone(require_prebuilt({**self.runtime, 'numsim_prebuilt': False}))  # a validation's cold sandboxes

    def test_the_runs_layer_decides_as_for_its_sandboxes(self):
        layer = str(self.root / 'layer/layer.json')
        shutil.rmtree(self.rootfs / self.worker.PREBUILT)
        self.assertTrue(require_prebuilt({**self.runtime, 'numsim_layer': layer})['seeded'])
        os.environ['TIRX_NUMSIM_LAYER'] = layer
        self.assertTrue(require_prebuilt(self.runtime)['seeded'])
        manifest = self.root / 'layer/cache/manifest.json'
        manifest.chmod(0o600)
        manifest.write_text('{}')
        with self.assertRaisesRegex(RuntimeError, r'\(NumSim layer .*manifest hash mismatch'):
            require_prebuilt(self.runtime)

    def test_every_launcher_of_episodes_asks_before_it_starts_anything(self):
        # The scripts that start a run (run_*.sh) with the episodes of generate.py, and those that call them.
        runs = {path.name for path in HERE.glob('run_*.sh') if 'examples.tirx_agent.generate.generate' in path.read_text()}
        self.assertTrue({'run_rollout_bench.sh', 'run_async_pithtrain.sh', 'run_one_step_pithtrain.sh'} <= runs)
        launchers = {path.name for path in HERE.glob('cluster_*.sh')
                     if any(re.search(rf'^[^#\n]*rl/{re.escape(run)}|TIRX_RUN_SCRIPT', path.read_text(), re.M) for run in runs)}
        self.assertEqual(launchers, {'cluster_rollout_bench.sh', 'cluster_one_step_pithtrain.sh', 'cluster_one_step.sh',
                                     'cluster_async_pithtrain.sh', 'cluster_smoke.sh'})
        for name in launchers:
            text = (HERE / name).read_text()
            with self.subTest(name):
                if name == 'cluster_smoke.sh':  # only checks the arguments, runs no episode
                    self.assertEqual(re.findall(r'rl/run_one_step\.sh (\S+)', text), ['--check-only'])
                    continue
                if name == 'cluster_async_pithtrain.sh':
                    self.assertIn('exec bash "$(dirname -- "${BASH_SOURCE[0]}")/cluster_one_step_pithtrain.sh"', text)
                    continue
                asks = text.find('require_prebuilt(runtime)')
                self.assertLess(0, text.find('localize(runtime)'))
                self.assertLess(text.find('localize(runtime)'), asks)
                self.assertLess(asks, text.find('megatron_env.sh bash', asks))
        # Node 1 of the training layout runs the script, node 0 only localizes for the paths in its executor.
        text = (HERE / 'localize_rootfs.py').read_text()
        self.assertIn('require_prebuilt(runtime)', text[text.find("if __name__ == '__main__'"):])


if __name__ == '__main__':
    unittest.main()
