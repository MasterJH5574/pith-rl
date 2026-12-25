import json
from pathlib import Path
import tempfile
import unittest

from localize_rootfs import check_image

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


if __name__ == '__main__':
    unittest.main()
