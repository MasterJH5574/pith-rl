import json
from pathlib import Path
import unittest

from localize_rootfs import check_image

HERE = Path(__file__).resolve().parent
IMAGE = json.loads((HERE.parent / 'runtime.json').read_text())['images']['gemm']


class CheckImageTests(unittest.TestCase):
    def test_only_the_checkouts_own_image(self):
        check_image({'tasks': {'gemm': {'source_image': IMAGE}, 'silu': {'source_image': IMAGE}}})
        for other in ({'gemm': {'source_image': 'sha256:' + '0' * 64}},
                      {'gemm': {'source_image': IMAGE}, 'silu': {'source_image': 'sha256:' + '0' * 64}}, {}):
            with self.subTest(other), self.assertRaisesRegex(RuntimeError, 'belongs to'):
                check_image({'tasks': other})

    def test_the_launch_checks_before_it_extracts(self):
        text = (HERE / 'prepare_launch.py').read_text()
        self.assertLess(0, text.find('\n    check_image(runtime)\n'))
        self.assertLess(text.find('\n    check_image(runtime)\n'), text.find('localize(runtime)'))
        for name in ('cluster_rollout_bench.sh', 'cluster_one_step_pithtrain.sh'):
            with self.subTest(name):
                self.assertIn('prepare_launch', (HERE / name).read_text())


if __name__ == '__main__':
    unittest.main()
