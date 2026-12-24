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

    def test_the_launchers_check_before_they_extract(self):
        for name in ('cluster_rollout_bench.sh', 'cluster_one_step_pithtrain.sh'):
            text = (HERE / name).read_text()
            with self.subTest(name):
                self.assertLess(0, text.find('\ncheck_image(runtime)\n'))
                self.assertLess(text.find('\ncheck_image(runtime)\n'), text.find('localize(runtime)'))


if __name__ == '__main__':
    unittest.main()
