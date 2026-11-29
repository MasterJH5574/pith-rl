"""prebuild_numsim_layer.py exports a reference build into an empty output root as a layer."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import prebuild_numsim_layer as layer  # noqa: E402
from examples.tirx_agent.test_numsim_prebuilt import fake_build  # noqa: E402


class LayerTests(unittest.TestCase):
    def test_layer_lands_in_an_empty_output_root_and_is_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rootfs = root / 'data' / 'validated-abc'
            rootfs.mkdir(parents=True)
            build = fake_build(root / 'scratch-build')
            output = root / 'out' / 'numsim-layer'  # does not exist yet
            image = 'sha256:' + 'ab' * 32
            argv = ['prebuild_numsim_layer.py', str(rootfs), image, str(output), str(root / 'scratch')]
            with patch.object(sys, 'argv', argv), patch.dict(os.environ, {'ENROOT_DATA_PATH': str(rootfs.parent)}), \
                    patch.object(layer, 'reference_build', return_value=(build, {'gate_seconds': 1}, {})), \
                    patch('builtins.print') as printed:
                layer.main()
                record_path = Path(printed.call_args.args[0])
                record = json.loads(record_path.read_text())
                self.assertEqual(record_path.parent, output / layer.layer_name(image, layer.worker.cpu_identity()))
                self.assertEqual(record['image_sha256'], image)
                self.assertEqual(record['cpu'], layer.worker.cpu_identity())
                self.assertTrue((record_path.parent / record['cache'] / 'manifest.json').is_file())
                self.assertEqual([p.name for p in output.iterdir()], [record_path.parent.name])  # no partial left
                # A second run on a node of this CPU model reuses the layer without building.
                with patch.object(layer, 'reference_build', side_effect=AssertionError('rebuilt')):
                    layer.main()
                self.assertEqual(Path(printed.call_args.args[0]), record_path)
            for path in output.rglob('*'):
                if path.is_dir() and not path.is_symlink():
                    path.chmod(0o755)
            for path in [output, *output.iterdir()]:
                path.chmod(0o755)


if __name__ == '__main__':
    unittest.main()
