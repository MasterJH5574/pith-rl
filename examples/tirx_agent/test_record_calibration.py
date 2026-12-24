"""rl/record_calibration.py: which evidence of a calibration it takes for this checkout."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from . import task_registry
from .performance_reward import DEVICE, HARNESS_CALIBRATION

TASK, SHAPE = 'nvfp4_quantize', 't512_d14336'


def tool():
    path = task_registry.BASE / 'rl/record_calibration.py'
    spec = importlib.util.spec_from_file_location('record_calibration', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RecordCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.tool = tool()
        self.task_id, self.worker, self.reference, self.files = task_registry.trusted_files(TASK, SHAPE)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        (self.directory / 'evaluations/gpu/trusted').mkdir(parents=True)

    def checked(self, oracle, **changes):
        """checked() of evidence measured with this oracle source."""
        (self.directory / 'evaluations/gpu/trusted' / self.reference).write_text(oracle)
        report = {'device_uuid': DEVICE, 'timer_id': HARNESS_CALIBRATION['timer_id'],
                  'trusted_source_hashes': copy.deepcopy(HARNESS_CALIBRATION['timing_sha256']), **changes}
        entry = {'reference_ms': 1.0, 'reference_from': 'control', 'control_ms': 1.0, 'pytorch_ms': 2.0, 'worker': self.worker, 'timing_backends': {},
                 'worker_sha256': self.tool.digest(self.files[self.worker]), 'reference_sha256': self.tool.digest(oracle)}
        (self.directory / 'result.json').write_text(json.dumps(
            {'status': 'completed', 'task_id': self.task_id, 'entry': entry, 'reports': [report] * 9}))
        return self.tool.checked(self.directory)

    def test_only_the_graded_part_of_the_oracle_must_match(self):
        now = self.files[self.reference]
        digest = self.tool.digest(now)
        self.assertEqual(self.checked(now)[1]['reference_sha256'], digest)
        name = "return 'mixed_blocks'"
        self.assertEqual(now.count(name), 1)
        self.assertEqual(self.checked(now.replace(name, "return 'another'"))[1]['reference_sha256'], digest)
        for graded in ('SLACK = 2.0**-20', 'rng.uniform(-3, 3'):
            self.assertEqual(now.count(graded), 1)
            with self.subTest(graded=graded), self.assertRaisesRegex(SystemExit, 'reference_sha256'):
                self.checked(now.replace(graded, graded.replace('3', '4').replace('20', '21')))

    def test_another_timer_is_refused(self):
        now = self.files[self.reference]
        hashes = {name: '0' * 64 for name in HARNESS_CALIBRATION['timing_sha256']}
        for changes in ({'timer_id': 'another'}, {'trusted_source_hashes': hashes}):
            with self.subTest(**changes), self.assertRaisesRegex(SystemExit, 'another timer'):
                self.checked(now, **changes)


if __name__ == '__main__':
    unittest.main()
