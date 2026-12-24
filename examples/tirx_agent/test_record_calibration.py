"""rl/record_calibration.py: which evidence of a calibration it takes for this checkout."""
from copy import deepcopy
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

    def checked(self, oracle, copy=True, tree=None, **changes):
        """checked() of evidence measured with this oracle source, which has a copy of it or not."""
        if copy:
            (self.directory / 'evaluations/gpu/trusted' / self.reference).write_text(oracle)
        report = {'device_uuid': DEVICE, 'timer_id': HARNESS_CALIBRATION['timer_id'],
                  'trusted_source_hashes': deepcopy(HARNESS_CALIBRATION['timing_sha256']), **changes}
        entry = {'reference_ms': 1.0, 'reference_from': 'control', 'control_ms': 1.0, 'pytorch_ms': 2.0, 'worker': self.worker, 'timing_backends': {},
                 'worker_sha256': self.tool.digest(self.files[self.worker]), 'reference_sha256': self.tool.digest(oracle)}
        (self.directory / 'result.json').write_text(json.dumps(
            {'status': 'completed', 'task_id': self.task_id, 'entry': entry, 'reports': [report] * 9}))
        return self.tool.checked(self.directory, tree)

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

    def test_what_was_added_for_the_numsim_case_does_not_count(self):
        now = self.files[self.reference]
        call = "    return 'mixed_blocks'"
        self.assertEqual(now.count(call), 1)
        same = self.tool.same_grading
        added = now.replace(call, '    helper(ADDED)\n' + call) + '\nADDED = (1, 2)\nfrom math import tau\n\ndef helper(x):\n    return x, tau\n'
        self.assertTrue(same(now, added) and same(added, now))
        for other in (added + '\ndef cases(seed):\n    return []\n',              # another definition of what the judge runs
                      added + '\ndef min(*x):\n    return 0\n' if 'min(' in now else added + '\nnp = None\n',  # a name its code uses
                      added + '\nnp.random.seed(0)\n', added + '\nSTATE = print()\n'):
            self.assertFalse(same(now, other), other[-60:])

    def test_the_checkout_that_measured_shows_its_oracle(self):
        """time_kernels.py's evidence has no copy of the oracle."""
        measured = self.files[self.reference].replace("return 'mixed_blocks'", "return 'another'")
        with self.assertRaisesRegex(SystemExit, 'reference_sha256'):
            self.checked(measured, copy=False)
        folder = self.directory / 'tree/setup/tirx-b200'
        folder.mkdir(parents=True)
        (folder / self.reference).write_text(measured)
        entry = self.checked(measured, copy=False, tree=self.directory / 'tree')[1]
        self.assertEqual(entry['reference_sha256'], self.tool.digest(self.files[self.reference]))

    def test_another_timer_is_refused(self):
        now = self.files[self.reference]
        hashes = {name: '0' * 64 for name in HARNESS_CALIBRATION['timing_sha256']}
        for changes in ({'timer_id': 'another'}, {'trusted_source_hashes': hashes}):
            with self.subTest(**changes), self.assertRaisesRegex(SystemExit, 'another timer'):
                self.checked(now, **changes)


if __name__ == '__main__':
    unittest.main()
