"""rl/record_calibration.py: which evidence of a calibration it takes for this checkout."""
import ast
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

    def checked(self, oracle, copy=True, tree=None, others={}, **changes):
        """checked() of evidence measured with this oracle source, which has a copy of it or not. `others`: other files
        that the judge had, {name: source or None}."""
        if copy:
            for name, source in {self.reference: oracle, **others}.items():
                (self.directory / 'evaluations/gpu/trusted' / name).write_text(source or '')
        sent = {**self.files, 'kernel.py': 'any', self.reference: oracle, **others}
        hashes = {name: self.tool.digest(source) for name, source in sent.items() if source is not None}
        report = {'device_uuid': DEVICE, 'timer_id': HARNESS_CALIBRATION['timer_id'],
                  'trusted_source_hashes': {**hashes, **deepcopy(HARNESS_CALIBRATION['timing_sha256'])}, **changes}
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

    def test_every_file_of_the_judge_must_match(self):
        now = self.files[self.reference]
        common, quant = self.files['oracle_common.py'], self.files['quant_formats.py']
        staged = (task_registry.BASE / 'staged_measure.py').read_text()
        self.checked(now, others={'staged_measure.py': staged})
        self.checked(now, others={'oracle_common.py': common + '\n\ndef mixed_rows(x):\n    return x\n'})
        self.assertEqual(common.count('2.0**-126'), 1)
        for name, source in (('oracle_common.py', common.replace('2.0**-126', '2.0**-120')), ('quant_formats.py', quant + '\nnp.random.seed(0)\n'),
                             ('quant_formats.py', None), ('staged_measure.py', staged + '\nprint()\n'), ('no_longer_here.py', 'X = 1\n')):
            with self.subTest(name=name), self.assertRaisesRegex(SystemExit, 'graded by other files.*' + name):
                self.checked(now, others={name: source})
        with self.assertRaisesRegex(SystemExit, 'graded by other files.*oracle_common.py'):  # harmless, but nothing shows it
            self.checked(now, copy=False, others={'oracle_common.py': common + '\nX = 1\n'})

    def test_a_name_bound_in_another_way_is_a_change(self):
        same = self.tool.same_grading
        source = (task_registry.BASE / 'gemm_swiglu_reference.py').read_text()
        cases = next(n for n in ast.parse(source).body if getattr(n, 'name', None) == 'cases')
        lines = source.splitlines()
        without = '\n'.join(lines[:cases.lineno - 1] + lines[cases.end_lineno:]) + '\n'
        self.assertTrue(same(source, source))
        for other in ('from other import cases\n', 'from other import draw as cases\n', 'cases = None\n', 'import cases\n'):
            self.assertFalse(same(source, without + other) or same(without + other, source), other)
            self.assertFalse(same(source, source + other), other)  # the later one counts

    def test_the_order_and_what_runs_at_import_count(self):
        same = self.tool.same_grading
        base = 'A = 1\nB = A\n\ndef cases(seed):\n    return B\n\ndef numsim_case():\n    return cases(0)\n'
        self.assertTrue(same(base, base.replace('cases(0)', 'cases(1)') + '\ndef extra(x=1):\n    return A\n'))
        for other in ('B = A\nA = 1\n' + base.split('B = A\n')[1], base + 'A = 2\n',
                      base + '\ndef extra(x=print()):\n    return x\n', base + '\n@cases\ndef extra():\n    pass\n',
                      base + 'from other import *\n', base + 'import other\n', base + '\nclass Extra:\n    pass\n'):
            self.assertFalse(same(base, other) or same(other, base), other)
        calls = base.replace('return B', 'return numsim_case()')
        self.assertFalse(same(calls, calls.replace('cases(0)', 'cases(1)')))  # the judge would run it

    def test_a_numsim_case_inside_a_function_does_not_count(self):
        source = (task_registry.BASE / 'gemm_oracle.py').read_text()
        self.assertEqual(source.count("return 'mixed', "), 1)
        self.assertTrue(self.tool.same_grading(source, source.replace("return 'mixed', ", "return 'another', ")))
        self.assertFalse(self.tool.same_grading(source, source.replace("'assess': assess", "'assess': None")))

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
