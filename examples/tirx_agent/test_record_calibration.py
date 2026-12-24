"""rl/record_calibration.py: which evidence of a calibration it takes for this checkout."""
import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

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

    def library(self, oks=(True, True), ms=.5, requests=9, oracle=None, task=None, others={}, **changes):
        """library_time() of evidence whose requests found the library correct on these cases."""
        oracle = self.files[self.reference] + '\n# a library\n' if oracle is None else oracle
        (self.directory / 'evaluations/gpu/trusted' / self.reference).write_text(oracle)
        hashes = {name: self.tool.digest(text) for name, text in {**self.files, self.reference: oracle, **others}.items()}
        source = {'name': 'any', 'version': '1', 'sha256': 'b' * 64}
        cases = [{'ok': True, 'library': {'ok': ok}} for ok in oks]
        cases[-1]['library'].update({} if ms is None else {'ms': ms, 'source': source})
        report = {'correct': True, 'device_uuid': DEVICE, 'timer_id': HARNESS_CALIBRATION['timer_id'], 'correctness_cases': cases,
                  'trusted_source_hashes': {**hashes, **deepcopy(HARNESS_CALIBRATION['timing_sha256'])}, **changes}
        (self.directory / 'result.json').write_text(json.dumps(
            {'status': 'completed', 'task_id': task or self.task_id, 'reports': [report] * requests}))
        return self.tool.library_time(self.directory)

    def test_a_library_time_needs_a_correct_output_on_every_case(self):
        task_id, found = self.library()
        self.assertEqual((task_id, found['library_ms'], found['library']['name']), (self.task_id, .5, 'any'))
        for change, message in (({'oks': (False, True)}, 'not correct on every case'), ({'oks': (True, None)}, 'not correct on every case'),
                                ({'correct': False}, 'not correct on every case'), ({'requests': 8}, '8 of 9 requests'), ({'ms': None}, 'did not time'),
                                ({'oracle': 'other = 1\n' + self.files[self.reference]}, 'does not begin with'),
                                ({'others': {'oracle_common.py': 'other = 1\n'}}, 'oracle_common.py'),
                                ({'timer_id': 'another'}, 'timer'), ({'device_uuid': 'another'}, 'GPU'),
                                ({'task': 'unknown_v1'}, 'unknown_v1')):
            with self.subTest(change=change), self.assertRaisesRegex(SystemExit, message):
                self.library(**change)

    def test_a_library_time_joins_the_recorded_entry(self):
        self.library(ms=1e-6)
        saved = {}
        with mock.patch.object(self.tool, 'save', lambda path, data, indent: saved.update({path.name: data})):
            self.tool.main([], libraries=[self.directory])
        old = json.loads(task_registry.HARNESS_CALIBRATION.read_text())['tasks']
        new = saved['harness-calibration.json']['tasks']
        self.assertEqual({k: v for k, v in new.items() if k != self.task_id}, {k: v for k, v in old.items() if k != self.task_id})
        self.assertEqual((new[self.task_id]['reference_ms'], new[self.task_id]['reference_from']), (1e-6, 'library'))
        self.assertEqual(new[self.task_id]['control_ms'], old[self.task_id]['control_ms'])
        self.assertEqual(saved['task_registry_golden.json']['calibration'][self.task_id][0], 1e-6)
        self.assertEqual(saved['baseline-times.json'], json.loads(self.tool.BASELINES.read_text()))

    def test_a_new_calibration_does_not_drop_a_library_time(self):
        calibration = json.loads(task_registry.HARNESS_CALIBRATION.read_text())
        calibration['tasks'][self.task_id]['library_ms'] = .5
        changed = self.directory / 'calibration.json'
        changed.write_text(json.dumps(calibration))
        with (mock.patch.object(task_registry, 'HARNESS_CALIBRATION', changed), mock.patch.object(self.tool, 'save') as save,
              mock.patch.object(self.tool, 'checked', return_value=(self.task_id, {}, [])),
              self.assertRaisesRegex(SystemExit, '--library')):
            self.tool.main([self.directory])
        save.assert_not_called()

    def test_the_probe_judges_and_times_the_library(self):
        """library_probe.py behind a small oracle, with stand-ins for the judge's modules and the GPU."""
        timing = SimpleNamespace(BACKENDS=['kernel'], samples_ms=lambda function, args, **options: function(*args) and [3., 1., 2.])
        worker = SimpleNamespace(to_torch=lambda value, device: list(value), from_torch=lambda value, dtype: list(value))
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        oracle = """
BUFFERS = (('A', (1,), 'float32', 'input'), ('D', (1,), 'float32', 'output'))
def assess(before, after, expected): return {'ok': after['D'] == expected and after['A'] == before['A']}
def torch_reference(A, D): return {'D': A}
LIBRARY = {'name': 'any', 'version': '1', 'sha256': 'b' * 64}
"""
        probe = (task_registry.BASE / 'rl/library_probe.py').read_text()
        for body, ok in (("return {'D': A}", True), ("return {'D': [9]}", False), ("A[0] = 7; return {'D': [2]}", False), ('1 / 0', False)):
            module = {}
            with self.subTest(body=body), mock.patch.dict(sys.modules, gpu_timing=SimpleNamespace(**vars(timing)), task_worker=worker, torch=torch):
                exec(oracle + f'def _library(): return run\ndef run(A, D): {body}\n' + probe, module)
                checks = [module['assess']({'A': [n], 'D': [0]}, {'A': [n], 'D': [n]}, [n]) for n in (1, 2)]
                sys.modules['gpu_timing'].samples_ms(module['torch_reference'], ([2], [0]))
            self.assertTrue(all(check['ok'] for check in checks))
            self.assertEqual(checks[1]['library']['ok'], ok)
            self.assertEqual(checks[1]['library'].get('ms'), 2. if ok else None)
            self.assertNotIn('ms', checks[0]['library'])


if __name__ == '__main__':
    unittest.main()
