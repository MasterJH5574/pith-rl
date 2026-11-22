"""The task registry reproduces the two hard-coded tasks exactly, and refuses what cannot run.

testdata/task_registry_golden.json was captured from the code before the registry existed
(trusted_files, task_prompt, TASK_IDS, KcoralEvaluator, CALIBRATION and the prepare_data rows, as
sha256 digests). ``snapshot`` computes the same record through today's code; they must be equal.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from . import explore_b200, generate, kcoral_evaluator, performance_reward, task_registry
from .task_registry import UncalibratedTask

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name('testdata') / 'task_registry_golden.json'
LEGACY = ('gemm', 'attention')


def digest(text):
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def snapshot():
    """The golden record's fields, computed through the current code paths."""
    out = {}
    prompts = {}
    for task, size in (('gemm', 128), ('gemm', 1024), ('attention', 128)):
        for turns, context in ((48, 131072), (48, 32768), (7, 1000), (60, 65536)):
            prompts[f'{task}/{size}/{turns}/{context}'] = digest(explore_b200.task_prompt(size, turns, context, task))
    prompts['default'] = digest(explore_b200.task_prompt())
    out['task_prompt_sha256'] = prompts
    errors = {}
    for args in ((256, 48, 1, 'gemm'), (1024, 48, 1, 'attention'), (128, 48, 1, 'conv'), (128, 0, 1, 'gemm'), (128, 1, 0, 'gemm')):
        try:
            explore_b200.task_prompt(*args)
            errors[repr(args)] = None
        except ValueError:
            errors[repr(args)] = 'ValueError'
    out['task_prompt_errors'] = errors
    out['generate_TASK_IDS'] = generate.TASK_IDS
    trusted = {}
    for task, size in (('gemm', 128), ('gemm', 1024), ('attention', 128)):
        task_id, worker, reference, files = kcoral_evaluator.trusted_files(task, size)
        trusted[f'{task}/{size}'] = {'task_id': task_id, 'worker': worker, 'reference_name': reference,
                                     'files': {k: digest(v) for k, v in sorted(files.items())}, 'order': list(files)}
    out['trusted_files'] = trusted
    out['default_image'] = {t: kcoral_evaluator.default_image({'backend': 'docker'}, t) for t in LEGACY}
    enroot = {'backend': 'enroot', 'tasks': {'gemm': {'source_image': 'G'}, 'attention': {'source_image': 'A'}}}
    out['default_image_enroot'] = {t: kcoral_evaluator.default_image(enroot, t) for t in LEGACY}
    out['calibration'] = {k: list(v) for k, v in sorted(performance_reward.CALIBRATION.items())}
    out['calibration_identity'] = {k: performance_reward.calibration_identity(k) for k in sorted(performance_reward.CALIBRATION)}
    out['harness_calibration_tasks'] = sorted(performance_reward.HARNESS_CALIBRATION['tasks'])
    rows = list(prepare_data().rows(json.loads((ROOT / 'setup/tirx-b200/rl/config.json').read_text())).values())
    out['prepare_data_rows_sha256'] = [digest(r) for r in rows]
    committed = {n: (ROOT / f'setup/tirx-b200/rl/{n}.jsonl').read_text() for n in ('gemm', 'attention', 'tasks')}
    out['committed_jsonl_sha256'] = {n: digest(v) for n, v in committed.items()}
    out['prepare_data_matches_committed'] = rows == [committed['gemm'], committed['attention']] and ''.join(rows) == committed['tasks']
    evaluators = {}
    for task, size in (('gemm', 128), ('gemm', 1024), ('attention', 128), ('attention', 1024), ('gemm', 256)):
        with tempfile.TemporaryDirectory() as directory:
            try:
                evaluator = kcoral_evaluator.KcoralEvaluator(Path(directory) / 'x', task=task, size=size,
                                                             execution_runtime={'backend': 'docker'}, image='img')
            except ValueError:
                evaluators[f'{task}/{size}'] = 'ValueError'
                continue
            evaluators[f'{task}/{size}'] = {'task_id': evaluator.task_id, 'worker': evaluator.worker,
                'reference_name': evaluator.reference_name, 'hashes': evaluator.hashes,
                'trusted_dir': sorted(p.name for p in (Path(directory) / 'x/trusted').iterdir())}
    out['kcoral_evaluator'] = evaluators
    return out


def prepare_data():
    import importlib.util
    spec = importlib.util.spec_from_file_location('prepare_data', ROOT / 'setup/tirx-b200/rl/prepare_data.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LegacyTaskEquivalenceTests(unittest.TestCase):
    def test_registry_reproduces_the_pre_registry_golden_record(self):
        golden = json.loads(GOLDEN.read_text())
        current = json.loads(json.dumps(snapshot(), sort_keys=True))
        self.assertEqual(set(current), set(golden))
        for key in golden:
            with self.subTest(field=key):
                self.assertEqual(current[key], golden[key])

    def test_trusted_files_keep_their_upload_order_and_bytes(self):
        for task, size in (('gemm', 128), ('gemm', 1024), ('attention', 128)):
            _, _, _, files = kcoral_evaluator.trusted_files(task, size)
            for name, source in files.items():
                if name == 'factory_worker.py':
                    self.assertEqual(source, 'import json\nfrom b200_worker import main\nprint(json.dumps(main(size=1024)))\n')
                elif name == 'harness_benchmark_common.py':
                    self.assertEqual(source, (task_registry.BASE / 'upstream/benchmark_common.py').read_text())
                else:
                    self.assertEqual(source, (task_registry.BASE / name).read_text())

    def test_pinned_worker_and_reference_bytes_match_calibration(self):
        """The judge-side bytes the registry names are the ones the calibration pinned."""
        for task in LEGACY:
            shape = task_registry.get_task(task).shape()
            entry = task_registry.calibration(shape.task_id)
            _, worker, reference, files = kcoral_evaluator.trusted_files(task)
            self.assertEqual(entry['worker'], worker)
            self.assertEqual(digest(files[worker]), entry['worker_sha256'])
            self.assertEqual(digest(files[reference]), entry['reference_sha256'])

    def test_expected_artifacts_follow_the_worker_as_before(self):
        for task, size in (('gemm', 128), ('gemm', 1024), ('attention', 128)):
            shape = task_registry.get_task(task).shape(size)
            legacy = {'prepare.json', 'candidate.so'} | ({'reference.so'} if shape.worker != 'attention_worker.py' else set())
            self.assertEqual(set(shape.artifacts), legacy)

    def test_cpu_gate_budget_is_unchanged(self):
        from .checked_evaluator import CPU_GATE_SECONDS, CheckedEvaluator
        for task in LEGACY:
            with tempfile.TemporaryDirectory() as directory:
                evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused', task=task,
                                             execution_runtime={'backend': 'docker'})
            self.assertEqual(evaluator.cpu_gate_seconds, CPU_GATE_SECONDS)
            self.assertEqual(task_registry.get_task(task).sandbox, {'image': task, 'tirx_task': task})


class RegistryRefusalTests(unittest.TestCase):
    def test_unknown_tasks_and_shapes_are_refused(self):
        for call in (lambda: task_registry.get_task('conv'),
                     lambda: task_registry.trusted_files('gemm', 256),
                     lambda: task_registry.task_prompt('attention', 1024),
                     lambda: task_registry.require_runnable('gemm', 512)):
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()

    def test_uncalibrated_shape_cannot_start_a_real_run(self):
        # The 1024 GEMM is wired for inference studies but has no B200 reference time.
        with self.assertRaises(UncalibratedTask):
            task_registry.require_runnable('gemm', 1024)
        for task in LEGACY:
            self.assertEqual(task_registry.require_runnable(task).task_id, generate.TASK_IDS[task])

    def test_placeholder_or_invalid_calibration_is_refused(self):
        data = json.loads(task_registry.HARNESS_CALIBRATION.read_text())
        task_id = 'example_task_v1'
        good = data['tasks'][generate.TASK_IDS['gemm']]
        cases = {'pending': {**data, 'pending': {task_id: {'todo': 'measure on the B200 judge'}}},
                 'null': {**data, 'tasks': {**data['tasks'], task_id: {**good, 'reference_ms': None}}},
                 'zero': {**data, 'tasks': {**data['tasks'], task_id: {**good, 'reference_ms': 0}}},
                 'nan': {**data, 'tasks': {**data['tasks'], task_id: {**good, 'reference_ms': float('nan')}}}}
        for name, value in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'calibration.json'
                path.write_text(json.dumps(value))
                with mock.patch.object(task_registry, 'HARNESS_CALIBRATION', path), \
                        self.assertRaisesRegex(UncalibratedTask, task_id):
                    task_registry.calibration(task_id)

    def test_banned_paths_are_recorded_not_enforced(self):
        for task in task_registry.tasks().values():
            self.assertIsInstance(task.banned_paths, tuple)

    def test_every_task_file_is_indexed_and_task_ids_are_unique(self):
        index = json.loads((task_registry.REGISTRY / 'index.json').read_text())
        self.assertEqual(list(task_registry.tasks()), index['tasks'])
        self.assertEqual(list(task_registry.tasks('active')), list(LEGACY))
        ids = [s.task_id for t in task_registry.tasks().values() for s in t.shapes.values()]
        self.assertEqual(len(ids), len(set(ids)))
        for task in task_registry.tasks().values():
            for shape in task.shapes.values():
                self.assertEqual(task_registry.find_task_id(shape.task_id), (task, shape))
        self.assertIsNone(task_registry.find_task_id('nope'))


if __name__ == '__main__':
    unittest.main()
