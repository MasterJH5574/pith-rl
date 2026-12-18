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
# GEMM v11 (no public-factory submissions) has its own B200 calibration; v10 keeps its entry.
CALIBRATED_LEGACY = ('gemm', 'attention')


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
    active = list(task_registry.tasks('active'))
    committed = {n: (ROOT / f'setup/tirx-b200/rl/{n}.jsonl').read_text() for n in (*active, 'tasks')}
    out['committed_jsonl_sha256'] = {n: digest(v) for n, v in committed.items()}
    out['prepare_data_matches_committed'] = rows == [committed[n] for n in active] and ''.join(rows) == committed['tasks']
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


def with_gate(task, **gate):
    """The task with these cpu_gate fields changed, on the task and its default shape (which carries the
    resolved budget the evaluator and command_timeout read)."""
    import dataclasses
    default = task.shape()
    shapes = {**task.shapes, default.label: dataclasses.replace(default, cpu_gate={**default.cpu_gate, **gate})}
    return dataclasses.replace(task, cpu_gate={**task.cpu_gate, **gate}, shapes=shapes)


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
        for task in CALIBRATED_LEGACY:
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
            sandbox = task_registry.get_task(task).sandbox
            self.assertEqual((sandbox['image'], sandbox['tirx_task']), (task, task))
            self.assertEqual(task_registry.get_task(task).cpu_gate['reference_seconds'], None)


class CpuGateBudgetTests(unittest.TestCase):
    def test_budget_is_four_times_the_reference_clamped_to_600_and_1800(self):
        for reference, budget in ((0.5, 600), (150, 600), (150.1, 601), (300, 1200), (449.9, 1800), (2000, 1800)):
            with self.subTest(reference=reference):
                self.assertEqual(task_registry.cpu_gate_budget(reference), budget)
        for bad in (0, -1, float('nan'), float('inf'), None, True, '30'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                task_registry.cpu_gate_budget(bad)

    def test_every_task_budget_follows_its_measured_reference(self):
        for task in task_registry.tasks().values():
            gate = task.cpu_gate
            expected = (task_registry.CPU_GATE_MIN_SECONDS if gate['reference_seconds'] is None
                        else task_registry.cpu_gate_budget(gate['reference_seconds']))
            self.assertEqual(gate['seconds'], expected, task.name)

    def test_registry_refuses_a_budget_that_disagrees_with_its_measurement(self):
        good = json.loads((task_registry.REGISTRY / 'silu_and_mul.json').read_text())
        cases = {'unmeasured_raised': {'seconds': 900},
                 'measured_wrong': {'reference_seconds': 300.0, 'reference_evidence': 'x', 'seconds': 600},
                 'measured_no_evidence': {'reference_seconds': 300.0, 'reference_evidence': None, 'seconds': 1200},
                 'measured_invalid': {'reference_seconds': -1, 'reference_evidence': 'x', 'seconds': 600}}
        for name, change in cases.items():
            data = {**good, 'cpu_gate': {**good['cpu_gate'], **change}}
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                (Path(directory) / 'silu_and_mul.json').write_text(json.dumps(data))
                with mock.patch.object(task_registry, 'REGISTRY', Path(directory)), \
                        self.assertRaisesRegex(ValueError, 'CPU-gate budget|cpu_gate|reference gate time'):
                    task_registry._load_task('silu_and_mul')
        data = {**good, 'cpu_gate': {**good['cpu_gate'], 'reference_seconds': 300.0,
                                     'reference_evidence': 'workspace/cpu-gate-budget/1.2-silu_and_mul', 'seconds': 1200}}
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'silu_and_mul.json').write_text(json.dumps(data))
            with mock.patch.object(task_registry, 'REGISTRY', Path(directory)):
                self.assertEqual(task_registry._load_task('silu_and_mul').cpu_gate['seconds'], 1200)

    def test_command_timeout_is_twice_the_reference_clamped_to_180_and_600(self):
        expected = {'gemm': 600, 'attention': 600, 'silu_and_mul': 180, 'add_rmsnorm': 180,
                    'mxfp8_quantize': 180, 'nvfp4_quantize': 180, 'gdn_decode': 209,
                    'grouped_fp8_gemm': 220, 'gqa_window_attention': 253,
                    'gqa_causal_prefill': 196, 'gqa_prefill_d256': 325, 'paged_gqa_decode': 180,
                    'gemm_mlp': 234, 'fp8_blockwise_gemm': 180,
                    'gemm_swiglu': 443, 'gemv_decode': 278, 'grouped_gemm': 180,
                    'gdn_verify': 180, 'gdn_prefill': 237, 'kda_decode': 180, 'kda_prefill': 291}
        self.assertEqual({name: task_registry.command_timeout(name) for name in task_registry.tasks()}, expected)
        task = task_registry.get_task('silu_and_mul')
        for reference, seconds in ((None, 600), (16.1, 180), (90, 180), (90.1, 181), (250.2, 501), (300, 600), (900, 600)):
            changed = with_gate(task, reference_seconds=reference)
            with self.subTest(reference=reference), mock.patch.object(task_registry, 'get_task', return_value=changed):
                self.assertEqual(task_registry.command_timeout('silu_and_mul'), seconds)

    def test_sandbox_limits_default_to_command_timeout_and_16g(self):
        for name in task_registry.tasks():
            with self.subTest(task=name):
                self.assertEqual(generate.sandbox_limits({}, name, None), (task_registry.command_timeout(name), '16g'))

    def test_sandbox_limits_gate_take_the_cpu_gate_budget_and_memory(self):
        from .checked_evaluator import CPU_GATE_MEMORY
        config = {'sandbox_command_seconds': 'gate', 'sandbox_memory': 'gate'}
        expected = {'gqa_causal_prefill': 600, 'gqa_prefill_d256': 650, 'gqa_window_attention': 600}
        for name, seconds in expected.items():
            with self.subTest(task=name):
                self.assertEqual(generate.sandbox_limits(config, name, None), (seconds, CPU_GATE_MEMORY))
        for name in task_registry.tasks():
            with self.subTest(task=name):
                gate = task_registry.get_task(name).shape(None).cpu_gate['seconds']
                self.assertEqual(generate.sandbox_limits(config, name, None)[0], gate)
        self.assertEqual(CPU_GATE_MEMORY, '32g')
        self.assertEqual(generate.sandbox_limits({'sandbox_command_seconds': 3600, 'sandbox_memory': '24g'},
                                                 'gqa_prefill_d256', None), (3600, '24g'))

    def test_sandbox_limits_refuse_bad_values(self):
        for config in ({'sandbox_command_seconds': 0}, {'sandbox_command_seconds': True},
                       {'sandbox_command_seconds': 60.5}, {'sandbox_command_seconds': '600'},
                       {'sandbox_memory': '32'}, {'sandbox_memory': '0g'}, {'sandbox_memory': 32},
                       {'sandbox_memory': '32G'}, {'sandbox_memory': '32gb'}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                generate.sandbox_limits(config, 'gqa_prefill_d256', None)

    def test_evaluator_uses_the_task_budget(self):
        from .checked_evaluator import CheckedEvaluator
        task = task_registry.get_task('silu_and_mul')
        changed = with_gate(task, seconds=1234)
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch('examples.tirx_agent.checked_evaluator.get_task', return_value=changed):
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused', task='silu_and_mul',
                                         execution_runtime={'backend': 'docker'})
        self.assertEqual(evaluator.cpu_gate_seconds, 1234)

    def test_measurement_accepts_only_warm_clean_runs(self):
        import importlib.util
        import subprocess
        spec = importlib.util.spec_from_file_location('measure', ROOT / 'setup/tirx-b200/rl/measure_cpu_gate_budget.py')
        measure = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(measure)
        clean = {m: {'source_sha256': 'd', 'report': {'verdict': 'clean'}} for m in ('synccheck', 'racecheck')}
        ok = subprocess.CompletedProcess([], 0, json.dumps(clean), '')
        warm = {'numsim_cache': {'seeded': True, 'cache_hit': True}, 'durations': {'gate_request': 70.2, 'checks': 66}}
        self.assertIsNone(measure.check_run(ok, warm, 'd'))
        self.assertEqual(measure.run_seconds(warm), (70.2, 'gate_request'))
        self.assertIn('not warm', measure.check_run(ok, {'numsim_cache': {'cache_hit': False}}, 'd'))
        self.assertIn('other bytes', measure.check_run(ok, warm, 'e'))
        racy = {**clean, 'racecheck': {'source_sha256': 'd', 'report': {'verdict': 'error'}}}
        self.assertIn('not clean', measure.check_run(subprocess.CompletedProcess([], 0, json.dumps(racy), ''), warm, 'd'))
        self.assertIn('exit 124', measure.check_run(subprocess.CompletedProcess([], 124, '', 'timeout'), warm, 'd'))
        runs = [{'run': i, 'seconds': s, 'problem': None} for i, s in enumerate((70.0, 200.0, 90.0))]
        self.assertEqual(measure.derive(runs), {'reference_seconds': 90.0, 'cpu_gate_seconds': 600})
        runs[0]['problem'] = 'NumSim cache was not warm'
        self.assertEqual(list(measure.derive(runs)), ['refused'])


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
        for task in CALIBRATED_LEGACY:
            self.assertEqual(task_registry.require_runnable(task).task_id, generate.TASK_IDS[task])
        # GEMM v11 is timed on its own (image v11), not scored against v10's calibration.
        calibration = json.loads(task_registry.HARNESS_CALIBRATION.read_text())
        self.assertIn(generate.TASK_IDS['gemm'], calibration['tasks'])
        self.assertNotIn(generate.TASK_IDS['gemm'], calibration['pending'])

    def test_placeholder_or_invalid_calibration_is_refused(self):
        data = json.loads(task_registry.HARNESS_CALIBRATION.read_text())
        task_id = 'example_task_v1'
        good = data['tasks'][generate.TASK_IDS['attention']]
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

    def test_sandbox_masks_are_plain_sorted_paths_that_spare_what_sandboxes_need(self):
        own = {name: list(task.sandbox.get('mask', [])) for name, task in task_registry.tasks().items()}
        for task, paths in own.items():
            self.assertEqual(paths, sorted(set(paths)), task)
        # Every copy of the GEMM kernel a GEMM task could copy, in the package and the knowledge base.
        for task in ('gemm', 'gemm_mlp'):
            self.assertIn('/opt/zoo_reference.py', own[task])
            # File level since v12g: the GEMM kernel itself, not its directory.
            self.assertIn('/opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/fp16_bf16_gemm.py', own[task])
            self.assertIn('/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/tirx_kernels/gemm/fp16_bf16_gemm.py',
                          own[task])
        check = task_registry._check_mask
        check('t', ['/opt/a/b', '/opt/a/c'], 'T.md', [])
        lite = '/opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite'
        for bad in (['/opt/a/c', '/opt/a/b'], ['/opt/a', '/opt/a'], ['opt/a'], ['/opt/a/../b'], ['/opt/a/'],
                    ['/opt/.hidden'], ['/opt/a b'], ['/opt'], ['/opt/a', '/opt/a/b'], '/opt/a', [lite],
                    [lite + '/README.md'], ['/opt/venv/lib/python3.12/site-packages/tirx_kernels'],
                    ['/opt/tirx-docs/T.md'], ['/opt/tirx-tasks'], ['/opt/cpu_gate.py'], ['/opt/oracle.py']):
            with self.subTest(mask=bad), self.assertRaisesRegex(ValueError, 'sandbox.mask'):
                check('t', bad, 'T.md', ['oracle.py'])

    def test_only_the_heldout_split_runs_masked(self):
        """Held-out tasks cover their sandbox.mask; training tasks cover nothing, so the public kernels
        of their own operator (tirx-kernels, flash-linear-attention, zoo_reference.py) stay readable.
        The held-out split is empty for now (every task trains); a patched one shows the rule."""
        index = json.loads((task_registry.REGISTRY / 'index.json').read_text())
        self.assertEqual(index['heldout'], [])
        self.assertEqual(task_registry.task_masks(), {name: [] for name in task_registry.tasks()})
        heldout = ['gemm', 'gqa_causal_prefill', 'nvfp4_quantize', 'gdn_verify']
        with tempfile.TemporaryDirectory() as directory:
            registry = Path(directory)
            for path in task_registry.REGISTRY.glob('*.json'):
                (registry / path.name).write_text(path.read_text())
            (registry / 'index.json').write_text(json.dumps({**index, 'heldout': heldout}))
            task_registry._registry.cache_clear()
            try:
                with mock.patch.object(task_registry, 'REGISTRY', registry):
                    masks = task_registry.task_masks()
                    self.assertEqual(list(masks), list(task_registry.tasks()))
                    for name, task in task_registry.tasks().items():
                        with self.subTest(task=name):
                            expected = 'heldout' if name in heldout else 'train'
                            self.assertEqual(task_registry.split(name), expected)
                            self.assertIn(task_registry.split(name), task_registry.SPLITS)
                            self.assertEqual(masks[name], list(task.sandbox.get('mask', []))
                                             if expected == 'heldout' else [])
                    for name in heldout:
                        self.assertTrue(masks[name], name)
                    self.assertIn('/opt/zoo_reference.py', masks['gemm'])
                    self.assertEqual(task_registry.task_masks(['gemm_mlp', 'gdn_verify']),
                                     {'gemm_mlp': [], 'gdn_verify': task_registry.get_task('gdn_verify').sandbox['mask']})
                    with self.assertRaisesRegex(ValueError, 'Unknown task'):
                        task_registry.split('nope')
            finally:
                task_registry._registry.cache_clear()

    def test_size_variant_shapes_resolve_their_overrides(self):
        variants = {'gemm_mlp': 'm128_n14336_k4096', 'gemv_decode': 'm16_n4096_k14336',
                    'silu_and_mul': 't512_d14336', 'add_rmsnorm': 't768_d7168', 'mxfp8_quantize': 't512_d14336'}
        self.assertEqual(set(task_registry.shape_controls()), set(variants.items()))
        shape_pins = task_registry.shape_file_pins()
        for name, label in variants.items():
            with self.subTest(task=name):
                task = task_registry.get_task(name)
                default, shape = task.shape(), task.shape(label)
                # The default shape keeps the task's values; the variant has its own.
                self.assertEqual((default.oracle, default.prompt, default.docs, default.cpu_gate),
                                 (task.oracle, task.prompt, task.sandbox['docs'], task.cpu_gate))
                self.assertNotEqual(shape.oracle['module'], task.oracle['module'])
                self.assertIn(shape.oracle['module'], task.trusted_files)
                self.assertEqual(task_registry.sandbox_shape(name), None)
                self.assertEqual(task_registry.sandbox_shape(name, default.label), None)
                self.assertEqual(task_registry.sandbox_shape(name, label), label)
                # Its guide is mounted at the task's guide path; every other mount is the default's.
                guide = f"/opt/tirx-docs/{task.sandbox['docs']}"
                pins = shape_pins[name][label]
                self.assertEqual(pins[guide]['source'], f'docs/{shape.docs}')
                default_pins = task_registry.task_file_pins([name])[name]
                self.assertEqual({k: v for k, v in pins.items() if k != guide},
                                 {k: v for k, v in default_pins.items() if k != guide})
                self.assertIn(f'/opt/tirx-docs/{task.sandbox["docs"]}', task_registry.task_prompt(name, label))
                self.assertNotEqual(task_registry.task_prompt(name, label), task_registry.task_prompt(name))
        self.assertIsNone(task_registry.sandbox_shape('gemm', 1024))
        self.assertEqual(task_registry.shape_file_pins(['gemm']), {})

    def test_shape_overrides_are_validated(self):
        task = json.loads((task_registry.REGISTRY / 'silu_and_mul.json').read_text())
        label = 't512_d14336'
        bad = {
            'default overrides': lambda d: d['shapes'][d['default_shape']].update(summary='x'),
            'unknown field': lambda d: d['shapes'][label].update(colour='red'),
            'missing prompt': lambda d: d['shapes'][label].update(prompt='nope.txt'),
            'missing docs': lambda d: d['shapes'][label].update(docs='NOPE.md'),
            'untrusted oracle': lambda d: d['shapes'][label]['oracle'].update(module='gemm_mlp_reference.py'),
            'unmeasured budget': lambda d: d['shapes'][label]['cpu_gate'].update(seconds=700),
            'bad label': lambda d: d['shapes'].update({'Big!': d['shapes'][label]}),
        }
        for name, change in bad.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                registry = Path(directory)
                for path in task_registry.REGISTRY.glob('*.json'):
                    (registry / path.name).write_text(path.read_text())
                data = json.loads(json.dumps(task))
                change(data)
                (registry / 'silu_and_mul.json').write_text(json.dumps(data))
                task_registry._registry.cache_clear()
                try:
                    with mock.patch.object(task_registry, 'REGISTRY', registry), \
                            self.assertRaisesRegex(ValueError, 'Invalid task registry'):
                        task_registry._registry()
                finally:
                    task_registry._registry.cache_clear()

    def test_heldout_must_name_registered_tasks_once(self):
        index = json.loads((task_registry.REGISTRY / 'index.json').read_text())
        for bad in (['gemm', 'gemm'], ['nope'], 'gemm', None):
            with self.subTest(heldout=bad), tempfile.TemporaryDirectory() as directory:
                registry = Path(directory)
                for path in task_registry.REGISTRY.glob('*.json'):
                    (registry / path.name).write_text(path.read_text())
                (registry / 'index.json').write_text(json.dumps({**index, 'heldout': bad}))
                task_registry._registry.cache_clear()
                try:
                    with mock.patch.object(task_registry, 'REGISTRY', registry), \
                            self.assertRaisesRegex(ValueError, 'heldout'):
                        task_registry._registry()
                finally:
                    task_registry._registry.cache_clear()

    def test_banned_paths_are_recorded_not_enforced(self):
        for task in task_registry.tasks().values():
            self.assertIsInstance(task.banned_paths, tuple)

    def test_every_task_file_is_indexed_and_task_ids_are_unique(self):
        index = json.loads((task_registry.REGISTRY / 'index.json').read_text())
        self.assertEqual(list(task_registry.tasks()), index['tasks'])
        self.assertEqual(list(task_registry.tasks('active')),
                         [*LEGACY, 'silu_and_mul', 'add_rmsnorm', 'mxfp8_quantize', 'nvfp4_quantize', 'gdn_decode', 'grouped_fp8_gemm',
                          'gqa_window_attention', 'gqa_causal_prefill', 'gqa_prefill_d256', 'gemm_mlp',
                          'fp8_blockwise_gemm', 'gemm_swiglu', 'gemv_decode', 'grouped_gemm',
                          'gdn_verify', 'gdn_prefill', 'kda_decode', 'kda_prefill'])
        ids = [s.task_id for t in task_registry.tasks().values() for s in t.shapes.values()]
        self.assertEqual(len(ids), len(set(ids)))
        for task in task_registry.tasks().values():
            for shape in task.shapes.values():
                self.assertEqual(task_registry.find_task_id(shape.task_id), (task, shape))
        self.assertIsNone(task_registry.find_task_id('nope'))


if __name__ == '__main__':
    unittest.main()
