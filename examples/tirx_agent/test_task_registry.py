"""The task registry's record of GEMM and of the datasets, and its refusal of what cannot run.

testdata/task_registry_golden.json records what a rollout and the judge get (trusted_files, task_prompt, TASK_IDS, KcoralEvaluator, CALIBRATION and the prepare_data rows, as
sha256 digests). ``snapshot`` computes the same record through today's code; they must be equal.
"""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from . import explore_b200, generate, kcoral_evaluator, performance_reward, task_registry
from .task_registry import UncalibratedTask

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name('testdata') / 'task_registry_golden.json'
GEMM_SIZES = (128, 1024, 2048)


def digest(text):
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def snapshot():
    """The golden record's fields, computed through the current code paths."""
    out = {}
    prompts = {}
    for task, size in (('gemm', size) for size in GEMM_SIZES):
        for turns, context in ((48, 131072), (48, 32768), (7, 1000), (60, 65536)):
            prompts[f'{task}/{size}/{turns}/{context}'] = digest(explore_b200.task_prompt(size, turns, context, task))
    prompts['default'] = digest(explore_b200.task_prompt())
    out['task_prompt_sha256'] = prompts
    errors = {}
    for args in ((256, 48, 1, 'gemm'), (128, 48, 1, 'attention'), (128, 48, 1, 'conv'), (128, 0, 1, 'gemm'), (128, 1, 0, 'gemm')):
        try:
            explore_b200.task_prompt(*args)
            errors[repr(args)] = None
        except ValueError:
            errors[repr(args)] = 'ValueError'
    out['task_prompt_errors'] = errors
    out['generate_TASK_IDS'] = generate.TASK_IDS
    trusted = {}
    for task, size in (('gemm', size) for size in GEMM_SIZES):
        task_id, worker, reference, files = kcoral_evaluator.trusted_files(task, size)
        trusted[f'{task}/{size}'] = {'task_id': task_id, 'worker': worker, 'reference_name': reference,
                                     'files': {k: digest(v) for k, v in sorted(files.items())}, 'order': list(files)}
    out['trusted_files'] = trusted
    out['default_image'] = {t: kcoral_evaluator.default_image({'backend': 'docker'}, t) for t in ('gemm',)}
    enroot = {'backend': 'enroot', 'tasks': {'gemm': {'source_image': 'G'}}}
    out['default_image_enroot'] = {t: kcoral_evaluator.default_image(enroot, t) for t in ('gemm',)}
    out['calibration'] = {k: list(v) for k, v in sorted(performance_reward.CALIBRATION.items())}
    out['harness_calibration_tasks'] = sorted(performance_reward.HARNESS_CALIBRATION['tasks'])
    config = json.loads((ROOT / 'setup/tirx-b200/rl/config.json').read_text())
    rows = list(prepare_data().rows(config).values())
    out['prepare_data_rows_sha256'] = [digest(r) for r in rows]
    active = list(task_registry.tasks('active'))
    committed = {n: (ROOT / f'setup/tirx-b200/rl/{n}.jsonl').read_text() for n in (*active, 'tasks')}
    out['committed_jsonl_sha256'] = {n: digest(v) for n, v in committed.items()}
    out['prepare_data_matches_committed'] = (rows == [committed[n] for n in active]
                                             and prepare_data().training_rows(config) == committed['tasks'])
    evaluators = {}
    for task, size in (*(('gemm', size) for size in GEMM_SIZES), ('gemm', 256)):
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
        for task, size in (('gemm', size) for size in GEMM_SIZES):
            _, _, _, files = kcoral_evaluator.trusted_files(task, size)
            for name, source in files.items():
                if name == task_registry.get_task(task).shape(size).worker:
                    self.assertIn('from task_worker import main', source)
                elif name == 'harness_benchmark_common.py':
                    self.assertEqual(source, (task_registry.BASE / 'upstream/benchmark_common.py').read_text())
                else:
                    self.assertEqual(source, (task_registry.BASE / name).read_text())

    def test_pinned_worker_and_reference_bytes_match_calibration(self):
        """The judge-side bytes the registry names are the ones the calibration pinned, for every
        calibrated shape: the judge reports the hashes of the worker and reference the client sends,
        and a pin left behind when either file changes leaves every score unverified (score_evaluation)."""
        calibrated = performance_reward.HARNESS_CALIBRATION['tasks']
        shapes = [(name, size, shape) for name, task in task_registry.tasks().items()
                  for size, shape in task.shapes.items() if shape.task_id in calibrated]
        self.assertTrue({'silu_and_mul', 'gemm_mlp'} <= {name for name, _, _ in shapes})
        for name, size, shape in shapes:
            with self.subTest(task_id=shape.task_id):
                entry = task_registry.calibration(shape.task_id)
                _, worker, reference, files = kcoral_evaluator.trusted_files(name, size)
                self.assertEqual(entry['worker'], worker)
                self.assertEqual(digest(files[worker]), entry['worker_sha256'])
                self.assertEqual(digest(files[reference]), entry['reference_sha256'])


class TimeLimitTests(unittest.TestCase):
    def test_every_task_and_shape_has_the_same_gate_limit(self):
        from .checked_evaluator import CheckedEvaluator
        for name, task in task_registry.tasks().items():
            for size in (None, *task.shapes):
                with self.subTest(task=name, shape=size), tempfile.TemporaryDirectory() as directory:
                    evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused', task=name, size=size,
                                                 execution_runtime={'backend': 'docker'})
                    self.assertEqual(evaluator.cpu_gate_seconds, 600)

    def test_a_task_records_no_gate_time(self):
        # A task needs no measured reference gate time, and one left in its file is refused.
        for task in task_registry.tasks().values():
            for shape in task.shapes.values():
                self.assertEqual(set(shape.cpu_gate), {'checks', 'numsim'})
        good = json.loads((task_registry.REGISTRY / 'silu_and_mul.json').read_text())
        for extra in ({'seconds': 600}, {'reference_seconds': 90.0}):
            data = {**good, 'cpu_gate': {**good['cpu_gate'], **extra}}
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as directory:
                (Path(directory) / 'silu_and_mul.json').write_text(json.dumps(data))
                with mock.patch.object(task_registry, 'REGISTRY', Path(directory)), \
                        self.assertRaisesRegex(ValueError, 'cpu_gate fields'):
                    task_registry._load_task('silu_and_mul')

    def test_sandbox_limits_default_to_900_s_and_32_gb(self):
        self.assertEqual(generate.sandbox_limits({}), (900, '32g'))
        self.assertEqual(generate.sandbox_limits({'sandbox_command_seconds': 600, 'sandbox_memory': '16g'}),
                         (600, '16g'))

    def test_sandbox_limits_refuse_bad_values(self):
        for config in ({'sandbox_command_seconds': 0}, {'sandbox_command_seconds': True},
                       {'sandbox_command_seconds': 60.5}, {'sandbox_command_seconds': '600'},
                       {'sandbox_command_seconds': None}, {'sandbox_memory': '32'}, {'sandbox_memory': '0g'},
                       {'sandbox_memory': 32}, {'sandbox_memory': '32G'}, {'sandbox_memory': '32gb'}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                generate.sandbox_limits(config)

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
        self.assertEqual(measure.derive(runs), {'median_seconds': 90.0})
        runs[0]['problem'] = 'NumSim cache was not warm'
        self.assertEqual(list(measure.derive(runs)), ['refused'])


class RegistryRefusalTests(unittest.TestCase):
    def test_unknown_tasks_and_shapes_are_refused(self):
        for call in (lambda: task_registry.get_task('conv'),
                     lambda: task_registry.trusted_files('gemm', 256),
                     lambda: task_registry.task_prompt('silu_and_mul', 1024),
                     lambda: task_registry.require_runnable('gemm', 512)):
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()

    def test_uncalibrated_shape_cannot_start_a_real_run(self):
        calibrated = json.loads(task_registry.HARNESS_CALIBRATION.read_text())['tasks']
        for name, task in task_registry.tasks('active').items():
            for label, shape in task.shapes.items():
                with self.subTest(task=name, shape=label):
                    if shape.task_id in calibrated:
                        self.assertEqual(task_registry.require_runnable(name, label), shape)
                    else:
                        with self.assertRaises(UncalibratedTask):
                            task_registry.require_runnable(name, label)

    def test_a_retired_task_cannot_run_and_its_records_stay_readable(self):
        index = json.loads((task_registry.REGISTRY / 'index.json').read_text())
        self.assertEqual(set(index['retired']), {'attention'})
        for name, task_id in index['retired'].items():
            self.assertNotIn(name, task_registry.tasks())
            for call in (task_registry.get_task, task_registry.trusted_files, task_registry.require_runnable,
                         kcoral_evaluator.trusted_files):
                with self.subTest(call=call), self.assertRaisesRegex(ValueError, 'retired'):
                    call(name)
            self.assertIsNone(task_registry.row_task_id({'task': name, 'task_id': task_id}))
            # A recorded report of the last task_id still scores as it did.
            pinned = performance_reward.HARNESS_CALIBRATION
            entry = task_registry.calibration(task_id)
            report = {'task_id': task_id, 'sha256': 'x', 'correct': True, 'eligible': True,
                      'numerically_correct': True, 'compiler_version': performance_reward.COMPILER,
                      'timer_id': pinned['timer_id'], 'device_uuid': performance_reward.DEVICE,
                      'reference_sha256': entry['reference_sha256'], 'latency_ms': entry['reference_ms'],
                      'trusted_source_hashes': {**pinned['timing_sha256'], entry['worker']: entry['worker_sha256']},
                      'service_instance_id': 'i', 'service_request_id': 'r'}
            report['timing_backends'] = performance_reward.pinned_backends(task_id, report)
            score = performance_reward.score_evaluation(task_id, 'x', report)
            self.assertAlmostEqual(score['reward'], math.log(2))

    def test_the_reference_is_the_faster_of_control_and_pytorch(self):
        self.assertEqual(task_registry.reference_time(.03, .05), {'reference_ms': .03, 'reference_from': 'control'})
        self.assertEqual(task_registry.reference_time(.6, .03), {'reference_ms': .03, 'reference_from': 'pytorch'})
        for times in ((.03, None), (None, .03), (.03, 0), (.03, float('nan')), (True, .03)):
            with self.assertRaises(ValueError):
                task_registry.reference_time(*times)
        task_id, check = generate.TASK_IDS['gemv_decode'], task_registry.checked_reference
        both = {'control_ms': .6, 'pytorch_ms': .03}
        self.assertEqual(check(task_id, {**both, 'reference_ms': .03, 'reference_from': 'pytorch'}), .03)
        for entry in ({'reference_ms': .6}, {'reference_ms': .6, 'reference_from': 'control', 'control_ms': .6},
                      {'reference_ms': .03, 'reference_from': 'pytorch', 'pytorch_ms': .03},
                      {**both, 'reference_ms': .6, 'reference_from': 'control'}, {**both, 'reference_ms': .03}):
            with self.subTest(entry=entry), self.assertRaisesRegex(UncalibratedTask, task_id):
                check(task_id, entry)
        self.assertEqual(check('a_retired_id_v1', {'reference_ms': .6}), .6)

    def test_a_library_time_with_its_origin_can_be_the_reference(self):
        time, check = task_registry.reference_time, task_registry.checked_reference
        self.assertEqual(time(.05, .8, library_ms=.04), {'reference_ms': .04, 'reference_from': 'library'})
        self.assertEqual(time(.05, .8, library_ms=.06), {'reference_ms': .05, 'reference_from': 'control'})
        self.assertEqual(time(.05, .03, library_ms=.04), {'reference_ms': .03, 'reference_from': 'pytorch'})
        for wrong in (None, 0, float('nan')):
            with self.assertRaises(ValueError):
                time(.05, .8, library_ms=wrong)
        task_id, library = generate.TASK_IDS['gemv_decode'], {'name': 'any', 'version': '1.2', 'sha256': 'a' * 64}
        entry = {'control_ms': .05, 'pytorch_ms': .8, 'library_ms': .04, 'library': library,
                 'reference_ms': .04, 'reference_from': 'library'}
        self.assertEqual(check(task_id, entry), .04)
        without = lambda *names: {k: v for k, v in entry.items() if k not in names}
        for wrong in (without('library'), without('library_ms'), {**entry, 'library': {**library, 'sha256': 'a'}},
                      {**entry, 'library': {**library, 'version': ''}}, {**entry, 'library': {'name': 'any'}},
                      {**entry, 'reference_ms': .05, 'reference_from': 'control'}):
            with self.subTest(entry=wrong), self.assertRaisesRegex(UncalibratedTask, task_id):
                check(task_id, wrong)

    def test_placeholder_or_invalid_calibration_is_refused(self):
        data = json.loads(task_registry.HARNESS_CALIBRATION.read_text())
        task_id = 'example_task_v1'
        good = data['tasks'][generate.TASK_IDS['silu_and_mul']]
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
        variants = [('gemm', '1024'), ('gemm', '2048'), ('gemm_mlp', 'm128_n14336_k4096'),
                    ('gemv_decode', 'm16_n4096_k14336'), ('silu_and_mul', 't512_d14336'),
                    ('add_rmsnorm', 't768_d7168'), ('mxfp8_quantize', 't512_d14336'),
                    ('nvfp4_quantize', 't512_d14336'), ('paged_gqa_decode', 'b64_hq32_hkv8_d128_p16'),
                    ('gqa_window_attention', 's8192_hq4_hkv1_d256_w512'),
                    ('causal_conv_silu', 'n2048_t4096_c5376_w4'), ('attention_residual', 'm2048_k2_h7168'),
                    ('gemm_bf16_nvfp4', 'm128_n17920_k5120'), ('block_sparse_attention', 't16380_h4_d128')]
        self.assertEqual(set(task_registry.shape_controls()), set(variants))
        shape_pins = task_registry.shape_file_pins()
        for name, label in variants:
            with self.subTest(task=name, shape=label):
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

    def test_shape_overrides_are_validated(self):
        task = json.loads((task_registry.REGISTRY / 'silu_and_mul.json').read_text())
        label = 't512_d14336'
        bad = {
            'default overrides': lambda d: d['shapes'][d['default_shape']].update(summary='x'),
            'unknown field': lambda d: d['shapes'][label].update(colour='red'),
            'missing prompt': lambda d: d['shapes'][label].update(prompt='nope.txt'),
            'missing docs': lambda d: d['shapes'][label].update(docs='NOPE.md'),
            'untrusted oracle': lambda d: d['shapes'][label]['oracle'].update(module='gemm_mlp_reference.py'),
            'gate time': lambda d: d['shapes'][label]['cpu_gate'].update(seconds=700),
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

    def test_a_held_task_runs_but_is_in_no_training_rows(self):
        hold = task_registry.training_hold()
        self.assertEqual(set(hold), {'moe_routing', 'top_k_top_p', 'grouped_mxfp8_gemm', 'video_qkv_projection',
                                     'gemm_bf16_fp8', 'top_k_varlen', 'block_sparse_attention'})
        for path in [ROOT / 'setup/tirx-b200/rl/tasks.jsonl', *(ROOT / 'setup/tirx-b200/rl/data').glob('*/tasks.jsonl')]:
            with self.subTest(file=str(path)):
                rows = [json.loads(line)['metadata']['task'] for line in path.read_text().splitlines()]
                self.assertEqual(rows, [name for name in task_registry.tasks('active') if name not in hold])
                self.assertTrue(all((path.parent / f'{name}.jsonl').exists() for name in hold))
        index = json.loads((task_registry.REGISTRY / 'index.json').read_text())
        for bad in ({'nope': 'x'}, {'moe_routing': ''}, ['moe_routing']):
            with self.subTest(training_hold=bad), tempfile.TemporaryDirectory() as directory:
                registry = Path(directory)
                for path in task_registry.REGISTRY.glob('*.json'):
                    (registry / path.name).write_text(path.read_text())
                (registry / 'index.json').write_text(json.dumps({**index, 'training_hold': bad}))
                task_registry._registry.cache_clear()
                try:
                    with mock.patch.object(task_registry, 'REGISTRY', registry), \
                            self.assertRaisesRegex(ValueError, 'training_hold'):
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
                         ['gemm', 'silu_and_mul', 'add_rmsnorm', 'mxfp8_quantize', 'nvfp4_quantize', 'gdn_decode', 'grouped_fp8_gemm',
                          'gqa_window_attention', 'gqa_causal_prefill', 'gqa_prefill_d256', 'paged_gqa_decode', 'gemm_mlp',
                          'fp8_blockwise_gemm', 'gemm_swiglu', 'gemv_decode', 'grouped_gemm',
                          'gdn_verify', 'gdn_prefill', 'kda_decode', 'kda_prefill',
                          'mxfp8_gemm', 'nvfp4_gemm', 'gqa_varlen_prefill', 'mla_decode', 'moe_routing',
                          'top_k_top_p', 'grouped_mxfp8_gemm', 'rope_kv_append', 'causal_conv_silu',
                          'attention_residual', 'video_qkv_projection', 'gemm_bf16_nvfp4', 'gemm_bf16_fp8', 'top_k_varlen',
                          'paged_gqa_decode_fp8kv', 'block_sparse_attention'])
        ids = [s.task_id for t in task_registry.tasks().values() for s in t.shapes.values()]
        self.assertEqual(len(ids), len(set(ids)))
        for task in task_registry.tasks().values():
            for shape in task.shapes.values():
                self.assertEqual(task_registry.find_task_id(shape.task_id), (task, shape))
        self.assertIsNone(task_registry.find_task_id('nope'))


if __name__ == '__main__':
    unittest.main()
