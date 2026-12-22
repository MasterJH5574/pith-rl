"""CPU-only checks of the start kernels' stored grades: python3 -m unittest examples.tirx_agent.test_start_grade."""
import copy
import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

from . import performance_reward, start_grade, start_kernel, task_registry
from .core import REUSED_RESULT, run_episode
from .credit import plan, resolve
from .milestones import summarize
from .performance_reward import CALIBRATION, COMPILER, DEVICE, HARNESS_CALIBRATION, final_evaluation
from .test_core import Sample, Tokenizer

ROOT = Path(__file__).resolve().parents[2]
VARIANT = start_kernel.get_variant('gemm_swiglu__start_slow_3f3f04f6')
TASK_ID = task_registry.get_task(VARIANT.task).shape().task_id
IMAGE = 'sha256:' + '1' * 64
RUNTIME = {'backend': 'enroot', 'gate_files': task_registry.gate_file_pins(), 'state_directory': '/secret/path'}
EVALUATE = '{"name":"evaluate","arguments":{}}'
LOOK = '{"name":"run_command","arguments":{"command":"look"}}'
REWRITE = '{"name":"run_command","arguments":{"command":"rewritten"}}'


def report(source, number, latency):
    """A passing CheckedEvaluator report of source, with what a real one carries beside the verdict."""
    _, worker, worker_sha, oracle = CALIBRATION[TASK_ID]
    digest = start_grade.hashlib.sha256(source.encode()).hexdigest()
    check = {'failure_kind': None, 'status': 'passed', 'tool': 'synccheck', 'source_sha256': digest,
             'report': {'verdict': 'clean', 'findings': [], 'findings_total': 0, 'summary': '/secret/path'}}
    return {'task_id': TASK_ID, 'sha256': digest, 'correct': True, 'eligible': True, 'numerically_correct': True,
            'failure_kind': None, 'evaluated_by': 'gpu', 'device_uuid': DEVICE, 'reference_sha256': oracle,
            'compiler_version': COMPILER, 'timer_id': HARNESS_CALIBRATION['timer_id'],
            'trusted_source_hashes': {**HARNESS_CALIBRATION['timing_sha256'], worker: worker_sha, 'kernel.py': digest},
            'timing_backends': HARNESS_CALIBRATION['tasks'][TASK_ID]['timing_backends'],
            'baseline': 'Torch reference; correctness independently checked on CPU', 'baseline_ms': .5,
            'latency_ms': latency, 'service_instance_id': 'instance', 'service_request_id': f'request-{number}',
            'cpu_checks': {'synccheck': check}, 'cpu_gate_time': {'seconds': 127.6, 'limit_seconds': 600},
            'worker_steps': {'prepare': {'host': 'secret-host'}}, 'service_lease_ms': {'wait': 1., 'held': 2.},
            'worker_cpu_seconds': {'user': 1., 'system': 1.}, 'client_timing': {'node': 'secret-host'}}


class Evaluator:
    """A passing evaluator that counts its requests: latencies in order, then the last one again."""

    def __init__(self, *latencies):
        self.latencies, self.sources = list(latencies), []

    async def __call__(self, source, metadata):
        self.sources.append(source)
        latency = self.latencies.pop(0) if len(self.latencies) > 1 else self.latencies[0]
        return latency if isinstance(latency, dict) else report(source, len(self.sources), latency)


def identity(**changes):
    return start_grade.evaluator_identity(VARIANT.task, changes.get('image', IMAGE), changes.get('runtime', RUNTIME))


async def make_grade(evaluate_ms=.1, rechecks=(.1, .101, .102)):
    evaluator = Evaluator(evaluate_ms, *rechecks)
    evaluate = await evaluator(VARIANT.source, {})
    final = await final_evaluation(evaluator, VARIANT.source, {'task_id': TASK_ID})
    content = start_grade.build(VARIANT, evaluate, final, identity(), '2026-12-22T00:00:00Z')
    return json.loads(json.dumps(content))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'setup/tirx-b200/rl/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ValidityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.directory = Path(self.scratch.name)
        self.grade = await make_grade()

    def tearDown(self):
        self.scratch.cleanup()

    def load(self, grade=None, now=None):
        (self.directory / f'{VARIANT.sha256}.json').write_text(json.dumps(self.grade if grade is None else grade))
        return start_grade.load(VARIANT, now or identity(), self.directory)

    def test_the_file_keeps_no_path_host_or_cost_of_the_grading_run(self):
        text = json.dumps(self.grade)
        for word in ('secret', 'worker_steps', 'service_lease', 'client_timing', 'worker_cpu', 'recheck_retries',
                     'infrastructure_retries'):
            self.assertNotIn(word, text)

    def test_anything_else_is_refused(self):
        self.assertEqual(start_grade.load(VARIANT, identity(), self.directory), (None, 'no file'))

        def changed(path, value):
            grade = copy.deepcopy(self.grade)
            target = grade
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            return grade
        score = ('recheck', 'report', 'performance_score')
        cases = {('schema',): 0, ('sha256',): '0' * 64, ('task_id',): 'other', ('recheck',): None, ('evaluate',): None,
                 ('recheck', 'calibration'): '0' * 64, (*score, 'latencies_ms'): [.1, .1], (*score, 'reward'): 9.,
                 (*score, 'requests'): [['i', '1']] * 3, ('evaluate', 'correct'): False, ('evaluate', 'sha256'): 'x',
                 ('evaluate', 'eligible'): False, ('evaluate', 'task_id'): 'x', ('evaluator',): {},
                 ('graded_at',): None, ('evaluate', 'latency_ms'): None}
        for path, value in cases.items():
            with self.subTest(path=path):
                grade, reason = self.load(changed(path, value))
                self.assertIsNone(grade)
                self.assertTrue(reason)
        for text in ('', '[]', '{"schema": 1'):
            (self.directory / f'{VARIANT.sha256}.json').write_text(text)
            self.assertIsNone(start_grade.load(VARIANT, identity(), self.directory)[0])

    def test_a_calibration_change_invalidates_it(self):
        reference, *pins = CALIBRATION[TASK_ID]
        with mock.patch.dict(performance_reward.CALIBRATION, {TASK_ID: (reference * 1.01, *pins)}):
            self.assertEqual(self.load(), (None, 'the rechecks are not reusable under this calibration'))

    def test_an_evaluator_change_invalidates_it(self):
        gate = copy.deepcopy(RUNTIME)
        gate['gate_files']['/opt/cpu_gate.py']['sha256'] = '0' * 64
        files = task_registry.trusted_files(VARIANT.task)
        files = (*files[:3], {**files[3], 'oracle_common.py': 'changed'})
        # The judge's own wrapper and test loop count too (JUDGE_FILES).
        read = Path.read_text
        self.assertEqual(self.load(now=identity(image='sha256:other')), (None, 'evaluator changed: image'))
        self.assertEqual(self.load(now=identity(runtime=gate)), (None, 'evaluator changed: gate_files'))
        with mock.patch.object(start_grade, 'trusted_files', return_value=files):
            self.assertEqual(self.load(now=identity()), (None, 'evaluator changed: judge_files'))
        for name in start_grade.JUDGE_FILES:
            with mock.patch.object(Path, 'read_text', lambda path, *a, **k: read(path, *a, **k) + '#' * (path.name == name)):
                now = identity()
            self.assertEqual(self.load(now=now), (None, 'evaluator changed: judge_files'))
        for name in ('COMPILER', 'DEVICE'):
            with mock.patch.object(start_grade, name, 'other'):
                self.assertEqual(self.load(now=identity()), (None, 'evaluator changed: judge'))
        # Where an executor keeps its sandboxes decides no verdict.
        self.assertEqual(identity(runtime={**RUNTIME, 'state_directory': '/elsewhere'}), identity())

    def test_configure_is_off_by_default_and_says_why_a_grade_is_not_used(self):
        def configure(config, variant=VARIANT):
            return start_grade.configure(config, variant, IMAGE, RUNTIME, self.directory)
        on = {'start_kernel_pregraded': True}
        self.assertEqual(configure(on), (None, {'sha256': VARIANT.sha256, 'used': False, 'reason': 'no file'}))
        self.load()
        self.assertEqual(configure({}), (None, None))
        self.assertEqual(configure(on, None), (None, None))
        grade, record = configure(on)
        self.assertEqual(grade, self.grade)
        self.assertEqual(record, {'sha256': VARIANT.sha256, 'used': True, 'reason': None, 'latency_ms': .1,
                                  'median_latency_ms': .101, 'graded_at': '2026-12-22T00:00:00Z'})
        with self.assertRaisesRegex(ValueError, 'true or false'):
            configure({'start_kernel_pregraded': 'yes'})

    def test_committed_grades_are_of_registered_start_kernels_and_name_no_path(self):
        known = {v.sha256 for v in start_kernel.variants().values()}
        for path in start_grade.GRADED.glob('*'):
            with self.subTest(path=path.name):
                self.assertIn(path.stem, known)
                self.assertEqual(json.loads(path.read_text())['sha256'], path.stem)
                self.assertIsNone(re.search(r'"/|/mnt|/home|/tmp', path.read_text()))


class EpisodeTests(unittest.IsolatedAsyncioTestCase):
    """run_episode over a workspace that starts with the start kernel."""

    async def asyncSetUp(self):
        self.grade = await make_grade()
        self.options = dict(evaluate_final_candidate=True, max_context=65536, include_progress=True,
                            start_kernel=VARIANT.source, evaluate_cpu_time=True, evaluate_next_step='v2')

    async def phase(self, actions, evaluator, *, state=None, **kwargs):
        """One run_episode; its sample, the workspace and every request's text."""
        sample, workspace = state or (Sample(), None)
        sample.metadata.setdefault('task_id', TASK_ID)
        if state is None:
            sample.metadata['task_id'] = TASK_ID
        requests, actions, tokenizer = [], list(actions), Tokenizer()

        class Workspace:
            source, commands = VARIANT.source, []

            async def run(self, command):
                self.commands.append(command)
                if command != 'look':
                    self.source = command if command != 'restore' else VARIANT.source
                return {'exit_code': 0, 'output': 'ok'}

            async def artifact(self):
                return self.source
        workspace = workspace or Workspace()

        async def infer(ids, remaining):
            requests.append(tokenizer.decode(ids))
            tokens = tokenizer.encode(actions.pop(0))
            return {'meta_info': {'output_token_logprobs': [[-.3, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}}}
        await run_episode(None, sample, tokenizer, infer, workspace, evaluator, **{**self.options, **kwargs})
        return sample, workspace, requests

    async def test_the_unchanged_start_sends_no_request_and_the_model_sees_the_same_result(self):
        # The same numbers from a real evaluator and from the file: every token the model reads is equal.
        real, stored = Evaluator(.1, .1, .101, .102), Evaluator(9.)
        shown = {}
        for name, evaluator, grade in (('real', real, None), ('stored', stored, self.grade)):
            sample, workspace, requests = await self.phase([LOOK, EVALUATE, LOOK], evaluator, max_turns=3,
                                                           start_grade=grade)
            shown[name] = requests, workspace.commands, sample
        self.assertEqual((len(real.sources), len(stored.sources)), (4, 0))
        self.assertEqual(shown['stored'][0], shown['real'][0])
        self.assertEqual(shown['stored'][1], ['look', 'look'])
        self.assertIn('latency_ms', shown['stored'][0][-1])
        for word in ('start_graded', 'graded_at', '2026-12-22', 'request-1', 'pregraded'):
            self.assertNotIn(word, shown['stored'][0][-1])
        real, stored = shown['real'][2], shown['stored'][2]
        self.assertEqual(stored.reward, real.reward)
        self.assertEqual(stored.tokens, real.tokens)
        [candidate] = stored.metadata['tirx_candidates']
        self.assertEqual(candidate['report'][start_grade.MARKER],
                         {'graded_at': '2026-12-22T00:00:00Z', 'service_request_id': 'request-1'})
        score = stored.metadata['tirx_performance_score']
        self.assertEqual(score['rechecks_reused_from']['phase'], 'start_graded')
        self.assertEqual(score['median_latency_ms'], .101)
        self.assertEqual(stored.metadata['tirx_rechecks'], [self.grade['recheck']])
        self.assertEqual(start_grade.requests_saved(stored.metadata), 4)
        self.assertEqual(start_grade.requests_saved(real.metadata), 0)

    async def test_the_start_is_no_incumbent_until_it_is_evaluated(self):
        stored = Evaluator(9.)
        sample, _, requests = await self.phase([LOOK, LOOK], stored, max_turns=2, start_grade=self.grade,
                                               evaluate_final_candidate=False)
        self.assertEqual((sample.metadata['tirx_candidates'], sample.metadata['tirx_rechecks']), ([], []))
        self.assertNotIn('tirx_best', sample.metadata)
        self.assertEqual(sample.reward, -1.)
        self.assertNotIn('"best"', requests[-1])
        # Never evaluated by the model, the finalizer evaluates it, from the file.
        sample, _, _ = await self.phase([LOOK], stored, max_turns=1, start_grade=self.grade)
        self.assertIn('tirx_terminal_evaluation', sample.metadata)
        self.assertEqual((sample.metadata['tirx_performance_score']['median_latency_ms'], stored.sources), (.101, []))

    async def test_changed_bytes_are_measured(self):
        evaluator = Evaluator(.05, .05, .0501, .0502)
        sample, _, _ = await self.phase([EVALUATE, REWRITE, EVALUATE], evaluator, max_turns=3, start_grade=self.grade)
        self.assertEqual(evaluator.sources, ['rewritten'] * 4)
        first, second = sample.metadata['tirx_candidates']
        self.assertIn(start_grade.MARKER, first['report'])
        self.assertNotIn(start_grade.MARKER, second['report'])
        score = sample.metadata['tirx_performance_score']
        self.assertEqual(score['median_latency_ms'], .0501)
        self.assertNotIn('rechecks_reused_from', score)
        # The stored triple was not used, so it is not in the record.
        self.assertEqual([r['origin']['phase'] for r in sample.metadata['tirx_rechecks']], ['acquisition'])
        self.assertEqual(start_grade.requests_saved(sample.metadata), 1)

    async def two_phases(self, actions, evaluator):
        sample, workspace, _ = await self.phase([EVALUATE], evaluator, max_turns=1, stop_on_correct=True,
                                                start_grade=self.grade)
        self.assertEqual(sample.metadata['tirx_termination'], 'first_correct')
        sample, _, _ = await self.phase(actions, evaluator, state=(sample, workspace), max_turns=len(actions),
                                        start_grade=self.grade, continuation_observation={'tool_result': {}})
        return sample

    async def test_both_final_evaluations_of_a_whole_episode_reuse_the_triple(self):
        evaluator = Evaluator(.2)
        sample = await self.two_phases([REWRITE, EVALUATE], evaluator)  # slower, so the start stays the winner
        self.assertEqual(len(evaluator.sources), 1)
        self.assertEqual(sample.metadata['tirx_rechecks'], [self.grade['recheck']])
        self.assertEqual(sample.metadata['tirx_performance_score']['rechecks_reused_from']['phase'], 'start_graded')
        self.assertNotIn('tirx_recheck_retries', sample.metadata)

    async def test_credit_uses_the_stored_triple_for_the_first_kernel(self):
        evaluator = Evaluator(.05)
        sample = await self.two_phases([REWRITE, EVALUATE], evaluator)
        self.assertEqual([r['origin']['phase'] for r in sample.metadata['tirx_rechecks']],
                         ['start_graded', 'optimization'])
        mode, options = resolve('two_phase', None)
        summary = plan(sample.metadata, mode, options)['summary']
        self.assertAlmostEqual(summary['first_speedup'], CALIBRATION[TASK_ID][0] / .101)

    async def test_repeated_evaluates_with_and_without_evaluate_reuse(self):
        for reuse in (False, True):
            with self.subTest(evaluate_reuse=reuse):
                evaluator = Evaluator(9.)
                sample, _, requests = await self.phase([EVALUATE, EVALUATE, LOOK], evaluator, max_turns=3,
                                                       start_grade=self.grade, evaluate_reuse=reuse)
                self.assertEqual(evaluator.sources, [])
                self.assertEqual(json.dumps(REUSED_RESULT.format(candidate=1))[1:-1] in requests[-1], reuse)
                self.assertEqual(start_grade.requests_saved(sample.metadata), 4 if reuse else 5)

    async def test_reports_do_not_count_the_stored_result_as_this_episodes(self):
        stored, _, _ = await self.phase([EVALUATE], Evaluator(9.), max_turns=1, start_grade=self.grade)
        real, _, _ = await self.phase([EVALUATE], Evaluator(.1), max_turns=1)
        stages = {name: summarize(sample)['stages'] for name, sample in (('stored', stored), ('real', real))}
        self.assertIn('gpu_worker_reached', stages['real'])
        self.assertNotIn('gpu_worker_reached', stages['stored'])
        self.assertIn('before the episode', stages['stored']['correct']['evidence'])
        script, timeline = load_script('start_kernel_report'), load_script('rollout_timeline')
        with tempfile.TemporaryDirectory() as directory:
            rows = {}
            for name, sample in (('stored', stored), ('real', real)):
                sample.metadata.update(task=VARIANT.task, start_kernel=VARIANT.id, tirx_start_kernel=VARIANT.record())
                path = Path(directory) / name / 'train' / 'group-0-episode-0'
                path.mkdir(parents=True)
                (path / 'episode.json').write_text(json.dumps({'group_index': 0, 'metadata': sample.metadata}))
                row = script.episode_row(path / 'episode.json')
                rows[name] = row['start_measured_ms'], row['pregraded_candidates'], row['final_pregraded'], timeline.reused_requests(path)
        self.assertEqual(rows, {'stored': (None, 1, True, (0, 4)), 'real': (.1, 0, False, (0, 0))})


class GradingScriptTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.script = load_script('grade_start_kernel')
        self.scratch = tempfile.TemporaryDirectory()
        self.output = Path(self.scratch.name)

    def tearDown(self):
        self.scratch.cleanup()

    async def grade(self, evaluator):
        async def sleep(seconds):
            self.slept.append(seconds)
        self.slept = []
        with redirect_stdout(io.StringIO()):
            return await self.script.grade(VARIANT, evaluator, identity(), self.output, sleep)

    async def test_four_requests_write_a_file_an_episode_uses(self):
        t = VARIANT.latency_ms
        evaluator = Evaluator(t, t, t * 1.01, t * 1.02)
        path = await self.grade(evaluator)
        self.assertEqual(evaluator.sources, [VARIANT.source] * 4)
        self.assertEqual(path, self.output / 'graded' / f'{VARIANT.sha256}.json')
        grade, reason = start_grade.load(VARIANT, identity(), path.parent)
        self.assertIsNone(reason)
        self.assertEqual(grade['evaluate']['latency_ms'], t)
        self.assertIn('worker_steps', (self.output / f'{VARIANT.id}.json').read_text())  # the full reports, kept aside

    async def test_a_failure_scattered_timings_or_an_unrecorded_speedup_write_no_file(self):
        failed = {'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'correctness'}
        cases = {'evaluate did not pass': (failed,), 'final evaluation did not pass': (.1, .1, failed),
                 'more than 5%': (.1, .1, .12, .15), 'by more than 5%': (.12, .1, .1, .1),
                 'faster than the recorded': (VARIANT.latency_ms / 1.2,)}
        for message, latencies in cases.items():
            with self.subTest(message):
                with self.assertRaisesRegex(RuntimeError, message):
                    await self.grade(Evaluator(*latencies))
                self.assertFalse((self.output / 'graded').exists())

    @unittest.skipUnless(importlib.util.find_spec('kcoral'), 'needs the judge client')
    async def test_an_unanswered_evaluate_is_sent_again(self):
        from .kcoral_evaluator import RETRYABLE_JUDGE_ERRORS, EvaluationInfrastructureError
        passing, calls = Evaluator(VARIANT.latency_ms), []

        async def busy_once(source, metadata):
            calls.append(source)
            if len(calls) == 1:
                raise EvaluationInfrastructureError(next(iter(RETRYABLE_JUDGE_ERRORS)))
            return await passing(source, metadata)
        await self.grade(busy_once)
        self.assertEqual((len(calls), self.slept), (5, [30]))


@unittest.skipUnless(importlib.util.find_spec('kcoral') and importlib.util.find_spec('torch'),
                     'needs the controller environment')
class GenerateTests(unittest.IsolatedAsyncioTestCase):
    """generate() itself, its model, sandbox and evaluator faked: the config key reaches run_episode."""

    async def run_generate(self, directory, **setting):
        import sys
        import types
        from . import explore_b200, generate
        from .test_core import QwenTokenizer, qwen_observation, tool_call
        from slime.utils.types import Sample as SlimeSample

        directory.mkdir()
        config = {'runtime_id': 'r', 'judge_url': 'u', 'context_tokens': 131072, 'episode_turns': 180,
                  'episode_generated_tokens': 163840, 'episode_seconds': 5400, 'compaction': False,
                  'low_context_tokens': 4096, 'turn_generation_tokens': 6144, 'observation_lines': 120, **setting}
        (directory / 'config.json').write_text(json.dumps(config))
        (directory / 'runtime.json').write_text(json.dumps(
            {'runtime_id': 'r', 'images': {task_registry.get_task(VARIANT.task).sandbox['image']: IMAGE}}))
        row = start_kernel.row(VARIANT.id, 180, 131072)
        sample = SlimeSample(index=0, group_index=0, rollout_id=0, prompt=row['prompt'], metadata=row['metadata'])
        actions, evaluator = [tool_call('evaluate'), tool_call('submit')], Evaluator(.1, .1, .101, .102)
        tokenizer = QwenTokenizer()

        class Sandbox:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return None

            async def run(self, command):
                return {'exit_code': 0, 'output': '', 'timed_out': False}

            async def artifact(self):
                return VARIANT.source

            async def snapshot(self, path):
                return None

        async def post(url, request, **_):
            tokens = tokenizer.encode(actions.pop(0))
            return {'meta_info': {'output_token_logprobs': [[-.3, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}, 'weight_version': '1'}}
        rollout = types.ModuleType('slime.rollout.sglang_rollout')
        rollout.GenerateState = lambda args: types.SimpleNamespace(tokenizer=tokenizer)
        args = types.SimpleNamespace(rollout_max_context_len=131072, sglang_router_ip='h', sglang_router_port=1)
        environment = {'TIRX_RL_CONFIG': str(directory / 'config.json'), 'TIRX_RL_OUTPUT': str(directory),
                       'TIRX_TASK_RUNTIME': str(directory / 'runtime.json'), 'TIRX_SANDBOX_BACKEND': 'docker'}
        with mock.patch.dict('os.environ', environment), \
                mock.patch.dict(sys.modules, {'slime.rollout.sglang_rollout': rollout}), \
                mock.patch('slime.utils.http_utils.post', post), \
                mock.patch.object(explore_b200, 'observation_formatter', lambda *_: qwen_observation), \
                mock.patch.object(explore_b200, 'assistant_turn_end', lambda *_: '<|im_end|>'), \
                mock.patch.object(generate, 'make_environment', lambda *_, **__: Sandbox()), \
                mock.patch('examples.tirx_agent.checked_evaluator.CheckedEvaluator', lambda *_, **__: evaluator):
            segments = await generate.generate(args, sample, {'temperature': 1})
        return sample, segments, evaluator

    async def test_the_config_key_selects_the_stored_grade(self):
        grade = await make_grade()
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            graded = scratch / 'graded'
            graded.mkdir()
            grade['evaluator'] = start_grade.evaluator_identity(VARIANT.task, IMAGE, {'backend': 'docker'})
            (graded / f'{VARIANT.sha256}.json').write_text(json.dumps(grade))
            real = start_grade.configure
            with mock.patch('examples.tirx_agent.generate.configure_start_grade',
                            lambda *a: real(*a, directory=graded)):
                off, off_segments, asked = await self.run_generate(scratch / 'off')
                self.assertEqual(len(asked.sources), 4)
                self.assertNotIn('tirx_start_grade', off.metadata)
                on, on_segments, asked = await self.run_generate(scratch / 'on', start_kernel_pregraded=True)
                self.assertEqual(len(asked.sources), 0)
                (graded / f'{VARIANT.sha256}.json').unlink()
                missing, _, asked = await self.run_generate(scratch / 'missing', start_kernel_pregraded=True)
                self.assertEqual(len(asked.sources), 4)
        self.assertEqual(missing.metadata['tirx_start_grade'],
                         {'sha256': VARIANT.sha256, 'used': False, 'reason': 'no file'})
        self.assertTrue(on.metadata['tirx_start_grade']['used'])
        self.assertEqual((on.metadata['tirx_termination'], on.reward), (off.metadata['tirx_termination'], off.reward))
        self.assertEqual(on.metadata['tirx_termination'], 'submitted')
        self.assertEqual([s.tokens for s in on_segments], [s.tokens for s in off_segments])


if __name__ == '__main__':
    unittest.main()
