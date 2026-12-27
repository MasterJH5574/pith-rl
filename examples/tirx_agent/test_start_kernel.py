"""CPU-only checks of the start-kernel variants: python3 -m unittest examples.tirx_agent.test_start_kernel."""
import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
import tokenize
import unittest

from . import enroot_worker, kernel_stub, start_kernel, task_registry
from .core import (FORECAST_EVALUATE, FORECAST_NONE_CORRECT, FORECAST_NONE_EVALUATED, FORECAST_START_COPY,
                   FORECAST_WRITE, run_episode)
from .test_core import Sample, Tokenizer
from .test_kernel_stub import Sandbox

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'setup/tirx-b200/rl/data/t180-c131072-start'
PROBE = {'fp8_blockwise_gemm', 'grouped_fp8_gemm', 'gqa_causal_prefill', 'gemm_swiglu'}
# Slow starts: the only correct kernel of the task's first 20 from-scratch episodes.
LOW_PRECISION = {'mxfp8_gemm': 'mxfp8_gemm__start_slow_9dcae04b', 'nvfp4_gemm': 'nvfp4_gemm__start_slow_ec7070e1'}
# Tasks with a slow and a median start, two different designs, and those that also have a best one: only
# where the library reaches a clearly shorter time than the fastest rollout kernel.
SLOW_MEDIAN = {'gqa_varlen_prefill', 'gemm_mlp', 'gqa_prefill_d256', 'gqa_window_attention', 'gdn_decode', 'gdn_verify',
               'kda_decode', 'mxfp8_gemm', 'nvfp4_gemm'}
WITH_BEST = {'gqa_prefill_d256', 'gqa_window_attention', 'gdn_verify'}
# Of the tasks above and these, a start may be of another shape than the default one: the rungs of each (task, shape).
SHAPED = {('attention_residual', None): {'slow', 'median'}, ('attention_residual', 'm2048_k2_h7168'): {'slow', 'median'},
          ('gemm_bf16_nvfp4', None): {'slow', 'median'}, ('gemm_bf16_nvfp4', 'm128_n17920_k5120'): {'slow', 'median'},
          ('gemm_bf16_fp8', None): {'slow', 'median', 'best'}, ('paged_gqa_decode', None): {'slow', 'median'},
          ('paged_gqa_decode', 'b64_hq32_hkv8_d128_p16'): {'slow', 'median', 'best'},
          ('grouped_gemm', None): {'slow', 'median'}, ('top_k_varlen', None): {'slow'}, ('video_qkv_projection', None): {'slow'}}
# Tasks with one start too, less far from the reference (LOW_PRECISION's are over 5x): the least start / reference time.
ONE_START = {'top_k_top_p': ('top_k_top_p__start_slow_22103e2e', 2.5),
             'mla_decode': ('mla_decode__start_slow_d77aa394', 1.5),
             'moe_routing': ('moe_routing__start_median_ef371d5b', 1.1)}
# Tasks whose starts are successive versions of one design, slowest first: each is at least 1.2x faster than the one before.
SUCCESSIVE = {'gdn_prefill': ['gdn_prefill__start_slow_f7006360', 'gdn_prefill__start_median_72030209',
                              'gdn_prefill__start_best_fe931422']}
# The exact model-facing prompt of one variant at the v12q long-context budget.
FP8_MEDIAN_PROMPT = """\
Implement a dense FP8 GEMM with blockwise scales (DeepGEMM style) on B200 (sm_100a),
D = A @ B.T with M=4096, N=2048, K=2048. Inputs (contiguous, row-major): A uint8
[4096,2048], the FP8 E4M3 (e4m3fn) codes of A; SFA float32 [4096,16], the scale of
A[m,128j:128j+128]; B uint8 [2048,2048], the E4M3 codes of B (K contiguous); SFB
float32 [16,16], the scale of B[128i:128i+128,128j:128j+128]. Write BF16 D [4096,2048]:
  D[m,n] = bf16( sum_k e4m3(A[m,k])*SFA[m,k/128] * e4m3(B[n,k])*SFB[n/128,k/128] )
Every scale is a power of two 2^e, |e| <= 40 (its float32 exponent field is the
UE8M0 code e+127), and SFA*SFB lies in [2^-60,2^60]. E4M3 codes are never NaN.
Accumulate in FP32 (any order).
The independent evaluator accepts |D - ref| <= 0.5 BF16 ULP(|ref|+E) + E, with
E = 2 gamma_K sum_k|products| (gamma_K = K u/(1-K u), u = 2^-24, K = 2048),
against a float64 reference. Preserve the inputs and write every element of D.
Choose instructions freely.

The workspace starts with a correct kernel in /workspace/kernel.py exporting fp8_blockwise_gemm(A,SFA,B,SFB,D) in one of the accepted forms described in
/opt/tirx-docs/FP8_BLOCKWISE_GEMM.md. That guide also describes the knowledge base and the checking
tools (Synccheck, Racecheck, NumSim, PTX dump). Make /workspace/kernel.py faster while keeping it correct.
The starting kernel is also saved in /workspace/start_kernel.py (read-only).

Budget: 180 turns, 131072 context tokens.
"""


class VariantRegistrationTests(unittest.TestCase):
    def test_probe_set_is_three_rungs_of_four_tasks_and_one_control(self):
        others = {*SLOW_MEDIAN, *ONE_START, *SUCCESSIVE, *(task for task, _ in SHAPED)}
        variants = {k: v for k, v in start_kernel.variants().items() if v.task not in others}
        self.assertEqual(len(variants), 13)
        self.assertEqual({v.task for v in variants.values()}, PROBE)
        for task in PROBE:
            rungs = ['slow', 'median', 'best'] + (['control'] if task == 'gqa_causal_prefill' else [])
            self.assertEqual(sorted(v.rung for v in variants.values() if v.task == task), sorted(rungs))

    def test_the_other_tasks_have_a_slow_and_a_median_start_and_some_a_best(self):
        for task in SLOW_MEDIAN:
            with self.subTest(task=task):
                latency = {v.rung: v.latency_ms for v in start_kernel.variants().values() if v.task == task}
                self.assertEqual(set(latency), {'slow', 'median'} | ({'best'} if task in WITH_BEST else set()))
                self.assertGreater(latency['slow'], 1.5 * latency['median'])
                self.assertGreater(latency['median'], latency.get('best', 0))

    def test_the_new_tasks_have_their_starts_at_each_shape(self):
        found = {}
        for v in start_kernel.variants().values():
            if v.task in {task for task, _ in SHAPED}:
                found.setdefault((v.task, v.shape), {})[v.rung] = v.latency_ms
        self.assertEqual({key: set(rungs) for key, rungs in found.items()}, SHAPED)
        for key, latency in found.items():
            with self.subTest(key=key):
                self.assertGreater(latency['slow'], 1.4 * latency.get('median', 0))
                self.assertGreater(latency.get('median', 9), 1.4 * latency.get('best', 0))
                task_id = task_registry.get_task(key[0]).shape(key[1]).task_id
                self.assertGreater(latency.get('median', latency['slow']), 1.2 * task_registry.calibration(task_id)['reference_ms'])

    def test_a_row_of_another_shape_than_the_start_kernels_is_refused(self):
        variant = next(v for v in start_kernel.variants().values() if v.shape)
        row = start_kernel.row(variant.id, 180, 131072)
        self.assertEqual(row['metadata']['shape'], variant.shape)
        self.assertIn(start_kernel.task_prompt(variant.task, variant.shape, 180, 131072).split('\n\n')[0], row['prompt'])
        for shape in (None, 'another'):
            with self.assertRaisesRegex(ValueError, f'at {variant.shape}'):
                start_kernel.for_row({**row['metadata'], 'shape': shape})

    def test_successive_starts_get_faster(self):
        for task, ids in SUCCESSIVE.items():
            starts = [v for v in start_kernel.variants().values() if v.task == task]
            self.assertEqual({v.id for v in starts}, set(ids))
            times = [start_kernel.variants()[i].latency_ms for i in ids]
            for slower, faster in zip(times, times[1:]):
                self.assertGreater(slower, 1.2 * faster)

    def test_low_precision_tasks_have_a_slow_start_from_a_rollout(self):
        variants = start_kernel.variants()
        self.assertEqual({v.task: v.id for v in variants.values() if v.task in LOW_PRECISION and v.rung == 'slow'},
                         LOW_PRECISION)
        for task, variant_id in LOW_PRECISION.items():
            with self.subTest(task=task):
                variant = variants[variant_id]
                self.assertEqual(variant.rung, 'slow')
                # Far slower than the task's reference, so an episode has room to improve it.
                task_id = task_registry.get_task(task).shape().task_id
                self.assertGreater(variant.latency_ms, 5 * task_registry.calibration(task_id)['control_ms'])
                # A model's kernel, not the operator's: that one must never reach the model.
                control = (ROOT / f'setup/tirx-b200/rl/controls/{task}.py').read_text()
                self.assertNotEqual(ast.dump(ast.parse(start_kernel.strip_comments(control))),
                                    ast.dump(ast.parse(variant.source)))
                for word in ('reward', 'verdict', 'judge', 'kcoral', 'episode', 'reference', 'latency', 'correct',
                             'graded', 'verified', 'weka', '/mnt', '/home', '/opt', 'http'):
                    self.assertNotIn(word, variant.source.lower())

    def test_tasks_with_one_start_begin_from_a_rollout_kernel(self):
        for task, (variant_id, factor) in ONE_START.items():
            with self.subTest(task=task):
                [variant] = [v for v in start_kernel.variants().values() if v.task == task]
                self.assertEqual(variant.id, variant_id)
                task_id = task_registry.get_task(task).shape().task_id
                self.assertGreater(variant.latency_ms, factor * task_registry.calibration(task_id)['reference_ms'])
                control = (ROOT / f'setup/tirx-b200/rl/controls/{task}.py').read_text()
                self.assertNotEqual(ast.dump(ast.parse(start_kernel.strip_comments(control))),
                                    ast.dump(ast.parse(variant.source)))

    def test_control_variant_is_the_control_without_comments(self):
        [variant] = [v for v in start_kernel.variants().values() if v.rung == 'control']
        control = (ROOT / 'setup/tirx-b200/rl/controls/gqa_causal_prefill.py').read_text()
        self.assertTrue(control.startswith('"""'))
        self.assertEqual(start_kernel.strip_comments(control), variant.source)
        for word in ('reference', 'control', 'operator', 'never exposed', 'ported', 'FlashAttention'):
            self.assertNotIn(word.lower(), variant.source.lower())
        task_id = task_registry.get_task('gqa_causal_prefill').shape().task_id
        self.assertEqual(variant.latency_ms, task_registry.calibration(task_id)['control_ms'])

    def test_variant_ids_name_task_rung_and_kernel(self):
        for variant_id, variant in start_kernel.variants().items():
            with self.subTest(variant=variant_id):
                match = start_kernel.ID.fullmatch(variant_id)
                self.assertEqual((match['task'], match['rung'], match['sha8']),
                                 (variant.task, variant.rung, variant.sha256[:8]))
                self.assertEqual(hashlib.sha256(variant.path.read_bytes()).hexdigest(), variant.sha256)
                self.assertGreater(variant.latency_ms, 0)
                # The base task's identity: the same timed shape, so the same oracle, reference,
                # calibration and timing.
                self.assertEqual(task_registry.require_runnable(variant.task, variant.shape).task_id,
                                 task_registry.get_task(variant.task).shape(variant.shape).task_id)
                self.assertNotIn(variant_id, task_registry.tasks())

    def test_kernels_have_no_comments_or_docstrings(self):
        # Stored stripped, so no comment of an earlier episode points the model at a reference file.
        for variant_id, variant in start_kernel.variants().items():
            with self.subTest(variant=variant_id):
                source = variant.source
                tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
                self.assertEqual([t.string for t in tokens if t.type == tokenize.COMMENT], [])
                self.assertEqual(start_kernel.docstrings(ast.parse(source)), [])
                self.assertEqual(start_kernel.strip_comments(source), source)
                self.assertEqual(variant_id, f'{variant.task}__start_{variant.rung}_{variant.sha256[:8]}')

    def test_strip_comments_keeps_the_code(self):
        source = ('"""Module."""\n\n# header\n\nimport x  # why\n\n\n# a\n\n# b\ndef f(a):\n'
                  '    """Doc,\n    two lines."""\n    s = "# not a comment"\n    return s  # done\n\n\n'
                  'class C:\n    \'\'\'Doc.\'\'\'\n    y = 1\n# tail\n')
        self.assertEqual(start_kernel.strip_comments(source),
                         'import x\n\n\ndef f(a):\n    s = "# not a comment"\n    return s\n\n\nclass C:\n    y = 1\n')
        with self.assertRaisesRegex(ValueError, 'shares a line'):
            start_kernel.strip_comments('def f(): """Doc."""; return 1\n')

    def test_rungs_are_ordered_by_start_latency(self):
        for task in PROBE:
            latency = {v.rung: v.latency_ms for v in start_kernel.variants().values()
                       if v.task == task and v.rung != 'control'}
            self.assertGreater(latency['slow'], latency['median'])
            self.assertGreater(latency['median'], latency['best'])

    def test_committed_rows_are_the_variant_rows(self):
        stems = sorted(path.stem for path in DATA.glob('*.jsonl'))
        self.assertEqual(stems, sorted(start_kernel.variants()))
        for variant_id, variant in start_kernel.variants().items():
            with self.subTest(variant=variant_id):
                row = json.loads((DATA / f'{variant_id}.jsonl').read_text())
                self.assertEqual(row, start_kernel.row(variant_id, 180, 131072))
                self.assertEqual(row['metadata'], {'task': variant.task, 'start_kernel': variant_id,
                                                   **({'shape': variant.shape} if variant.shape else {}),
                                                   'task_id': task_registry.get_task(variant.task).shape(variant.shape).task_id})
                # The cohort check of one_step admits the row as its base task's.
                self.assertEqual(task_registry.row_task_id(row['metadata']), row['metadata']['task_id'])
                self.assertIs(start_kernel.for_row(row['metadata']), variant)

    def test_prepare_data_writes_the_rows(self):
        spec = importlib.util.spec_from_file_location('prepare_data', ROOT / 'setup/tirx-b200/rl/prepare_data.py')
        prepare_data = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prepare_data)
        rows = prepare_data.start_rows({'episode_turns': 180, 'context_tokens': 131072})
        self.assertEqual(rows, {stem: (DATA / f'{stem}.jsonl').read_text() for stem in start_kernel.variants()})
        # The base tasks' rows are unchanged: no row names a variant.
        base = prepare_data.rows({'episode_turns': 180, 'context_tokens': 131072})
        self.assertFalse([row for row in base.values() if start_kernel.FIELD in row])

    def test_rows_outside_the_variants_are_refused(self):
        self.assertIsNone(start_kernel.for_row({'task': 'gemm_swiglu', 'task_id': 'x'}))
        with self.assertRaisesRegex(ValueError, 'Unknown start-kernel variant'):
            start_kernel.for_row({'task': 'gemm_swiglu', 'start_kernel': 'gemm_swiglu__start_best_00000000'})
        variant = next(iter(start_kernel.variants().values()))
        with self.assertRaisesRegex(ValueError, 'default shape'):
            start_kernel.for_row({'task': 'gemm', 'start_kernel': variant.id})
        with self.assertRaisesRegex(ValueError, 'default shape'):
            start_kernel.for_row({'task': variant.task, 'shape': '1024', 'start_kernel': variant.id})


class PromptTests(unittest.TestCase):
    def test_exact_prompt_of_one_variant(self):
        self.assertEqual(start_kernel.prompt('fp8_blockwise_gemm__start_median_9d5ba6fb', 180, 131072),
                         FP8_MEDIAN_PROMPT)

    def test_prompt_is_the_base_prompt_with_the_start_paragraph(self):
        for variant_id, variant in start_kernel.variants().items():
            with self.subTest(variant=variant_id):
                task = task_registry.get_task(variant.task)
                base = task_registry.task_prompt(variant.task, variant.shape, 180, 131072)
                prompt = start_kernel.prompt(variant_id, 180, 131072)
                statement = base[:base.index('\n\nWrite /workspace/kernel.py')]
                self.assertTrue(prompt.startswith(statement + '\n\n'))
                paragraph = prompt[len(statement) + 2:prompt.index('\n\nBudget: ')]
                self.assertEqual(base.replace(start_kernel.write_paragraph(task), paragraph), prompt)
                self.assertIn(f'a correct kernel in /workspace/kernel.py exporting {task.entry}(', paragraph)
                self.assertIn('Make /workspace/kernel.py faster while keeping it correct.', paragraph)
                self.assertNotIn(kernel_stub.EMPTY_SENTENCE, prompt)
                self.assertTrue(prompt.endswith('\n\nBudget: 180 turns, 131072 context tokens.\n'))

    def test_prompt_states_nothing_about_the_kernel_or_the_reward(self):
        # The start paragraph is the same for every variant but the entry and guide: no latency, no
        # reference timing, no reward or threshold, no provenance, no optimization hint.
        banned = ('ms', 'latency', 'reference', 'reward', 'bonus', 'speedup', 'threshold', '%', 'percent',
                  'rollout', 'episode', 'model', 'slow', 'median', 'best', 'control', 'ladder', 'tcgen05', 'TMA', 'mma',
                  'tile', 'pipeline', 'cluster', 'warp', 'shared memory')
        template = (task_registry.BASE / 'prompts' / start_kernel.TEMPLATE).read_text()
        paragraph = template.split('\n\n')[1]
        for word in banned:
            with self.subTest(word=word):
                self.assertIsNone(re.search(rf'(?<!\w){re.escape(word)}(?!\w)', paragraph, re.IGNORECASE))
        for variant_id, variant in start_kernel.variants().items():
            prompt = start_kernel.prompt(variant_id, 180, 131072)
            self.assertNotIn(variant.sha256[:8], prompt)
            self.assertNotIn(f'{variant.latency_ms:.3f}', prompt)

    def test_budget_line_takes_the_v11_rewrite(self):
        from .core import budget_prompt
        prompt = start_kernel.prompt('gemm_swiglu__start_best_2948674e', 180, 131072)
        self.assertTrue(budget_prompt(prompt, 180, 131072, 163840).endswith(
            'Budget: 180 turns, 131072 context tokens, 163840 generated tokens.\n'))

    def test_the_system_text_names_only_the_start_kernels_speedup(self):
        content = json.loads((ROOT / 'setup/tirx-b200/profiles/provider-neutral-coding.json').read_text())['content']
        text = '\n'.join(item['text'] for item in content)
        shown = start_kernel.instructions(text)
        self.assertIn('it reports the latency and the\n  speedup over the starting kernel.', shown)
        self.assertNotIn('PyTorch', shown)
        with self.assertRaisesRegex(ValueError, 'do not state once'):
            start_kernel.instructions(shown)

    def test_stub_cannot_apply_to_a_variant(self):
        prompt = start_kernel.prompt('gemm_swiglu__start_best_2948674e', 180, 131072)
        with self.assertRaisesRegex(ValueError, 'workspace has no kernel.py'):
            kernel_stub.stub_prompt(prompt)


class GuideTests(unittest.TestCase):
    def test_every_guide_has_a_start_variant_that_differs_only_in_the_starter_wording(self):
        docs = task_registry.BASE / 'docs'
        for directory in (docs, *sorted((docs / 'v12j').glob('guide_*'))):
            for name, task in task_registry.tasks().items():
                with self.subTest(guide=f'{directory.name}/{task.sandbox["docs"]}'):
                    path, before = '/opt/tirx-docs/GUIDE.md', (directory / task.sandbox['docs']).read_text()
                    files = {path: before.encode(), '/opt/other.py': b'x'}
                    shown = enroot_worker.start_guide(files, path)
                    after = shown[path].decode()
                    self.assertEqual(shown['/opt/other.py'], b'x')
                    self.assertEqual(files[path], before.encode())
                    self.assertNotIn('starter', after)
                    self.assertEqual(after.count(enroot_worker.START_GUIDE), 1)
                    restored = after.replace(enroot_worker.START_GUIDE, 'There is no starter or designated example.')
                    words = before.replace('No designated starter is preloaded in the workspace.', '').split()
                    self.assertEqual(restored.split(), words)

    def test_a_guide_without_the_sentence_is_refused(self):
        for text in ('No such sentence.', 'There is no starter or designated example. ' * 2):
            with self.assertRaisesRegex(RuntimeError, 'does not state once'):
                enroot_worker.start_guide({'/g': text.encode()}, '/g')
        with self.assertRaisesRegex(RuntimeError, 'does not state once'):
            enroot_worker.start_guide({}, '/g')


class SeedingTests(unittest.IsolatedAsyncioTestCase):
    async def test_seed_writes_the_start_kernel_once(self):
        variant = start_kernel.get_variant('grouped_fp8_gemm__start_slow_68d5007b')
        with tempfile.TemporaryDirectory() as directory:
            path, copy = str(Path(directory) / 'kernel.py'), str(Path(directory) / 'start_kernel.py')
            sandbox = Sandbox()
            Path(copy).write_text(variant.source)
            Path(copy).chmod(0o444)  # stands in for the read-only mount
            await start_kernel.seed(sandbox, variant, path, copy)
            self.assertTrue(Path(path).stat().st_mode & 0o200)
            # The copy can replace a changed or a missing kernel.py, which stays writable.
            restore = f'cat {copy} > {path}'
            for change in (lambda: Path(path).write_text('broken'), lambda: Path(path).unlink()):
                change()
                self.assertEqual((await Sandbox().run(restore))['exit_code'], 0)
                self.assertEqual(Path(path).read_text(), variant.source)
                self.assertTrue(Path(path).stat().st_mode & 0o200)
            self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), variant.sha256)
            self.assertEqual(len(sandbox.commands), 1)
            with self.assertRaisesRegex(RuntimeError, 'already exists'):
                await start_kernel.seed(sandbox, variant, path, copy)

    async def test_seed_refuses_a_copy_that_is_missing_writable_or_another_kernel(self):
        variant = start_kernel.get_variant('grouped_fp8_gemm__start_slow_68d5007b')
        for source, mode in ((None, None), (variant.source, 0o644), ('another', 0o444)):
            with self.subTest(source=source and source[:9], mode=mode), tempfile.TemporaryDirectory() as directory:
                path, copy = Path(directory) / 'kernel.py', Path(directory) / 'start_kernel.py'
                if source is not None:
                    copy.write_text(source)
                    copy.chmod(mode)
                with self.assertRaisesRegex(RuntimeError, 'write failed'):
                    await start_kernel.seed(Sandbox(), variant, str(path), str(copy))

    async def test_a_plain_cp_of_the_mounted_copy_can_be_written(self):
        # Rollout episodes copied the former 0444 file and got "Permission denied" on their own copy.
        variant = start_kernel.get_variant('grouped_fp8_gemm__start_slow_68d5007b')
        with tempfile.TemporaryDirectory() as directory:
            workspace, specs = Path(directory) / 'workspace', Path(directory) / 'specs'
            workspace.mkdir()
            specs.mkdir()
            line = enroot_worker.start_copy(variant.sha256, workspace, specs)
            source, target, _, options = line.split()[:4]
            self.assertEqual((source, target), (str(specs / 'start_kernel.py'), kernel_stub.START_COPY))
            self.assertIn('ro', options.split(','))
            self.assertEqual((workspace / 'start_kernel.py').read_text(), variant.source)
            run = await Sandbox().run(f'cp {source} {workspace}/varA.py && echo "# mine" >> {workspace}/varA.py')
            self.assertEqual(run['exit_code'], 0, run)
            for sha256 in ('../' + variant.sha256[3:], 'x', variant.sha256.upper()):
                with self.assertRaisesRegex(RuntimeError, 'Invalid start kernel'):
                    enroot_worker.start_copy(sha256, workspace, specs)

    def test_record_names_the_start(self):
        variant = start_kernel.get_variant('gqa_causal_prefill__start_best_91449370')
        self.assertEqual(variant.record(), {'variant': variant.id, 'task': 'gqa_causal_prefill', 'rung': 'best',
                                            'sha256': variant.sha256, 'latency_ms': variant.latency_ms,
                                            'latency_source': variant.latency_source})

    async def episode(self, actions, start, reports=None, **kwargs):
        """run_episode over a workspace that starts with `start`; each action's command, when not
        'look', replaces the kernel with it. reports: {source: evaluate's report}, else a failure."""
        sample, tokenizer, evaluated, requests = Sample(), Tokenizer(), [], []

        class Workspace:
            source = start

            async def run(self, command):
                if command != 'look':
                    self.source = command
                return {'exit_code': 0, 'output': 'ok'}

            async def artifact(self):
                if self.source is None:
                    raise FileNotFoundError()
                return self.source

        async def infer(ids, remaining):
            requests.append(tokenizer.decode(ids))
            tokens = tokenizer.encode(actions.pop(0))
            return {'meta_info': {'output_token_logprobs': [[-.3, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}}}

        async def evaluate(source, metadata):
            evaluated.append(source)
            return (reports or {}).get(source, {'correct': False})

        await run_episode(None, sample, tokenizer, infer, Workspace(), evaluate, evaluate_final_candidate=True,
                          max_context=16384, start_kernel=start, **kwargs)
        return sample, evaluated, requests

    async def test_unchanged_start_is_evaluated_at_the_end(self):
        # The start kernel is no incumbent: an episode that never evaluates it is finalized on it.
        start = start_kernel.get_variant('gemm_swiglu__start_slow_3f3f04f6').source
        look = '{"name":"run_command","arguments":{"command":"look"}}'
        sample, evaluated, _ = await self.episode([look], start, max_turns=1)
        self.assertEqual(evaluated, [start])
        self.assertIn('tirx_terminal_evaluation', sample.metadata)

    async def test_forecast_says_evaluate_not_write(self):
        start = start_kernel.get_variant('gemm_swiglu__start_slow_3f3f04f6').source
        look = '{"name":"run_command","arguments":{"command":"look"}}'
        _, _, requests = await self.episode([look, look], start, max_turns=2, include_progress=True,
                                            low_context_tokens=16384, max_generated_tokens=1000,
                                            warning_forecast=True, episode_messages='v11')
        self.assertIn(FORECAST_EVALUATE, requests[-1])
        self.assertNotIn(FORECAST_WRITE, requests[-1])
        self.assertNotIn(FORECAST_START_COPY, requests[-1])

    async def test_forecast_names_the_copy_until_a_candidate_is_correct(self):
        start = start_kernel.get_variant('gemm_swiglu__start_slow_3f3f04f6').source
        rewrite = '{"name":"run_command","arguments":{"command":"rewritten"}}'
        evaluate = '{"name":"evaluate","arguments":{}}'
        budget = dict(include_progress=True, low_context_tokens=16384, max_generated_tokens=1000,
                      warning_forecast=True, episode_messages='v11')
        _, _, requests = await self.episode([rewrite, rewrite], start, max_turns=2, **budget)
        self.assertIn(f'{FORECAST_NONE_EVALUATED} {FORECAST_EVALUATE}{FORECAST_START_COPY}', requests[-1])
        # A failing evaluate does not end the warning, and it no longer says that none was evaluated.
        _, evaluated, requests = await self.episode([rewrite, evaluate, rewrite], start, max_turns=3, **budget)
        self.assertEqual(evaluated[0], 'rewritten')
        self.assertIn(f'{FORECAST_NONE_CORRECT} {FORECAST_EVALUATE}{FORECAST_START_COPY}', requests[-1])

    async def test_evaluate_best_warning_and_record_tell_the_same_story(self):
        # SwiGLU episode 9 T111-115: "status": "passed", "speedup": 27.1 and "best": null for a kernel without credit,
        # then the warning "No evaluated candidate is correct yet".
        from .compaction import verified_record
        start = start_kernel.get_variant('gemm_swiglu__start_slow_3f3f04f6').source
        passed = {'correct': True, 'eligible': True, 'latency_ms': .028, 'baseline_ms': .76, 'evaluated_by': 'gpu'}
        unscored = {'correct': False, 'eligible': False, 'failure_kind': 'checker_unsupported',
                    'evaluated_by': 'cpu_gate', 'gpu_unchecked_pass': passed}
        failed = {'correct': False, 'failure_kind': 'numerical_mismatch', 'evaluated_by': 'gpu'}
        run = '{"name":"run_command","arguments":{"command":"%s"}}'
        evaluate = '{"name":"evaluate","arguments":{}}'

        async def story(*reports):
            sources = {f'kernel {n}': report for n, report in enumerate(reports, 1)}
            actions = [action for source in sources for action in (run % source, evaluate)] + [run % 'look']
            sample, _, _ = await self.episode(
                actions, start, sources, max_turns=len(actions), include_progress=True, low_context_tokens=16384,
                max_generated_tokens=2000, warning_forecast=True, episode_messages='v11')
            events = sample.metadata['tirx_events']
            record = verified_record(sample.metadata, None, tools=[], turns_used=1, turns_total=9, generated_left=1,
                                     generated_total=2, compactions_used=1, compactions_total=1, tokenizer=Tokenizer(),
                                     limit=100000)
            best = next(line for line in record.splitlines() if line.startswith('- Best passing candidate'))
            shown = events[len(actions) - 2]['observation']['tool_result']
            return shown, events[-1]['observation']['episode_progress'].get('budget_warning'), best

        said = 'candidate 1 passed the GPU tests, but the CPU checks reached no verdict on it'
        shown, warning, best = await story(unscored)
        self.assertEqual((shown['status'], shown['best']), ('not_graded', None))
        self.assertIn('passed the GPU tests, but the CPU checks reached no verdict on it, so this candidate is not scored',
                      shown['message'])
        self.assertIn(f'No evaluated candidate is scored as correct yet; {said}: {FORECAST_EVALUATE}', warning)
        self.assertEqual(best, f'- Best passing candidate so far: none is scored as correct yet; {said}.')
        # Two of them, and a failure between.
        shown, warning, best = await story(unscored, failed, unscored)
        said = 'candidates 1 and 3 passed the GPU tests, but the CPU checks reached no verdict on them'
        self.assertIn(said, warning)
        self.assertIn(said, best)
        # The same bytes that also failed, as evaluate's `unchanged` says.
        from .finding_feedback import standing
        self.assertEqual(standing([{'id': 1, 'sha256': 'a', 'report': failed}, {'id': 2, 'sha256': 'a', 'report': unscored}])['unscored'],
                         'candidate 2 (the same bytes failed as candidate 1) passed the GPU tests, but the CPU checks reached '
                         'no verdict on it')
        # A failure alone keeps its words; a scored pass is the best, with no warning, whatever came before.
        shown, warning, best = await story(failed)
        self.assertEqual(shown['status'], 'failed')
        self.assertIn(FORECAST_NONE_CORRECT, warning)
        self.assertEqual(best, '- Best passing candidate so far: none has passed yet.')
        shown, warning, best = await story(unscored, passed)
        self.assertEqual((shown['status'], shown['best']['candidate'], warning), ('passed', 2, None))
        self.assertTrue(best.startswith('- Best passing candidate so far: candidate 2 ('), best)


def report_module():
    spec = importlib.util.spec_from_file_location('start_kernel_report', ROOT / 'setup/tirx-b200/rl/start_kernel_report.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReportTests(unittest.TestCase):
    def test_features_come_from_code_not_comments(self):
        report = report_module()
        expected = {'fp8_blockwise_gemm__start_slow_bd4f3861': [], 'fp8_blockwise_gemm__start_median_9d5ba6fb': ['mma_sync'],
                    'fp8_blockwise_gemm__start_best_2962eca7': ['tcgen05', 'tma'],
                    'gemm_swiglu__start_slow_3f3f04f6': ['tcgen05'],
                    'gemm_swiglu__start_best_2948674e': ['cta2', 'tcgen05', 'tma']}
        for variant_id, features in expected.items():
            self.assertEqual(report.features(start_kernel.get_variant(variant_id).source), features)
        self.assertEqual(report.features('# tcgen05.mma\n"""cp.async.bulk.tensor"""\nX = "mma.sync"\n'), ['mma_sync'])

    def test_bins_use_the_rewards_two_percent_band(self):
        report = report_module()
        self.assertEqual([report.speed_bin(s) for s in (None, 1.03, 1.021, 1.01, 0.99, 0.97)],
                         ['fail', 'faster', 'faster', 'same', 'same', 'slower'])

    def test_episode_and_group_rows(self):
        report = report_module()
        variant = start_kernel.get_variant('gemm_swiglu__start_median_53c7b310')
        start = variant.source
        faster = start.replace('\n', '\n\n', 3)

        def episode(final_ms, source, correct=True):
            candidate = {'sha256': hashlib.sha256(source.encode()).hexdigest(), 'source': source,
                         'report': {'correct': correct, 'latency_ms': final_ms, 'failure_kind': None if correct else 'correctness'}}
            score = ({'reward': 0.5, 'failure_kind': None, 'median_latency_ms': final_ms} if correct
                     else {'reward': -1.0, 'failure_kind': 'no_correct_candidate'})
            return {'group_index': 0, 'metadata': {
                'task': variant.task, 'start_kernel': variant.id, 'tirx_start_kernel': variant.record(),
                'tirx_candidates': [candidate], 'tirx_performance_score': score,
                'tirx_best': candidate if correct else None, 'tirx_termination': 'turn_limit'}}

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / 'run'
            cases = [episode(variant.latency_ms, start), episode(variant.latency_ms / 1.2, faster),
                     episode(None, faster, correct=False)]
            for index, case in enumerate(cases):
                path = run / 'train' / f'group-0-episode-{index}'
                path.mkdir(parents=True)
                (path / 'episode.json').write_text(json.dumps(case))
            rows = [report.episode_row(path) for path in sorted(run.glob('train/*/episode.json'))]
        self.assertEqual([r['bin'] for r in rows], ['same', 'faster', 'fail'])
        self.assertEqual([r['identical_to_start'] for r in rows], [True, False, False])
        self.assertEqual(rows[0]['similarity'], 1.0)
        self.assertEqual(rows[0]['start_measured_ms'], variant.latency_ms)
        self.assertEqual(rows[1]['features_added'], [])
        self.assertEqual(rows[2]['final_source'], 'last_candidate')
        groups = report.group_rows(rows)
        self.assertEqual(len(groups), 1)
        self.assertEqual((groups[0]['faster'], groups[0]['same'], groups[0]['fail']), (1, 1, 1))
        self.assertTrue(groups[0]['bins_vary'])
        self.assertTrue(report.group_rows(rows[:1] * 3)[0]['bins_vary'] is False)


if __name__ == '__main__':
    unittest.main()
