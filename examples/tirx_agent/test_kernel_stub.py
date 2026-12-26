"""CPU-only checks of the optional starter stub: python3 -m unittest examples.tirx_agent.test_kernel_stub."""
import itertools

import ast
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from . import kernel_stub, task_registry
from .core import FORECAST_STUB, run_episode
from .test_core import Sample, Tokenizer

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
SPECS = json.loads(kernel_stub.SPECS.read_text())['tasks']
# The approved arm's tasks: seven of the v11 tasks, the four probe tasks and the nine GEMM-family and
# GQA registry tasks.
ARM_TASKS = {'add_rmsnorm', 'silu_and_mul', 'mxfp8_quantize', 'nvfp4_quantize', 'gemm',
             'grouped_fp8_gemm', 'gdn_decode', 'gdn_prefill', 'gdn_verify', 'kda_decode', 'kda_prefill',
             'gemm_mlp', 'fp8_blockwise_gemm', 'gemm_swiglu', 'gemv_decode', 'grouped_gemm',
             'gqa_window_attention', 'gqa_causal_prefill', 'gqa_prefill_d256', 'paged_gqa_decode', 'mxfp8_gemm',
             'nvfp4_gemm', 'gqa_varlen_prefill', 'mla_decode', 'moe_routing', 'top_k_top_p',
             'grouped_mxfp8_gemm', 'rope_kv_append', 'causal_conv_silu', 'attention_residual', 'video_qkv_projection',
             'gemm_bf16_nvfp4', 'gemm_bf16_fp8', 'top_k_varlen', 'paged_gqa_decode_fp8kv', 'block_sparse_attention'}
PROMPT_DTYPES = {'bfloat16': ('BF16',), 'float32': ('FP32', 'float32'), 'int32': ('INT32', 'int32'),
                 'uint8': ('uint8',)}


def constants(tree):
    """The values of a module's top-level constant assignments that evaluate without imports."""
    namespace = {'__builtins__': {'sum': sum, 'tuple': tuple, 'len': len, 'int': int}}
    for node in tree.body:
        if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets):
            try:
                value = eval(compile(ast.Expression(node.value), '<constant>', 'eval'), namespace)
            except Exception:
                continue
            for target in node.targets:
                namespace[target.id] = value
    return namespace


def control_interface(path, entry):
    """[(name, shape, dtype)] of a control kernel's entry annotations (T.Tensor / txl.Tensor)."""
    tree = ast.parse(Path(path).read_text())
    names = constants(tree)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry)
    found = []
    for arg in fn.args.args:
        call = arg.annotation
        shape = eval(compile(ast.Expression(call.args[0]), '<shape>', 'eval'), names)
        found.append([arg.arg, list(shape), ast.literal_eval(call.args[1])])
    return found


def oracle_interface(path):
    """(ENTRY, [(name, shape, dtype)]) of an oracle module's BUFFERS, or None without them."""
    names = constants(ast.parse(Path(path).read_text()))
    if 'BUFFERS' not in names:
        return None
    return names['ENTRY'], [[name, list(shape), dtype] for name, shape, dtype, _ in names['BUFFERS']]


def interface_problems(base, task):
    """Disagreements between the stub spec of a task and the repository's own definitions under
    base (setup/tirx-b200): the registry task, its prompt, its control and its oracle BUFFERS."""
    spec, problems = SPECS[task], []
    record = json.loads((base / 'tasks' / f'{task}.json').read_text())
    shape = record['shapes'][record['default_shape']]
    if spec['task_id'] != shape['task_id']:
        problems.append(f'task_id {spec["task_id"]} != {shape["task_id"]}')
    if [p[0] for p in spec['parameters']] != record['parameters']:
        problems.append(f'parameters != {record["parameters"]}')
    control = base / 'rl/controls' / f'{task}.py'
    if control_interface(control, record['entry']) != spec['parameters']:
        problems.append(f'control {control_interface(control, record["entry"])}')
    oracle = oracle_interface(base / record['oracle']['module'])
    if oracle is not None and oracle != (record['entry'], spec['parameters']):
        problems.append(f'oracle {oracle}')
    prompt = (base / 'prompts' / record['prompt']).read_text().format(
        **shape['prompt_fields'], max_turns=1, max_context=1)
    numbers = set(prompt.replace(',', ' ').replace('[', ' ').replace(']', ' ').replace('x', ' ').split())
    for name, dims, dtype in spec['parameters']:
        if name not in prompt:
            problems.append(f'{name} not in the prompt')
        if not any(word in prompt for word in PROMPT_DTYPES[dtype]):
            problems.append(f'{dtype} of {name} not in the prompt')
        problems += [f'{n} of {name} not in the prompt' for n in dims if str(n) not in numbers]
    return problems


class Sandbox:
    """Runs commands with the local shell, as the sandbox runs the controller's commands."""
    def __init__(self):
        self.commands = []

    async def run(self, command):
        self.commands.append(command)
        process = await asyncio.create_subprocess_shell(command, stdout=asyncio.subprocess.PIPE,
                                                        stderr=asyncio.subprocess.STDOUT)
        output, _ = await process.communicate()
        return {'exit_code': process.returncode, 'timed_out': False, 'output': output.decode()}


class KernelStubTests(unittest.IsolatedAsyncioTestCase):
    def test_off_by_default_keeps_the_prompt(self):
        prompt = task_registry.task_prompt('gemm', None, 112, 32768)
        for config in ({}, {'seed_kernel_stub': False}):
            self.assertEqual(kernel_stub.prepare(config, 'gemm', None, prompt), (None, prompt))
        with self.assertRaisesRegex(ValueError, 'true, false, "placeholder" or "txl"'):
            kernel_stub.prepare({'seed_kernel_stub': 'yes'}, 'gemm', None, prompt)

    def test_on_replaces_only_the_workspace_sentence(self):
        for task in task_registry.task_ids():
            with self.subTest(task=task):
                prompt = task_registry.task_prompt(task, None, 112, 32768)
                stub, stated = kernel_stub.prepare({'seed_kernel_stub': True}, task,
                                                   task_registry.get_task(task).shape().task_id, prompt)
                self.assertEqual(stated.count(kernel_stub.STUB_SENTENCE), 1)
                self.assertNotIn(kernel_stub.EMPTY_SENTENCE, stated)
                self.assertEqual(stated.replace(kernel_stub.STUB_SENTENCE, kernel_stub.EMPTY_SENTENCE), prompt)
                self.assertEqual(stub, kernel_stub.stub_source(task))
                placeholder, stated_p = kernel_stub.prepare({'seed_kernel_stub': 'placeholder'}, task,
                                                            task_registry.get_task(task).shape().task_id, prompt)
                self.assertEqual(stated_p, stated)
                self.assertEqual(placeholder, stub.replace('grid=1, block=1', 'grid=..., block=...'))
                lite, stated_l = kernel_stub.prepare({'seed_kernel_stub': 'txl'}, task,
                                                     task_registry.get_task(task).shape().task_id, prompt)
                self.assertEqual(stated_l, stated)
                self.assertEqual(lite, kernel_stub.stub_source(task, style='txl'))
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            kernel_stub.stub_prompt('Write a kernel.')
        with self.assertRaisesRegex(ValueError, 'describes'):
            kernel_stub.stub_source('gemm', 'gemm_bf16_b200_open_nt_1024_stable_harness_v12')

    def test_specs_cover_the_arm_and_every_active_task(self):
        self.assertEqual(set(SPECS), ARM_TASKS | set(task_registry.task_ids()))

    def test_specs_match_registry_control_oracle_and_prompt(self):
        for task in SPECS:
            if not (BASE / 'tasks' / f'{task}.json').exists():
                continue  # A probe task not on this branch; interface_problems runs on its checkout.
            with self.subTest(task=task):
                self.assertEqual(interface_problems(BASE, task), [])

    def test_stub_is_an_interface_with_an_empty_body(self):
        import sys
        sys.path.insert(0, str(BASE))
        try:
            from exploration_contract import validate
        finally:
            sys.path.remove(str(BASE))
        imports = {'T': 'from tvm_tirx.script import tirx as T', 'txl': 'import tirx_kernels.tirx_lite as txl'}
        decorators = {'T': 'T.function', 'txl': 'txl.kernel()'}
        for (task, spec), style in itertools.product(SPECS.items(), kernel_stub.STYLES):
            with self.subTest(task=task, style=style):
                form, launch = kernel_stub.STYLES[style]
                source = kernel_stub.stub_source(task, style=style)
                parameters = tuple(p[0] for p in spec['parameters'])
                tree = validate(source, entry=task, parameters=parameters)
                self.assertEqual(len(tree.body), 2)
                self.assertIsInstance(tree.body[1], ast.FunctionDef)
                self.assertEqual(ast.unparse(tree.body[0]), imports[form])
                fn = tree.body[1]
                self.assertEqual([ast.unparse(d) for d in fn.decorator_list], [decorators[form]])
                self.assertEqual([ast.unparse(s) for s in fn.body],
                                 [f'{form}.device_entry(launch={form}.cuda.LaunchConfig({launch}))'])
                for arg, (name, shape, dtype) in zip(fn.args.args, spec['parameters']):
                    self.assertEqual(ast.unparse(arg.annotation), f'{form}.Tensor({tuple(shape)!r}, {dtype!r})')
                # Nothing computes: no loops, arithmetic, indexing, assignments or comments.
                banned = (ast.For, ast.While, ast.If, ast.With, ast.Assign, ast.AugAssign, ast.AnnAssign,
                          ast.BinOp, ast.UnaryOp, ast.Compare, ast.Subscript, ast.Return, ast.Lambda)
                self.assertFalse([n for n in ast.walk(tree) if isinstance(n, banned)])
                self.assertNotIn('#', source)

    async def test_seed_writes_the_stub_once(self):
        source = kernel_stub.stub_source('gdn_decode')
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'kernel.py')
            sandbox = Sandbox()
            await kernel_stub.seed(sandbox, source, path)
            self.assertEqual(Path(path).read_text(), source)
            self.assertTrue(sandbox.commands[0].startswith('/usr/bin/python3 -I -c '))
            with self.assertRaisesRegex(RuntimeError, 'already exists'):
                await kernel_stub.seed(sandbox, '# other', path)
            self.assertEqual(Path(path).read_text(), source)

    async def episode(self, actions, seeded=None, **kwargs):
        """run_episode over a workspace that starts with `seeded` (None: empty); each action's
        command, when not None, replaces the kernel with it."""
        sample, tokenizer, evaluated, requests = Sample(), Tokenizer(), [], []

        class Workspace:
            source = seeded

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
            return {'correct': False}

        await run_episode(None, sample, tokenizer, infer, Workspace(), evaluate, evaluate_final_candidate=True,
                          max_context=16384, seeded_kernel=seeded, **kwargs)
        return sample, evaluated, requests

    async def test_unchanged_stub_is_not_evaluated_at_the_end(self):
        stub = kernel_stub.stub_source('gemm')
        look = '{"name":"run_command","arguments":{"command":"look"}}'
        sample, evaluated, _ = await self.episode([look], stub, max_turns=1)
        self.assertEqual(evaluated, [])
        self.assertEqual(sample.reward, -1)
        self.assertNotIn('tirx_terminal_evaluation', sample.metadata)
        # A changed kernel is evaluated as without the stub.
        write = '{"name":"run_command","arguments":{"command":"# written"}}'
        sample, evaluated, _ = await self.episode([write], stub, max_turns=1)
        self.assertEqual(evaluated, ['# written'])

    async def test_forecast_names_the_stub(self):
        stub = kernel_stub.stub_source('gemm')
        look = '{"name":"run_command","arguments":{"command":"look"}}'
        _, _, requests = await self.episode([look, look], stub, max_turns=2, include_progress=True,
                                            low_context_tokens=16384, max_generated_tokens=1000,
                                            warning_forecast=True, episode_messages='v11')
        self.assertIn(FORECAST_STUB, requests[-1])


if __name__ == '__main__':
    unittest.main()
