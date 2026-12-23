"""No-starter B200 GEMM and attention rollouts with native tools and independent verification."""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import shutil
import re
import time
from types import SimpleNamespace

from examples.tirx_agent.local_trace import LocalTrace as Sample
from .core import run_episode, bounded_process, parse_action
from .environment import DockerEnvironment
from .inference import TransformersInference, TOOLS
from .kcoral_evaluator import BASE
from .checked_evaluator import CheckedEvaluator
from .alignment import verify_alignment
from .compaction import Checkpoint
from .milestones import summarize
from . import task_registry

IMAGES = json.loads((BASE / 'runtime.json').read_text())['images']
DEFAULT_IMAGE = IMAGES['gemm']
ATTENTION_IMAGE = IMAGES['attention']
DEFAULT_PROFILE = str(BASE / 'profiles/provider-neutral-coding.json')


def task_prompt(size=128, max_turns=48, max_context=131072, task='gemm'):
    """The prompt of an active registry task shape (task_registry)."""
    return task_registry.task_prompt(task, size, max_turns, max_context, status='active')


def observation_formatter(tokenizer, thinking):
    marker = 'OBSERVATION_SENTINEL_564957'
    messages = [{'role': 'user', 'content': 'probe'},
                {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'type': 'function', 'function': {'name': 'evaluate', 'arguments': {}}}]},
                {'role': 'tool', 'content': marker}]
    rendered = tokenizer.apply_chat_template(messages, tools=TOOLS, enable_thinking=thinking,
                                             tokenize=False, add_generation_prompt=True)
    start = rendered.rfind('<|im_start|>user\n')
    if start < 0:
        start = rendered.rfind('<|observation|>')
    if start < 0 or rendered.count(marker) != 1:
        raise ValueError('Unsupported native tool response template')
    prefix, suffix = (('' if rendered[start:].startswith('<|observation|>') else '\n') + rendered[start:]).split(marker)
    return lambda observation: prefix + json.dumps(observation) + suffix


def observations_formatter(tokenizer, thinking):
    """The frame of several tool results after one assistant turn of several tool calls, cut from the
    chat template as observation_formatter cuts one: a function of a list of observations. Qwen
    renders consecutive tool messages as one user turn of <tool_response> blocks; the frame is
    checked against the template's own rendering of two to eight results."""
    marker = 'OBSERVATION_SENTINEL_564957_{}'

    def tail(count):
        """The template's text after the assistant turn of `count` calls, as the frame starts it."""
        messages = [{'role': 'user', 'content': 'probe'},
                    {'role': 'assistant', 'content': '', 'tool_calls': [
                        {'type': 'function', 'function': {'name': 'evaluate', 'arguments': {}}}] * count},
                    *({'role': 'tool', 'content': marker.format(index)} for index in range(count))]
        rendered = tokenizer.apply_chat_template(messages, tools=TOOLS, enable_thinking=thinking,
                                                 tokenize=False, add_generation_prompt=True)
        start = rendered.rfind('<|im_start|>user\n')
        if start < 1 or rendered[start - 1] != '\n':
            raise ValueError('Unsupported native tool response template')
        return '\n' + rendered[start:]
    two = tail(2)
    first, second = marker.format(0), marker.format(1)
    if two.count(first) != 1 or two.count(second) != 1:
        raise ValueError('Unsupported native tool response template')
    prefix, rest = two.split(first)
    separator, suffix = rest.split(second)
    for count in range(2, 9):  # every count parallel_tool_calls allows
        if prefix + separator.join(marker.format(index) for index in range(count)) + suffix != tail(count):
            raise ValueError(f'The template renders {count} tool results differently')
    single = observation_formatter(tokenizer, thinking)
    if single('x') != prefix + json.dumps('x') + suffix:
        raise ValueError('The several-result frame differs from the single-result frame')
    return lambda observations: prefix + separator.join(json.dumps(item) for item in observations) + suffix


def assistant_turn_end(tokenizer, thinking):
    """The text the chat template puts between an assistant tool call and the observation_formatter
    prefix: on Qwen the <|im_end|> the model samples to end its turn. A turn cut at the per-turn
    token cap never sampled it, so the controller inserts it before the observation."""
    marker = 'OBSERVATION_SENTINEL_564957'
    messages = [{'role': 'user', 'content': 'probe'},
                {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'type': 'function', 'function': {'name': 'evaluate', 'arguments': {}}}]},
                {'role': 'tool', 'content': marker}]
    rendered = tokenizer.apply_chat_template(messages, tools=TOOLS, enable_thinking=thinking,
                                             tokenize=False, add_generation_prompt=True)
    start = rendered.rfind('<|im_start|>user\n')
    call = rendered.rfind('</tool_call>', 0, start)
    if start < 0 or call < 0:
        raise ValueError('Unsupported native tool call template')
    end = rendered[call + len('</tool_call>'):start]
    if not end.endswith('\n') or not end[:-1] or '\n' in end[:-1]:
        raise ValueError('Unexpected assistant message end: ' + repr(end))
    return end[:-1]


class HarmonyProtocol:
    """Preserve native sampled headers and address observations to their tool."""
    def __init__(self, tokenizer):
        self.tool = 'run_command'
        self.frames = {}
        marker = 'OBSERVATION_SENTINEL_564957'
        for name in ('run_command', 'evaluate', 'submit'):
            messages = [{'role': 'user', 'content': 'probe'},
                        {'role': 'assistant', 'tool_calls': [{'type': 'function',
                         'function': {'name': name, 'arguments': {}}}]},
                        {'role': 'tool', 'name': name, 'content': marker}]
            rendered = tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False,
                                                       add_generation_prompt=True)
            start = rendered.rfind('<|start|>functions.' + name)
            # This checkpoint template JSON-quotes string tool content. Insert
            # the actual observation object at that position, not quoted JSON.
            if start < 0 or rendered.count(marker) != 1:
                raise ValueError('Unsupported Harmony tool response template')
            self.frames[name] = rendered[start:].split(json.dumps(marker))
            if len(self.frames[name]) != 2:
                raise ValueError('Unexpected Harmony tool-content serialization')

    def parse(self, text):
        name, args = parse_action(text)
        self.tool = name
        return name, args

    def format(self, observation):
        prefix, suffix = self.frames[self.tool]
        return prefix + json.dumps(observation) + suffix


class GlmProtocol:
    """GLM samples the next observation-role delimiter as its stop token."""
    def __init__(self, tokenizer, thinking):
        self.format_response = observation_formatter(tokenizer, thinking)
        self.role_started = False

    def parse(self, text):
        self.role_started = text.endswith('<|observation|>')
        if text.endswith('<|user|>') and '<tool_call>' not in text:
            return 'finish', {}
        return parse_action(text)

    def format(self, observation):
        response = self.format_response(observation)
        if self.role_started:
            response = response.removeprefix('<|observation|>')
        return response


async def main(options):
    directory = Path(options.output)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'run_config.json').write_text(json.dumps(vars(options), indent=2))
    instruction_text = None
    if options.instructions_json:
        profile = json.loads(Path(options.instructions_json).read_text())
        content = profile['content']
        if isinstance(content, str):
            instruction_text = content
        elif isinstance(content, list) and content and all(
                isinstance(item, dict) and item.get('type') == 'input_text'
                and isinstance(item.get('text'), str) for item in content):
            instruction_text = '\n'.join(item['text'] for item in content)
        else:
            raise ValueError('Instruction profile must contain text')
        # Local chat templates keep their existing system role; this experiment
        # transfers instruction text, not provider-specific message semantics.
        (directory / 'instructions.json').write_text(json.dumps({
            'source_profile': profile, 'effective_role': 'system',
            'instruction_text': instruction_text}, indent=2))
    implementation = directory / 'implementation'
    for source_dir, destination in ((BASE, implementation / 'setup'),
                                    (Path(__file__).parent, implementation / 'controller')):
        destination.mkdir(parents=True, exist_ok=True)
        for path in source_dir.glob('*.py'):
            shutil.copy2(path, destination / path.name)
    shutil.copy2(BASE / 'runtime.json', implementation / 'setup/runtime.json')
    size = options.size
    spec = task_registry.get_task(options.task, status='active')
    task_id = spec.shape(size).task_id
    task = task_prompt(size, options.max_turns, options.max_context, options.task)
    (directory / 'prompt.txt').write_text(task)
    sample = Sample(prompt=task, metadata={'task_id': task_id, 'condition': 'no-starter'})
    result = {'success': False}
    started = time.monotonic()
    try:
        image = json.loads(subprocess.check_output(['docker', 'image', 'inspect', options.image or IMAGES[spec.sandbox['image']]]))[0]
        (directory / 'image.json').write_text(json.dumps(image, indent=2))
        inference = TransformersInference(directory / 'inference', device='cuda:0', seed=options.seed,
            model=options.model, revision=options.revision, max_new_tokens=options.max_new_tokens,
            temperature=0.6, top_p=0.95, top_k=20, device_map=options.device_map,
            prefill_chunk_size=options.prefill_chunk_size,
            expert_chunk_size=options.expert_chunk_size)
        if options.verify_context:
            inference.verify_context(options.max_context)
        if options.compact_context and (inference.model.config.model_type != "qwen3_5" or options.generated_budget is None):
            raise ValueError("The inference-only compaction pilot requires Qwen3.8 and --generated-budget")
        harmony = HarmonyProtocol(inference.tokenizer) if inference.model.config.model_type == 'gpt_oss' else None
        protocol = harmony
        native_reasoning = options.reasoning_effort or ('high' if harmony else None)
        if harmony and native_reasoning == 'max':
            raise ValueError('gpt-oss supports low, medium or high reasoning effort')
        if inference.model.config.model_type == 'glm5_next':
            protocol = GlmProtocol(inference.tokenizer, options.thinking)
            native_reasoning = options.reasoning_effort or 'max'
            if native_reasoning == 'medium':
                raise ValueError('This GLM template supports low, high or max reasoning effort')
        formatter = protocol.format if protocol else observation_formatter(inference.tokenizer, options.thinking)
        (directory / 'native-template-check.json').write_text(json.dumps({
            'suffix': formatter({'probe': True}), 'reasoning_effort': native_reasoning}))
        sample.metadata['argument_constraints'] = inference.settings['argument_constraints']
        evaluator = CheckedEvaluator(directory / 'evaluations', image['Id'], options.url,
                                     size=size, task=options.task,
                                     # The legacy score of a shape without a calibration is over the baseline.
                                     time_baseline=True)
        async with DockerEnvironment(image['Id'], log_dir=directory / 'commands', memory='16g',
                                     workspace_size='4g', command_timeout=600) as env:
            bootstrap = await env.run('''test ! -e /workspace/kernel.py && test ! -e /opt/trusted/native_reference.py && mkdir /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/ && python - <<'PY'
import hashlib, inspect, json, os
from pathlib import Path
import torch
from tirx_kernels.gemm import fp16_bf16_gemm
assert torch.version.cuda is None, "Development Torch must be CPU-only"
reference = Path(inspect.getfile(fp16_bf16_gemm))
assert reference.read_bytes() == Path("/opt/zoo_reference.py").read_bytes(), "Reference checkout/runtime mismatch"
print(json.dumps({"uid": os.getuid(), "torch": torch.__version__,
    "reference_import": str(reference),
    "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest()}))
PY''')
            (directory / 'bootstrap.json').write_text(json.dumps(bootstrap, indent=2))
            if bootstrap['exit_code']:
                raise RuntimeError('Episode image preflight failed')
            check = await env.run('test -x /usr/local/bin/apply_patch')
            if check['exit_code']:
                raise RuntimeError('Baseline image must provide apply_patch')
            await asyncio.wait_for(run_episode(SimpleNamespace(), sample, inference.tokenizer,
                inference, env, evaluator, max_turns=options.max_turns, max_context=options.max_context,
                max_observation_tokens=4096, format_observation=formatter, tools=TOOLS,
                enable_thinking=options.thinking, action_parser=protocol.parse if protocol else None,
                reasoning_effort=native_reasoning,
                include_progress=True,
                stop_on_correct=True,
                evaluate_final_candidate=True,
                instruction_text=instruction_text, max_generated_tokens=options.generated_budget,
                compaction=Checkpoint() if options.compact_context else None), timeout=options.timeout)
            try:
                (directory / 'last_kernel.py').write_text(await env.artifact())
            except FileNotFoundError:
                pass
            for filename in ('synccheck-report.json', 'racecheck-report.json', 'dump-report.json',
                             'kernel.cuda', 'kernel.ptx', 'numsim-report.json'):
                artifact = await bounded_process(['docker', 'exec', env.name, 'cat', '/workspace/' + filename],
                                                 timeout=10, limit=2_000_000)
                if artifact['exit_code'] == 0 and not artifact['truncated']:
                    (directory / ('model-' + filename)).write_text(artifact['output'])
            listing = await bounded_process(['docker', 'exec', env.name, 'ls', '/workspace/harness-reports'],
                                            timeout=10, limit=32000)
            if listing['exit_code'] == 0:
                saved = directory / 'model-harness-history'
                saved.mkdir()
                for name in listing['output'].splitlines():
                    if not re.fullmatch(r'(synccheck|racecheck|dump|numsim)-[0-9a-f]{64}\.json', name):
                        continue
                    artifact = await bounded_process(['docker', 'exec', env.name, 'cat', '/workspace/harness-reports/' + name],
                                                     timeout=10, limit=2_000_000)
                    if artifact['exit_code'] == 0 and not artifact['truncated']:
                        (saved / name).write_text(artifact['output'])
        alignment = verify_alignment(sample, directory)
        report = sample.metadata.get('tirx_report', {})
        success = report.get('correct') is True and report.get('eligible') is True
        if sample.metadata.get('tirx_best'):
            (directory / 'kernel.py').write_text(sample.metadata['tirx_best']['source'])
        result = {'success': success, 'termination': sample.metadata.get('tirx_termination'),
                  'report': report, 'alignment': alignment}
    except Exception as exc:
        result = {'success': False, 'failure_kind': 'infrastructure', 'error': repr(exc)}
        sample.status = Sample.Status.FAILED
        raise
    finally:
        result['elapsed_seconds'] = time.monotonic() - started
        (directory / 'result.json').write_text(json.dumps(result, indent=2))
        (directory / 'milestones.json').write_text(json.dumps(summarize(sample), indent=2))
        (directory / 'sample.json').write_text(json.dumps(sample.to_dict(), indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result['success'] else 2


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--task', choices=list(task_registry.tasks('active')), default='gemm')
    parser.add_argument('--size', type=int, choices=[128, 1024], default=128,
                        help='Square GEMM size; attention has fixed sequence length 128')
    parser.add_argument('--instructions-json', default=DEFAULT_PROFILE,
                        help='Native system instruction text; defaults to the frozen neutral coding profile')
    parser.add_argument('--revision')
    parser.add_argument('--device-map', choices=['balanced'], help='Shard a large model across explicitly selected idle GPUs')
    parser.add_argument('--prefill-chunk-size', type=int, help='Bound prefill memory; verifies equivalence before rollout')
    parser.add_argument('--expert-chunk-size', type=int, help='Bound Qwen3Next expert memory; verifies logits before rollout')
    parser.add_argument('--thinking', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--reasoning-effort', choices=['low', 'medium', 'high', 'max'],
                        help='Native effort for GLM/gpt-oss; Qwen uses its thinking template')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-turns', type=int, default=48)
    parser.add_argument('--max-context', type=int, default=131072)
    parser.add_argument('--max-new-tokens', type=int, default=8192)
    parser.add_argument('--timeout', type=int, default=10800)
    parser.add_argument('--compact-context',action='store_true',help='Enable one automatic inference-only Qwen checkpoint')
    parser.add_argument('--generated-budget',type=int,help='Total sampled tokens including summary generation')
    parser.add_argument('--verify-context', action='store_true', help='Run an independent full-context capacity probe')
    parser.add_argument('--image', help='Pinned image override; otherwise use the task image')
    parser.add_argument('--url', default='http://127.0.0.1:8901')
    return parser


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main(argument_parser().parse_args())))
