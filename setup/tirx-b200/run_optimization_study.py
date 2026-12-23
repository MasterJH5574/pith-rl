"""Paired full-history continuations: latency feedback versus latency + NCU.

Each seed starts from an empty workspace. The entire workspace and model state
at first correctness are forked before either arm runs. This is an inference
experiment, not a training-data integration or cross-episode memory system.
"""
import argparse
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.tirx_agent.core import run_episode, compute_reward, parse_action
from examples.tirx_agent.performance_reward import final_score, no_incumbent_score
from examples.tirx_agent.environment import DockerEnvironment
from examples.tirx_agent.explore_b200 import CheckedEvaluator, task_prompt, observation_formatter, DEFAULT_PROFILE, DEFAULT_IMAGE
from examples.tirx_agent.inference import TransformersInference, TOOLS
from examples.tirx_agent.alignment import verify_alignment
from examples.tirx_agent.kcoral_evaluator import EvaluationInfrastructureError
from examples.tirx_agent.profiling import GPUProfiler
from examples.tirx_agent.local_trace import LocalTrace as Sample

# This study's own two-phase framing (the RL rollout no longer uses phases or an objective text).
OBJECTIVE = '''The first-correct phase has finished. The task now is to improve measured GPU latency while preserving the same correctness requirements. This supersedes the earlier instruction to stop at first correctness. Continue from your own workspace and findings. You may substantially redesign the kernel, use the public knowledge base, or improve the current design. No instruction family is required. Evaluate meaningful changes and repair failures; the controller retains the fastest verified snapshot even if a later edit fails. Do not stop merely because a kernel is correct. Use the remaining optimization budget to seek measurable improvements. Submit when finished. Measurements apply only to the exact identified candidate; do not generalize an observation without testing it.'''
PHASE_NOTICE = '\nAfter the controller ends this first-correct phase, the experiment may resume your exact workspace and conversation with an explicit performance-optimization objective. No findings from other episodes will be provided.\n'

TASK_ID = 'gemm_bf16_b200_open_nt_128_rc2_v6'




def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def concise(report):
    compact = {k: v for k, v in report.items() if k not in (
        'correctness_cases', 'trusted_source_hashes', 'cpu_checks', 'isolation')}
    if not report.get('correct') and 'cpu_checks' in report:
        compact['cpu_checks'] = report['cpu_checks']
    return compact


class StudyEvaluator:
    def __init__(self, directory, image, profiling=False, *, task="gemm"):
        self.checked = CheckedEvaluator(directory, image, 'http://127.0.0.1:8901', task=task)
        self.profiler = GPUProfiler(directory / 'profiles') if profiling else None

    async def __call__(self, source, metadata):
        deadline = time.monotonic() + 900
        while True:
            try:
                report = await self.checked(source, metadata)
                break
            except EvaluationInfrastructureError as error:
                # Only this pre-submission busy rejection is safe to retry.
                if str(error) != 'kcoral is busy; retry when idle' or time.monotonic() >= deadline:
                    raise
                await asyncio.sleep(5)
        if self.profiler and report.get('correct') and report.get('eligible', True):
            report['hardware_profile'] = await self.profiler(source, report)
        return report


async def bootstrap(env):
    result = await env.run('mkdir -p /workspace/cargo; cp -r /opt/cargo/registry /workspace/cargo/; test -x /usr/local/bin/apply_patch; test ! -f /workspace/kernel.py')
    if result['exit_code']:
        raise RuntimeError('Workspace bootstrap failed: ' + str(result))


def snapshot(env, path):
    # Only common checker/package caches are regenerated. All model-created
    # source, probes, notes, and outputs under /workspace are preserved.
    with path.open('wb') as stream:
        subprocess.run(['docker', 'exec', env.name, 'tar', '--exclude=./cargo',
                        '--exclude=./.cache', '-C', '/workspace', '-cf', '-', '.'],
                       stdout=stream, check=True, timeout=120)


def restore(env, path):
    with path.open('rb') as stream:
        # /workspace is a root-owned tmpfs mount. Skip only its exact archive
        # member; --no-recursion prevents excluding its model-owned descendants.
        subprocess.run(['docker', 'exec', '-i', env.name, 'tar', '--no-recursion',
                        '--anchored', '--no-wildcards', '--exclude=.',
                        '-C', '/workspace', '-xf', '-'],
                       stdin=stream, check=True, timeout=120)


async def local_phase(inference, directory, env, evaluator, prompt, instructions, seed,
                      budget, parent=None, initial=None, compaction=None, task_id=TASK_ID):
    from transformers import set_seed
    set_seed(seed)
    inference.output_dir = directory / 'inference'
    inference.output_dir.mkdir(parents=True, exist_ok=True)
    if parent is not None:
        sample = deepcopy(parent)
        # Raw acquisition records remain available to independently verify the
        # entire append-only prefix in either branch.
        for path in (directory.parent / 'first' / 'inference').glob('*.json'):
            shutil.copy2(path, inference.output_dir / path.name)
        inference.count = len(list(inference.output_dir.glob('generation-*.json')))
    else:
        inference.count = 0
        sample = Sample(prompt=prompt, metadata={'task_id': task_id, 'condition': 'no-starter'})
    content = instructions['content']
    instruction_text = content if isinstance(content, str) else '\n'.join(item['text'] for item in content)
    try:
        await run_episode(SimpleNamespace(), sample, inference.tokenizer, inference, env, evaluator,
            max_turns=48 if parent is None else 64, max_context=131072,
            max_observation_tokens=4096, format_observation=observation_formatter(inference.tokenizer, True),
            tools=TOOLS, enable_thinking=True, include_progress=True,
            stop_on_correct=parent is None, evaluate_final_candidate=True,
            instruction_text=instruction_text, continuation_observation=initial,
            max_generated_tokens=budget, compaction=compaction)
        save(directory / 'alignment.json', verify_alignment(sample, directory))
    finally:
        save(directory / 'sample.json', sample.to_dict())
    return sample


async def api_phase(directory, env, evaluator, prompt, instructions, endpoint, budget,
                    tokenizer, parent=None, initial=None):
    state = deepcopy(parent) if parent is not None else {
        'history': [instructions, {'role': 'user', 'content': prompt}],
        'usage': {'input_tokens': 0, 'output_tokens': 0, 'reasoning_tokens': 0},
        'candidates': [], 'best': None, 'events': []}
    if initial is not None:
        # The acquisition checkpoint includes its successful call and output.
        # Both branches receive a new, identical user objective, plus arm-specific
        # measured counters. Native call IDs and reasoning items remain intact.
        state['history'].append({'role': 'user', 'content': json.dumps(initial)})
    generated_before = state['usage']['output_tokens']
    tools = [{'type': 'function', 'name': t['function']['name'],
              'description': t['function']['description'], 'parameters': t['function']['parameters'],
              'strict': False} for t in TOOLS]

    async def checkpoint(source):
        report = await evaluator(source, {'task_id': TASK_ID})
        compute_reward(report)
        item = {'source': source, 'sha256': hashlib.sha256(source.encode()).hexdigest(),
                'report': report, 'generated_tokens': state['usage']['output_tokens']}
        state['candidates'].append(item)
        if report['correct'] and report.get('eligible', True) and (
                state['best'] is None or report['latency_ms'] < state['best']['report']['latency_ms']):
            state['best'] = deepcopy(item)
        return {'report': concise(report), 'best_latency_ms': state['best']['report']['latency_ms'] if state['best'] else None}

    def request(payload):
        req = urllib.request.Request(endpoint + '/responses', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=650) as response:
            return json.load(response)

    reason = 'turn_limit'
    try:
        for turn in range(1, (48 if parent is None else 64) + 1):
            remaining = budget - (state['usage']['output_tokens'] - generated_before)
            if remaining <= 0:
                reason = 'generated_token_limit'
                break
            payload = {'model': 'deepseek-flash', 'reasoning': {'effort': 'low'},
                       'max_output_tokens': min(32768, remaining), 'input': state['history'],
                       'tools': tools, 'parallel_tool_calls': False, 'stream': False}
            save(directory / f'request-{turn:03d}.json', payload)
            response = await asyncio.to_thread(request, payload)
            save(directory / f'response-{turn:03d}.json', response)
            usage = response.get('usage') or {}
            for key in ('input_tokens', 'output_tokens'):
                state['usage'][key] += usage.get(key, 0)
            state['usage']['reasoning_tokens'] += usage.get('output_tokens_details', {}).get('reasoning_tokens', 0)
            print(json.dumps({'phase': directory.name, 'turn': turn, 'usage': usage}), flush=True)
            if response.get('status') != 'completed':
                reason = 'incomplete_response'
                break
            if usage.get('input_tokens', 0) + usage.get('output_tokens', 0) > 131072:
                reason = 'context_limit'
                break
            state['history'].extend(response['output'])
            calls = [x for x in response['output'] if x['type'] == 'function_call']
            if not calls:
                reason = 'model_finished'
                break
            if len(calls) != 1:
                raise RuntimeError('Provider returned multiple tool calls despite parallel_tool_calls=false')
            call = calls[0]
            finish = False
            try:
                name, arguments = parse_action(json.dumps({
                    'name': call.get('name'), 'arguments': json.loads(call['arguments'])}))
            except (ValueError, TypeError, KeyError) as exc:
                observation = {'error': 'Malformed arguments: ' + str(exc)}
            else:
                if name == 'run_command':
                    observation = await env.run(arguments['command'])
                elif name in ('evaluate', 'submit'):
                    try:
                        source = await env.artifact()
                    except FileNotFoundError:
                        observation = {'error': 'Write /workspace/kernel.py first.'}
                    else:
                        observation = await checkpoint(source)
                        valid = observation['report']['correct'] and observation['report'].get('eligible', True)
                        finish = valid and (parent is None or name == 'submit')
                        if not valid and name == 'submit':
                            observation['hint'] = 'Submission failed; repair and evaluate again while budget remains.'
            try:
                source = await env.artifact()
                digest = hashlib.sha256(source.encode()).hexdigest()
                (directory / 'drafts').mkdir(exist_ok=True)
                (directory / 'drafts' / (digest + '.py')).write_text(source)
            except FileNotFoundError:
                digest = None
            visible = {'episode_progress': {'turn': turn,
                'generated_tokens_remaining': budget - (state['usage']['output_tokens'] - generated_before)},
                'tool_result': observation}
            ids = tokenizer.encode(json.dumps(visible), add_special_tokens=False)
            if len(ids) > 4096:
                visible = {'warning': 'Observation truncated; narrow the query.', 'excerpt': tokenizer.decode(ids[:3950])}
            state['history'].append({'type': 'function_call_output', 'call_id': call['call_id'],
                'output': [{'type': 'input_text', 'text': json.dumps(visible)}]})
            state['events'].append({'call': call, 'observation': observation, 'delivered': visible,
                'source_sha256': digest, 'generated_tokens': state['usage']['output_tokens']})
            save(directory / 'state.json', state)
            if finish:
                reason = 'first_correct' if parent is None else 'submitted'
                break
        try:
            source = await env.artifact()
        except FileNotFoundError:
            source = None
        if source is not None and not any(x['source'] == source for x in state['candidates']):
            await checkpoint(source)
        if state['best']:
            state['recheck'] = final_score(TASK_ID, state['best']['sha256'], state['best']['report'])
            state['performance_score'] = state['recheck']['performance_score']
        else:
            state['performance_score'] = no_incumbent_score(
                TASK_ID, state['candidates'], source and hashlib.sha256(source.encode()).hexdigest())
        state['termination'] = reason
    finally:
        save(directory / 'state.json', state)
    return state


def outcome(state, model, generated_before=0):
    if model == 'qwen':
        metadata = state.metadata
        report = metadata.get('tirx_report')
        # An aborted continuation still carries acquisition's report and best
        # snapshot. They are a fallback, not a fresh result from this phase.
        phase_rechecked = report is not None and state.reward is not None and metadata.get('tirx_termination') != 'inference_abort'
        return {'success': bool(phase_rechecked and report and report.get('correct') and report.get('eligible', True)),
                'termination': metadata.get('tirx_termination'), 'report': report if phase_rechecked else None,
                'phase_rechecked': phase_rechecked,
                'verified_fallback': ({'sha256': metadata['tirx_best']['sha256'], 'report': report}
                                      if not phase_rechecked and metadata.get('tirx_best') and report
                                      and report.get('correct') and report.get('eligible', True) else None),
                'generated_tokens': metadata.get('tirx_token_costs',{}).get('generated_tokens',sum(state.loss_mask)) - generated_before,
                'best': metadata.get('tirx_best'), 'candidates': len(metadata.get('tirx_candidates', []))}
    return {'success': bool(state.get('recheck', {}).get('correct')), 'termination': state.get('termination'),
            'report': state.get('recheck'), 'generated_tokens': state['usage']['output_tokens'] - generated_before,
            'best': state['best'], 'candidates': len(state['candidates'])}


def load_first_checkpoint(directory, model, seed, additional_tokens):
    config = json.loads((directory / 'config.json').read_text())
    if (config['model'], config['seed'], config['additional_tokens']) != (model, seed, additional_tokens):
        raise ValueError('Resume must preserve the original model, replicate and optimization budget')
    for arm in config['arms']:
        phase = directory / arm
        if (phase / 'sample.json').exists() or list(phase.glob('request-*.json')) or list(phase.glob('response-*.json')):
            raise ValueError('Cannot restart from first correctness after continuation generation has begun: ' + str(phase))
        acquisition_count = len(list((directory / 'first/inference').glob('generation-*.json')))
        if len(list((phase / 'inference').glob('generation-*.json'))) > acquisition_count:
            raise ValueError('Continuation inference already exists: ' + str(phase))
    state_path = directory / 'first' / ('sample.json' if model == 'qwen' else 'state.json')
    raw = json.loads(state_path.read_text())
    state = Sample.from_dict(raw) if model == 'qwen' else raw
    initial = outcome(state, model)
    if not initial['success'] or initial['termination'] != 'first_correct' or not initial['report'].get('eligible', True):
        raise ValueError('Resume requires a freshly verified first-correct acquisition')
    best = initial['best']
    digest = hashlib.sha256(best['source'].encode()).hexdigest()
    if best['sha256'] != digest or initial['report'].get('sha256') != digest:
        raise ValueError('Acquisition source/report identity mismatch')
    if not (directory / 'workspace.tar').is_file():
        raise ValueError('Acquisition workspace snapshot is missing')
    return config, state, initial


async def main(args):
    out = args.output.resolve()
    origin = args.resume_from_first.resolve() if args.resume_from_first else None
    if origin and (out == origin or origin in out.parents):
        raise ValueError('Resume output must be a new directory outside the original attempt')
    if origin:
        original_config, state, initial_result = load_first_checkpoint(
            origin, args.model, args.seed, args.additional_tokens)
        image = original_config['image']
        prompt = (origin / 'prompt.txt').read_text()
        instructions = json.loads((origin / 'instructions.json').read_text())
    else:
        image = DEFAULT_IMAGE
        prompt = task_prompt() + PHASE_NOTICE
        instructions = json.loads(Path(DEFAULT_PROFILE).read_text())
    out.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), 'output': str(out), 'resume_from_first': str(origin) if origin else None,
              'started_at': datetime.now(timezone.utc).isoformat(),
              'image': image, 'training_compatible': False, 'compaction': False,
              'cross_episode_memory': False,
              'arms': original_config['arms'] if origin else (['latency', 'profile'] if args.seed % 2 else ['profile', 'latency'])}
    save(out / 'config.json', config)
    (out / 'prompt.txt').write_text(prompt)
    save(out / 'instructions.json', instructions)
    if origin:
        shutil.copytree(origin / 'first', out / 'first')
        shutil.copy2(origin / 'workspace.tar', out / 'workspace.tar')
        shutil.copytree(origin / 'implementation', out / 'acquisition-implementation')
        evidence = [origin / name for name in ('config.json', 'prompt.txt', 'instructions.json',
                                              'workspace.tar', 'infrastructure-error.json')]
        evidence.extend(path for path in (origin / 'first').rglob('*') if path.is_file())
        evidence.extend(path for path in (origin / 'implementation').rglob('*') if path.is_file())
        save(out / 'acquisition-origin.json', {
            'directory': str(origin), 'config': original_config,
            'previous_failure': json.loads((origin / 'infrastructure-error.json').read_text())
                                if (origin / 'infrastructure-error.json').exists() else None,
            'sha256': {str(path.relative_to(origin)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in evidence if path.is_file()},
            'note': 'Exact acquisition reused; no acquisition sampling or evaluation rerun. Previous attempt remains unchanged.'})
    (out / 'implementation').mkdir()
    for source in [Path(__file__), *Path(ROOT / 'examples/tirx_agent').glob('*.py'),
                   *Path(ROOT / 'setup/tirx-b200').glob('*.py')]:
        shutil.copy2(source, out / 'implementation' / source.name)
    if args.model == 'qwen':
        inference = TransformersInference(out / ('resume-model-load' if origin else 'first/inference'), device='cuda:0', seed=args.seed,
            model='/raid/catalyst/models/Qwen3.8-27B', max_new_tokens=8192,
            temperature=.6, top_p=.95, top_k=20)
        tokenizer = inference.tokenizer
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('/raid/catalyst/models/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a', local_files_only=True)
        inference = None
    first = out / 'first'
    first.mkdir(exist_ok=True)
    if not origin:
        async with DockerEnvironment(image, log_dir=first / 'commands', memory='16g', workspace_size='4g', command_timeout=600) as env:
            await bootstrap(env)
            evaluator = StudyEvaluator(first / 'evaluations', image)
            if args.model == 'qwen':
                state = await local_phase(inference, first, env, evaluator, prompt, instructions,
                                          args.seed, 65536)
            else:
                state = await api_phase(first, env, evaluator, prompt, instructions,
                    args.proxy + '/' + out.name + '-first', 65536, tokenizer)
            initial_result = outcome(state, args.model)
            save(first / 'result.json', initial_result)
            if not initial_result['success'] or initial_result['termination'] != 'first_correct':
                save(out / 'result.json', {'first': initial_result, 'continuations': [], 'reason': 'No verified first-correct checkpoint; no resampling'})
                return
            snapshot(env, out / 'workspace.tar')
    generated_before = initial_result['generated_tokens']
    results = {}
    for arm in config['arms']:
        directory = out / arm
        directory.mkdir()
        evaluator = StudyEvaluator(directory / 'evaluations', image, profiling=arm == 'profile')
        initial = {'phase': 'optimization', 'instruction': OBJECTIVE,
                   'additional_generated_token_budget': args.additional_tokens,
                   'first_correct_report': concise(initial_result['report'])}
        if arm == 'profile':
            initial['first_correct_report']['hardware_profile'] = await evaluator.profiler(
                initial_result['best']['source'], initial_result['report'])
        save(directory / 'continuation.json', initial)
        async with DockerEnvironment(image, log_dir=directory / 'commands', memory='16g', workspace_size='4g', command_timeout=600) as env:
            await bootstrap(env)
            restore(env, out / 'workspace.tar')
            if await env.artifact() != initial_result['best']['source']:
                raise RuntimeError('Workspace/checkpoint mismatch')
            if args.model == 'qwen':
                result_state = await local_phase(inference, directory, env, evaluator, prompt,
                    instructions, args.seed + 1000, args.additional_tokens, parent=state, initial=initial)
            else:
                result_state = await api_phase(directory, env, evaluator, prompt, instructions,
                    args.proxy + '/' + out.name + '-' + arm, args.additional_tokens, tokenizer,
                    parent=state, initial=initial)
            result = outcome(result_state, args.model, generated_before)
            result['speedup_over_first'] = (initial_result['report']['latency_ms'] / result['report']['latency_ms']) if result['success'] else None
            if result['best']:
                (directory / 'kernel.py').write_text(result['best']['source'])
            save(directory / 'result.json', result)
            results[arm] = result
        save(out / 'result.json', {'first': initial_result, 'continuations': results})
        print(json.dumps({'seed': args.seed, 'model': args.model, 'arm': arm,
                          'success': result['success'], 'speedup': result['speedup_over_first'],
                          'generated_tokens': result['generated_tokens']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=['qwen', 'deepseek'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--additional-tokens', type=int, default=32768)
    parser.add_argument('--proxy', default='http://127.0.0.1:8913')
    parser.add_argument('--resume-from-first', type=Path,
                        help='Reuse a saved acquisition in this run directory; --output must be a new attempt directory')
    args = parser.parse_args()
    if args.additional_tokens < 1:
        parser.error('Additional budget must be positive')
    if args.output.exists():
        parser.error('Output must be a new directory; existing attempts are immutable')
    try:
        asyncio.run(main(args))
    except Exception as error:
        save(args.output / 'infrastructure-error.json', {'type': type(error).__name__, 'error': str(error)})
        raise
