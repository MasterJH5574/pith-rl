"""Fresh diagnostic kernel dialogue with real tools and an early compaction.

Retains ungraded contexts for probability checks only. Never emits a training
batch or substitutes this diagnostic episode into the twenty-sibling group.
"""
import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace
import urllib.request

from transformers import AutoTokenizer
from slime.utils.types import Sample
from examples.tirx_agent.core import run_episode
from examples.tirx_agent.compaction import Checkpoint
from examples.tirx_agent.generate import policy_versions, TASK_IDS
from examples.tirx_agent.environment import make_environment
from examples.tirx_agent.checked_evaluator import CheckedEvaluator
from examples.tirx_agent.kcoral_evaluator import EvaluationInfrastructureError
from kcoral.errors import KCoralError
from examples.tirx_agent.explore_b200 import task_prompt, observation_formatter
from examples.tirx_agent.inference import TOOLS

REPO = Path(__file__).resolve().parents[3]


def completed_replay_sample(sample, input_ids, output):
    """Retain a complete resumed action without executing its pending tool."""
    if not any(c.get('kind') == 'summary' and c.get('landed')
               for c in sample.metadata.get('tirx_closed_segments', [])):
        return None
    if output['meta_info']['finish_reason']['type'] != 'stop':
        return None
    if input_ids != sample.tokens:
        raise ValueError('Resumed diagnostic generation lost its exact context')
    saved = Sample.from_dict(deepcopy(sample.to_dict()))
    pairs = output['meta_info']['output_token_logprobs']
    saved.append_response_tokens(SimpleNamespace(), tokens=[p[1] for p in pairs],
        log_probs=[p[0] for p in pairs], trainable=True, meta_info=output['meta_info'])
    saved.metadata['tirx_generations'].append({'chunk_tokens': len(pairs),
        'finish_reason': 'stop', 'diagnostic_cutoff': True})
    saved.metadata['tirx_diagnostic_cutoff'] = (
        'First complete resumed assistant response captured; pending tool was not executed')
    saved.metadata['tirx_termination'] = 'diagnostic_coverage_complete'
    saved.status = Sample.Status.TRUNCATED
    saved.reward = None
    return saved


class DiagnosticStopped(Exception):
    def __init__(self, sample):
        self.sample = sample


def validated_executor():
    """The executor the diagnostic sandbox runs under: TIRX_SOURCE_EXECUTOR (a staged arm's copy,
    cluster_pithtrain_contexts.sh) or else the live validated one. Its execution pins must match this
    checkout and each task's rootfs must be an extraction of the pinned image."""
    path = Path(os.environ.get('TIRX_SOURCE_EXECUTOR') or REPO / 'workspace/runtime/tirx-enroot/validated/executor.json')
    runtime = json.loads(path.read_text())
    for name, expected in runtime['execution_sha256'].items():
        if hashlib.sha256((REPO / 'examples/tirx_agent' / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Validated executor changed: {name} (executor {path})')
    for task in runtime['tasks'].values():
        root = Path(task['rootfs'])
        if root.with_name(root.name + '.image-sha256').read_text().strip() != task['source_image'].removeprefix('sha256:'):
            raise RuntimeError(f'Task extraction {root} does not match validated image (executor {path})')
    return path, runtime


async def main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    _, runtime = validated_executor()
    for task in runtime['tasks'].values():
        task['node'] = socket.gethostname()  # Current allocated node; immutable rootfs.
    runtime['backend'] = 'enroot'
    runtime['state_directory'] = str(out / 'workers')
    (out / 'executor.json').write_text(json.dumps(runtime, indent=2))
    tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    sample = Sample(index=0, group_index=0, rollout_id=0,
        prompt=task_prompt(None, args.max_turns, args.context_length, args.task),
        metadata={'task': args.task, 'task_id': TASK_IDS[args.task]})
    # Diagnostic trigger/budget are recorded separately from production settings.
    # The normal compactor still requires a complete, shorter continuation.
    cp = Checkpoint(args.compaction_trigger)
    inference = out / 'inference'
    inference.mkdir(exist_ok=True)
    calls = 0

    async def infer(ids, remaining):
        nonlocal calls
        if any(c.get('kind') == 'summary' and not c.get('landed')
               for c in sample.metadata.get('tirx_closed_segments', [])):
            # Production attempts compaction once. Once that note is rejected,
            # this accepted-context diagnostic cannot gain the missing coverage.
            sample.metadata['tirx_diagnostic_cutoff'] = 'Summary rejected; accepted-compaction coverage unavailable'
            sample.status = Sample.Status.TRUNCATED
            sample.reward = None
            raise DiagnosticStopped(sample)
        calls += 1
        payload = {'input_ids': ids, 'return_logprob': True, 'sampling_params': {
            # The compactor allows one complete summary of up to 2048 tokens; a smaller
            # transport cap makes it reject a truncated note.
            'temperature': 1., 'top_p': 1., 'top_k': -1,
            'max_new_tokens': min(args.turn_tokens, remaining)}}
        path = inference / f'{calls:04d}.json'
        path.write_text(json.dumps({'request': payload}))
        snapshot = out / 'sample-before-inference.tmp'
        snapshot.write_text(json.dumps(sample.to_dict()))
        snapshot.replace(out / 'sample-before-inference.json')
        def send():
            request = urllib.request.Request(args.url + '/generate', data=json.dumps(payload).encode(),
                headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.load(response)
        response = await asyncio.to_thread(send)
        path.write_text(json.dumps({'request': payload, 'response': response}))
        if policy_versions(response['meta_info']) != {'frozen-checkpoint-smoke'}:
            raise RuntimeError('Generation crossed the frozen policy version')
        complete = completed_replay_sample(sample, ids, response)
        if complete is not None:
            await env.snapshot(out / 'workspace-at-cutoff.tar')
            raise DiagnosticStopped(complete)
        return response

    image = runtime['tasks']['gemm']['source_image']
    evaluator = CheckedEvaluator(out / 'evaluations', image, os.environ['TIRX_KCORAL_URL'],
        task=args.task, execution_runtime=runtime)
    profile = json.loads((REPO / 'setup/tirx-b200/profiles/provider-neutral-coding.json').read_text())['content']
    if not isinstance(profile, str):
        profile = '\n'.join(item['text'] for item in profile)
    capture_error = None
    try:
        async with make_environment(image, task=args.task, runtime=runtime, log_dir=out / 'commands') as env:
            check = await env.run('test ! -e /workspace/kernel.py && test ! -e /dev/nvidia0 && test ! -e /run/munge/munge.socket.2 && mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/')
            if check['exit_code'] or check['timed_out']:
                raise RuntimeError('Enroot bootstrap failed: ' + str(check))
            await run_episode(SimpleNamespace(), sample, tok, infer, env, evaluator,
                max_turns=args.max_turns, max_context=args.context_length, max_generated_tokens=args.token_budget,
                max_observation_tokens=4096, tools=TOOLS, enable_thinking=True,
                format_observation=observation_formatter(tok, True), include_progress=True,
                instruction_text=profile, compaction=cp)
            await env.snapshot(out / 'workspace-final.tar')
    except DiagnosticStopped as done:
        sample = done.sample
    except (EvaluationInfrastructureError, KCoralError) as error:
        # This ungraded diagnostic tests probability replay, not task completion.
        # Preserve the exact actions up to an unavailable judge, with no invented
        # observation or reward. The separate live-judge gate still blocks RL.
        capture_error = repr(error)
        sample.metadata['tirx_diagnostic_infrastructure_error'] = capture_error
        sample.status = Sample.Status.ABORTED
        sample.reward = None
    finally:
        (out / 'episode.json').write_text(json.dumps(sample.to_dict(), indent=2))
    contexts = list(sample.metadata.get('tirx_closed_segments', [])) + [{
        'kind': 'execution', 'tokens': sample.tokens, 'response_length': sample.response_length,
        'loss_mask': sample.loss_mask, 'rollout_log_probs': sample.rollout_log_probs,
        'weight_versions': sample.weight_versions}]
    contexts = [c for c in contexts if any(c['loss_mask'])]
    generated = sum(g['chunk_tokens'] for g in sample.metadata['tirx_generations'])
    generated += sum(c['response_length'] for c in contexts if c['kind'] == 'summary')
    terminal_costs = sample.metadata.get('tirx_token_costs')
    if terminal_costs is not None and generated != terminal_costs['generated_tokens']:
        raise RuntimeError('Generation records disagree with terminal token accounting')
    manifest = {'checkpoint': args.checkpoint, 'purpose': 'diagnostic only; ungraded, never train',
        # The rollout's inference recipe (rollout_recipe.py), at the training engines' TP size.
        'deterministic_inference': False, 'disable_radix_cache': False, 'cuda_graph': True,
        'tp_size': args.tp_size,
        'diagnostic_cutoff': sample.metadata.get('tirx_diagnostic_cutoff'),
        'contexts': contexts, 'compaction_attempted': cp.attempted,
        'compaction_trigger': args.compaction_trigger, 'token_budget': args.token_budget,
        'max_turns': args.max_turns, 'task': args.task, 'context_length': args.context_length,
        'context_tokens': [len(c['tokens']) for c in contexts],
        'infrastructure_error': capture_error, 'episode_interrupted': capture_error is not None,
        'generated_tokens': generated,
        'inference_requests': calls}
    (out / 'contexts.json').write_text(json.dumps(manifest, indent=2))
    if sum(sum(c['loss_mask']) for c in contexts) != manifest['generated_tokens']:
        raise RuntimeError('Context export lost or duplicated generated tokens')
    if not cp.attempted or len(contexts) != 3 or not contexts[1].get('landed'):
        raise RuntimeError('Diagnostic did not obtain an accepted compaction and resumed actions; retained trace needs inspection')
    if not any(0 in c['loss_mask'] for c in contexts):
        raise RuntimeError('No tool-observation mask coverage')
    manifest['status'] = 'passed'
    manifest['passed_scope'] = 'context/action accounting and accepted-compaction coverage only; not task grading'
    (out / 'contexts.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-executor', action='store_true',
        help='Only check the executor (pins and task rootfs identity), print it and exit')
    parser.add_argument('--checkpoint')
    parser.add_argument('--output')
    parser.add_argument('--url')
    parser.add_argument('--compaction-trigger', type=float,
        default=float(os.environ.get('TIRX_DIAGNOSTIC_COMPACTION_TRIGGER', '.30')))
    parser.add_argument('--token-budget', type=int,
        default=int(os.environ.get('TIRX_DIAGNOSTIC_TOKEN_BUDGET', '12000')))
    parser.add_argument('--max-turns', type=int,
        default=int(os.environ.get('TIRX_DIAGNOSTIC_MAX_TURNS', '6')))
    parser.add_argument('--context-length', type=int, default=32768)
    parser.add_argument('--turn-tokens', type=int,
        default=int(os.environ.get('TIRX_DIAGNOSTIC_TURN_TOKENS', '2048')))
    parser.add_argument('--task', default=os.environ.get('TIRX_DIAGNOSTIC_TASK', 'silu_and_mul'),
        help='An active registry task')
    parser.add_argument('--tp-size', type=int, help="The serving engine's TP size")
    arguments = parser.parse_args()
    if arguments.check_executor:
        path, runtime = validated_executor()
        print(json.dumps({'executor': str(path), 'runtime_id': runtime['runtime_id'],
                          'execution_sha256': sorted(runtime['execution_sha256'])}))
    else:
        missing = [f'--{name.replace("_", "-")}' for name in ('checkpoint', 'output', 'url', 'tp_size')
                   if getattr(arguments, name) is None]
        if missing:
            parser.error('the following arguments are required: ' + ', '.join(missing))
        asyncio.run(main(arguments))
