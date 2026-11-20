"""Kernel workflow behind Slime's custom-generation hook.

The framework owns scheduling, synchronization and training. An infrastructure
interruption retains evidence and raises; it does not replace a sibling.
"""
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import time

from .compaction import Checkpoint
from .core import run_episode
from .environment import make_environment, sandbox_runtime
from .training import UngradedEpisode, export_episode
from .workflow import OBJECTIVE, PHASE_NOTICE

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
TASK_IDS = {'gemm': 'gemm_bf16_b200_open_nt_128_stable_harness_v9',
            'attention': 'attention_bf16_b200_causal_window_128_64_17_stable_harness_v6'}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def validate_sampling(params):
    if (params.get('temperature', 1) != 1 or params.get('top_p', 1) != 1
            or params.get('top_k', -1) not in (-1, 0)
            or params.get('min_p', 0) != 0
            or params.get('frequency_penalty', 0) != 0
            or params.get('presence_penalty', 0) != 0
            or params.get('repetition_penalty', 1) != 1):
        raise ValueError('Initial RL requires temperature=1 and unmodified full-support sampling')


def policy_versions(meta):
    versions = [span['version'] for span in meta.get('weight_versions', [])]
    if 'weight_version' not in meta:
        raise ValueError('SGLang did not report its weight version')
    versions.append(meta['weight_version'])
    if any(v is None or str(v) == '' for v in versions) or len(set(versions)) != 1:
        raise ValueError('A generation crossed policy versions or lacks provenance')
    return set(versions)


async def generate(args, sample, sampling_params, evaluation=False):
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post
    from .checked_evaluator import CheckedEvaluator
    from .explore_b200 import observation_formatter, task_prompt
    from .inference import TOOLS
    from .kcoral_evaluator import BUSY_RETRIES, EvaluationInfrastructureError, judge_wait_seconds

    if any(getattr(args, flag, False) for flag in
           ('partial_rollout', 'group_rm', 'use_rollout_routing_replay', 'use_score_centering')):
        raise ValueError('Initial TIRx integration does not support partial rollout, group RM, R3 or score centering')
    validate_sampling(sampling_params)
    config = json.loads(Path(os.environ['TIRX_RL_CONFIG']).read_text())
    config['judge_url'] = os.environ.get('TIRX_KCORAL_URL', config['judge_url'])
    runtime = json.loads(Path(os.environ.get('TIRX_TASK_RUNTIME', BASE / 'runtime.json')).read_text())
    if runtime['runtime_id'] != config['runtime_id']:
        raise ValueError('Task runtime changed since the RL configuration was pinned')
    context = args.rollout_max_context_len
    if not context or context != config['context_tokens']:
        raise ValueError('Trainer/rollout context must match the pinned configuration')
    task = sample.metadata['task']
    if sample.metadata['task_id'] != TASK_IDS[task]:
        raise ValueError('Dataset task and evaluator identity disagree')
    expected_prompt = task_prompt(128, config['acquisition_turns'], context, task) + PHASE_NOTICE
    if sample.prompt != expected_prompt:
        raise ValueError('Dataset prompt differs from the pinned kernel task')
    identity = sample.rollout_id if sample.rollout_id is not None else sample.index
    if identity is None or sample.group_index is None:
        raise ValueError('Missing independent episode/group identity')
    directory = Path(os.environ['TIRX_RL_OUTPUT']) / ('eval' if evaluation else 'train') / f'group-{sample.group_index}-episode-{identity}'
    directory.mkdir(parents=True, exist_ok=False)
    sample.metadata['tirx_trace_directory'] = str(directory.resolve())
    sample.metadata['tirx_policy_versions'] = []
    state = GenerateState(args)
    tokenizer = state.tokenizer
    instructions = json.loads((BASE / 'profiles/provider-neutral-coding.json').read_text())['content']
    if not isinstance(instructions, str):
        instructions = '\n'.join(item['text'] for item in instructions)
    image = runtime['images'][task]
    execution_runtime = sandbox_runtime()
    if runtime.get('image_format') == 'enroot-squashfs' and execution_runtime['backend'] != 'enroot':
        raise ValueError('The selected task runtime requires the Enroot execution backend')
    save(directory / 'manifest.json', {'config':config, 'runtime':runtime, 'image':image,
         'sandbox_runtime': execution_runtime,
         'sampling':sampling_params, 'prompt':sample.prompt, 'instructions':instructions})
    generation = 0
    versions = set()

    async def infer(ids, remaining):
        nonlocal generation
        generation += 1
        params = {**sampling_params, 'max_new_tokens':min(8192, remaining), 'top_k':-1}
        headers = ({'X-SMG-Routing-Key':sample.session_id} if sample.session_id
                   and getattr(args, 'router_policy', None) == 'consistent_hashing' else None)
        request = {'input_ids':ids, 'sampling_params':params, 'return_logprob':True}
        path = directory / 'inference' / f'generation-{generation:04d}.json'
        save(path, {'request':request})
        output = await post(f'http://{args.sglang_router_ip}:{args.sglang_router_port}/generate',
                            request, headers=headers)
        save(path, {'request':request, 'output':output})
        versions.update(policy_versions(output['meta_info']))
        sample.metadata['tirx_policy_versions'] = sorted(versions)
        if len(versions) != 1:
            raise ValueError('Initial smoke episode must finish under one frozen policy')
        return output

    checked = CheckedEvaluator(directory / 'evaluations', image, config['judge_url'], task=task,
                               execution_runtime=execution_runtime)

    async def evaluate(source, metadata, **options):
        # options: repeats=3 from final_evaluation (one judge request for the rechecks).
        started = time.monotonic()
        deadline = started + judge_wait_seconds()
        retries = 0
        while True:
            # Each attempt's .service.json/.busy.json records how many busy retries preceded it.
            token = BUSY_RETRIES.set(retries)
            try:
                report = await checked(source, metadata, **options)
            except EvaluationInfrastructureError as error:
                if str(error) != 'kcoral is busy; retry when idle' or time.monotonic() >= deadline:
                    if retries:
                        print(f'{directory.name}: evaluation failed after {retries} kcoral busy retries, '
                              f'{time.monotonic() - started:.1f}s: {error}', flush=True)
                    raise
                retries += 1
                print(f'{directory.name}: kcoral busy (503); retry {retries} after '
                      f'{time.monotonic() - started:.1f}s', flush=True)
                await asyncio.sleep(5)
            else:
                if retries:
                    print(f'{directory.name}: kcoral accepted after {retries} busy retries, '
                          f'{time.monotonic() - started:.1f}s', flush=True)
                return report
            finally:
                BUSY_RETRIES.reset(token)

    evaluate.batches_rechecks = True

    checkpoint = Checkpoint() if config['compaction'] else None
    phase_options = dict(max_context=context, max_observation_tokens=4096,
        format_observation=observation_formatter(tokenizer, True), tools=TOOLS,
        enable_thinking=True, include_progress=True, evaluate_final_candidate=True,
        instruction_text=instructions, compaction=checkpoint)
    try:
        async with make_environment(image, task=task, runtime=execution_runtime,
                                     log_dir=directory / 'commands', memory='16g',
                                     workspace_size='4g', command_timeout=600) as env:
            bootstrap = await env.run('mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/ && test -x /usr/local/bin/apply_patch && test ! -e /workspace/kernel.py')
            if bootstrap['exit_code'] or bootstrap['timed_out']:
                raise RuntimeError('Empty-workspace bootstrap failed: ' + str(bootstrap))
            await run_episode(args, sample, tokenizer, infer, env, evaluate,
                max_turns=config['acquisition_turns'], stop_on_correct=True,
                max_generated_tokens=config['acquisition_tokens'], **phase_options)
            save(directory / 'first.json', sample.to_dict())
            if sample.status == sample.Status.ABORTED:
                reason = sample.metadata.get('tirx_performance_score', {}).get('failure_kind', 'unknown')
                raise UngradedEpisode(f'Acquisition needs evaluator adjudication: {reason}; trace: {directory}')
            if sample.metadata['tirx_termination'] == 'first_correct':
                await env.snapshot(directory / 'workspace-first.tar')
                report = deepcopy(sample.metadata['tirx_report'])
                for field in ('correctness_cases', 'trusted_source_hashes', 'cpu_checks', 'isolation'):
                    report.pop(field, None)
                initial = {'phase':'optimization', 'instruction':OBJECTIVE,
                    'first_correct_report':report,
                    'budget':{'additional_generated_tokens':config['optimization_tokens']}}
                observation_ids = tokenizer.encode(phase_options['format_observation'](initial), add_special_tokens=False)
                if len(observation_ids) > 4096:
                    raise ValueError('Optimization notice exceeds the fixed observation cap')
                if len(sample.tokens) + len(observation_ids) >= context:
                    # Context exhaustion is a policy budget outcome, not a lost grade.
                    # The acquisition finalizer already rechecked the incumbent.
                    sample.metadata['tirx_termination'] = 'optimization_context_limit'
                    sample.status = sample.Status.TRUNCATED
                else:
                    await run_episode(args, sample, tokenizer, infer, env, evaluate,
                        max_turns=config['optimization_turns'], stop_on_correct=False,
                        max_generated_tokens=config['optimization_tokens'],
                        continuation_observation=initial, **phase_options)
        return export_episode(sample)
    finally:
        save(directory / 'episode.json', sample.to_dict())
