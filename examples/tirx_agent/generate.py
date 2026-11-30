"""Kernel workflow behind Slime's custom-generation hook.

The framework owns scheduling, synchronization and training. An infrastructure
interruption retains evidence and never replaces a sibling. A judge interruption
(EvaluationInfrastructureError) raises once its retries are spent. A sandbox
failure (SandboxInfrastructureError) is retried once in a fresh sandbox when the
sandbox starts or an evaluation's own sandbox fails; one that persists, or one
inside the episode's running sandbox, excludes only that episode, as an ungraded
episode (training.exclusion_causes) is excluded, and the run goes on. Excluded
episodes are not trained on and not resampled; post_process_rewards withholds a
group with too many. In an evaluation rollout a persistent sandbox failure still
raises. A candidate whose CPU gate output overflows is reported ungraded
(checked_evaluator), and a workspace too large to snapshot skips the snapshot
(snapshot_workspace); neither stops the run.
"""
import asyncio
import json
import os
from pathlib import Path
import random
import time

from . import cancellation
from .compaction import REATTACH_MODES, REATTACH_TOKENS, Checkpoint, prompt_version
from .core import budget_instructions, budget_prompt, episode_messages, evaluate_messages, run_episode, tool_result
from .credit import resolve as resolve_credit
from .environment import (SandboxInfrastructureError, SandboxTracker, candidate_driven, make_environment,
                          open_sandbox, sandbox_runtime)
from .task_registry import command_timeout, get_task, require_runnable, task_ids, task_prompt
from .training import UngradedEpisode, excluded_episode, exclusion_causes, export_episode

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
# The RL dataset identities: each active registry task's default (timed) shape.
TASK_IDS = task_ids()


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


def policy_versions(meta, allow_crossing=False):
    """The policy versions SGLang reports for one response. A response spans several only when a
    weight sync paused it in place (async_steps.allows_policy_crossing); then its spans must be
    consecutive versions ending at the reported one."""
    versions = [span['version'] for span in meta.get('weight_versions', [])]
    if 'weight_version' not in meta:
        raise ValueError('SGLang did not report its weight version')
    versions.append(meta['weight_version'])
    if any(v is None or str(v) == '' for v in versions):
        raise ValueError('A generation lacks policy provenance')
    if len(set(versions)) != 1:
        if not allow_crossing:
            raise ValueError('A generation crossed policy versions')
        if not all(str(v).isdigit() for v in versions) or [int(v) for v in versions] != sorted(map(int, versions)):
            raise ValueError(f'Policy versions of a paused generation are not in order: {versions}')
    return set(versions)


def exclude_ungraded(sample, error, directory, evaluation=False, causes=None):
    """The training placeholder for an ungraded episode, with excluded.json in its trace; None when
    the UngradedEpisode must stop the run instead: an evaluation rollout or an inference abort
    (training.exclusion_causes). Infrastructure errors (EvaluationInfrastructureError, SandboxInfrastructureError) are not
    UngradedEpisode and never reach here, except a sandbox failure, which passes its own causes
    (sandbox_failure_cause). The excluded episode is not
    trained on and not resampled; post_process_rewards withholds its group if too many siblings
    end the same way."""
    if causes is None and not evaluation:
        causes = exclusion_causes(sample)
    if evaluation:
        causes = None
    if causes is None:
        return None
    placeholder = excluded_episode(sample, str(error), causes)
    save(directory / 'excluded.json', placeholder.metadata['tirx_excluded'])
    print(f'{directory.name}: excluded from training '
          f'({", ".join(placeholder.metadata["tirx_excluded"]["failure_kinds"])}): {error}', flush=True)
    return placeholder


# Fresh-sandbox retries for a sandbox that fails to start and for an evaluation whose own sandbox
# (CPU gate, judge build) fails. A failure inside the episode's running sandbox is not retried:
# its workspace exists only in that worker, and a fresh one would change the episode.
SANDBOX_RETRIES = 1


def excludes_sandbox_failure(error, evaluation):
    """Whether a sandbox failure that persisted excludes its episode rather than stopping the run:
    always, except in an evaluation rollout or when the candidate can cause it."""
    return not evaluation and not candidate_driven(error)


def sandbox_failure_cause(evidence):
    """The exclusion cause (training.excluded_episode) of an episode its sandbox failed."""
    return {'candidate_id': None, 'sha256': None, 'failure_kind': 'sandbox_infrastructure',
            'stage': evidence['call'], 'exit_code': None, 'error': evidence['summary'][-500:],
            'sandbox': evidence}


# Resubmissions of an evaluation the judge gave no verdict on (kcoral_evaluator.RETRYABLE_JUDGE_ERRORS):
# PITH_TIRX_JUDGE_ATTEMPTS attempts in all (default 4), after an exponential backoff with jitter. A
# new attempt must start within judge_wait_seconds() (default 900 s) plus the longest attempt so far
# of the first one's start, so a task whose single attempt takes its whole limit (a large compile:
# 895 s) still gets a second attempt.
JUDGE_ATTEMPTS = 4
JUDGE_BACKOFF_SECONDS = 15
JUDGE_BACKOFF_CAP_SECONDS = 240


def judge_attempts():
    """Attempts per evaluation for no-verdict judge errors; PITH_TIRX_JUDGE_ATTEMPTS overrides 4."""
    value = int(os.environ.get('PITH_TIRX_JUDGE_ATTEMPTS', str(JUDGE_ATTEMPTS)))
    if value < 1:
        raise ValueError('PITH_TIRX_JUDGE_ATTEMPTS must be at least 1')
    return value


def judge_backoff(retry, rng=random.random):
    """Seconds before retry number `retry` (1, 2, ...): the exponential step, capped, half of it
    fixed and half random, so concurrent episodes that failed together do not resubmit together."""
    step = min(JUDGE_BACKOFF_CAP_SECONDS, JUDGE_BACKOFF_SECONDS * 2 ** (retry - 1))
    return step / 2 + step / 2 * rng()


async def evaluate_with_retries(checked, source, metadata, *, name, tracker=None, on_retried=None,
                                sleep=asyncio.sleep, clock=time.monotonic, rng=random.random):
    """checked(source, metadata), resubmitted while the judge gives no verdict.

    Everything here happens before any result returns to the model: it sees one evaluate call
    and one tool_result, whatever the retries. A retryable judge error (RETRYABLE_JUDGE_ERRORS) is
    resubmitted up to judge_attempts() attempts in all, after judge_backoff(); no kcoral slot is
    held while waiting (KcoralEvaluator takes one per request). The window for starting a new
    attempt is judge_wait_seconds() plus the longest attempt so far. Once the attempts or the window
    are spent the last error is raised as before: an infrastructure error that drops the sample. A
    failed evaluation sandbox (CPU gate, judge build) is retried SANDBOX_RETRIES times in a fresh
    one. UNCONFIRMED_TIMEOUTS tells the evaluator how many unattributed measurement timeouts came
    before (KcoralEvaluator._timed_out), and UNCLEAR_TIMEOUTS how many of them had kcoral's evidence. on_retried(seconds) receives, once a report is returned,
    the time from the first attempt to the start of the last: what the episode's clock excludes."""
    from .kcoral_evaluator import (BUSY_RETRIES, JUDGE_TIMEOUT_UNCLEAR, JUDGE_TIMEOUT_UNCONFIRMED,
                                   RETRYABLE_JUDGE_ERRORS, UNCLEAR_TIMEOUTS, UNCONFIRMED_TIMEOUTS,
                                   EvaluationInfrastructureError, judge_wait_seconds)
    started = clock()
    window = judge_wait_seconds()
    attempts = judge_attempts()
    retries = sandbox_failures = unconfirmed = unclear = 0
    longest = 0.0
    while True:
        # Each attempt's .service.json/.busy.json records how many retries preceded it.
        tokens = BUSY_RETRIES.set(retries), UNCONFIRMED_TIMEOUTS.set(unconfirmed), UNCLEAR_TIMEOUTS.set(unclear)
        if tracker is not None:
            tracker.call = 'evaluate'
        attempt_started = clock()
        try:
            report = await checked(source, metadata)
        except SandboxInfrastructureError as error:
            # The CPU gate and judge build run in fresh sandboxes of their own: a retry is a
            # fresh sandbox on the same bytes.
            if sandbox_failures >= SANDBOX_RETRIES or candidate_driven(error):
                raise
            sandbox_failures += 1
            print(f'{name}: evaluation sandbox failed: {error}; retry {sandbox_failures} '
                  f'of {SANDBOX_RETRIES} in a fresh sandbox', flush=True)
        except EvaluationInfrastructureError as error:
            if str(error) not in RETRYABLE_JUDGE_ERRORS:
                raise
            detail = f' ({error.detail})' if getattr(error, 'detail', None) else ''
            delay = judge_backoff(retries + 1, rng)
            longest = max(longest, clock() - attempt_started)
            if retries + 1 >= attempts or clock() + delay >= started + window + longest:
                print(f'{name}: kcoral gave no verdict in {retries + 1} attempts over '
                      f'{clock() - started:.0f}s; dropping the sample as an infrastructure failure: '
                      f'{error}{detail}', flush=True)
                raise
            retries += 1
            unconfirmed += str(error) in (JUDGE_TIMEOUT_UNCONFIRMED, JUDGE_TIMEOUT_UNCLEAR)
            unclear += str(error) == JUDGE_TIMEOUT_UNCLEAR
            print(f'{name}: kcoral gave no verdict: {error}{detail}; attempt {retries + 1} of {attempts} '
                  f'in {delay:.0f}s ({clock() - started:.0f}s after the first)', flush=True)
            await sleep(delay)
        else:
            if retries or sandbox_failures:
                print(f'{name}: evaluation completed after {retries} judge and {sandbox_failures} sandbox '
                      f'retries, {clock() - started:.1f}s', flush=True)
                if on_retried is not None:
                    on_retried(attempt_started - started)
            return report
        finally:
            BUSY_RETRIES.reset(tokens[0])
            UNCONFIRMED_TIMEOUTS.reset(tokens[1])
            UNCLEAR_TIMEOUTS.reset(tokens[2])


async def snapshot_workspace(env, directory, metadata):
    """Keep the workspace behind the verified first-correct kernel (workspace-first.tar), evidence
    only: nothing grades or resumes from it. A workspace the model filled past the snapshot's
    64 MiB limit (or a tar that failed in it) skips the snapshot, recorded in tirx_snapshot_skipped,
    and the episode goes on; a real sandbox failure still raises."""
    try:
        await env.snapshot(directory / 'workspace-first.tar')
    except SandboxInfrastructureError as error:
        if not candidate_driven(error):
            raise
        metadata['tirx_snapshot_skipped'] = str(error)
        print(f'{directory.name}: workspace snapshot skipped: {error}', flush=True)


def optimization_follows(metadata):
    """Whether the optimization phase continues from this acquisition. Only a first-correct kernel
    whose final recheck passed is a verified checkpoint. When the recheck fails (a flaky winner), the
    finalizer has already graded the episode conservatively on that recheck; it ends there, labelled
    first_correct_recheck_failed so the logs tell it apart from a verified first-correct."""
    if metadata.get('tirx_termination') != 'first_correct':
        return False
    if (metadata.get('tirx_report') or {}).get('correct'):
        return True
    metadata['tirx_termination'] = 'first_correct_recheck_failed'
    return False


def continuation_observation(result, turns, context_left, length, generated_left=None):
    """The observation that continues the episode after its first passing evaluate: exactly what
    that evaluate returns (its tool_result) with the usual episode_progress, so the model sees one
    seamless episode. turns is what the episode's turn budget has left; the context left is counted after
    the observation itself (`length(observation)` tokens), as core.run_episode counts it.
    generated_left (episode_messages v11) also reports the generated tokens left."""
    progress = {'turns_remaining': turns, 'context_tokens_remaining': context_left}
    if generated_left is not None:
        progress['generated_tokens_remaining'] = generated_left
    observation = {'episode_progress': progress, 'tool_result': result}
    for _ in range(3):
        left = max(0, context_left - length(observation))
        if left == progress['context_tokens_remaining']:
            break
        progress['context_tokens_remaining'] = left
    return observation


async def generate(args, sample, sampling_params, evaluation=False):
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post
    from .checked_evaluator import CheckedEvaluator
    from .explore_b200 import assistant_turn_end, observation_formatter
    from .inference import TOOLS
    from . import edit_tool as edit
    from .async_steps import allows_policy_crossing

    if any(getattr(args, flag, False) for flag in
           ('partial_rollout', 'group_rm', 'use_rollout_routing_replay', 'use_score_centering')):
        raise ValueError('Initial TIRx integration does not support partial rollout, group RM, R3 or score centering')
    validate_sampling(sampling_params)
    started = time.monotonic()
    config = json.loads(Path(os.environ['TIRX_RL_CONFIG']).read_text())
    # Past episode_seconds of wall time from here, the episode ends before its next turn as the turn
    # limit ends it ('wall_clock'): the final evaluation grades it; it is never excluded. Time spent
    # on retried evaluation attempts does not count (retried_seconds below).
    deadline = started + config['episode_seconds']
    config['judge_url'] = os.environ.get('TIRX_KCORAL_URL', config['judge_url'])
    runtime = json.loads(Path(os.environ.get('TIRX_TASK_RUNTIME', BASE / 'runtime.json')).read_text())
    if runtime['runtime_id'] != config['runtime_id']:
        raise ValueError('Task runtime changed since the RL configuration was pinned')
    # Credit assignment inside the episode (credit.py); 'episode' unless the config says otherwise.
    credit = resolve_credit(config.get('credit_mode', 'episode'), config.get('credit_options'))
    context = args.rollout_max_context_len
    if not context or context != config['context_tokens']:
        raise ValueError('Trainer/rollout context must match the pinned configuration')
    task = sample.metadata['task']
    if sample.metadata['task_id'] != require_runnable(task).task_id:
        raise ValueError('Dataset task and evaluator identity disagree')
    expected_prompt = task_prompt(task, None, config['episode_turns'], context)
    # "episode_messages": "v11" also states the generated-token budget in the instructions and the
    # prompt's budget line (core.budget_instructions, core.budget_prompt), reports it in every
    # episode_progress and names the limit that stopped a command; absent or "v10" keeps v10's.
    limits = episode_messages(config)
    if limits == 'v11':
        stated = budget_prompt(expected_prompt, config['episode_turns'], context, config['episode_generated_tokens'])
        # The dataset row is the v10 prompt; a sample generated again already shows v11's.
        if sample.prompt == expected_prompt:
            sample.prompt = stated
        expected_prompt = stated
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
    # "edit_tool": true adds the edit_file tool (edit_tool.py) and its instructions; an A/B arm.
    # "workflow_note": true (requires edit_tool) adds edit_tool.WORKFLOW_NOTE after those instructions.
    edit_tool, tools, instructions = edit.configure(config, TOOLS, instructions)
    if limits == 'v11':
        instructions = budget_instructions(instructions, config['episode_turns'], context,
                                           config['episode_generated_tokens'])
    image = runtime['images'][get_task(task).sandbox['image']]
    execution_runtime = sandbox_runtime()
    if runtime.get('image_format') == 'enroot-squashfs' and execution_runtime['backend'] != 'enroot':
        raise ValueError('The selected task runtime requires the Enroot execution backend')
    save(directory / 'manifest.json', {'config':config, 'runtime':runtime, 'image':image,
         'sandbox_runtime': execution_runtime,
         'sampling':sampling_params, 'prompt':sample.prompt, 'instructions':instructions})
    generation = 0
    versions = set()
    # Under in-place weight syncs (the asynchronous run) an episode may continue under the next
    # policy; each token keeps the log-prob of the policy that sampled it. Otherwise it must finish
    # under the one policy it started with.
    crossing = allows_policy_crossing(args) and not evaluation

    async def infer(ids, remaining):
        nonlocal generation
        generation += 1
        params = {**sampling_params, 'max_new_tokens':min(config['turn_generation_tokens'], remaining), 'top_k':-1}
        headers = ({'X-SMG-Routing-Key':sample.session_id} if sample.session_id
                   and getattr(args, 'router_policy', None) == 'consistent_hashing' else None)
        request = {'input_ids':ids, 'sampling_params':params, 'return_logprob':True}
        path = directory / 'inference' / f'generation-{generation:04d}.json'
        save(path, {'request':request})
        output = await post(f'http://{args.sglang_router_ip}:{args.sglang_router_port}/generate',
                            request, headers=headers)
        save(path, {'request':request, 'output':output})
        versions.update(policy_versions(output['meta_info'], allow_crossing=crossing))
        sample.metadata['tirx_policy_versions'] = sorted(versions, key=lambda v: (len(str(v)), str(v)))
        if len(versions) != 1 and not crossing:
            raise ValueError('Initial smoke episode must finish under one frozen policy')
        return output

    checked = CheckedEvaluator(directory / 'evaluations', image, config['judge_url'], task=task,
                               execution_runtime=execution_runtime)

    tracker = SandboxTracker()

    # Seconds this episode spent on evaluation attempts that were retried (a judge that gave no
    # verdict, an evaluation sandbox that failed) and their backoff. They are added to the wall-clock
    # deadline, so a stalled judge never shortens the episode the model sees.
    retried_seconds = [0.0]

    def exclude(seconds):
        retried_seconds[0] += seconds

    async def evaluate(source, metadata):
        return await evaluate_with_retries(checked, source, metadata, name=directory.name, tracker=tracker,
                                           on_retried=exclude)

    # "compaction_prompt": "v3" selects the v3 summary request and resume message (compaction.py);
    # absent or "v2" keeps v2. With "edit_tool" the v3 request may name edit_file as the next action.
    # "max_compactions" (default 2) caps the summaries per episode; past it a full context ends the
    # episode (context_limit). "report_windows" states that cap in the compaction notice, counts the
    # compactions left in episode_progress and holds the low-context warning while one remains.
    # Controller fixes from the v11 failure analyses, each off by default so it can be ablated:
    # "compaction_tail_bound" bounds the resumed tail and replaces the 2-exchange cool-down with a
    # trigger that leaves room for a whole turn and its observation; "summary_retry" retries an
    # unusable summary once, then replaces it with a controller-built note; "state_block" adds the
    # controller record of the episode to every resumed context and words compaction as the same
    # episode continuing; "truncation_note": "v12" ends a cut summary without asking to reread;
    # "summary_order": "state_first" (v3 prompt) asks for the observed state before the next action;
    # "cut_turn_note" drops a cut turn's text from the context; "warning_forecast" warns only on the
    # budget that will end the episode; "summary_template": "facts" (v3 prompt, no summary_order)
    # asks for a fact-only note of about 500 tokens capped at 1024; "resume_wording": "window"
    # numbers the context windows of the one episode; "summary_overflow": "shorten" rewrites a summary
    # that reaches its cap instead of cutting it; "summary_thinking" lets the summary call think (at
    # most 1024 tokens) before the note; "fact_ledger" (facts template) checks [ran] tags against the
    # tool history and carries fixed errors and dead ends across compactions (compaction.py, core.py);
    # "summary_template": "next_first" (v3 prompt) asks for a six-field note of about 450 tokens with
    # the next action and kernel.py state first, in place of summary_order's request;
    # "summary_verbatim" appends a copy-exactly sentence to the summary request.
    switches = {key: config.get(key, False) for key in
                ('compaction_tail_bound', 'summary_retry', 'state_block', 'cut_turn_note', 'warning_forecast',
                 'summary_thinking', 'fact_ledger', 'summary_verbatim')}
    for key, value in switches.items():
        if not isinstance(value, bool):
            raise ValueError(f'{key} must be true or false')
        if value and key != 'warning_forecast' and not config['compaction']:
            raise ValueError(f'{key} requires compaction')
    # "reattach": "kernel" | "recent" (with "reattach_tokens", default 6000) restores current file
    # contents after each compaction that lands (compaction.reattach_block); off when absent.
    reattach = config.get('reattach')
    reattach_tokens = config.get('reattach_tokens', REATTACH_TOKENS)
    if reattach is not None:
        if reattach not in REATTACH_MODES:
            raise ValueError(f'reattach must be one of {list(REATTACH_MODES)}')
        if not isinstance(reattach_tokens, int) or isinstance(reattach_tokens, bool) or reattach_tokens < 1:
            raise ValueError('reattach_tokens must be a positive integer')
        if not config['compaction']:
            raise ValueError('reattach requires compaction')
    summary_prompt = prompt_version(config)
    checkpoint = (Checkpoint(prompt=summary_prompt, edit_tool=edit_tool,
                             max_compactions=config.get('max_compactions', 2),
                             report_windows=config.get('report_windows', False),
                             turn_tokens=config['turn_generation_tokens'],
                             tail_bound=switches['compaction_tail_bound'], retry=switches['summary_retry'],
                             state=switches['state_block'],
                             truncation_note=config.get('truncation_note', 'v11'),
                             summary_order=config.get('summary_order', 'v3'),
                             summary_template=config.get('summary_template', 'v3'),
                             resume_wording=config.get('resume_wording', 'episode'),
                             summary_overflow=config.get('summary_overflow', 'truncate'),
                             summary_verbatim=switches['summary_verbatim'],
                             thinking=switches['summary_thinking'], ledger=switches['fact_ledger'],
                             generated_total=config['episode_generated_tokens'],
                             reattach=reattach, reattach_tokens=reattach_tokens)
                  if config['compaction'] else None)
    # "evaluate_messages": "v10" names the operation a CPU checker could not analyze and its line in
    # evaluate results (core.tool_result); absent or "v9" keeps the v9 wording.
    messages = evaluate_messages(config)
    # "kernel_probe": true appends the source_contract and trace stages of harness_check probe to the
    # observation of a tool call that changed /workspace/kernel.py (core.KERNEL_PROBE_COMMAND); off
    # by default.
    kernel_probe = config.get('kernel_probe', False)
    if not isinstance(kernel_probe, bool):
        raise ValueError('kernel_probe must be true or false')
    # "thinking_budget": N closes a turn's thinking after N sampled tokens (core.THINK_CLOSE, inserted
    # untrained) and continues the same turn for its action, within turn_generation_tokens; off when
    # absent.
    thinking_budget = config.get('thinking_budget')
    if thinking_budget is not None and (not isinstance(thinking_budget, int) or isinstance(thinking_budget, bool)
                                        or not 0 < thinking_budget < config['turn_generation_tokens']):
        raise ValueError('thinking_budget must be a positive integer below turn_generation_tokens')
    phase_options = dict(max_context=context, max_observation_tokens=4096,
        format_observation=observation_formatter(tokenizer, True), tools=tools, edit_tool=edit_tool,
        evaluate_messages=messages, episode_messages=limits, kernel_probe=kernel_probe,
        enable_thinking=True, include_progress=True, evaluate_final_candidate=True,
        instruction_text=instructions, compaction=checkpoint,
        low_context_tokens=config['low_context_tokens'],
        max_turn_tokens=config['turn_generation_tokens'], turn_closer=assistant_turn_end(tokenizer, True),
        max_output_lines=config['observation_lines'], deadline=lambda: deadline + retried_seconds[0],
        drop_cut_turns=config.get('drop_cut_turns', False),
        cut_turn_note=switches['cut_turn_note'], warning_forecast=switches['warning_forecast'],
        thinking_budget=thinking_budget)
    # SIGTERM (a Slurm cancel or preemption) cancels this episode so its sandboxes close first.
    cancellation.install()
    untrack = cancellation.track()
    try:
        async with open_sandbox(lambda: make_environment(image, task=task, runtime=execution_runtime,
                                    log_dir=directory / 'commands', memory='16g', workspace_size='4g',
                                    command_timeout=command_timeout(task)),
                                directory / 'commands', tracker, retries=SANDBOX_RETRIES) as env:
            bootstrap = await env.run('mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/ && test -x /usr/local/bin/apply_patch && test ! -e /workspace/kernel.py')
            if bootstrap['exit_code'] or bootstrap['timed_out']:
                raise RuntimeError('Empty-workspace bootstrap failed: ' + str(bootstrap))
            await run_episode(args, sample, tokenizer, infer, env, evaluate,
                max_turns=config['episode_turns'], stop_on_correct=True,
                max_generated_tokens=config['episode_generated_tokens'], **phase_options)
            save(directory / 'first.json', sample.to_dict())
            if sample.status == sample.Status.ABORTED:
                reason = sample.metadata.get('tirx_performance_score', {}).get('failure_kind', 'unknown')
                raise UngradedEpisode(f'Acquisition needs evaluator adjudication: {reason}; trace: {directory}')
            if optimization_follows(sample.metadata):
                await snapshot_workspace(env, directory, sample.metadata)
                best = sample.metadata['tirx_best']
                # One budget for the whole episode: the second segment gets what the first left.
                turns_left = config['episode_turns'] - len(sample.metadata['tirx_events'])
                generated_left = (config['episode_generated_tokens']
                                  - sample.metadata['tirx_token_costs']['generated_tokens'])
                initial = continuation_observation(tool_result(best['report'], best['id'], best, messages=messages),
                    turns_left, context - len(sample.tokens),
                    lambda observation: len(tokenizer.encode(phase_options['format_observation'](observation),
                                                             add_special_tokens=False)),
                    generated_left=generated_left if limits == 'v11' else None)
                observation_ids = tokenizer.encode(phase_options['format_observation'](initial), add_special_tokens=False)
                if len(observation_ids) > 4096:
                    raise ValueError('Continuation observation exceeds the fixed observation cap')
                if turns_left <= 0 or generated_left <= 0:
                    # The first passing evaluate used the episode's last turn or tokens.
                    sample.metadata['tirx_termination'] = 'turn_limit' if turns_left <= 0 else 'generated_token_limit'
                    sample.status = sample.Status.TRUNCATED
                elif len(sample.tokens) + len(observation_ids) >= context:
                    # Context exhaustion is a policy budget outcome, not a lost grade.
                    # The acquisition finalizer already rechecked the incumbent.
                    sample.metadata['tirx_termination'] = 'optimization_context_limit'
                    sample.status = sample.Status.TRUNCATED
                else:
                    await run_episode(args, sample, tokenizer, infer, env, evaluate,
                        max_turns=turns_left, stop_on_correct=False,
                        max_generated_tokens=generated_left,
                        continuation_observation=initial, **phase_options)
        return export_episode(sample, allow_crossing=crossing, credit_mode=credit[0], credit_options=credit[1])
    except UngradedEpisode as error:
        placeholder = exclude_ungraded(sample, error, directory, evaluation)
        if placeholder is None:
            raise
        return [placeholder]
    except SandboxInfrastructureError as error:
        evidence = tracker.evidence(error, directory / 'commands',
                                    side_root=directory / 'evaluations' if tracker.call == 'evaluate' else None)
        save(directory / 'sandbox-failure.json', evidence)
        print(f'{directory.name}: {evidence["summary"]}', flush=True)
        if not excludes_sandbox_failure(error, evaluation):
            if evidence['step_pending']:
                raise SandboxInfrastructureError(evidence['summary']) from error
            raise
        sample.metadata['tirx_sandbox_failure'] = evidence
        return [exclude_ungraded(sample, error, directory, causes=[sandbox_failure_cause(evidence)])]
    finally:
        untrack()
        save(directory / 'episode.json', sample.to_dict())
